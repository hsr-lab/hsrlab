# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Perturbation modules: the ``stress`` fidelity level (physical-v1 + these).

Each module is a function ``module(env_cfg, ...) -> env_cfg`` that mutates ONE env-cfg INSTANCE in place
and returns it. They exist so that "physical-v1 with 2 steps of action delay and 20 mm pose error" is a
command-line choice rather than a new task class:

=============================  ===============================================================  ==================
module                         what it does                                                     reuses
=============================  ===============================================================  ==================
object_pose_noise(m)           uniform +-m (metres) on the object-derived policy observations   PickPlace perception arms
                               (object_position, object_ee_offset, object_target_offset)        (``PERCEIVED_OBJECT_TERMS``)
action_delay(n | (lo, hi))     wraps the ARM action term in ``DelayedActionCfg``                 PickPlace latency arms
mass_randomization((lo, hi))   object mass scaled per reset                                     ``randomize_rigid_body_mass``
friction_randomization(...)    object static/dynamic friction sampled at startup                ``randomize_rigid_body_material``
actuator_gain_randomization    arm-chain stiffness and damping scaled per reset                 ``randomize_actuator_gains``
=============================  ===============================================================  ==================

Rules (the internal v0.2-dev contract):

* a module never touches a class, a class default or a module-level constant: every object it puts
  on the cfg is NEW (noise cfgs, event terms) or a DEEP COPY (the wrapped action term), so a v0 class
  instantiated afterwards is byte-identical to one instantiated before (``tests/test_perturbations.py``);
* arguments are validated before anything is changed (the ``validate_*`` functions are pure Python and
  importable without Isaac Lab);
* every application is recorded on the cfg in ``hsrlab_perturbations`` (a new list each time), which
  lands in the run's ``params/env.yaml`` -- the provenance of a stress run is in the run directory;
* applying the same module twice is refused (it would silently stack).

Isaac Lab is imported lazily inside the appliers, so this module loads in plain Python.
"""

from __future__ import annotations

import copy
import math

MODULES = ("object_pose_noise", "action_delay", "mass_randomization", "friction_randomization",
           "actuator_gain_randomization")

#: Object-derived policy terms (``tasks/manager_based/pickplace/pickplace_env_cfg.py``
#: ``PERCEIVED_OBJECT_TERMS``; Grasp carries the first two). Duplicated as a fallback only for the pure
#: validator; the applier reads the task module's own constant.
_OBJECT_TERMS_FALLBACK = ("object_position", "object_ee_offset", "object_target_offset")

# Sanity bounds. Not physics claims -- guards against unit mistakes (mm for m, percent for scale).
MAX_POSE_NOISE_M = 0.20
MAX_DELAY_STEPS = 30
SCALE_BOUNDS = (0.05, 5.0)
FRICTION_BOUNDS = (0.0, 3.0)

PROVENANCE_ATTR = "hsrlab_perturbations"


class PerturbationError(ValueError):
    pass


# --------------------------------------------------------------------------------------------
# Validation (pure Python)
# --------------------------------------------------------------------------------------------

def _finite(x, name) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise PerturbationError(f"{name}: expected a number, got {x!r}") from None
    if not math.isfinite(v):
        raise PerturbationError(f"{name}: must be finite, got {x!r}")
    return v


def validate_object_pose_noise(magnitude_m) -> float:
    m = _finite(magnitude_m, "object_pose_noise")
    if not 0.0 < m <= MAX_POSE_NOISE_M:
        raise PerturbationError(
            f"object_pose_noise: magnitude is in METRES and must be in (0, {MAX_POSE_NOISE_M}], got {m} "
            "(20 mm = 0.02; the v0 tasks already carry +-0.005)")
    return m


def validate_action_delay(steps) -> int | tuple[int, int]:
    def _int(v):
        if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
            raise PerturbationError(f"action_delay: steps must be whole policy steps, got {v!r}")
        try:
            return int(v)
        except (TypeError, ValueError):
            raise PerturbationError(f"action_delay: steps must be an int or (min, max), got {steps!r}") from None

    if isinstance(steps, (tuple, list)):
        if len(steps) != 2:
            raise PerturbationError(f"action_delay: a range is (min, max), got {steps!r}")
        lo, hi = _int(steps[0]), _int(steps[1])
        if not 1 <= lo <= hi <= MAX_DELAY_STEPS:
            raise PerturbationError(f"action_delay: need 1 <= min <= max <= {MAX_DELAY_STEPS}, got ({lo}, {hi})")
        return lo if lo == hi else (lo, hi)
    n = _int(steps)
    if not 1 <= n <= MAX_DELAY_STEPS:
        raise PerturbationError(
            f"action_delay: need 1 <= steps <= {MAX_DELAY_STEPS} (a 0-step delay is no delay), got {n}")
    return n


def validate_range(name: str, r, bounds: tuple[float, float]) -> tuple[float, float]:
    if not isinstance(r, (tuple, list)) or len(r) != 2:
        raise PerturbationError(f"{name}: expected a (low, high) pair, got {r!r}")
    lo, hi = _finite(r[0], name), _finite(r[1], name)
    if not bounds[0] <= lo <= hi <= bounds[1]:
        raise PerturbationError(f"{name}: need {bounds[0]} <= low <= high <= {bounds[1]}, got ({lo}, {hi})")
    return lo, hi


def validate_scale_range(name: str, r) -> tuple[float, float]:
    lo, hi = validate_range(name, r, SCALE_BOUNDS)
    if lo == hi == 1.0:
        raise PerturbationError(f"{name}: (1.0, 1.0) changes nothing; omit the module")
    return lo, hi


def parse_pair(text: str, name: str) -> tuple[float, float]:
    """'0.8,1.2' or '0.8:1.2' -> (0.8, 1.2); used by the CLI."""
    parts = [p for p in str(text).replace(":", ",").split(",") if p.strip()]
    if len(parts) != 2:
        raise PerturbationError(f"{name}: expected LOW,HIGH, got {text!r}")
    return _finite(parts[0], name), _finite(parts[1], name)


def parse_delay(text: str):
    """'2' -> 2; '1,3' -> (1, 3); used by the CLI."""
    parts = [p for p in str(text).replace(":", ",").split(",") if p.strip()]
    if len(parts) == 1:
        return validate_action_delay(_finite(parts[0], "action_delay"))
    if len(parts) == 2:
        return validate_action_delay((_finite(parts[0], "action_delay"), _finite(parts[1], "action_delay")))
    raise PerturbationError(f"action_delay: expected N or MIN,MAX, got {text!r}")


def validate_spec(spec: dict) -> dict:
    """Normalise a ``{module: params}`` spec (the CLI's JSON hand-off). Unknown modules are refused."""
    out = {}
    for name, params in spec.items():
        if name not in MODULES:
            raise PerturbationError(f"unknown perturbation module {name!r}; known: {', '.join(MODULES)}")
        if name == "object_pose_noise":
            out[name] = {"magnitude_m": validate_object_pose_noise(params["magnitude_m"])}
        elif name == "action_delay":
            d = validate_action_delay(params["steps"])
            out[name] = {"steps": list(d) if isinstance(d, tuple) else d}
        elif name == "mass_randomization":
            out[name] = {"scale_range": list(validate_scale_range(name, params["scale_range"]))}
        elif name == "friction_randomization":
            s = validate_range(name, params["static_range"], FRICTION_BOUNDS)
            d = params.get("dynamic_range")
            d = validate_range(name, d, FRICTION_BOUNDS) if d is not None else s
            out[name] = {"static_range": list(s), "dynamic_range": list(d)}
        elif name == "actuator_gain_randomization":
            out[name] = {"scale_range": list(validate_scale_range(name, params["scale_range"]))}
    return out


# --------------------------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------------------------

def applied(env_cfg) -> list[dict]:
    return list(getattr(env_cfg, PROVENANCE_ATTR, None) or [])


def _record(env_cfg, module: str, params: dict, changed: list[str]) -> None:
    if any(p["module"] == module for p in applied(env_cfg)):
        raise PerturbationError(f"{module} is already applied to this cfg; applying it twice would stack")
    # A NEW list every time: never append to a list another cfg (or a class default) could share.
    setattr(env_cfg, PROVENANCE_ATTR, applied(env_cfg) + [{"module": module, "params": params, "changed": changed}])


def _check_fresh(env_cfg, module: str) -> None:
    if any(p["module"] == module for p in applied(env_cfg)):
        raise PerturbationError(f"{module} is already applied to this cfg; applying it twice would stack")


def _require_object(env_cfg, asset: str, module: str) -> None:
    if getattr(env_cfg.scene, asset, None) is None:
        raise PerturbationError(f"{module}: this task has no scene entity {asset!r} (Reach and Navigation have no object)")


# --------------------------------------------------------------------------------------------
# Modules
# --------------------------------------------------------------------------------------------

def object_pose_noise(env_cfg, magnitude_m: float, *, keep_at_evaluation: bool = True):
    """Uniform +-``magnitude_m`` on every object-derived policy observation present on the task.

    Replaces each term's ``noise`` with a NEW ``UniformNoiseCfg`` (the task's own +-5 mm is replaced, not
    added to -- the same semantics as the PickPlace perception arms). With ``keep_at_evaluation`` the
    policy group's corruption is switched on (as ``HSRPickPlaceEMAPerceptionEnvCfg_PLAY`` does): pose
    error is a property of the robot, not a training aid. Note that this also turns on the task's
    encoder noise on joint terms in a PLAY cfg, exactly as the perception PLAY arms do.
    """
    m = validate_object_pose_noise(magnitude_m)
    _check_fresh(env_cfg, "object_pose_noise")
    from isaaclab.utils.noise import UniformNoiseCfg

    try:
        from hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg import PERCEIVED_OBJECT_TERMS as terms
    except ImportError:  # pragma: no cover - only if the task module moves
        terms = _OBJECT_TERMS_FALLBACK
    policy = env_cfg.observations.policy
    present = [t for t in terms if getattr(policy, t, None) is not None]
    if not present:
        raise PerturbationError("object_pose_noise: this task has no object-derived policy observation")
    for t in present:
        getattr(policy, t).noise = UniformNoiseCfg(n_min=-m, n_max=m)
    changed = [f"observations.policy.{t}.noise" for t in present]
    if keep_at_evaluation:
        if not policy.enable_corruption:
            changed.append("observations.policy.enable_corruption")
        policy.enable_corruption = True
        env_cfg.evaluation_keeps_observation_noise = True
        changed.append("evaluation_keeps_observation_noise")
    _record(env_cfg, "object_pose_noise", {"magnitude_m": m, "terms": present,
                                           "keep_at_evaluation": keep_at_evaluation}, changed)
    return env_cfg


def action_delay(env_cfg, steps, *, term: str = "arm_action"):
    """Deliver the ``term`` action ``steps`` policy steps late (int, or inclusive (min, max) per episode).

    Only the arm is delayed by default, as in the PickPlace latency arms (delaying the gripper too would
    confound the delay with release timing). The wrapped term is a DEEP COPY of the task's.
    """
    d = validate_action_delay(steps)
    _check_fresh(env_cfg, "action_delay")
    import hsrlab.mdp as mdp

    inner = getattr(env_cfg.actions, term, None)
    if inner is None:
        raise PerturbationError(f"action_delay: this task has no action term {term!r}")
    if type(inner).__name__ == "DelayedActionCfg":
        raise PerturbationError(f"action_delay: {term} is already delayed by the task itself")
    wrapped = copy.deepcopy(inner)
    setattr(env_cfg.actions, term, mdp.DelayedActionCfg(asset_name=wrapped.asset_name, wrapped=wrapped, delay_steps=d))
    _record(env_cfg, "action_delay", {"steps": list(d) if isinstance(d, tuple) else d, "term": term},
            [f"actions.{term}"])
    return env_cfg


def mass_randomization(env_cfg, scale_range=(0.75, 1.25), *, asset: str = "object"):
    """Scale ``asset``'s mass by U(scale_range) at every reset (``randomize_rigid_body_mass``)."""
    lo, hi = validate_scale_range("mass_randomization", scale_range)
    _check_fresh(env_cfg, "mass_randomization")
    _require_object(env_cfg, asset, "mass_randomization")
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    import hsrlab.mdp as mdp

    env_cfg.events.stress_mass = EventTermCfg(
        func=mdp.randomize_rigid_body_mass, mode="reset",
        params={"asset_cfg": SceneEntityCfg(asset), "mass_distribution_params": (lo, hi), "operation": "scale"})
    _record(env_cfg, "mass_randomization", {"scale_range": [lo, hi], "asset": asset}, ["events.stress_mass"])
    return env_cfg


def friction_randomization(env_cfg, static_range=(0.9, 1.5), dynamic_range=None, *, asset: str = "object"):
    """Sample ``asset``'s friction at startup (``randomize_rigid_body_material``, 64 buckets).

    ``dynamic_range`` defaults to ``static_range``; ``make_consistent`` keeps dynamic <= static per sample.
    """
    s = validate_range("friction_randomization", static_range, FRICTION_BOUNDS)
    d = validate_range("friction_randomization", dynamic_range, FRICTION_BOUNDS) if dynamic_range is not None else s
    _check_fresh(env_cfg, "friction_randomization")
    _require_object(env_cfg, asset, "friction_randomization")
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    import hsrlab.mdp as mdp

    env_cfg.events.stress_friction = EventTermCfg(
        func=mdp.randomize_rigid_body_material, mode="startup",
        params={"asset_cfg": SceneEntityCfg(asset), "static_friction_range": s, "dynamic_friction_range": d,
                "restitution_range": (0.0, 0.0), "num_buckets": 64, "make_consistent": True})
    _record(env_cfg, "friction_randomization", {"static_range": list(s), "dynamic_range": list(d), "asset": asset},
            ["events.stress_friction"])
    return env_cfg


def actuator_gain_randomization(env_cfg, scale_range=(0.8, 1.2), *, joint_names=None):
    """Scale the arm chain's stiffness AND damping by U(scale_range) at every reset (``randomize_actuator_gains``).

    Default joints: ``hsrlab.robots.hsr.ARM_CHAIN_JOINTS`` (arm + wrist), as Grasp's ``medium`` DR. The
    gripper is deliberately excluded (its armature sits near a measured stability cliff).
    """
    lo, hi = validate_scale_range("actuator_gain_randomization", scale_range)
    _check_fresh(env_cfg, "actuator_gain_randomization")
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    import hsrlab.mdp as mdp

    if joint_names is None:
        from hsrlab.robots.hsr import ARM_CHAIN_JOINTS

        joint_names = ARM_CHAIN_JOINTS
    joints = list(joint_names)
    env_cfg.events.stress_actuator_gains = EventTermCfg(
        func=mdp.randomize_actuator_gains, mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=joints),
                "stiffness_distribution_params": (lo, hi), "damping_distribution_params": (lo, hi),
                "operation": "scale"})
    _record(env_cfg, "actuator_gain_randomization", {"scale_range": [lo, hi], "joints": joints},
            ["events.stress_actuator_gains"])
    return env_cfg


def apply_spec(env_cfg, spec: dict):
    """Apply a validated ``{module: params}`` spec in the fixed order of :data:`MODULES`."""
    spec = validate_spec(spec)
    for name in MODULES:
        if name not in spec:
            continue
        p = spec[name]
        if name == "object_pose_noise":
            object_pose_noise(env_cfg, p["magnitude_m"])
        elif name == "action_delay":
            s = p["steps"]
            action_delay(env_cfg, tuple(s) if isinstance(s, list) else s)
        elif name == "mass_randomization":
            mass_randomization(env_cfg, tuple(p["scale_range"]))
        elif name == "friction_randomization":
            friction_randomization(env_cfg, tuple(p["static_range"]), tuple(p["dynamic_range"]))
        elif name == "actuator_gain_randomization":
            actuator_gain_randomization(env_cfg, tuple(p["scale_range"]))
    return env_cfg
