"""Perturbation modules (``hsrlab.profiles.perturbations``): change exactly what they say, nothing shared.

The validators are pure Python and always run. The appliers need ``isaaclab`` importable (NOT a running
simulator: env cfgs instantiate without one, as in tests/test_physical_limits_v1.py), so they are
skipped under plain python3 and run under ``./hsrlab.sh -p -m pytest tests/test_perturbations.py``.

The v0 change-control rule (the internal v0.2-dev contract) is tested directly: a v0 class instantiated
AFTER the modules have been applied to another instance serialises identically to one instantiated
before, and no module-level constant moved.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("hsrlab_public_perturbations",
                                               ROOT / "source/hsrlab/hsrlab/profiles/perturbations.py")
P = sys.modules.get("hsrlab_public_perturbations") or importlib.util.module_from_spec(_spec)
if "hsrlab_public_perturbations" not in sys.modules:
    sys.modules["hsrlab_public_perturbations"] = P
    _spec.loader.exec_module(P)


# --- validation (pure) --------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -0.01, 0.5, float("nan"), "x", None])
def test_pose_noise_validation(bad):
    with pytest.raises(P.PerturbationError):
        P.validate_object_pose_noise(bad)


def test_pose_noise_accepts_metres():
    assert P.validate_object_pose_noise(0.02) == 0.02


@pytest.mark.parametrize("good,norm", [(1, 1), (2.0, 2), ((1, 3), (1, 3)), ([2, 2], 2)])
def test_delay_validation_accepts(good, norm):
    assert P.validate_action_delay(good) == norm


@pytest.mark.parametrize("bad", [0, -1, 1.5, (3, 1), (0, 2), (1, 2, 3), True, 31, "two"])
def test_delay_validation_refuses(bad):
    with pytest.raises(P.PerturbationError):
        P.validate_action_delay(bad)


@pytest.mark.parametrize("bad", [(1.2, 0.8), (0.0, 1.0), (1.0, 1.0), (0.5,), "0.8,1.2", (0.5, 9.0)])
def test_scale_range_validation(bad):
    with pytest.raises(P.PerturbationError):
        P.validate_scale_range("mass_randomization", bad)


def test_spec_validation_normalises_and_refuses_unknown_modules():
    assert P.validate_spec({"action_delay": {"steps": [2, 2]}}) == {"action_delay": {"steps": 2}}
    assert P.validate_spec({"friction_randomization": {"static_range": [0.8, 1.2]}}) == {
        "friction_randomization": {"static_range": [0.8, 1.2], "dynamic_range": [0.8, 1.2]}}
    with pytest.raises(P.PerturbationError, match="unknown"):
        P.validate_spec({"gravity": {}})


def test_cli_parsers():
    assert P.parse_delay("2") == 2 and P.parse_delay("1,3") == (1, 3) and P.parse_delay("1:3") == (1, 3)
    assert P.parse_pair("0.8,1.2", "m") == (0.8, 1.2)
    with pytest.raises(P.PerturbationError):
        P.parse_pair("0.8", "m")


# --- application (needs isaaclab importable) ----------------------------------------------------

isaaclab = None
try:  # importorskip at module level would also skip the pure tests above
    import isaaclab  # noqa: F401
except ImportError:
    pass
needs_isaaclab = pytest.mark.skipif(isaaclab is None, reason="needs the Isaac python (./hsrlab.sh -p -m pytest)")

PP = "hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg"
GR = "hsrlab.tasks.manager_based.grasp.grasp_env_cfg"
RE = "hsrlab.tasks.manager_based.reach.reach_env_cfg"


def _cls(mod, name):
    import importlib

    return getattr(importlib.import_module(mod), name)


def _dict(cfg):
    import re

    def norm(o):
        if isinstance(o, dict):
            return {str(k): norm(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [norm(v) for v in o]
        if isinstance(o, (str, int, float, bool)) or o is None:
            return re.sub(r" at 0x[0-9a-f]+", "", o) if isinstance(o, str) else o
        return re.sub(r" at 0x[0-9a-f]+", "", repr(o))
    return norm(cfg.to_dict())


def _changed(a, b, pre=""):
    out = set()
    for k in set(a) | set(b):
        if k not in a or k not in b:
            out.add(pre + k)
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out |= _changed(a[k], b[k], pre + k + ".")
        elif a[k] != b[k]:
            out.add(pre + k)
    return out


def _under(paths, prefixes):
    return all(any(p == q or p.startswith(q + ".") for q in prefixes) for p in paths)


PROV = {"hsrlab_perturbations"}

CASES = [
    # (module, kwargs, class to perturb, allowed changed top paths)
    ("object_pose_noise", {"magnitude_m": 0.02}, (PP, "HSRPickPlaceFreeGraspEMAEnvCfg"),
     {"observations.policy.object_position.noise", "observations.policy.object_ee_offset.noise",
      "observations.policy.object_target_offset.noise", "evaluation_keeps_observation_noise"}),
    ("object_pose_noise", {"magnitude_m": 0.02}, (GR, "HSRGraspSmoothLateEnvCfg_PLAY"),
     {"observations.policy.object_position.noise", "observations.policy.object_ee_offset.noise",
      "observations.policy.enable_corruption", "evaluation_keeps_observation_noise"}),
    ("action_delay", {"steps": 2}, (PP, "HSRPickPlaceFreeGraspEMAEnvCfg"), {"actions.arm_action"}),
    ("action_delay", {"steps": (1, 3)}, (RE, "HSRReachEnvCfg"), {"actions.arm_action"}),
    ("mass_randomization", {"scale_range": (0.8, 1.2)}, (PP, "HSRPickPlaceFreeGraspEMAEnvCfg"), {"events.stress_mass"}),
    ("friction_randomization", {"static_range": (0.8, 1.4)}, (GR, "HSRGraspSmoothLateEnvCfg"), {"events.stress_friction"}),
    ("actuator_gain_randomization", {"scale_range": (0.9, 1.1)}, (RE, "HSRReachEnvCfg"), {"events.stress_actuator_gains"}),
]


def _apply(module, cfg, kwargs):
    fn = getattr(P, module)
    args = list(kwargs.values())
    return fn(cfg, *args)


@needs_isaaclab
@pytest.mark.parametrize("module,kwargs,target,allowed", CASES, ids=[f"{c[0]}-{c[2][1]}" for c in CASES])
def test_module_changes_only_its_fields_and_records_itself(module, kwargs, target, allowed):
    cls = _cls(*target)
    reference = _dict(cls())
    cfg = cls()
    assert _apply(module, cfg, kwargs) is cfg
    changed = _changed(reference, _dict(cfg))
    assert changed, f"{module} changed nothing"
    assert _under(changed, allowed | PROV), sorted(changed - PROV)
    rec = P.applied(cfg)
    assert [r["module"] for r in rec] == [module]
    # and the class is untouched: a fresh instance is identical to the one taken before
    assert _dict(cls()) == reference


@needs_isaaclab
def test_object_pose_noise_values_and_fresh_noise_objects():
    cls = _cls(PP, "HSRPickPlaceFreeGraspEMAEnvCfg")
    a, b = cls(), cls()
    P.object_pose_noise(a, 0.02)
    for t in ("object_position", "object_ee_offset", "object_target_offset"):
        n = getattr(a.observations.policy, t).noise
        assert (n.n_min, n.n_max) == (-0.02, 0.02)
        assert n is not getattr(b.observations.policy, t).noise
        assert getattr(b.observations.policy, t).noise.n_max == 0.005    # the other instance keeps the v0 value
    assert a.observations.policy.joint_pos.noise.n_max == b.observations.policy.joint_pos.noise.n_max


@needs_isaaclab
def test_action_delay_wraps_a_deep_copy():
    cls = _cls(PP, "HSRPickPlaceFreeGraspEMAEnvCfg")
    cfg = cls()
    inner = cfg.actions.arm_action
    P.action_delay(cfg, 2)
    assert type(cfg.actions.arm_action).__name__ == "DelayedActionCfg"
    assert cfg.actions.arm_action.wrapped is not inner
    assert cfg.actions.arm_action.wrapped.to_dict() == inner.to_dict()
    assert cfg.actions.arm_action.delay_steps == 2
    with pytest.raises(P.PerturbationError, match="already"):
        P.action_delay(cfg, 1)


@needs_isaaclab
def test_action_delay_refuses_a_task_that_already_delays():
    cfg = _cls(PP, "HSRPickPlaceEMALatencyEnvCfg")()
    with pytest.raises(P.PerturbationError, match="already delayed"):
        P.action_delay(cfg, 1)


@needs_isaaclab
def test_objectless_task_refuses_object_modules():
    cfg = _cls(RE, "HSRReachEnvCfg")()
    for fn, args in ((P.object_pose_noise, (0.02,)), (P.mass_randomization, ((0.8, 1.2),)),
                     (P.friction_randomization, ((0.8, 1.2),))):
        with pytest.raises(P.PerturbationError):
            fn(cfg, *args)
    assert P.applied(cfg) == []


@needs_isaaclab
def test_validation_happens_before_any_change():
    cls = _cls(PP, "HSRPickPlaceFreeGraspEMAEnvCfg")
    cfg = cls()
    before = _dict(cfg)
    with pytest.raises(P.PerturbationError):
        P.object_pose_noise(cfg, 20)
    with pytest.raises(P.PerturbationError):
        P.mass_randomization(cfg, (1.2, 0.8))
    assert _dict(cfg) == before


@needs_isaaclab
def test_apply_spec_full_stack_and_module_constants_unchanged():
    import importlib

    pp = importlib.import_module(PP)
    from hsrlab import randomization
    from hsrlab.mdp.actions_cfg import DelayedActionCfg

    consts = (pp.ACTION_DELAY_STEPS, pp.PERCEPTION_OBJECT_NOISE_M, pp.PERCEIVED_OBJECT_TERMS,
              copy.deepcopy(randomization.LEVELS), DelayedActionCfg().delay_steps)
    cls = pp.HSRPickPlaceFreeGraspEMAEnvCfg
    reference = _dict(cls())
    cfg = cls()
    P.apply_spec(cfg, {"object_pose_noise": {"magnitude_m": 0.02}, "action_delay": {"steps": [1, 3]},
                       "mass_randomization": {"scale_range": [0.8, 1.2]},
                       "friction_randomization": {"static_range": [0.8, 1.4]},
                       "actuator_gain_randomization": {"scale_range": [0.9, 1.1]}})
    assert [r["module"] for r in P.applied(cfg)] == list(P.MODULES)
    json.dumps(P.applied(cfg))                          # provenance is plain data (lands in env.yaml)
    assert cfg.actions.arm_action.delay_steps == (1, 3)
    assert (pp.ACTION_DELAY_STEPS, pp.PERCEPTION_OBJECT_NOISE_M, pp.PERCEIVED_OBJECT_TERMS,
            randomization.LEVELS, DelayedActionCfg().delay_steps) == consts
    assert _dict(cls()) == reference


@needs_isaaclab
@pytest.mark.parametrize("target", [(PP, "HSRPickPlaceFreeGraspEMAEnvCfg_PLAY"), (PP, "HSRPickPlaceEMALatencyEnvCfg"),
                                    (GR, "HSRGraspSmoothLateEnvCfg"), (RE, "HSRReachEnvCfg_PLAY")])
def test_v0_classes_fingerprint_identically_after_perturbing_siblings(target):
    """The change-control fingerprint (v0.1 task-cfg fingerprint tool, dev tooling) of v0 classes, before and after."""
    import hashlib

    def fp(c):
        return hashlib.sha256(json.dumps(_dict(c), sort_keys=True).encode()).hexdigest()

    cls = _cls(*target)
    before = fp(cls())
    for mod, kwargs, tgt, _ in CASES:
        c = _cls(*tgt)()
        try:
            _apply(mod, c, kwargs)
        except P.PerturbationError:
            pass
    assert fp(cls()) == before
