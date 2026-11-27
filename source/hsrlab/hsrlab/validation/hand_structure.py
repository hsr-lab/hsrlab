# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-HAND: hand load-path structure study, H0 tooling (the internal DEV02-HAND plan).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. DIAGNOSTIC ONLY: every condition here is a temporary override
of the env cfg (and, for the mimic couplings, of the IN-MEMORY stage at spawn) on the
``HSR-{PickPlace,Grasp}-Physical-Play-v1.1`` ids only. Nothing here writes a file on disk, and nothing changes a
registered task.

Conditions (values fixed by the plan; never changed here):

* ``v11`` -- the v1.1 hand. The level caps hand_{l,r}_proximal / distal as Stage B (``registered`` = no change).
* ``A``   -- passive-chain compliance: hand_{l,r}_spring_proximal_joint stiffness k = 5.0 N.m/rad about q0 = 0,
  damping 0.5, limits unchanged; mimic_distal coupled to -q(spring) (A.2). Proximal / distal / motor drives as
  v1.1, the level capping proximal / distal as Stage B.
* ``B``   -- explicit motor path: proximal coupled to q(motor) x 1, distal to -q(motor) - 0.087 (URDF mimic,
  relative to its parent); proximal and distal drives removed (stiffness 0, passive damping 0.5);
  hand_motor_joint the only driven gripper joint (PD 500 / 100), capped per level (S/2 1.8, S 3.6, P 7.2,
  registered 20 N.m). Spring / mimic_distal as v1.1.
* ``C``   -- A + B.

Couplings use PhysX mimic constraints. This build's PhysX parses ``NewtonMimicAPI`` (and the deprecated
``PhysxMimicJointAPI``) on articulation joints -- the converted HSR asset already carries a NewtonMimicAPI on every
URDF ``<mimic>`` joint, and the H0 probe measured them ENFORCED (see ``MIMIC_ANGULAR_OFFSET_UNIT``). The spawn hook
only (re)authors what a condition needs, on the in-memory stage, and records before / after.

Everything at module level is pure python (no Isaac import), so the CLI refusals run before the simulator boots and
the metrics are unit-testable. Sim-side helpers import lazily.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence

# =================================================================================================
# Constants (plan, fixed)
# =================================================================================================

PLAN = "DEV02-HAND plan (internal record)"
TASKS = ("HSR-PickPlace-Physical-Play-v1.1", "HSR-Grasp-Physical-Play-v1.1")
HELD_OUT_SEEDS = (2024, 7, 4242)
CONDITIONS = ("v11", "A", "B", "C")
LEVELS = ("S/2", "S", "P", "registered")

MOTOR = "hand_motor_joint"
PROX = ("hand_l_proximal_joint", "hand_r_proximal_joint")
SPRING = ("hand_l_spring_proximal_joint", "hand_r_spring_proximal_joint")
MIMIC = ("hand_l_mimic_distal_joint", "hand_r_mimic_distal_joint")
DISTAL = ("hand_l_distal_joint", "hand_r_distal_joint")
#: The 9 hand DOFs, in the order every per-step vector here uses.
HAND_JOINTS = (MOTOR, PROX[0], SPRING[0], MIMIC[0], DISTAL[0], PROX[1], SPRING[1], MIMIC[1], DISTAL[1])
FINGERS = ("l", "r")
DRIVEN_GROUP, PASSIVE_GROUP = "gripper", "gripper_passive"

#: Stage B finger caps (proximal, distal) N.m per level, plus the S/2 the plan adds; registered = v1.1 (no cap).
FINGER_CAPS = {"S/2": (0.9, 0.25), "S": (1.8, 0.5), "P": (3.6, 1.0), "registered": None}
#: Condition B / C motor caps: 2 x the per-finger crank torque (URDF 1:1 virtual work); registered = 20.
MOTOR_CAPS = {"S/2": 1.8, "S": 3.6, "P": 7.2, "registered": 20.0}
SPRING_K = 5.0
SPRING_K_SENSITIVITY = (2.5, 10.0)  # H2 only, dev seed, descriptive
SPRING_Q0 = 0.0
PASSIVE_DAMPING = 0.5
MOTOR_GAINS = (500.0, 100.0)
DISTAL_OFFSET = -0.087  # rad, URDF <mimic> offset of hand_*_distal_joint against hand_motor_joint
CRANK_L = 0.070  # m, proximal/spring axis -> distal axis (Stage A, both robots)
LIMIT_TOL = 0.02  # rad: |q - limit| <= this counts as limit-occupied
SAT_FRAC = 0.98  # |applied| >= this x cap counts as saturated
COUPLING_TOL = 0.01  # rad: pre-registered selection rule for the coupling method
EQ_RATIO_RANGE = (0.5, 2.0)
JOINT_LIMITS = {MOTOR: (-0.798, 1.24), **{j: (-0.798, 1.24) for j in PROX}, **{j: (0.0, 0.698) for j in SPRING},
                **{j: (-0.698, 0.0) for j in MIMIC}, **{j: (-1.24, 0.798) for j in DISTAL}}

#: The PhysX NewtonMimicAPI parser reads ``newton:mimicCoef0`` of a revolute follower in DEGREES (schema doc:
#: "Units: distance or degrees"). Measured in H0 (dev seed 101, v1.1, free closure): the asset's
#: coef0 = -0.087 gives distal + motor = -0.00152 rad = -0.087 deg, i.e. the URDF's -0.087 RAD offset was imported
#: as -0.087 DEG. Condition B / C author the URDF offset as math.degrees(-0.087).
MIMIC_ANGULAR_OFFSET_UNIT = "deg"


def couplings_for(condition: str) -> dict[str, tuple[str, float, float]]:
    """follower -> (leader, coef1, coef0_rad) the condition REQUIRES (q_f = coef0 + coef1 * q_leader)."""
    out: dict[str, tuple[str, float, float]] = {}
    if condition in ("A", "C"):
        out.update({m: (s, -1.0, 0.0) for m, s in zip(MIMIC, SPRING)})
    if condition in ("B", "C"):
        out.update({p: (MOTOR, 1.0, 0.0) for p in PROX})
        out.update({d: (MOTOR, -1.0, DISTAL_OFFSET) for d in DISTAL})
    return out


#: Every URDF coupling, for the coupling-error log in every condition (v11 included).
URDF_COUPLINGS = {**{p: (MOTOR, 1.0, 0.0) for p in PROX}, **{m: (s, -1.0, 0.0) for m, s in zip(MIMIC, SPRING)},
                  **{d: (MOTOR, -1.0, DISTAL_OFFSET) for d in DISTAL}}


# =================================================================================================
# Request resolution (pure; runs before the app boots)
# =================================================================================================


def level_from_diag_grip(level: str | None) -> str:
    """validate_task's ``--diag_grip`` value -> a hand level (none -> registered)."""
    return "registered" if level in (None, "none") else str(level)


def hand_request(condition: str, level: str, task: str, seed: int | None, spring_k: float | None = None,
                 allow_k_sensitivity: bool = False) -> tuple[dict | None, str | None]:
    """Resolve a request. Returns ``(spec, None)`` or ``(None, refusal)``; ``condition == "none"`` -> (None, None).

    Refused: an unknown condition / level, any id outside :data:`TASKS`, a held-out seed when ``seed`` is given and
    the caller is a dev runner (``allow_k_sensitivity``), a spring k other than 5.0 unless the caller allows the H2
    sensitivity (then only k in {2.5, 5.0, 10.0} and only on a condition with a spring, A / C)."""
    condition = condition or "none"
    if condition == "none":
        return None, None
    if condition not in CONDITIONS:
        return None, f"--diag_hand/--condition {condition!r}: expected one of {', '.join(CONDITIONS)}"
    if level not in LEVELS:
        return None, f"level {level!r}: expected one of {', '.join(LEVELS)}"
    if task not in TASKS:
        return None, (f"DEV02-HAND condition refused on {task}: diagnostic conditions apply to {', '.join(TASKS)} "
                      f"only ({PLAN})")
    k = None
    if condition in ("A", "C"):
        k = SPRING_K if spring_k is None else float(spring_k)
        allowed = (SPRING_K, *SPRING_K_SENSITIVITY) if allow_k_sensitivity else (SPRING_K,)
        if not any(abs(k - a) < 1e-9 for a in allowed):
            return None, (f"spring k {k:g} refused: allowed {', '.join(f'{a:g}' for a in allowed)} N.m/rad "
                          + ("(H2 sensitivity)" if allow_k_sensitivity else "(the sensitivity k runs in H2 only)"))
    elif spring_k is not None:
        return None, f"spring k given for condition {condition}, which has no spring stiffness"
    spec = {"condition": condition, "level": level, "spring_k": k,
            "finger_caps": None, "motor_cap": None, "couplings": {f: list(v) for f, v in couplings_for(condition).items()}}
    if condition in ("v11", "A"):
        fc = FINGER_CAPS[level]
        spec["finger_caps"] = None if fc is None else {"proximal": fc[0], "distal": fc[1]}
    else:
        spec["motor_cap"] = MOTOR_CAPS[level]
    return spec, None


def refuse_held_out(seed: int | None) -> str | None:
    """Dev runners (H1 / H2) never touch the held-out seeds."""
    if seed is not None and int(seed) in HELD_OUT_SEEDS:
        return f"seed {seed} refused: {', '.join(map(str, HELD_OUT_SEEDS))} are the H3 held-out seeds (dev seeds only)"
    return None


def label(spec: Mapping | None) -> str:
    """One-line DIAGNOSTIC label for reports."""
    if spec is None:
        return ""
    c, lv = spec["condition"], spec["level"]
    parts = [f"DEV02-HAND condition {c} level {lv}"]
    if spec.get("spring_k") is not None:
        parts.append(f"spring k {spec['spring_k']:g} N.m/rad")
    if spec.get("finger_caps"):
        parts.append(f"proximal / distal caps {spec['finger_caps']['proximal']:g} / {spec['finger_caps']['distal']:g} "
                     "N.m")
    if spec.get("motor_cap") is not None:
        parts.append(f"motor cap {spec['motor_cap']:g} N.m, proximal / distal drives removed")
    return ("DIAGNOSTIC " + ", ".join(parts) + f" ({PLAN}) -- TASK MODIFIED, NOT A GATE RUN OF THE REGISTERED TASK")


# =================================================================================================
# Actuator plan (pure) and cfg override
# =================================================================================================


def joint_plan(spec: Mapping, base: Mapping[str, Mapping[str, float]]) -> dict[str, dict[str, float]]:
    """Per hand joint -> {stiffness, damping, effort_limit} the condition wants, starting from ``base`` (the v1.1
    values per joint). Only the entries the plan names change."""
    out = {j: dict(base[j]) for j in HAND_JOINTS}
    c, fc = spec["condition"], spec.get("finger_caps")
    if fc:
        for j in PROX:
            out[j]["effort_limit"] = float(fc["proximal"])
        for j in DISTAL:
            out[j]["effort_limit"] = float(fc["distal"])
    if c in ("A", "C"):
        for j in SPRING:
            out[j]["stiffness"] = float(spec["spring_k"])
            out[j]["damping"] = PASSIVE_DAMPING
    if c in ("B", "C"):
        for j in PROX + DISTAL:
            out[j]["stiffness"] = 0.0
            out[j]["damping"] = PASSIVE_DAMPING
        out[MOTOR]["stiffness"], out[MOTOR]["damping"] = MOTOR_GAINS
        out[MOTOR]["effort_limit"] = float(spec["motor_cap"])
    return out


def _resolve(current, joint: str) -> float:
    """Scalar-or-{regex: value} actuator parameter for one joint (Isaac Lab matching: fullmatch)."""
    import re

    if isinstance(current, (int, float)):
        return float(current)
    if isinstance(current, Mapping):
        hits = [float(v) for k, v in current.items() if re.fullmatch(k, joint)]
        if len(hits) != 1:
            raise ValueError(f"{joint}: {len(hits)} entries of {dict(current)!r} match (want exactly 1)")
        return hits[0]
    raise TypeError(f"unsupported actuator value {current!r} for {joint}")


_ATTR = {"stiffness": "stiffness", "damping": "damping", "effort_limit": "effort_limit_sim"}


def _base_from_cfg(actuators) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    base, group_of = {}, {}
    for g in (DRIVEN_GROUP, PASSIVE_GROUP):
        act = actuators[g]
        if getattr(act, "effort_limit", None) is not None:
            raise ValueError(f"actuators['{g}'].effort_limit is set; the override only knows effort_limit_sim")
        for j in act.joint_names_expr:
            if j not in HAND_JOINTS:
                raise ValueError(f"actuators['{g}'] holds {j}, not a hand joint (expected exact names)")
            group_of[j] = g
            base[j] = {k: _resolve(getattr(act, a), j) for k, a in _ATTR.items()}
    missing = [j for j in HAND_JOINTS if j not in base]
    if missing:
        raise ValueError(f"hand joints {missing} not in the gripper actuator groups")
    return base, group_of


def apply_hand_condition(env_cfg, spec: Mapping | None) -> dict | None:
    """Apply a resolved spec to ``env_cfg`` in place (before gym.make). None -> no-op, returns None.

    Changes: per-joint ``stiffness`` / ``damping`` / ``effort_limit_sim`` tables of the two gripper actuator groups
    (one exact-name entry per joint: Isaac Lab leaves an unmatched dict joint at zero), and -- for every condition --
    a spawn hook that records the mimic constraints on the in-memory stage, (re)authoring those the condition needs.
    """
    if spec is None:
        return None
    acts = env_cfg.scene.robot.actuators
    base, group_of = _base_from_cfg(acts)
    plan = joint_plan(spec, base)
    rec = {"groups": {}, "plan": plan, "base": base}
    for g in (DRIVEN_GROUP, PASSIVE_GROUP):
        act = acts[g]
        names = list(act.joint_names_expr)
        before = {a: (dict(getattr(act, a)) if isinstance(getattr(act, a), Mapping) else getattr(act, a))
                  for a in _ATTR.values()}
        for k, a in _ATTR.items():
            setattr(act, a, {j: float(plan[j][k]) for j in names})
        rec["groups"][g] = {"joints": names, "before": before,
                            "after": {a: dict(getattr(act, a)) for a in _ATTR.values()}}
    spawn = env_cfg.scene.robot.spawn
    rec["spawn_hook"] = install_mimic_spawn_hook(spawn, couplings_for(spec["condition"]))
    return rec


# =================================================================================================
# Mimic constraints on the in-memory stage (sim side; lazy imports)
# =================================================================================================

#: Filled by the spawn hook: one record per follower joint per env root (before / after).
MIMIC_STATE: dict = {"records": [], "error": None}


def mimic_coef0_authored(coef0_rad: float) -> float:
    """The value to author in ``newton:mimicCoef0`` for a revolute follower (see MIMIC_ANGULAR_OFFSET_UNIT)."""
    return math.degrees(coef0_rad) if MIMIC_ANGULAR_OFFSET_UNIT == "deg" else float(coef0_rad)


def install_mimic_spawn_hook(spawn_cfg, required: Mapping[str, tuple[str, float, float]]) -> dict:
    """Wrap ``spawn_cfg.func``: after the original spawn (and its cloning) every robot root's hand joints get their
    mimic state recorded, and each follower in ``required`` gets a NewtonMimicAPI with the required leader / coefs
    authored on the in-memory stage (nothing is saved to any layer file). Returns a description."""
    orig = spawn_cfg.func
    if getattr(orig, "_hsrlab_hand_hook", False):
        raise RuntimeError("hand-structure spawn hook already installed")
    req = {f: (l, float(c1), float(c0)) for f, (l, c1, c0) in required.items()}

    def hooked(prim_path, cfg, *a, **kw):
        prim = orig(prim_path, cfg, *a, **kw)
        try:
            from isaaclab.sim.utils.queries import find_matching_prim_paths

            stage = prim.GetStage()
            roots = find_matching_prim_paths(str(prim_path)) or [str(prim.GetPath())]
            for root in roots:
                MIMIC_STATE["records"].extend(author_mimics(stage, root, req))
        except Exception as e:  # noqa: BLE001
            MIMIC_STATE["error"] = f"{type(e).__name__}: {e}"
            raise
        return prim

    hooked._hsrlab_hand_hook = True  # type: ignore[attr-defined]
    hooked.__name__ = getattr(orig, "__name__", "spawn")
    spawn_cfg.func = hooked
    return {"wrapped": getattr(orig, "__name__", repr(orig)),
            "required": {f: {"leader": l, "coef1": c1, "coef0_rad": c0, "coef0_authored": mimic_coef0_authored(c0),
                             "coef0_unit": MIMIC_ANGULAR_OFFSET_UNIT} for f, (l, c1, c0) in req.items()}}


def _find_joint(stage, root: str, name: str):
    from pxr import Usd, UsdPhysics

    for p in Usd.PrimRange(stage.GetPrimAtPath(root)):
        if p.GetName() == name and p.IsA(UsdPhysics.Joint):
            return p
    return None


def read_mimic(prim) -> dict:
    """The NewtonMimicAPI / PhysxMimicJointAPI state authored on a joint prim."""
    schemas = list(prim.GetAppliedSchemas())
    out = {"schemas": [s for s in schemas if "Mimic" in s]}
    if "NewtonMimicAPI" in schemas:
        rel = prim.GetRelationship("newton:mimicJoint")
        out.update({"enabled": prim.GetAttribute("newton:mimicEnabled").Get(),
                    "leader": [str(t) for t in rel.GetTargets()] if rel else [],
                    "coef0": prim.GetAttribute("newton:mimicCoef0").Get(),
                    "coef1": prim.GetAttribute("newton:mimicCoef1").Get()})
    return out


def author_mimics(stage, root: str, required: Mapping[str, tuple[str, float, float]]) -> list[dict]:
    """Record every hand joint's mimic state under ``root``; author the required ones (in-memory stage only)."""
    from pxr import Sdf

    recs = []
    for name in HAND_JOINTS:
        p = _find_joint(stage, root, name)
        if p is None:
            recs.append({"root": root, "joint": name, "error": "joint prim not found"})
            continue
        before = read_mimic(p)
        rec = {"root": root, "joint": name, "path": str(p.GetPath()), "before": before}
        if name in required:
            leader, c1, c0 = required[name]
            lp = _find_joint(stage, root, leader)
            if lp is None:
                raise RuntimeError(f"mimic leader {leader} not found under {root}")
            if "NewtonMimicAPI" not in p.GetAppliedSchemas():
                p.AddAppliedSchema("NewtonMimicAPI")
            p.CreateAttribute("newton:mimicEnabled", Sdf.ValueTypeNames.Bool).Set(True)
            p.CreateAttribute("newton:mimicCoef1", Sdf.ValueTypeNames.Float).Set(float(c1))
            p.CreateAttribute("newton:mimicCoef0", Sdf.ValueTypeNames.Float).Set(float(mimic_coef0_authored(c0)))
            p.CreateRelationship("newton:mimicJoint").SetTargets([lp.GetPath()])
            rec["after"] = read_mimic(p)
            rec["authored"] = True
        recs.append(rec)
    return recs


def mimic_state_on_stage(robot_prim_path_regex: str) -> dict:
    """After the scene is built: the mimic state of every hand joint on every env's robot (all clones), read from
    the in-memory stage. -> {joint: [distinct states]} plus the number of roots read."""
    import omni.usd
    from isaaclab.sim.utils.queries import find_matching_prim_paths

    stage = omni.usd.get_context().get_stage()
    roots = find_matching_prim_paths(robot_prim_path_regex)
    recs = []
    for root in roots:
        for name in HAND_JOINTS:
            p = _find_joint(stage, root, name)
            recs.append({"root": root, "joint": name, "before": read_mimic(p)} if p is not None else
                        {"root": root, "joint": name, "error": "joint prim not found"})
    out = {j: d["before"] for j, d in mimic_summary(recs).items()}
    return {"roots": len(roots), "states": out}


def mimic_summary(records: Sequence[Mapping]) -> dict:
    """Per joint: the distinct before / after states over all env roots (should be one each)."""
    out: dict = {}
    for r in records:
        j = r["joint"]
        d = out.setdefault(j, {"roots": 0, "before": [], "after": [], "authored": False, "errors": []})
        d["roots"] += 1
        if "error" in r:
            d["errors"].append(r["error"])
            continue
        b = {k: v for k, v in r["before"].items()}
        b.pop("leader", None)
        b["leader"] = [x.rsplit("/", 1)[-1] for x in r["before"].get("leader", [])]
        if b not in d["before"]:
            d["before"].append(b)
        if r.get("authored"):
            d["authored"] = True
            a = dict(r["after"])
            a["leader"] = [x.rsplit("/", 1)[-1] for x in r["after"].get("leader", [])]
            if a not in d["after"]:
                d["after"].append(a)
    return out


# =================================================================================================
# Readback of the drive parameters in effect (sim side)
# =================================================================================================


def drive_params_in_effect(robot) -> dict[str, dict[str, list[float]]]:
    """Per source -> {param: per-joint value (env 0)} for the 9 hand joints: Isaac Lab data and PhysX view."""
    import torch

    jn = list(robot.joint_names)
    ids = [jn.index(j) for j in HAND_JOINTS]
    d = robot.data
    out = {"data": {"stiffness": d.joint_stiffness.torch[0, ids].tolist(),
                    "damping": d.joint_damping.torch[0, ids].tolist(),
                    "effort_limit": d.joint_effort_limits.torch[0, ids].tolist()}}
    try:
        import warp as wp

        def t(x):
            return x if isinstance(x, torch.Tensor) else wp.to_torch(x)

        v = robot.root_view
        out["physx"] = {"stiffness": t(v.get_dof_stiffnesses())[:, ids].tolist(),
                        "damping": t(v.get_dof_dampings())[:, ids].tolist(),
                        "effort_limit": t(v.get_dof_max_forces())[:, ids].tolist()}
    except Exception as e:  # noqa: BLE001
        out["physx_error"] = f"{type(e).__name__}: {e}"
    return out


def verify_drive_params(plan: Mapping[str, Mapping[str, float]], in_effect: Mapping, tol: float = 1e-4
                        ) -> tuple[bool, list[str]]:
    """Every source, every env (PhysX gives all envs), every hand joint matches the plan."""
    bad = []
    for src in ("data", "physx"):
        if src not in in_effect:
            bad.append(f"{src}: not read ({in_effect.get(src + '_error')})")
            continue
        for k in ("stiffness", "damping", "effort_limit"):
            vals = in_effect[src][k]
            rows = vals if (vals and isinstance(vals[0], list)) else [vals]
            for row in rows:
                for j, v in zip(HAND_JOINTS, row):
                    if abs(float(v) - float(plan[j][k])) > tol:
                        bad.append(f"{src}.{k}[{j}] {float(v):.4g} != {float(plan[j][k]):.4g}")
    return (not bad), sorted(set(bad))


def projected_joint_forces(robot):
    """(n, num_joints) PhysX projected joint forces (``get_dof_projected_joint_forces``): the incoming joint
    force/torque of each DOF's child link projected on the DOF's motion axis -- what the joint actually transmits,
    drive + limit + mimic constraint reactions included (N.m for revolute)."""
    import torch

    x = robot.root_view.get_dof_projected_joint_forces()
    if not isinstance(x, torch.Tensor):
        import warp as wp

        x = wp.to_torch(x)
    return x


# =================================================================================================
# Torque-path predictor (pure)
# =================================================================================================


def crank_angle(q_prox: float, q_spring: float) -> float:
    """alpha = q(proximal) + q(spring_proximal) (Stage A convention; left and right alike)."""
    return float(q_prox) + float(q_spring)


def r_vw(alpha: float) -> float:
    """Parallel-link virtual-work lever (m): L cos(alpha + 0.087), L = 0.070 m (Stage A §2)."""
    return CRANK_L * math.cos(float(alpha) - DISTAL_OFFSET)


def f_hat(tau_crank: float, alpha: float) -> float | None:
    """F-hat = tau_crank / r_vw(alpha) (N); None if the lever is not positive."""
    r = r_vw(alpha)
    return None if r <= 1e-6 else abs(float(tau_crank)) / r


#: tau_crank variants. Primary per condition = the plan's torque path; the rest are reported beside it.
#:   spring      k * q_spring              (A, C: the spring in series carries the crank torque)
#:   motor_half  |tau_motor| / 2           (B: motor -> coupling -> crank, 1:1 virtual work, two fingers)
#:   prox_drive  |tau_proximal drive|      (the finger drive, Stage B's reading)
#:   spring_proj |projected spring force|  (what the spring joint actually transmits, any condition)
FHAT_VARIANTS = ("spring", "motor_half", "prox_drive", "spring_proj")
PRIMARY_FHAT = {"v11": None, "A": "spring", "B": "motor_half", "C": None}
"""C: the plan fixes no F-hat for C ("A + B"); both its paths (spring, motor_half) are reported, none is primary."""


def tau_crank_variants(finger: int, q9: Sequence[float], applied9: Sequence[float], proj9: Sequence[float] | None,
                       spring_k: float | None) -> dict[str, float | None]:
    """Per finger (0 = left, 1 = right), from 9-vectors in :data:`HAND_JOINTS` order."""
    pi, si = (1, 2) if finger == 0 else (5, 6)
    return {"spring": None if not spring_k else float(spring_k) * (float(q9[si]) - SPRING_Q0),
            "motor_half": abs(float(applied9[0])) / 2.0,
            "prox_drive": abs(float(applied9[pi])),
            "spring_proj": None if proj9 is None else abs(float(proj9[si]))}


def coupling_errors(q9: Sequence[float], couplings: Mapping[str, tuple[str, float, float]] = URDF_COUPLINGS
                    ) -> dict[str, float]:
    """|q_follower - (coef0 + coef1 q_leader)| per follower (rad)."""
    q = dict(zip(HAND_JOINTS, (float(v) for v in q9)))
    return {f: abs(q[f] - (c0 + c1 * q[l])) for f, (l, c1, c0) in couplings.items()}


def at_limit(q: float, lo: float, hi: float, tol: float = LIMIT_TOL) -> bool:
    return abs(float(q) - lo) <= tol or abs(float(q) - hi) <= tol


def passive_limit_flags(q9: Sequence[float], tol: float = LIMIT_TOL) -> tuple[bool, bool]:
    """(left, right): spring_proximal OR mimic_distal within ``tol`` of one of its limits."""
    q = dict(zip(HAND_JOINTS, q9))
    out = []
    for s, m in zip(SPRING, MIMIC):
        out.append(at_limit(q[s], *JOINT_LIMITS[s], tol) or at_limit(q[m], *JOINT_LIMITS[m], tol))
    return out[0], out[1]


# =================================================================================================
# Accumulator (pure python)
# =================================================================================================


def _med(xs):
    v = [float(x) for x in xs if x is not None and x == x]
    return statistics.median(v) if v else None


def _r(v, d=4):
    return None if v is None else round(float(v), d)


class HandAccumulator:
    """Per-env hand-structure instrumentation over the steps a caller includes (held steps, or a static window).

    ``update(live, include, q9, applied9, proj9, caps9, force_l=None, force_r=None, obj_palm=None)``: 9-vectors in
    :data:`HAND_JOINTS` order. Every live step counts for the coupling error; included steps for the rest:

    * limit occupancy: fraction of included steps with spring_proximal OR mimic_distal within LIMIT_TOL of a limit,
      per finger and for either finger (``any``);
    * medians over included steps of q, applied torque (Isaac Lab estimate) and PhysX projected joint force;
    * saturation: fraction of included steps with |applied| >= SAT_FRAC x cap, per hand joint;
    * force per finger (median over included steps) and F-hat per variant (median); equilibrium ratio per finger
      = median F / median F-hat; the trial's ratio = the mean of the two fingers;
    * slip: max palm-frame object displacement from the first included step of each contiguous segment.
    """

    def __init__(self, n_envs: int, spring_k: float | None = None,
                 couplings: Mapping[str, tuple[str, float, float]] = URDF_COUPLINGS):
        self.n, self.k = int(n_envs), spring_k
        self.cpl = dict(couplings)
        self.steps = [0] * self.n
        self.occ = [[0, 0, 0] for _ in range(self.n)]  # left, right, any
        self.q = [[[] for _ in HAND_JOINTS] for _ in range(self.n)]
        self.app = [[[] for _ in HAND_JOINTS] for _ in range(self.n)]
        self.prj = [[[] for _ in HAND_JOINTS] for _ in range(self.n)]
        self.sat = [[0] * len(HAND_JOINTS) for _ in range(self.n)]
        self.f = [[[], []] for _ in range(self.n)]
        self.fh = [{v: [[], []] for v in FHAT_VARIANTS} for _ in range(self.n)]
        self.cerr_max = [{f: 0.0 for f in self.cpl} for _ in range(self.n)]
        self.cerr = [{f: [] for f in self.cpl} for _ in range(self.n)]
        self.cerr_inc_max = [{f: 0.0 for f in self.cpl} for _ in range(self.n)]
        self.live_steps = [0] * self.n
        self.ref = [None] * self.n
        self.slip = [None] * self.n

    def update(self, live, include, q9, applied9, proj9, caps9, force_l=None, force_r=None, obj_palm=None) -> None:
        for i in range(self.n):
            if not bool(live[i]):
                self.ref[i] = None
                continue
            self.live_steps[i] += 1
            ce = coupling_errors(q9[i], self.cpl)
            for f, e in ce.items():
                self.cerr_max[i][f] = max(self.cerr_max[i][f], e)
                self.cerr[i][f].append(e)
            if not bool(include[i]):
                self.ref[i] = None
                continue
            for f, e in ce.items():
                self.cerr_inc_max[i][f] = max(self.cerr_inc_max[i][f], e)
            self.steps[i] += 1
            l, r = passive_limit_flags(q9[i])
            self.occ[i][0] += int(l)
            self.occ[i][1] += int(r)
            self.occ[i][2] += int(l or r)
            p9 = proj9[i] if proj9 is not None else None
            for j in range(len(HAND_JOINTS)):
                self.q[i][j].append(float(q9[i][j]))
                self.app[i][j].append(float(applied9[i][j]))
                if p9 is not None:
                    self.prj[i][j].append(float(p9[j]))
                if abs(float(applied9[i][j])) >= SAT_FRAC * float(caps9[i][j]):
                    self.sat[i][j] += 1
            for fi, (pi, si) in enumerate(((1, 2), (5, 6))):
                alpha = crank_angle(q9[i][pi], q9[i][si])
                for v, tau in tau_crank_variants(fi, q9[i], applied9[i], p9, self.k).items():
                    self.fh[i][v][fi].append(None if tau is None else f_hat(tau, alpha))
            if force_l is not None and force_r is not None:
                self.f[i][0].append(float(force_l[i]))
                self.f[i][1].append(float(force_r[i]))
            if obj_palm is not None:
                p = [float(x) for x in obj_palm[i]]
                if self.ref[i] is None:
                    self.ref[i] = p
                d = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, self.ref[i])))
                self.slip[i] = d if self.slip[i] is None else max(self.slip[i], d)

    def row(self, i: int) -> dict:
        n = self.steps[i]
        out: dict = {"steps": n, "live_steps": self.live_steps[i]}
        out["coupling_error_max_rad"] = {f: _r(v, 5) for f, v in self.cerr_max[i].items()}
        out["coupling_error_median_rad"] = {f: _r(_med(v), 5) for f, v in self.cerr[i].items()}
        out["coupling_error_max_included_rad"] = {f: _r(v, 5) for f, v in self.cerr_inc_max[i].items()} if n else None
        if not n:
            out.update({"limit_occupancy": None, "q_median": None, "applied_median_Nm": None,
                        "projected_median_Nm": None, "saturation_frac": None, "force_median_N": None,
                        "fhat_median_N": None, "eq_ratio": None, "slip_max_m": None})
            return out
        out["limit_occupancy"] = {"l": _r(self.occ[i][0] / n), "r": _r(self.occ[i][1] / n),
                                  "any": _r(self.occ[i][2] / n)}
        out["q_median"] = {j: _r(_med(v)) for j, v in zip(HAND_JOINTS, self.q[i])}
        out["applied_median_Nm"] = {j: _r(_med(v)) for j, v in zip(HAND_JOINTS, self.app[i])}
        out["projected_median_Nm"] = ({j: _r(_med(v)) for j, v in zip(HAND_JOINTS, self.prj[i])}
                                      if self.prj[i][0] else None)
        out["saturation_frac"] = {j: _r(s / n) for j, s in zip(HAND_JOINTS, self.sat[i])}
        fm = [_med(self.f[i][0]), _med(self.f[i][1])] if self.f[i][0] else None
        out["force_median_N"] = None if fm is None else [_r(x, 3) for x in fm]
        fh = {v: [_med(self.fh[i][v][0]), _med(self.fh[i][v][1])] for v in FHAT_VARIANTS}
        out["fhat_median_N"] = {v: [_r(x, 3) for x in p] for v, p in fh.items()}
        eq = {}
        for v, p in fh.items():
            if fm is None or any(x is None or x <= 0 for x in p):
                eq[v] = None
                continue
            lr = [fm[0] / p[0], fm[1] / p[1]]
            eq[v] = {"l": _r(lr[0]), "r": _r(lr[1]), "mean": _r((lr[0] + lr[1]) / 2)}
        out["eq_ratio"] = eq
        out["slip_max_m"] = _r(self.slip[i], 5)
        return out


def _spread(xs) -> dict:
    v = sorted(float(x) for x in xs if x is not None and x == x)
    if not v:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {"n": len(v), "median": round(statistics.median(v), 5), "min": round(v[0], 5), "max": round(v[-1], 5)}


def hand_summary(rows: Sequence[Mapping | None], primary: str | None = None) -> dict:
    """Pool per-trial :meth:`HandAccumulator.row` records: medians over trials (with min / max)."""
    d = [x for x in rows if x]
    used = [x for x in d if x["steps"]]
    out: dict = {"trials": len(d), "trials_with_steps": len(used), "primary_fhat": primary}
    out["limit_occupancy_any"] = _spread(x["limit_occupancy"]["any"] for x in used)
    out["limit_occupancy_l"] = _spread(x["limit_occupancy"]["l"] for x in used)
    out["limit_occupancy_r"] = _spread(x["limit_occupancy"]["r"] for x in used)
    fm = [x["force_median_N"] for x in used if x.get("force_median_N")]
    out["force_per_finger_N"] = _spread((p[0] + p[1]) / 2 for p in fm)
    out["force_left_N"] = _spread(p[0] for p in fm)
    out["force_right_N"] = _spread(p[1] for p in fm)
    out["eq_ratio"] = {v: _spread(((x["eq_ratio"] or {}).get(v) or {}).get("mean") for x in used)
                       for v in FHAT_VARIANTS}
    out["fhat_per_finger_N"] = {v: _spread(None if None in x["fhat_median_N"][v] else
                                           (x["fhat_median_N"][v][0] + x["fhat_median_N"][v][1]) / 2 for x in used)
                                for v in FHAT_VARIANTS}
    js = list(HAND_JOINTS)
    out["applied_median_Nm"] = {j: _spread(x["applied_median_Nm"][j] for x in used) for j in js}
    out["projected_median_Nm"] = {j: _spread((x["projected_median_Nm"] or {}).get(j) for x in used) for j in js}
    out["q_median"] = {j: _spread(x["q_median"][j] for x in used) for j in js}
    out["saturation_frac"] = {j: _spread(x["saturation_frac"][j] for x in used) for j in js}
    cf = list((d[0]["coupling_error_max_rad"] if d else {}).keys())
    out["coupling_error_max_rad"] = {f: _spread(x["coupling_error_max_rad"][f] for x in d) for f in cf}
    out["slip_max_m"] = _spread(x["slip_max_m"] for x in used)
    return out


def coupling_selection(errors_max: Mapping[str, float | None], required: Sequence[str]) -> dict:
    """Pre-registered rule: PhysX mimic if it holds every REQUIRED coupling's error <= COUPLING_TOL (H1)."""
    req = list(required)
    worst = max((float(errors_max[f]) for f in req if errors_max.get(f) is not None), default=None)
    ok = bool(req) and worst is not None and worst <= COUPLING_TOL and all(errors_max.get(f) is not None for f in req)
    return {"required": req, "worst_error_rad": worst, "tol_rad": COUPLING_TOL,
            "physx_mimic_holds": ok if req else None,
            "method": ("physx_mimic" if ok else "software") if req else "n/a (no coupling required)"}
