# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""CONFIG layer of the model auditor: checks on an instantiated env cfg. No simulator needed.

Everything here reads attributes of the cfg object only (``scene.robot.actuators``, ``actions``,
``observations``, ``scene``); the decisions are delegated to :mod:`hsrlab.audit.rules`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from . import rules as R
from .report import Finding

#: Joint -> report section.
ARM_JOINTS = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
TORSO_JOINTS = ["torso_lift_joint", "head_pan_joint", "head_tilt_joint"]
PLANAR_BASE_JOINTS = ["odom_x_joint", "odom_y_joint", "odom_t_joint"]
GROUP_SECTION = {"arm": "Arm", "torso": "Torso", "head": "Torso", "gripper": "Hand", "gripper_passive": "Hand",
                 "base": "Base", "passive_wheels": "Base"}
#: Groups that are position-driven and must have a positive stiffness.
POSITION_GROUPS = ("arm", "torso", "head", "gripper")


def joint_section(name: str) -> str:
    if name.startswith(("arm_", "wrist_")):
        return "Arm"
    if name.startswith(("torso", "head")):
        return "Torso"
    if name.startswith("hand_"):
        return "Hand"
    return "Base"


def body_section(name: str) -> str:
    return joint_section(name)


def _cls_path(x) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, type):
        return f"{x.__module__}:{x.__name__}"
    return repr(x)


def action_terms_as_dicts(actions_cfg) -> dict[str, dict]:
    """``{term: {class_type, joint_names, wrapped?, delay_steps?, cfg_type}}`` for every active term."""
    out = {}
    for name, t in vars(actions_cfg).items():
        if t is None or not hasattr(t, "class_type"):
            continue
        out[name] = _term_dict(t)
    return out


def _term_dict(t) -> dict:
    d = {"cfg_type": type(t).__name__, "class_type": _cls_path(getattr(t, "class_type", "")),
         "joint_names": list(getattr(t, "joint_names", None) or [])}
    if hasattr(t, "delay_steps"):
        d["delay_steps"] = getattr(t, "delay_steps")
    if getattr(t, "wrapped", None) is not None:
        d["wrapped"] = _term_dict(t.wrapped)
    if getattr(t, "planar", None) is not None:
        d["planar"] = _term_dict(t.planar)
    for k in ("max_lin_vel", "max_ang_vel", "alpha", "scale"):
        if hasattr(t, k):
            v = getattr(t, k)
            d[k] = v if isinstance(v, (int, float, str, type(None))) else repr(v)
    return d


def _inner(d: dict) -> dict:
    while "wrapped" in d:
        d = d["wrapped"]
    return d


def _joint_names_of(d: dict) -> list[str]:
    d = _inner(d)
    if d.get("joint_names"):
        return d["joint_names"]
    if "planar" in d:
        return d["planar"].get("joint_names", [])
    return []


def resolve_groups(actuators: Mapping, joints: list[str]) -> dict[str, list[str]]:
    return {g: [j for j in joints if any(re.fullmatch(e, j) for e in a.joint_names_expr)]
            for g, a in actuators.items()}


def check_config(cfg, task_id: str, joints: list[str] | None = None, level_profile: str | None = None) -> list[Finding]:
    """All CONFIG-layer findings for ``cfg``. ``joints``: the articulation's joint names if known
    (from a build); otherwise taken from ``hsrlab.robots.hsr`` constants."""
    from ..robots import hsr as H

    F: list[Finding] = []
    act = cfg.scene.robot.actuators
    if joints is None:
        joints = (H.BASE_JOINTS + H.TORSO_JOINTS + H.ARM_CHAIN_JOINTS + H.HEAD_JOINTS + H.GRIPPER_JOINTS
                  + H.PASSIVE_BASE_JOINTS)
    groups = resolve_groups(act, joints)

    # --- joint assignment: every joint claimed by exactly one actuator group --------------------
    owners: dict[str, list[str]] = {j: [g for g, js in groups.items() if j in js] for j in joints}
    for sec in ("Arm", "Torso", "Hand", "Base"):
        sj = [j for j in joints if joint_section(j) == sec]
        bad0 = [j for j in sj if not owners[j]]
        bad2 = [f"{j}->{owners[j]}" for j in sj if len(owners[j]) > 1]
        if bad0 or bad2:
            F.append(Finding(sec, "actuator joint assignment",
                             f"unclaimed {bad0} / claimed twice {bad2}", "structural"))
        else:
            gs = sorted({owners[j][0] for j in sj})
            F.append(Finding(sec, "actuator joint assignment",
                             f"{len(sj)} joints, each in exactly one group ({', '.join(gs)})", "pass"))

    # --- per-group gains / effort / velocity table ---------------------------------------------
    for g, a in act.items():
        sec = GROUP_SECTION.get(g, "Base")
        gj = groups.get(g, [])
        stiff, damp, eff = a.stiffness, a.damping, a.effort_limit_sim
        F.append(Finding(sec, f"actuator `{g}` gains", f"{type(a).__name__} joints={len(gj)} stiffness={stiff} "
                         f"damping={damp} effort_limit_sim={eff}", "info"))
        if g in POSITION_GROUPS:
            vals = R.resolve_table(gj, stiff)
            zero = [j for j, v in vals.items() if not v]
            if zero:
                F.append(Finding(sec, f"actuator `{g}` stiffness", f"position group with zero/absent stiffness on {zero}",
                                 "structural"))
        kind, unc, dead = R.velocity_table_coverage(gj, a.velocity_limit_sim)
        if kind == "partial" or dead:
            F.append(Finding(sec, f"velocity_limit_sim `{g}` completeness",
                             f"partial table {a.velocity_limit_sim!r}: uncovered {unc}, dead keys {dead} -- Isaac Lab "
                             f"writes 0.0 to uncovered joints of the group (measured 2026-10-31), freezing them",
                             "structural"))
        elif kind == "absent":
            if g in ("arm", "torso"):
                F.append(Finding(sec, f"velocity_limit_sim `{g}`",
                                 "None -> the converted asset's maxJointVelocity applies (checked in the built layer)",
                                 "info"))
        else:
            F.append(Finding(sec, f"velocity_limit_sim `{g}` completeness",
                             f"{kind}: {a.velocity_limit_sim!r}", "pass"))
            vals = R.resolve_table(gj, a.velocity_limit_sim)
            for j, v in vals.items():
                src = R.VENDOR_VELOCITY_LIMITS.get(j)
                if j in ("arm_lift_joint", "torso_lift_joint", "odom_x_joint", "odom_y_joint"):
                    ok, why = R.prismatic_velocity_verdict(j, v, src)
                    cls = "pass" if ok else ("gap" if j.startswith("odom") else "physical")
                    F.append(Finding(sec, f"prismatic velocity units (cfg) {j}", why, cls, None if ok else "N45"))
                elif src is not None and v is not None and abs(v - src) > 1e-6:
                    F.append(Finding(sec, f"revolute velocity limit (cfg) {j}",
                                     f"{v:g} rad/s, vendor URDF {src:g} rad/s", "advisory"))
    # --- action terms vs actuated joints ---------------------------------------------------------
    terms = action_terms_as_dicts(cfg.actions)
    commanded: set[str] = set()
    for name, d in terms.items():
        jn = _joint_names_of(d)
        resolved = [j for j in joints if any(re.fullmatch(e, j) for e in jn)]
        missing_expr = [e for e in jn if not any(re.fullmatch(e, j) for j in joints)]
        commanded.update(resolved)
        sec = joint_section(resolved[0]) if resolved else "Arm"
        passive = [j for j in resolved if owners.get(j) and owners[j][0] in ("gripper_passive", "passive_wheels")]
        if missing_expr or passive:
            F.append(Finding(sec, f"action `{name}` joints",
                             f"unresolved {missing_expr}, writes passive joints {passive}", "structural"))
        else:
            inner = _inner(d)
            extra = f", delay_steps={d['delay_steps']}" if "delay_steps" in d else ""
            F.append(Finding(sec, f"action `{name}` joints",
                             f"{inner['cfg_type']} -> {len(resolved)} actuated joints {resolved}{extra}", "pass"))
    arm_uncmd = [j for j in ARM_JOINTS if j not in commanded]
    if arm_uncmd and any(j in commanded for j in ARM_JOINTS):
        F.append(Finding("Arm", "arm joints commanded", f"arm joints with no action term: {arm_uncmd}", "advisory"))

    # --- torso: N32 -------------------------------------------------------------------------------
    torso_writers = R.writes_torso(terms)
    if torso_writers:
        F.append(Finding("Torso", "torso_lift target written by action path", f"yes: {torso_writers}", "pass", "N32"))
    else:
        F.append(Finding("Torso", "torso_lift target written by action path",
                         "no action term writes torso_lift_joint; its actuator holds 0.0 while the URDF mimic "
                         "(0.5 x arm_lift) drags it -- measured 20-48 mm arm-height sag", "gap", "N32"))
    hd = [j for j in ("head_pan_joint", "head_tilt_joint") if j in commanded]
    F.append(Finding("Torso", "head commanded", f"{hd or 'no'} (head held at its default pose)", "info"))

    # --- base ------------------------------------------------------------------------------------
    planar = [j for j in PLANAR_BASE_JOINTS if j in joints]
    base_cmd = [j for j in planar if j in commanded]
    if planar:
        how = (f"commanded by the policy ({base_cmd})" if base_cmd else
               f"held by the `base` drive (stiffness {act['base'].stiffness if 'base' in act else '?'})")
        F.append(Finding("Base", "planar base", f"virtual joints {planar} present, {how} -- ABSTRACTED "
                         "(no wheel dynamics, no measured lag/stopping encoded)", "gap"))
    wheels = groups.get("passive_wheels", [])
    if wheels:
        F.append(Finding("Base", "wheel joints", f"{len(wheels)} wheel/caster joints present and undriven "
                         f"(stiffness {act['passive_wheels'].stiffness}); the base moves via the virtual joints",
                         "advisory"))

    # --- hand ------------------------------------------------------------------------------------
    if "gripper" in act:
        F.append(Finding("Hand", "grip force", f"gripper effort_limit_sim={act['gripper'].effort_limit_sim} is an "
                         "engineering value; the real grip force is UNKNOWN (encoded_in_sim: false)", "gap"))

    # --- N42: HSR-C actuators equal the HSR-B parent's --------------------------------------------
    cls = type(cfg)
    if R.is_hsrc_variant(cls):
        parent = R.nearest_hsrb_parent(cls)
        if parent is None:
            F.append(Finding("Arm", "HSR-C actuators == HSR-B parent", f"{cls.__name__}: no HSR-B parent in MRO",
                             "structural", "N42"))
        else:
            diffs = R.actuator_diffs({g: a.to_dict() for g, a in act.items()},
                                     {g: a.to_dict() for g, a in parent().scene.robot.actuators.items()})
            F.append(Finding("Arm", "HSR-C actuators == HSR-B parent",
                             f"{cls.__name__} vs {parent.__name__}: " + ("identical" if not diffs else "; ".join(diffs)),
                             "pass" if not diffs else "structural", "N42"))
    else:
        F.append(Finding("Arm", "HSR-C actuators == HSR-B parent", f"{cls.__name__} is not an HSR-C variant", "info", "N42"))

    # --- observations: privileged terms in the actor ------------------------------------------------
    F.extend(check_observations(cfg))
    # --- sensors declared in the scene ------------------------------------------------------------
    sens = []
    for k, v in vars(cfg.scene).items():
        tn = type(v).__name__
        if tn.endswith("Cfg") and any(s in tn for s in ("Sensor", "Camera", "Transformer", "RayCaster")):
            sens.append(f"{k}:{tn}")
    F.append(Finding("Sensors", "scene sensors (cfg)", ", ".join(sens) or "none", "info"))
    return F


def check_observations(cfg) -> list[Finding]:
    F = []
    obs = cfg.observations
    groups = {k: v for k, v in vars(obs).items() if v is not None and hasattr(v, "enable_corruption")}
    actor = groups.get("policy")
    if actor is None:
        F.append(Finding("Sensors", "actor observation group", "no `policy` group", "structural"))
        return F
    priv, stand = [], []
    for k, t in vars(actor).items():
        if not hasattr(t, "func"):
            continue
        fn = getattr(t.func, "__name__", str(t.func))
        c = R.classify_obs_term(fn)
        if c == "privileged":
            priv.append(f"{k}({fn})")
        elif c == "perception_standin":
            stand.append(f"{k}({fn})")
    F.append(Finding("Sensors", "privileged terms in actor",
                     ("none" if not priv else ", ".join(priv) + " -- simulator ground truth no real HSR provides"),
                     "pass" if not priv else "physical"))
    if stand:
        F.append(Finding("Sensors", "perception stand-ins in actor",
                         ", ".join(stand) + " -- simulator ground truth (noised in training) standing in for perception",
                         "info"))
    F.append(Finding("Sensors", "actor corruption", f"enable_corruption={actor.enable_corruption}", "info"))
    for g, grp in groups.items():
        if g == "policy":
            continue
        terms = [f"{k}({getattr(t.func, '__name__', t.func)})" for k, t in vars(grp).items() if hasattr(t, "func")]
        F.append(Finding("Sensors", f"critic-only group `{g}`", ", ".join(terms), "info"))
    return F
