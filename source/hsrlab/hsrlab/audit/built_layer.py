# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""BUILT layer of the model auditor: read the PhysX articulation back and check what the solver
will actually integrate. Needs a running SimulationApp and a built env (num_envs 1-4).

Values are read through ``robot.root_view`` (the PhysX tensor view: ``get_dof_max_velocities``,
``get_dof_stiffnesses``, ``get_dof_dampings``, ``get_dof_max_forces``, ``get_dof_limits``,
``get_dof_types``, ``get_masses``, ``get_coms``, ``get_inertias``) -- the same getters
internal file probe_hand_dynamics.py (not released) uses -- never from the cfg, so a cfg that was not applied shows up.
"""

from __future__ import annotations

import math

from . import rules as R
from .config_layer import body_section, joint_section, resolve_groups
from .report import Finding

VIRTUAL_BODIES = ("odom_root_link", "odom_x_link", "odom_y_link")
PRISMATIC = 1  # PhysX DOF type code (0 revolute, 1 prismatic), verified on hsrb4s 2026-10-31


def _t(x):
    import torch

    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, "torch"):
        return x.torch
    import warp as wp

    return wp.to_torch(x)


def read_articulation(robot) -> dict:
    """Plain-python snapshot of env 0's articulation (lists, floats)."""
    v = robot.root_view
    nb, nj = robot.num_bodies, robot.num_joints

    def row(getter, width=None):
        x = _t(getter()).reshape(robot.num_instances, -1)[0].detach().cpu().tolist()
        if width:
            return [x[i * width:(i + 1) * width] for i in range(len(x) // width)]
        return x

    return {
        "joints": list(robot.joint_names),
        "bodies": list(robot.body_names),
        "dof_types": [int(t) for t in row(v.get_dof_types)][:nj],
        "max_velocity": row(v.get_dof_max_velocities),
        "stiffness": row(v.get_dof_stiffnesses),
        "damping": row(v.get_dof_dampings),
        "max_force": row(v.get_dof_max_forces),
        "armature": row(v.get_dof_armatures),
        "limits": row(v.get_dof_limits, 2),
        "mass": row(v.get_masses)[:nb],
        "com": row(v.get_coms, 7)[:nb],
        "inertia": row(v.get_inertias, 9)[:nb],
    }


def body_extents(robot_prim_path: str, body_names: list[str]) -> dict[str, list[float] | None]:
    """Axis-aligned size of each body's OWN geometry (child rigid bodies pruned), in the body frame."""
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from ..robots.hsr import resolve_body_prim_path

    stage = omni.usd.get_context().get_stage()
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide]
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes)
    out: dict[str, list[float] | None] = {}
    for b in body_names:
        try:
            prim = stage.GetPrimAtPath(resolve_body_prim_path(stage, robot_prim_path, b))
        except Exception:
            out[b] = None
            continue
        rng = Gf.Range3d()

        def visit(p):
            for c in p.GetFilteredChildren(Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
                if c.HasAPI(UsdPhysics.RigidBodyAPI):
                    continue
                if c.IsA(UsdGeom.Gprim) or c.IsInstance():
                    r = cache.ComputeRelativeBound(c, prim).ComputeAlignedRange()
                    if not r.IsEmpty():
                        rng.UnionWith(r)
                else:
                    visit(c)

        visit(prim)
        out[b] = None if rng.IsEmpty() else [float(x) for x in rng.GetSize()]
    return out


def _close(a: float, b: float, rel: float = 1e-4, abs_: float = 1e-6) -> bool:
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def check_built(snap: dict, cfg, extents: dict | None = None, sensors: dict | None = None,
                urdf: dict | None = None) -> list[Finding]:
    """All BUILT-layer findings from a :func:`read_articulation` snapshot and the env cfg.

    ``urdf``: :func:`rules.parse_urdf` of the URDF the asset was generated from. When given, its
    joint velocity limits are the "intended source" for the unit check and its masses (after
    fixed-joint merging) are compared with the built bodies; otherwise the vendor table is used.
    """
    F: list[Finding] = []
    vendor = dict(R.VENDOR_VELOCITY_LIMITS)
    if urdf is not None:
        vendor.update({j: d["velocity"] for j, d in urdf["joints"].items()
                       if d["type"] != "fixed" and d["velocity"] is not None})
    J = snap["joints"]
    idx = {j: i for i, j in enumerate(J)}
    act = cfg.scene.robot.actuators
    groups = resolve_groups(act, J)
    owner = {j: g for g, js in groups.items() for j in js}

    # --- drive properties: built == cfg ----------------------------------------------------------
    for sec in ("Arm", "Torso", "Hand", "Base"):
        bad = []
        for j in J:
            if joint_section(j) != sec or j not in owner:
                continue
            a, i = act[owner[j]], idx[j]
            for field, built in (("stiffness", snap["stiffness"][i]), ("damping", snap["damping"][i]),
                                 ("effort_limit_sim", snap["max_force"][i])):
                want = R.resolve_table([j], getattr(a, field))[j]
                if want is not None and not _close(built, want):
                    bad.append(f"{j}.{field} built {built:g} != cfg {want:g}")
            want_v = R.resolve_table([j], a.velocity_limit_sim)[j]
            if want_v is not None and not _close(snap["max_velocity"][i], want_v):
                bad.append(f"{j}.velocity built {snap['max_velocity'][i]:g} != cfg {want_v:g}")
        F.append(Finding(sec, "built drives == cfg", "; ".join(bad) if bad else "stiffness, damping, effort, velocity as configured",
                         "structural" if bad else "pass", layer="built"))

    # --- zero velocity limits / zero-range DOFs ----------------------------------------------------
    for sec in ("Arm", "Torso", "Hand", "Base"):
        zero_v = [j for j in J if joint_section(j) == sec and snap["max_velocity"][idx[j]] <= 0.0]
        zr = [j for j in J if joint_section(j) == sec and abs(snap["limits"][idx[j]][1] - snap["limits"][idx[j]][0]) < 1e-9]
        if zero_v:
            F.append(Finding(sec, "zero joint velocity limits", f"{zero_v} cannot move (partial velocity table?)",
                             "structural", layer="built"))
        if zr:
            F.append(Finding(sec, "zero-range DOFs", f"{zr}: lower == upper", "structural", layer="built"))
        if not zero_v and not zr:
            F.append(Finding(sec, "zero velocity limits / zero-range DOFs", "none", "pass", layer="built"))

    # --- prismatic units (N45) and revolute limits vs vendor ----------------------------------------
    mv = {j: snap["max_velocity"][idx[j]] for j in J}
    lift = mv.get("arm_lift_joint")
    for j in J:
        i = idx[j]
        if snap["dof_types"][i] == PRISMATIC:
            ok, why = R.prismatic_velocity_verdict(j, mv[j], vendor.get(j))
            sec = joint_section(j)
            if j == "torso_lift_joint" and lift is not None:
                eff = R.effective_follower_bound(mv[j], lift, 0.5)
                src = vendor.get(j, 0.1)
                if ok:
                    F.append(Finding(sec, f"prismatic velocity units {j}", why, "pass", layer="built"))
                elif eff <= src * 1.05:
                    F.append(Finding(sec, f"prismatic velocity units {j}", why + f"; non-binding: the torso follows "
                                     f"arm_lift by mimic at 0.5, so its effective bound is {eff:.4g} m/s",
                                     "gap", "N45", layer="built"))
                else:
                    F.append(Finding(sec, f"prismatic velocity units {j}", why + f"; effective bound via mimic "
                                     f"(0.5 x arm_lift) {eff:.4g} m/s > {src:g}", "physical", "N45", layer="built"))
            elif j.startswith("odom_"):
                F.append(Finding("Base", f"prismatic velocity units {j}",
                                 why + ("" if ok else "; virtual planar joint (ABSTRACTED base), commanded speed capped by "
                                        "the base action, not by this limit"), "pass" if ok else "gap",
                                 None if ok else "N45", layer="built"))
            else:
                F.append(Finding(sec, f"prismatic velocity units {j}", why, "pass" if ok else "physical",
                                 None if ok else "N45", layer="built"))
        elif j in vendor and joint_section(j) in ("Arm", "Torso"):
            if not _close(mv[j], vendor[j], 1e-4):
                F.append(Finding(joint_section(j), f"revolute velocity limit {j}",
                                 f"built {mv[j]:.6g} rad/s, vendor URDF {vendor[j]:g}", "advisory", layer="built"))
    arm_rev = [j for j in ("arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint") if j in mv]
    if arm_rev and all(_close(mv[j], vendor[j], 1e-4) for j in arm_rev):
        F.append(Finding("Arm", "revolute velocity limits", ", ".join(f"{j.replace('_joint', '')} {mv[j]:.4g}" for j in arm_rev)
                         + " rad/s == vendor URDF", "pass", layer="built"))
    F.append(Finding("Arm", "arm speed table (built)", R.describe_arm_table(
        {j: mv[j] for j in R.PHYSICAL_V1_ARM_TABLE if j in mv}), "info", layer="built"))

    # --- wheels -----------------------------------------------------------------------------------
    wheels = [j for j in J if "wheel" in j or j == "base_roll_joint"]
    undriven = [j for j in wheels if snap["stiffness"][idx[j]] == 0.0]
    if wheels:
        F.append(Finding("Base", "wheel joints (built)", f"{len(wheels)} present, {len(undriven)} undriven "
                         f"(stiffness 0, damping {sorted({snap['damping'][idx[j]] for j in undriven})})",
                         "advisory" if undriven else "pass", layer="built"))

    # --- mass properties (N44) ----------------------------------------------------------------------
    try:
        from ..assets.urdf_patch import _PLACEHOLDER_INERTIA_FIXES as _FIX

        known = {n: (f.mass, f.inertia) for n, f in _FIX.items()}
    except Exception:  # pragma: no cover
        known = {}
    bodies = []
    for k, b in enumerate(snap["bodies"]):
        bodies.append({"name": b, "mass": snap["mass"][k], "inertia": snap["inertia"][k],
                       "extent": (extents or {}).get(b)})
    probs = R.inertial_findings(bodies, virtual=VIRTUAL_BODIES, known_estimates=known)
    by_sec: dict[str, list] = {}
    for p in probs:
        first = p["body"].split(",")[0]
        sec = "Base" if p["problem"] == "virtual_body" else body_section(first)
        by_sec.setdefault(sec, []).append(p)
    virt = [p for p in probs if p["problem"] == "virtual_body"]
    if virt:
        F.append(Finding("Base", "virtual base bodies", f"{len(virt)} virtual planar-base links "
                         f"({', '.join(p['body'] for p in virt)}) carry m={snap['mass'][0]:g} kg each -- ABSTRACTED",
                         "gap", layer="built"))
    for sec in ("Arm", "Torso", "Hand", "Base"):
        rows = [p for p in by_sec.get(sec, []) if p["problem"] != "virtual_body"]
        nb = sum(1 for b in snap["bodies"] if body_section(b) == sec and b not in VIRTUAL_BODIES)
        if not rows:
            F.append(Finding(sec, "mass properties", f"{nb} bodies: mass > 0, PD inertia, triangle inequality, "
                             "no placeholder, radius of gyration within body size", "pass", "N44", layer="built"))
        order = {"structural": 3, "physical": 2, "gap": 1, "advisory": 1, "info": 0, "pass": 0}
        per_body: dict[str, list] = {}
        for p in rows:
            if p["problem"] == "shared_isotropic":
                F.append(Finding(sec, "mass properties: shared isotropic tensor", p["detail"], p["cls"], "N44", layer="built"))
            else:
                per_body.setdefault(p["body"], []).append(p)
        for b, ps in per_body.items():
            cls = max((p["cls"] for p in ps), key=lambda c: order[c])
            text = "; ".join(p["detail"].split(": ", 1)[1] for p in ps)
            F.append(Finding(sec, f"mass properties {b}", f"{text} ({', '.join(p['problem'] for p in ps)})", cls, "N44",
                             layer="built"))
    if urdf is not None:
        merged = R.merged_link_masses(urdf)
        for sec in ("Arm", "Torso", "Hand", "Base"):
            diff = [f"{b} built {snap['mass'][k]:.6g} != URDF {merged[b]:.6g}"
                    for k, b in enumerate(snap["bodies"])
                    if body_section(b) == sec and b in merged and not _close(snap["mass"][k], merged[b], 1e-4)]
            F.append(Finding(sec, "built masses == source URDF (after fixed-joint merging)",
                             "; ".join(diff) if diff else "equal", "physical" if diff else "pass", layer="built"))
    m = {b: snap["mass"][k] for k, b in enumerate(snap["bodies"])}
    tot = sum(v for b, v in m.items() if b not in VIRTUAL_BODIES)
    hand = sum(v for b, v in m.items() if b.startswith("hand_"))
    F.append(Finding("Hand", "hand mass (built)", f"{hand:.4f} kg over {sum(1 for b in m if b.startswith('hand_'))} bodies "
                     f"(palm merged into the wrist body)", "info", layer="built"))
    F.append(Finding("Base", "robot mass (built)", f"{tot:.3f} kg excluding virtual links", "info", layer="built"))

    # --- sensors present in the built scene -------------------------------------------------------
    if sensors is not None:
        cams = [k for k, v in sensors.items() if "Camera" in v]
        F.append(Finding("Sensors", "sensors in built scene", ", ".join(f"{k}:{v}" for k, v in sensors.items()) or "none",
                         "info", layer="built"))
        F.append(Finding("Sensors", "cameras", (", ".join(cams) if cams else
                         "none -- the HSR's head RGB-D/stereo and hand cameras are not simulated in this task"),
                         "info", layer="built"))
    return F


def built_summary(snap: dict) -> dict:
    """Compact per-joint table for the JSON report."""
    out = {}
    for i, j in enumerate(snap["joints"]):
        out[j] = {"type": "prismatic" if snap["dof_types"][i] == PRISMATIC else "revolute",
                  "max_velocity": snap["max_velocity"][i], "stiffness": snap["stiffness"][i],
                  "damping": snap["damping"][i], "max_force": snap["max_force"][i], "limits": snap["limits"][i]}
    return out


def nan_safe(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x
