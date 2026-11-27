# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Bridge to the physical-v1 provenance record (``hsrlab.profiles.provenance``), imported lazily.

If ``hsrlab.profiles`` or ``configs/robot/hsr_physical_v1_provenance.yaml`` is absent, the auditor
reports one INFO and skips these checks.

Rule: for every entry with ``encoded_in_sim: true`` that applies to the audited plant and profile,
and that names something the built layer can read back (a joint's velocity limit, range, gains,
effort, a body's mass/inertia) or the cfg states (control rate, physics dt, EMA alpha, action delay,
solver iterations), the BUILT/cfg value must equal the provenance value -> FAIL on mismatch (class
``physical``: WARN at ``basic``). Which entries apply:

* profile ``physical-v1``: entries with ``in_physical_v1_tasks: true``;
* any other profile: encoded entries NOT ``set_by_physical_v1`` (those are written only by
  ``apply_physical_v1``);
* in both cases ``applies_to`` must be ``both`` or the plant family (``hsrb4s`` / ``hsrc``), and a
  key suffix ``.hsrb4s`` / ``.hsrc`` / ``.hsrc_v1`` / ``.hsrc_v2`` must match the plant.

Entries with ``encoded_in_sim: false`` are counted (INFO); the unknown ones (value null) are named.
"""

from __future__ import annotations

import importlib
import math
import os

from .report import Finding

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
PROVENANCE_YAML = os.path.join(ROOT, "configs", "robot", "hsr_physical_v1_provenance.yaml")

ARM = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
GRIPPER_DRIVEN = ["hand_motor_joint", "hand_l_proximal_joint", "hand_r_proximal_joint",
                  "hand_l_distal_joint", "hand_r_distal_joint"]
HSRB_FRAME_LINKS = ["hand_motor_dummy_link", "hand_l_proximal_link", "hand_r_proximal_link",
                    "hand_l_mimic_distal_link", "hand_r_mimic_distal_link"]


def load_profiles_module():
    try:
        return importlib.import_module("hsrlab.profiles.provenance")
    except Exception:
        return None


def plant_family(plant: str) -> str:
    return "hsrc" if plant.startswith("hsrc") else ("hsrb4s" if plant.startswith("hsrb4s") else plant)


def applies(entry, plant: str, profile: str) -> bool:
    fam = plant_family(plant)
    if entry.applies_to not in ("both", fam):
        return False
    tail = entry.key.rsplit(".", 1)[-1]
    if tail in ("hsrb4s", "hsrc") and tail != fam:
        return False
    if tail in ("hsrc_v1", "hsrc_v2") or ".hsrc_v1." in entry.key or ".hsrc_v2." in entry.key:
        want = "hsrc1s" if ("hsrc_v1" in entry.key) else "hsrc_v2"
        if plant != want:
            return False
    if ".hsrb4s." in entry.key and fam != "hsrb4s":
        return False
    if profile == "physical-v1":
        return bool(entry.in_physical_v1_tasks)
    if entry.set_by_physical_v1:
        return False
    if "benchmark_v0" in entry.key and profile != "benchmark-v0":
        return False
    return True


def _close(a, b, rel=1e-4, abs_=1e-6) -> bool:
    return abs(float(a) - float(b)) <= max(abs_, rel * max(abs(float(a)), abs(float(b))))


def comparisons(entry, snap: dict | None, cfg, urdf: dict | None = None) -> list[tuple[str, float, float]] | None:
    """``[(what, actual, expected), ...]`` for a machine-checkable entry, else None."""
    k, v = entry.key, entry.value
    out: list[tuple[str, float, float]] = []
    J = {j: i for i, j in enumerate(snap["joints"])} if snap else {}
    B = {b: i for i, b in enumerate(snap["bodies"])} if snap else {}

    def joint(field, j, want):
        if snap is None or j not in J:
            return
        out.append((f"{j}.{field}", snap[field][J[j]], want))

    parts = k.split(".")
    if k.startswith("arm.velocity_limit."):
        # "<joint>_benchmark_v0_asset" records the v0 asset's built value for that same joint.
        j = parts[2].removesuffix("_benchmark_v0_asset")
        joint("max_velocity", j, v)
    elif k.startswith(("arm.joint_range.", "hand.joint_range.")):
        name = parts[2]
        js = {"spring_proximal": ["hand_l_spring_proximal_joint", "hand_r_spring_proximal_joint"],
              "distal": ["hand_l_distal_joint", "hand_r_distal_joint"]}.get(name, [name])
        for j in js:
            if snap is not None and j in J:
                lo, hi = snap["limits"][J[j]]
                out += [(f"{j}.lower", lo, v[0]), (f"{j}.upper", hi, v[1])]
    elif k in ("arm.actuator.stiffness", "arm.actuator.damping", "arm.actuator.effort_limit_sim"):
        field = {"stiffness": "stiffness", "damping": "damping", "effort_limit_sim": "max_force"}[parts[2]]
        for j, x in v.items():
            joint(field, j, x)
    elif k == "hand.actuator.gripper":
        for j in GRIPPER_DRIVEN:
            joint("stiffness", j, v["stiffness"])
            joint("damping", j, v["damping"])
            joint("max_force", j, v["effort_limit_sim"])
            if "armature" in v and snap is not None and "armature" in snap:
                joint("armature", j, v["armature"])
    elif k == "base.virtual_joint_velocity_caps":
        joint("max_velocity", "odom_x_joint", v["linear"])
        joint("max_velocity", "odom_y_joint", v["linear"])
        joint("max_velocity", "odom_t_joint", v["angular"])
    elif k == "base.base_link_mass" and snap is not None and "base_link" in B:
        out.append(("base_link.mass", snap["mass"][B["base_link"]], v))
    elif k in ("hand.inertial.hsrb4s.finger_links_vendor", "hand.inertial.hsrc_v2.finger_links") and snap is not None:
        # Per-link URDF masses; the built body also carries every fixed-joint child merged into it
        # (e.g. the fingertip frames fold into hand_*_distal_link), taken from the source URDF.
        merged = None
        if urdf is not None:
            from .rules import merged_link_masses

            merged = merged_link_masses(urdf)
        for b, m in v.items():
            if b in B and isinstance(m, (int, float)):
                extra = (merged[b] - urdf["links"].get(b, 0.0)) if merged and b in merged else 0.0
                label = f"{b}.mass" + (f" (incl. {extra:g} kg merged fixed children)" if extra else "")
                out.append((label, snap["mass"][B[b]], m + extra))
    elif k == "hand.inertial.hsrb4s.frame_links" and snap is not None:
        for b in HSRB_FRAME_LINKS:
            if b in B:
                out.append((f"{b}.mass", snap["mass"][B[b]], v["mass"]))
                out.append((f"{b}.ixx", snap["inertia"][B[b]][0], v["ixx_iyy_izz"]))
    elif k == "hand.inertial.hsrc_v1.placeholder" and snap is not None:
        for b in HSRB_FRAME_LINKS:
            if b in B:
                out.append((f"{b}.mass", snap["mass"][B[b]], v["mass"]))
    elif k == "control.policy_rate" and cfg is not None:
        out.append(("policy rate Hz", 1.0 / (cfg.sim.dt * cfg.decimation), v))
    elif k == "control.physics_dt" and cfg is not None:
        out.append(("sim.dt", cfg.sim.dt, v))
    elif k == "control.arm_action_ema_alpha" and cfg is not None:
        a = getattr(getattr(cfg.actions, "arm_action", None), "alpha", None)
        if a is not None and not isinstance(a, dict):
            out.append(("arm_action.alpha", a, v))
    elif k == "control.arm_action_delay" and cfg is not None:
        t = getattr(cfg.actions, "arm_action", None)
        steps = getattr(t, "delay_steps", 0) if t is not None else 0
        steps = max(steps) if isinstance(steps, (tuple, list)) else steps
        out.append(("arm_action delay s", steps * cfg.sim.dt * cfg.decimation, v))
    elif k == "contact.solver_iterations" and cfg is not None:
        ap = cfg.scene.robot.spawn.articulation_props
        out.append(("solver_position_iteration_count", ap.solver_position_iteration_count, v["position"]))
        out.append(("solver_velocity_iteration_count", ap.solver_velocity_iteration_count, v["velocity"]))
    else:
        return None
    return out


def check_provenance(snap: dict | None, profile_name: str, cfg=None, plant: str = "hsrb4s",
                     urdf: dict | None = None) -> list[Finding]:
    mod = load_profiles_module()
    F: list[Finding] = []
    if mod is None or not os.path.isfile(PROVENANCE_YAML):
        F.append(Finding("Provenance", "provenance record",
                         f"{'hsrlab.profiles absent' if mod is None else 'provenance YAML absent'} -- "
                         "provenance-consistency checks skipped", "info", layer="provenance"))
        return F
    try:
        prov = mod.load_provenance()
    except Exception as e:  # schema violation: the record itself is broken
        F.append(Finding("Provenance", "provenance record", f"failed to load/validate: {e}", "structural",
                         layer="provenance"))
        return F
    es = list(prov.values())
    enc = [e for e in es if e.encoded_in_sim]
    F.append(Finding("Provenance", "provenance record",
                     f"{os.path.relpath(PROVENANCE_YAML, ROOT)}: {len(es)} entries, {len(enc)} encoded_in_sim, "
                     f"{len(es) - len(enc)} reported-not-encoded (schema valid)", "info", layer="provenance"))
    app = [e for e in enc if applies(e, plant, profile_name)]
    checked, unchecked, bad, good = 0, [], [], 0
    for e in app:
        cmp = comparisons(e, snap, cfg, urdf)
        if cmp is None:
            unchecked.append(e.key)
            continue
        if not cmp:
            unchecked.append(e.key + " (needs built layer)" if snap is None else e.key + " (not in this articulation)")
            continue
        checked += 1
        for what, got, want in cmp:
            if got is None or (isinstance(got, float) and not math.isfinite(got)) or not _close(got, want):
                bad.append((e.key, what, got, want))
            else:
                good += 1
    F.append(Finding("Provenance", "entries applicable here",
                     f"{len(app)} encoded entries apply to plant {plant} / profile {profile_name}; "
                     f"{checked} machine-checked ({good} values equal)", "info", layer="provenance"))
    if not bad and checked:
        F.append(Finding("Provenance", "built == provenance", f"all {good} compared values equal the record",
                         "pass", layer="provenance"))
    for key, what, got, want in bad:
        conv = ""
        if got and want and abs(got - want * 180.0 / math.pi) <= 1e-3 * abs(got):
            conv = " (= provenance x 180/pi: the N45 rad->deg conversion on a prismatic joint; the record " \
                   "states the URDF value, the asset holds the converted one)"
        F.append(Finding("Provenance", f"built == provenance {key}",
                         f"{what}: built {got:.6g} != provenance {want:g}{conv}", "physical",
                         "N45" if conv else None, layer="provenance"))
    if unchecked:
        F.append(Finding("Provenance", "encoded entries not machine-checked", ", ".join(unchecked), "info",
                         layer="provenance"))
    unknown = [e.key for e in es if e.value is None]
    if unknown:
        F.append(Finding("Provenance", "UNKNOWN in the record (not encoded)", ", ".join(unknown), "info",
                         layer="provenance"))
    if profile_name == "physical-v1" and hasattr(importlib.import_module("hsrlab.profiles.physical_v1"),
                                                  "provenance_mismatches"):
        drift = importlib.import_module("hsrlab.profiles.physical_v1").provenance_mismatches()
        F.append(Finding("Provenance", "apply_physical_v1 table == record", "; ".join(drift) or "agree",
                         "structural" if drift else "pass", layer="provenance"))
    return F
