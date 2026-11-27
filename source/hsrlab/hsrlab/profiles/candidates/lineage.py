# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Lineage of the experimental calibrated-arm candidates (the maintainers' record).

Not a candidate itself (no ``NAME``): the record the maintainers keep about the candidates in this package.

Three jobs, all pure Python (no Isaac):

1. **Freeze.** :data:`LINEAGE` pins ``hsrb-candidate-calibrated-arm-v0-dev`` as the arm_lift-only candidate of the
   2026-11-11 checkpoint (an internal record): its module source and the
   controller-emulator sources by sha256 (``tests/test_candidate_lineage.py`` fails if any changes). Only a critical
   implementation bug may change them, as a maintainer decision that re-pins here and says so in the checkpoint log.
   A scientific change is a NEW identity.
   Re-pinned 2026-11-28 for the v0.2.0 release: comment and docstring wording only, the code is AST-identical;
   the robot sessions ran the earlier text of the same code.
2. **Result identity.** :func:`result_identity` is the record every candidate result carries (profile identity and
   version, controller-emulator version, per-joint calibration versions, operational and vendor limits, task id,
   manifest id, commit). :func:`assert_single_identity` refuses to pool results of different identities, so v0-dev and
   v1-dev numbers never mix silently.
3. **Inheritance rule.** :data:`V1_RULE` and :func:`check_v1` state what ``hsrb-candidate-calibrated-arm-v1-dev`` may
   be: v0-dev unchanged (JTC command path, deployment semantics, arm_lift calibration) PLUS a held-out-accepted
   arm_roll drive/limit model, nothing else. v1-dev may only be created when the arm_roll study returns ACCEPTED.
"""

from __future__ import annotations

import hashlib
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))

V0 = "hsrb-candidate-calibrated-arm-v0-dev"
V1 = "hsrb-candidate-calibrated-arm-v1-dev"
V2 = "hsrb-candidate-calibrated-arm-v2-dev"
V3 = "hsrb-candidate-calibrated-arm-v3-dev"
ARM_JOINTS = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")

#: Controller emulator identity: ros2_controllers JTC 2.52.1 rules, emulated. Version 1 = the sources pinned below.
CONTROLLER_EMULATOR = {
    "id": "jtc-2.52.1-emu-1",
    "emulates": "ros2_controllers joint_trajectory_controller 2.52.1 (100 Hz, header stamp 0, open loop)",
    "sources_sha256": {
        "source/hsrlab/hsrlab/calibration/arm/jtc.py":
            "2d7c6ecc7e0c35f8a886fcd0a5dd8fdbee716a74391424bf77600fdd394e34bb",
        "source/hsrlab/hsrlab/command_path/jtc_batched.py":
            "48f9ba06ca234c06a4d12b6d008fb699f7252e3f6f09cabacf7a33c8f4995eb6",
        "source/hsrlab/hsrlab/command_path/semantics.py":
            "4a3bc7a259b37b82a3660444ae3edd80c869070bb822a85a1a9dc656454a7e66",
        "source/hsrlab/hsrlab/command_path/action.py":
            "449330592ab9d9bbabbfbc48302ccaa88cec961029811b0e26c7954fbe8325ad",
    },
    "deployment_semantics": "stream-20hz-tfs1of20",
    "validated_on_hardware_for": ("arm_lift_joint",),
}

#: Per-joint calibration versions. None = not calibrated (Physical-v1.1 drive, vendor limit).
CALIBRATIONS_V0 = {
    "arm_lift_joint": {"id": "arm-lift-cmdpath-s2-2026-11-10",
                       "study": "experiments/real_sim/2026-11-10-arm-lift-command-path",
                       "status": "heldout-validated", "damping": 900.0, "stiffness": 1.0e4,
                       "operational_velocity_limit": 0.15},
    "arm_flex_joint": None,
    "arm_roll_joint": None,
    "wrist_flex_joint": None,
    "wrist_roll_joint": None,
}

VENDOR_VELOCITY_LIMITS = {"arm_lift_joint": 0.2, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
                          "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}

#: Unresolved gaps, kept explicit (never hidden behind "calibrated").
KNOWN_GAPS = {
    "G1": "arm_lift static sag: sim about -7 mm (-6.7) vs about 0 mm on hardware; not modelled",
    "G2": "simulated joint-velocity observation may carry solver noise; observation unchanged",
    "G3": "arm_flex uncalibrated (Physical-v1.1 drive, vendor limit 1.2 rad/s)",
    "G4": "wrist_flex uncalibrated (Physical-v1.1 drive, vendor limit 1.5 rad/s)",
    "G5": "wrist_roll uncalibrated (Physical-v1.1 drive, vendor limit 1.5 rad/s)",
    "G6": "20 Hz deployment message scheme (stream-20hz-tfs1of20) not validated on hardware for Reach",
    "G7": "Reach bounded-incremental action/exploration authority fails E1 (palm 3.5 cm / 2 s; 4.5 cm ideal)",
    "G8": "scripted Reach controller assumes the old target-state semantics (reads the JTC reference as its last "
          "command); success 1.00 -> 0.84, stable 1.00 -> 0.41",
}
#: arm_roll is uncalibrated in v0-dev too; it is the next study, not a G-item (it closes or stays open with v1-dev).
OPEN_CALIBRATION = {"arm_roll_joint": "uncalibrated in v0-dev; vendor 2.0 rad/s vs HSR-B servo suspected ~1.0 rad/s; "
                                      "handoff docs/calibration/handoffs/2026-11-10-arm-roll.md"}

LINEAGE = {
    V0: {
        "profile": V0,
        "profile_version": "v0-dev",
        "base_profile": "physical-v1.1",
        "state": "frozen-experimental",
        "frozen_at_commit": "197b28d1ea4798d91ba83c27c3d1723188307983",
        "checkpoint": "docs/internal/checkpoints/2026-11-11-calarm-v0-dev.md",
        "module": "source/hsrlab/hsrlab/profiles/candidates/hsrb_calibrated_arm_v0_dev.py",
        "module_sha256": "ab43940d9eb9fc964167ef763b534db9380e4b96812eb06e8f895730e57034f0",
        "controller_emulator": CONTROLLER_EMULATOR["id"],
        "calibrations": CALIBRATIONS_V0,
        "operational_velocity_limits_hsrb": {"arm_lift_joint": 0.15},
        "vendor_velocity_limits": VENDOR_VELOCITY_LIMITS,
        "tasks": ("HSRX-Reach-HSRB-CalArm-BInc-v0-dev", "HSRX-Reach-HSRB-CalArm-BInc-Play-v0-dev"),
        "public": False,
        "training_eligible": False,
        "deployment_ready": False,
        "known_gaps": tuple(KNOWN_GAPS),
    },
}

CALIBRATIONS_V1 = dict(CALIBRATIONS_V0, arm_roll_joint={
    "id": "arm-roll-cmdpath-2026-11-11", "study": "experiments/real_sim/2026-11-11-arm-roll-response",
    "status": "heldout-validated", "damping": 30.0, "stiffness": 2000.0, "operational_velocity_limit": 1.0,
    "preregistered": "18b4f29", "frozen": "2da1ac3", "accepted": "42ab3bd"})

LINEAGE[V1] = {
    "profile": V1,
    "profile_version": "v1-dev",
    "base_profile": "physical-v1.1",
    "parent_candidate": V0,
    "state": "experimental",
    "created": "2026-11-11 after the ACCEPTED arm_roll study (calibration/hsrb 42ab3bd, merged into v0.2-dev 71bef21)",
    "module": "source/hsrlab/hsrlab/profiles/candidates/hsrb_calibrated_arm_v1_dev.py",
    "module_sha256": "4002fd5f774d06ff8ea4e8e365bcb6067b109bd9e097a81a00cba5661d4decfd",
    "controller_emulator": CONTROLLER_EMULATOR["id"],
    "calibrations": CALIBRATIONS_V1,
    "calibrated_joints": ("arm_lift_joint", "arm_roll_joint"),
    "uncalibrated_joints": ("arm_flex_joint", "wrist_flex_joint", "wrist_roll_joint"),
    "operational_velocity_limits_hsrb": {"arm_lift_joint": 0.15, "arm_roll_joint": 1.0},
    "vendor_velocity_limits": VENDOR_VELOCITY_LIMITS,
    "tasks": ("HSRX-Reach-HSRB-CalArm-v1-BInc-v0-dev", "HSRX-Reach-HSRB-CalArm-v1-BInc-Play-v0-dev"),
    "public": False,
    "training_eligible": False,
    "deployment_ready": False,
    "known_gaps": tuple(KNOWN_GAPS),
}
CALIBRATIONS_V2 = dict(CALIBRATIONS_V1, arm_flex_joint={
    "id": "arm-flex-cmdpath-2026-11-11", "study": "experiments/real_sim/2026-11-11-arm-flex-response",
    "status": "heldout-validated", "damping": 640.0, "stiffness": 4000.0, "extra_delay_s": 1.0 / 120.0,
    "operational_velocity_limit": 1.0, "postures": ("A q=-0.60", "B q=-1.10 (held-out only)"),
    "preregistered": "987b7bd", "frozen": "4cc532e", "accepted": "a898378"})

#: Where each HSR-B operational limit comes from (a configured value is never presented as a measured ceiling).
LIMIT_PROVENANCE = {
    "arm_lift_joint": {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": True},
    "arm_roll_joint": {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": True},
    "arm_flex_joint": {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": False},
    "wrist_flex_joint": {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": False},
}
UNRESOLVED_V2 = {"static_gravity_hold_fidelity": "unresolved", "joint_velocity_observation_fidelity": "unresolved"}

LINEAGE[V2] = {
    "profile": V2,
    "profile_version": "v2-dev",
    "base_profile": "physical-v1.1",
    "parent_candidate": V1,
    "state": "experimental",
    "created": "2026-11-11 after the ACCEPTED arm_flex study (calibration/hsrb a898378, merged into v0.2-dev 1806b5c)",
    "module": "source/hsrlab/hsrlab/profiles/candidates/hsrb_calibrated_arm_v2_dev.py",
    "module_sha256": "bbed2507ed45dd4a2c90e22974c6e73aed9e30e187a4559ba29b369c35fd25b1",
    "extra_sources_sha256": {"source/hsrlab/hsrlab/command_path/delay.py": "614d426d3048117c885c3846ccff69f7e5e7c59e03b92dc4698e2287c72ed9e7"},
    "controller_emulator": CONTROLLER_EMULATOR["id"],
    "servo_delay_s": {"arm_flex_joint": 1.0 / 120.0},
    "calibrations": CALIBRATIONS_V2,
    "calibrated_joints": ("arm_lift_joint", "arm_roll_joint", "arm_flex_joint"),
    "uncalibrated_joints": ("wrist_flex_joint", "wrist_roll_joint"),
    "operational_velocity_limits_hsrb": {"arm_lift_joint": 0.15, "arm_roll_joint": 1.0, "arm_flex_joint": 1.0},
    "vendor_velocity_limits": VENDOR_VELOCITY_LIMITS,
    "unresolved": UNRESOLVED_V2,
    "tasks": ("HSRX-Reach-HSRB-CalArm-v2-BInc-v0-dev", "HSRX-Reach-HSRB-CalArm-v2-BInc-Play-v0-dev"),
    "public": False,
    "training_eligible": False,
    "deployment_ready": False,
    "known_gaps": tuple(KNOWN_GAPS),
}
CALIBRATIONS_V3 = dict(CALIBRATIONS_V2, wrist_flex_joint={
    "id": "wrist-flex-cmdpath-2026-11-11", "study": "experiments/real_sim/2026-11-11-wrist-flex-response",
    "status": "heldout-validated", "damping": 18.75, "stiffness": 1500.0, "extra_delay_s": 0.0,
    "operational_velocity_limit": 1.0, "postures": ("A q0=-1.10", "B q0=-0.75 (held-out only)"),
    "preregistered": "f154129", "frozen": "1cadd35", "accepted": "4bc9a92"})
UNRESOLVED_V3 = dict(UNRESOLVED_V2, wrist_flex_wrist_roll_dynamic_coupling="unresolved")

LINEAGE[V3] = {
    "profile": V3,
    "profile_version": "v3-dev",
    "base_profile": "physical-v1.1",
    "parent_candidate": V2,
    "state": "experimental",
    "created": "2026-11-11 after the ACCEPTED wrist_flex study (calibration/hsrb 4bc9a92, merged into v0.2-dev e0098f9)",
    "module": "source/hsrlab/hsrlab/profiles/candidates/hsrb_calibrated_arm_v3_dev.py",
    "module_sha256": "a7903cd05dbb751db4ced66360158767d86a7d23a4bc557ef458437a564fcfb4",
    "controller_emulator": CONTROLLER_EMULATOR["id"],
    "servo_delay_s": {"arm_flex_joint": 1.0 / 120.0},
    "calibrations": CALIBRATIONS_V3,
    "calibrated_joints": ("arm_lift_joint", "arm_roll_joint", "arm_flex_joint", "wrist_flex_joint"),
    "uncalibrated_joints": ("wrist_roll_joint",),
    "operational_velocity_limits_hsrb": {"arm_lift_joint": 0.15, "arm_roll_joint": 1.0, "arm_flex_joint": 1.0,
                                         "wrist_flex_joint": 1.0},
    "vendor_velocity_limits": VENDOR_VELOCITY_LIMITS,
    "unresolved": UNRESOLVED_V3,
    "tasks": ("HSRX-Reach-HSRB-CalArm-v3-BIncFS-v0-dev", "HSRX-Reach-HSRB-CalArm-v3-BIncFS-Play-v0-dev"),
    "public": False,
    "training_eligible": False,
    "deployment_ready": False,
    "known_gaps": tuple(KNOWN_GAPS),
}
for _rec in LINEAGE.values():
    _rec.setdefault("calibrated_joints", tuple(j for j, c in _rec["calibrations"].items() if c))
    _rec.setdefault("uncalibrated_joints", tuple(j for j, c in _rec["calibrations"].items() if not c))
    _rec.setdefault("servo_delay_s", {})
    _rec.setdefault("extra_sources_sha256", {})
    _rec.setdefault("unresolved", {"static_gravity_hold_fidelity": "unresolved",
                                   "joint_velocity_observation_fidelity": "unresolved"})
    _rec["operational_limit_provenance"] = {j: dict(LIMIT_PROVENANCE[j]) for j in _rec["operational_velocity_limits_hsrb"]}

#: What v1-dev may be. Checked by :func:`check_v1` against the v1 module.
V1_RULE = {
    "name": V1,
    "precondition": "the arm_roll hardware study returns ACCEPTED on its own new held-out session "
                    "(status heldout-validated); REJECTED -> no v1-dev, v0-dev unchanged, Reach stays blocked",
    "inherits_unchanged": ("base_profile physical-v1.1", "controller emulator jtc-2.52.1-emu-1 and its deployment "
                           "semantics", "arm_lift calibration arm-lift-cmdpath-s2-2026-11-10 (stiffness, damping, "
                           "operational 0.15 m/s)", "vendor velocity table", "all other Physical-v1.1 values"),
    "may_add": ("arm_roll_joint damping (and stiffness only if the study fitted it)",
                "arm.operational_velocity_limit.arm_roll_joint.hsrb (new parameter; vendor 2.0 rad/s kept)",
                "arm_roll_joint effective velocity limit = that operational limit"),
    "forbidden": ("arm_flex, wrist_flex, wrist_roll calibration", "gravity-sag correction",
                  "velocity-observation filtering", "Reach reward / action / exploration / success changes",
                  "deployment semantics (send rate, time_from_start, header stamp) changes",
                  "any change to an arm_lift value"),
}
V1_MAY_CHANGE_JOINT = "arm_roll_joint"
V1_ALLOWED_PARAMETERS = frozenset({"arm.actuator.damping", "arm.actuator.stiffness",
                                   "arm.operational_velocity_limit.arm_roll_joint.hsrb"})


class LineageError(ValueError):
    """A candidate breaks the frozen lineage or the v1-dev rule, or results of different identities were pooled."""


def sha256(rel: str, root: str = ROOT) -> str:
    with open(os.path.join(root, rel), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def verify_frozen(name: str = V0, root: str = ROOT) -> list[str]:
    """Every pinned source of ``name`` (module + controller emulator) still has its recorded sha256. [] = intact."""
    pins = dict(CONTROLLER_EMULATOR["sources_sha256"])
    rec = LINEAGE[name]
    while rec is not None:                       # the record and every ancestor candidate
        pins[rec["module"]] = rec["module_sha256"]
        pins.update(rec.get("extra_sources_sha256", {}))
        rec = LINEAGE[rec["parent_candidate"]] if rec.get("parent_candidate") else None
    return [f"{p}: sha256 {sha256(p, root)} != pinned {h}" for p, h in pins.items() if sha256(p, root) != h]


def result_identity(profile: str, task_id: str, manifest: dict | str | None, commit: str | None,
                    dirty: bool | None) -> dict:
    """The identity block a candidate result carries. ``manifest`` is the evaluation manifest ({path, sha256}) or
    None for manifest-free studies (e.g. the exploration audit's random rollouts) -- stated, never omitted.
    ``commit``/``dirty`` None = not recorded by that run (stated, never guessed)."""
    if profile not in LINEAGE:
        raise LineageError(f"{profile!r} has no lineage record")
    rec = LINEAGE[profile]
    return {"profile": rec["profile"], "profile_version": rec["profile_version"], "base_profile": rec["base_profile"],
            "controller_emulator": rec["controller_emulator"],
            "deployment_semantics": CONTROLLER_EMULATOR["deployment_semantics"],
            "calibration_versions": {j: (c["id"] if c else None) for j, c in rec["calibrations"].items()},
            "calibrated_joints": list(rec["calibrated_joints"]), "uncalibrated_joints": list(rec["uncalibrated_joints"]),
            "operational_velocity_limits_hsrb": dict(rec["operational_velocity_limits_hsrb"]),
            "operational_limit_provenance": {j: dict(v) for j, v in rec["operational_limit_provenance"].items()},
            "servo_delay_s": dict(rec["servo_delay_s"]),
            "vendor_velocity_limits": dict(rec["vendor_velocity_limits"]),
            "unresolved": dict(rec["unresolved"]),
            "task_id": task_id, "manifest": manifest, "commit": commit,
            "dirty": None if dirty is None else bool(dirty),
            "known_gaps": list(rec["known_gaps"])}


IDENTITY_KEYS = ("profile", "profile_version", "controller_emulator", "deployment_semantics", "calibration_versions",
                 "calibrated_joints", "operational_velocity_limits_hsrb", "vendor_velocity_limits")


def assert_single_identity(records) -> dict:
    """Refuse to pool results whose profile identity differs. Returns the common identity."""
    records = list(records)
    if not records:
        raise LineageError("no records")
    ref = {k: records[0].get(k) for k in IDENTITY_KEYS}
    for i, r in enumerate(records[1:], 1):
        diff = [k for k in IDENTITY_KEYS if r.get(k) != ref[k]]
        if diff:
            raise LineageError(f"record {i} differs from record 0 in {diff}: results of different candidate "
                               f"identities ({ref['profile']} vs {r.get('profile')}) must not be pooled")
    return ref


def _change_table(cand) -> dict:
    return {c.key: c for c in cand.changes}


V2_RULE = {
    "name": V2,
    "precondition": "the arm_flex hardware study returns ACCEPTED on its own held-out session (done: a898378, 8/8)",
    "inherits_unchanged": ("everything in v1-dev (base, JTC path and deployment semantics, arm_lift, arm_roll, vendor "
                           "table)",),
    "may_add": ("arm_flex_joint damping (and stiffness only if fitted)",
                "arm.operational_velocity_limit.arm_flex_joint.hsrb (new; vendor 1.2 rad/s kept; provenance stated)",
                "control.arm_command_delay.arm_flex_joint.hsrb (the fitted extra servo delay)"),
    "forbidden": ("wrist calibration", "gravity-sag correction", "velocity-observation filtering",
                  "Reach reward / action / exploration / success changes", "deployment semantics changes",
                  "any change to an arm_lift or arm_roll value"),
}
V2_MAY_CHANGE_JOINT = "arm_flex_joint"
V2_ALLOWED_PARAMETERS = frozenset({"arm.actuator.damping", "arm.actuator.stiffness",
                                   "arm.operational_velocity_limit.arm_flex_joint.hsrb",
                                   "control.arm_command_delay.arm_flex_joint.hsrb"})


def check_step(prev_mod, mod, candidate, prev_candidate, name: str, joint: str, allowed: frozenset) -> list[str]:
    """One lineage step as a check: ``mod`` = ``prev_mod`` except ``joint``'s drive/limit/delay entries; the record keeps
    every change of ``prev_candidate`` (``joint``'s table entries excepted) and adds only ``allowed`` parameters."""
    errs = []
    if getattr(mod, "NAME", None) != name:
        errs.append(f"NAME {getattr(mod, 'NAME', None)!r} != {name!r}")
    if getattr(mod, "PARENT", prev_mod.NAME) != prev_mod.NAME:
        errs.append(f"PARENT {getattr(mod, 'PARENT', None)!r} != {prev_mod.NAME!r}")
    for k in ("BASE", "ARM_JOINTS", "VENDOR_VELOCITY_LIMITS", "FROZEN_DAMPING"):
        if getattr(mod, k, None) != getattr(prev_mod, k):
            errs.append(f"{k} differs from the parent")
    for k in ("STIFFNESS", "DAMPING", "OPERATIONAL_VELOCITY_LIMITS_HSRB", "SERVO_DELAY_S"):
        a, b = dict(getattr(prev_mod, k, {})), dict(getattr(mod, k, {}))
        a.pop(joint, None)
        b.pop(joint, None)
        if a != b:
            errs.append(f"{k} differs from the parent outside {joint}: {a} vs {b}")
    if joint not in getattr(mod, "OPERATIONAL_VELOCITY_LIMITS_HSRB", {}):
        errs.append(f"{name} must record the {joint} operational limit")
    if getattr(mod, "DEPLOYMENT_SEMANTICS", CONTROLLER_EMULATOR["deployment_semantics"]) != \
            CONTROLLER_EMULATOR["deployment_semantics"]:
        errs.append("deployment semantics changed")
    if candidate.status != "heldout-validated":
        errs.append(f"status {candidate.status!r}: {name} needs an ACCEPTED (heldout-validated) {joint} study")
    if candidate.base_profile != "physical-v1.1":
        errs.append(f"base {candidate.base_profile!r} != physical-v1.1")
    t0, t1 = _change_table(prev_candidate), _change_table(candidate)
    for p, c0 in t0.items():
        if p not in t1:
            errs.append(f"parent change {p} dropped")
            continue
        n0, n1 = c0.proposed_value, t1[p].proposed_value
        if isinstance(n0, dict) and isinstance(n1, dict):
            n0, n1 = {k: v for k, v in n0.items() if k != joint}, {k: v for k, v in n1.items() if k != joint}
        if n0 != n1 or c0.frozen_value != t1[p].frozen_value:
            errs.append(f"parent change {p} altered outside {joint}")
    for p in set(t1) - set(t0):
        if p not in allowed:
            errs.append(f"parameter {p} not permitted in {name} (only {joint} drive/limit/delay)")
    return errs


def check_v2(v1_mod, v2_mod, v2_candidate, v1_candidate) -> list[str]:
    """The v2-dev rule (:data:`V2_RULE`). [] = conforms."""
    return check_step(v1_mod, v2_mod, v2_candidate, v1_candidate, V2, V2_MAY_CHANGE_JOINT, V2_ALLOWED_PARAMETERS)


V3_RULE = {
    "name": V3,
    "precondition": "the wrist_flex hardware study returns ACCEPTED on its own held-out set (done: 4bc9a92, 9/9)",
    "inherits_unchanged": ("everything in v2-dev (base, JTC path and deployment semantics, arm_lift, arm_roll, "
                           "arm_flex incl. its servo delay, vendor table)",),
    "may_add": ("wrist_flex_joint damping (and stiffness only if fitted)",
                "arm.operational_velocity_limit.wrist_flex_joint.hsrb (new; vendor 1.5 rad/s kept; provenance stated)",
                "control.arm_command_delay.wrist_flex_joint.hsrb (only if a non-zero delay was fitted; fitted 0)"),
    "forbidden": ("wrist_roll calibration", "wrist_flex -> wrist_roll coupling model", "gravity-sag correction",
                  "velocity-observation filtering", "Reach reward / action / exploration / success changes",
                  "deployment semantics changes", "any change to an arm_lift, arm_roll or arm_flex value"),
}
V3_MAY_CHANGE_JOINT = "wrist_flex_joint"
V3_ALLOWED_PARAMETERS = frozenset({"arm.actuator.damping", "arm.actuator.stiffness",
                                   "arm.operational_velocity_limit.wrist_flex_joint.hsrb",
                                   "control.arm_command_delay.wrist_flex_joint.hsrb"})


def check_v3(v2_mod, v3_mod, v3_candidate, v2_candidate) -> list[str]:
    """The v3-dev rule (:data:`V3_RULE`). [] = conforms."""
    return check_step(v2_mod, v3_mod, v3_candidate, v2_candidate, V3, V3_MAY_CHANGE_JOINT, V3_ALLOWED_PARAMETERS)


def check_v1(v0_mod, v1_mod, v1_candidate, v0_candidate) -> list[str]:
    """The v1-dev rule as a check on the two candidate modules and their records. [] = conforms.

    Module constants: everything equal to v0-dev except the arm_roll entries of STIFFNESS/DAMPING and
    OPERATIONAL_VELOCITY_LIMITS_HSRB. Records: v0's changes kept (arm_roll entry of the damping/stiffness tables
    excepted), only allowed parameters added, status heldout-validated, base physical-v1.1.
    """
    errs = []
    j = V1_MAY_CHANGE_JOINT
    if getattr(v1_mod, "NAME", None) != V1:
        errs.append(f"NAME {getattr(v1_mod, 'NAME', None)!r} != {V1!r}")
    for k in ("BASE", "ARM_JOINTS", "VENDOR_VELOCITY_LIMITS", "FROZEN_DAMPING"):
        if getattr(v1_mod, k, None) != getattr(v0_mod, k):
            errs.append(f"{k} differs from v0-dev")
    for k in ("STIFFNESS", "DAMPING", "OPERATIONAL_VELOCITY_LIMITS_HSRB"):
        a, b = dict(getattr(v0_mod, k)), dict(getattr(v1_mod, k, {}))
        a.pop(j, None)
        b.pop(j, None)
        if a != b:
            errs.append(f"{k} differs from v0-dev outside {j}: {a} vs {b}")
    if j not in getattr(v1_mod, "OPERATIONAL_VELOCITY_LIMITS_HSRB", {}):
        errs.append(f"v1-dev must record the measured {j} operational limit")
    if getattr(v1_mod, "DEPLOYMENT_SEMANTICS", CONTROLLER_EMULATOR["deployment_semantics"]) != \
            CONTROLLER_EMULATOR["deployment_semantics"]:
        errs.append("deployment semantics changed")
    if v1_candidate.status != "heldout-validated":
        errs.append(f"status {v1_candidate.status!r}: v1-dev needs an ACCEPTED (heldout-validated) arm_roll study")
    if v1_candidate.base_profile != "physical-v1.1":
        errs.append(f"base {v1_candidate.base_profile!r} != physical-v1.1")
    t0, t1 = _change_table(v0_candidate), _change_table(v1_candidate)
    for p, c0 in t0.items():
        if p not in t1:
            errs.append(f"v0-dev change {p} dropped")
            continue
        n0, n1 = c0.proposed_value, t1[p].proposed_value
        if isinstance(n0, dict) and isinstance(n1, dict):
            n0, n1 = {k: v for k, v in n0.items() if k != j}, {k: v for k, v in n1.items() if k != j}
        if n0 != n1 or c0.frozen_value != t1[p].frozen_value:
            errs.append(f"v0-dev change {p} altered outside {j}")
    for p in set(t1) - set(t0):
        if p not in V1_ALLOWED_PARAMETERS:
            errs.append(f"parameter {p} not permitted in v1-dev (only arm_roll drive/limit)")
    return errs
