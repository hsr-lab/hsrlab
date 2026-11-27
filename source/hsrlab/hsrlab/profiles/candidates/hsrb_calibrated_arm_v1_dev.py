# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Candidate profile ``hsrb-candidate-calibrated-arm-v1-dev``: v0-dev (JTC path + arm_lift) + the HSR-B arm_roll.

EXPERIMENTAL. NOT a public profile, NOT Physical-v1.2, NOT a baseline, no public Gym id. Created by the
maintainers on 2026-11-11 under the v1-dev rule (``hsrlab.profiles.candidates.lineage.V1_RULE``;
``docs/calibration/hsrb_arm_command_path.md`` §9) after the arm_roll study returned ACCEPTED on its own held-out session
(internal study 2026-11-11-arm-roll-response, 7/7 gates; proposal
``docs/calibration/proposals/2026-11-11-hsrb-calibrated-arm-v1-dev.md``).

It is ``hsrb-candidate-calibrated-arm-v0-dev`` applied UNCHANGED (its own ``apply``: JTC 2.52.1 command path on the five
arm joints with the deployment semantics, arm_lift k 1e4 / d 900, arm_lift ceiling 0.15 m/s), then ONLY:

D. the calibrated arm_roll drive: stiffness 2000 (unchanged, asserted), damping 900 -> 30 N*m*s/rad (d/k 0.015 s);
E. the HSR-B arm_roll operational velocity limit 1.0 rad/s as the arm_roll ``velocity_limit_sim``.

Vendor declarations are not changed: arm_roll 2.0 rad/s and arm_lift 0.2 m/s are kept as :data:`VENDOR_VELOCITY_LIMITS`.

**Calibrated:** arm_lift, arm_roll. **Uncalibrated:** arm_flex, wrist_flex, wrist_roll -- their Physical-v1.1 drives
(never hardware validated) and VENDOR limits, used as their effective limits only because no HSR-B measurement exists.
Nothing here claims hardware validity for them.

Known gaps (``lineage.KNOWN_GAPS`` G1-G8) are unchanged: sag, velocity observation, the three uncalibrated joints, the
20 Hz deployment scheme, Reach exploration authority, the scripted controller's target-state assumption.

Pure Python at import; :func:`apply` imports Isaac Lab cfg classes lazily (through v0-dev's ``apply``).
"""

from __future__ import annotations

import importlib.util
import os
import sys


def _v0():
    """The frozen v0-dev module: the package module when importable, else loaded by path (pure-Python tests)."""
    try:
        from hsrlab.profiles.candidates import hsrb_calibrated_arm_v0_dev as m  # noqa: PLC0415
        return m
    except Exception:
        pass
    name = "hsrlab_cand_calarm"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsrb_calibrated_arm_v0_dev.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


P0 = _v0()

NAME = "hsrb-candidate-calibrated-arm-v1-dev"
BASE = P0.BASE                                   # physical-v1.1
PARENT = P0.NAME                                 # hsrb-candidate-calibrated-arm-v0-dev, applied unchanged
ROLL = "arm_roll_joint"
LIFT = P0.LIFT
ARM_JOINTS = P0.ARM_JOINTS
CALIBRATED_JOINTS = ("arm_lift_joint", "arm_roll_joint")
UNCALIBRATED_JOINTS = ("arm_flex_joint", "wrist_flex_joint", "wrist_roll_joint")

#: D. drive (study arm-roll 2026-11-11: C_dk0.015_dl0, frozen 2da1ac3, held-out ACCEPTED 42ab3bd).
STIFFNESS = dict(P0.STIFFNESS, **{ROLL: 2000.0})
DAMPING = dict(P0.DAMPING, **{ROLL: 30.0})
FROZEN_DAMPING = dict(P0.FROZEN_DAMPING)         # what v0-dev asserts on its parent (arm_lift 4500)
#: arm_roll values asserted on the cfg AFTER v0-dev's apply (i.e. Physical-v1.1's, untouched by v0-dev).
PARENT_ARM_ROLL = {"stiffness": 2000.0, "damping": 900.0, "velocity_limit_sim": 2.0}

VENDOR_VELOCITY_LIMITS = dict(P0.VENDOR_VELOCITY_LIMITS)
#: E. HSR-B operational limits measured so far: arm_lift (servo config, L6 plateau 0.150) and arm_roll (servo config
#: velocity_limit 1.0 rad/s, reduction 1.0; R11 plateau 1.000 / 1.001 rad/s).
OPERATIONAL_VELOCITY_LIMITS_HSRB = dict(P0.OPERATIONAL_VELOCITY_LIMITS_HSRB, **{ROLL: 1.0})
EFFECTIVE_VELOCITY_LIMITS = {j: OPERATIONAL_VELOCITY_LIMITS_HSRB.get(j, VENDOR_VELOCITY_LIMITS[j]) for j in ARM_JOINTS}
LIMIT_SOURCE = {j: ("hsrb-operational (measured)" if j in OPERATIONAL_VELOCITY_LIMITS_HSRB else
                    "vendor (UNCALIBRATED: not measured on the HSR-B)") for j in ARM_JOINTS}
DRIVE_SOURCE = {"arm_lift_joint": "calibrated (arm-lift-cmdpath-s2-2026-11-10, held-out ACCEPTED)",
                "arm_roll_joint": "calibrated (arm-roll-cmdpath-2026-11-11, held-out ACCEPTED)",
                "arm_flex_joint": "UNCALIBRATED (Physical-v1.1 value, not hardware validated)",
                "wrist_flex_joint": "UNCALIBRATED (Physical-v1.1 value, not hardware validated)",
                "wrist_roll_joint": "UNCALIBRATED (Physical-v1.1 value, not hardware validated)"}

KNOWN_GAPS = {
    "G1": "arm_lift static sag: sim about -7 mm vs about 0 mm on hardware; not modelled",
    "G2": "simulated joint-velocity observation fidelity / solver noise unresolved; observation unchanged",
    "G3": "arm_flex uncalibrated",
    "G4": "wrist_flex uncalibrated",
    "G5": "wrist_roll uncalibrated",
    "G6": "deployment message timing (stream-20hz-tfs1of20) not validated on hardware for the learned-policy path",
    "G7": "Reach exploration scale failed E1 on v0-dev",
    "G8": "scripted Reach controller's target-state assumption differs from the command-path semantics",
}
#: Residuals of the arm_roll calibration itself (from the study; not gaps of the profile's identity).
ARM_ROLL_RESIDUALS = {
    "posture": "one posture (arm vertical, no gravity torque on roll); arm_flex != 0 untested",
    "peak_velocity": "sim peak velocity median 1.09 x real (light drive on 10 ms reference steps)",
    "physics_step": "real tau <~ 5 ms is below the 8.3 ms physics step: lag and shape reproduced, not servo internals",
    "velocity_limit": "1.0 rad/s confirmed by the R11 diagnostic only; no held-out trial reached it",
}

STUDY_ROLL = "experiments/real_sim/2026-11-11-arm-roll-response"
ROLL_MANIFEST = "data/hardware/2026-11-11/m18/manifest.json"


def apply(cfg):
    """v0-dev's apply (unchanged), then D + E on arm_roll only. Asserts every parent value it replaces."""
    P0.apply(cfg)
    arm = cfg.scene.robot.actuators["arm"]
    stiff, damp = dict(arm.stiffness), dict(arm.damping)
    vlim = dict(arm.velocity_limit_sim)
    if stiff.get(ROLL) != PARENT_ARM_ROLL["stiffness"]:
        raise AssertionError(f"arm_roll stiffness {stiff.get(ROLL)!r} != {PARENT_ARM_ROLL['stiffness']} (fit assumed it)")
    if damp.get(ROLL) != PARENT_ARM_ROLL["damping"]:
        raise AssertionError(f"arm_roll damping {damp.get(ROLL)!r} != parent {PARENT_ARM_ROLL['damping']}")
    if vlim.get(ROLL) != PARENT_ARM_ROLL["velocity_limit_sim"]:
        raise AssertionError(f"arm_roll velocity_limit_sim {vlim.get(ROLL)!r} != parent {PARENT_ARM_ROLL['velocity_limit_sim']}")
    if vlim != P0.EFFECTIVE_VELOCITY_LIMITS or damp.get(LIFT) != P0.DAMPING[LIFT]:
        raise AssertionError("v0-dev's apply did not leave its own values; refusing")
    arm.damping = dict(damp, **{ROLL: DAMPING[ROLL]})
    arm.velocity_limit_sim = dict(EFFECTIVE_VELOCITY_LIMITS)
    cp = dict(cfg.command_path)
    cp.update({"profile": NAME, "parent_candidate": PARENT,
               "operational_velocity_limits_hsrb": dict(OPERATIONAL_VELOCITY_LIMITS_HSRB),
               "vendor_velocity_limits": dict(VENDOR_VELOCITY_LIMITS),
               "effective_velocity_limits": dict(EFFECTIVE_VELOCITY_LIMITS),
               "limit_source": dict(LIMIT_SOURCE), "drive_source": dict(DRIVE_SOURCE),
               "calibrated_joints": list(CALIBRATED_JOINTS), "uncalibrated_joints": list(UNCALIBRATED_JOINTS),
               "known_gaps": dict(KNOWN_GAPS), "arm_roll_residuals": dict(ARM_ROLL_RESIDUALS)})
    cfg.command_path = cp
    return cfg


def _ids(rel, split, root):
    import json

    with open(os.path.join(root, rel), encoding="utf-8") as fh:
        return tuple(d["id"] for d in json.load(fh)["datasets"] if split in ("*", d["split"]))


def build(root: str | None = None):
    """The candidate record: v0-dev's three changes (arm_roll entry added to the damping table) + the arm_roll limit."""
    import dataclasses

    C = P0._cands()
    root = root or C.ROOT
    v0 = P0.build(root)
    fit_r, ho_r = _ids(ROLL_MANIFEST, "fit", root), _ids(ROLL_MANIFEST, "heldout", root)
    sc_r = ("scripts/hardware/m18_arm_roll_response.py",)

    def ev_roll(method, script, notes=""):
        return C.Evidence(fit_datasets=fit_r, heldout_datasets=ho_r, measurement_scripts=sc_r, fit_method=method,
                          fit_script=script, notes=notes)

    changes = []
    for c in v0.changes:
        if c.key == "arm.actuator.damping":
            e0 = c.evidence
            ev = C.Evidence(fit_datasets=e0.fit_datasets + fit_r, heldout_datasets=e0.heldout_datasets + ho_r,
                            measurement_scripts=e0.measurement_scripts + sc_r, fit_method=e0.fit_method,
                            fit_script=e0.fit_script,
                            notes=e0.notes + "; arm_roll: batched sim grid on JTC-emulated references, PLAN rule "
                                  f"(amendments 2, 4), {STUDY_ROLL}/score.py; held-out median RMSE 58.9 -> 0.354 mrad")
            c = dataclasses.replace(c, proposed_value=dict(c.proposed_value, **{ROLL: DAMPING[ROLL]}), evidence=ev,
                                    unit="N*s/m (arm_lift), N*m*s/rad (arm_roll)")
        elif c.key == "control.arm_command_interpolation":
            e0 = c.evidence
            c = dataclasses.replace(c, evidence=dataclasses.replace(
                e0, notes=e0.notes + "; arm_roll: same emulator, calibration median 0.0012 mrad"))
        changes.append(c)
    changes.append(C.ParameterChange(
        "arm.operational_velocity_limit.arm_roll_joint.hsrb", None, OPERATIONAL_VELOCITY_LIMITS_HSRB[ROLL], "rad/s",
        ev_roll("servo config velocity_limit 1.0 (reduction 1.0); R11 plateau 1.000 rad/s",
                f"{STUDY_ROLL}/results/r11_probe.json", "vendor arm.velocity_limit.arm_roll_joint 2.0 unchanged"),
        new_parameter=True))
    return C.CandidateProfile(name=NAME, base_profile=BASE, status="heldout-validated", changes=tuple(changes),
                              apply=apply,
                              proposer="orchestrator (from calibration/hsrb proposal 2026-11-11-hsrb-calibrated-arm-v1-dev)",
                              notes=f"{PARENT} unchanged + arm_roll ({STUDY_ROLL}); calibrated: arm_lift, arm_roll; "
                                    "UNCALIBRATED: arm_flex, wrist_flex, wrist_roll; EXPERIMENTAL, not public")
