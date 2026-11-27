# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Candidate profile ``hsrb-candidate-calibrated-arm-v3-dev``: v2-dev (JTC + arm_lift + arm_roll + arm_flex) + the
HSR-B wrist_flex.

EXPERIMENTAL. NOT a public profile, NOT Physical-v1.2, NOT a baseline, no public Gym id. Created by the
maintainers on 2026-11-11 after the wrist_flex study returned ACCEPTED on its own held-out set, including the
Reach-like held-out pattern (W11) and a held-out second posture (internal study 2026-11-11-wrist-flex-response,
9/9 gates; proposal ``docs/calibration/proposals/2026-11-11-hsrb-calibrated-arm-v3-dev.md``).

Lineage: physical-v1.1 -> v0-dev [JTC path, arm_lift] -> v1-dev [arm_roll] -> v2-dev [arm_flex] -> **v3-dev
[wrist_flex]**. It is ``hsrb-candidate-calibrated-arm-v2-dev`` applied UNCHANGED (its own ``apply``), then ONLY:

I. the calibrated wrist_flex drive: stiffness 1500 (unchanged, asserted), damping 700 -> 18.75 N*m*s/rad
   (d/k 0.0125 s), no extra servo delay (fitted 0; no delay term entry);
J. the HSR-B wrist_flex operational velocity limit 1.0 rad/s as the wrist_flex ``velocity_limit_sim``. PROVENANCE: the
   servo configuration value. The W12 probe (1.2 rad/s) aborted at 81 ms on the wrist_roll coupling gate after a
   1.23 rad/s transient with no plateau (``hardware_saturation_confirmed = False``); it is NOT a measured ceiling.
   The vendor 1.5 rad/s is kept separately.

wrist_flex already runs through the shared JTC command-path term (it covers all five arm joints since v0-dev); the
emulator is unchanged and was re-validated for wrist_flex by the study (held-out median 0.0012 mrad).

**Calibrated:** arm_lift, arm_roll, arm_flex, wrist_flex. **Uncalibrated:** wrist_roll (Physical-v1.1 drive, vendor
1.5 rad/s, never hardware validated). The arm is NOT fully calibrated.

Unresolved and NOT changed here: static gravity-hold fidelity (arm_lift sag about -7 mm, arm_flex -1.45 / -2.39 mrad,
wrist_flex -0.5 to -0.6 mrad in sim; hardware about 0), joint-velocity observation fidelity, the wrist_flex ->
wrist_roll dynamic coupling (about 31 mrad drag on hardware at a fast wrist_flex start; unmodelled), wrist_roll, the
20 Hz deployment scheme, the scripted controller's target-state assumption (G8), the E3 residual policy.

Pure Python at import; :func:`apply` imports Isaac Lab cfg classes lazily.
"""

from __future__ import annotations

import importlib.util
import os
import sys


def _v2():
    """The v2-dev module: the package module when importable, else loaded by path (pure-Python tests)."""
    try:
        from hsrlab.profiles.candidates import hsrb_calibrated_arm_v2_dev as m  # noqa: PLC0415
        return m
    except Exception:
        pass
    name = "hsrlab_cand_calarm_v2"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsrb_calibrated_arm_v2_dev.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


P2 = _v2()
P1 = P2.P1
P0 = P2.P0

NAME = "hsrb-candidate-calibrated-arm-v3-dev"
BASE = P2.BASE                                   # physical-v1.1
PARENT = P2.NAME                                 # hsrb-candidate-calibrated-arm-v2-dev, applied unchanged
WFLEX = "wrist_flex_joint"
ARM_JOINTS = P2.ARM_JOINTS
CALIBRATED_JOINTS = P2.CALIBRATED_JOINTS + (WFLEX,)
UNCALIBRATED_JOINTS = tuple(j for j in P2.UNCALIBRATED_JOINTS if j != WFLEX)

#: I. drive (wrist_flex study: C_dk0.0125_dl0, frozen 1cadd35, held-out ACCEPTED 4bc9a92).
STIFFNESS = dict(P2.STIFFNESS, **{WFLEX: 1500.0})
DAMPING = dict(P2.DAMPING, **{WFLEX: 18.75})
FROZEN_DAMPING = dict(P2.FROZEN_DAMPING)
#: wrist_flex values asserted on the cfg AFTER v2-dev's apply (Physical-v1.1's, untouched by v0/v1/v2).
PARENT_WRIST_FLEX = {"stiffness": 1500.0, "damping": 700.0, "velocity_limit_sim": 1.5}
#: Extra servo delay after the JTC reference: wrist_flex fitted 0, so the table is v2-dev's (arm_flex only).
SERVO_DELAY_S = dict(P2.SERVO_DELAY_S)
WRIST_FLEX_EXTRA_DELAY_S = 0.0

VENDOR_VELOCITY_LIMITS = dict(P2.VENDOR_VELOCITY_LIMITS)
OPERATIONAL_VELOCITY_LIMITS_HSRB = dict(P2.OPERATIONAL_VELOCITY_LIMITS_HSRB, **{WFLEX: 1.0})
EFFECTIVE_VELOCITY_LIMITS = {j: OPERATIONAL_VELOCITY_LIMITS_HSRB.get(j, VENDOR_VELOCITY_LIMITS[j]) for j in ARM_JOINTS}
#: J. provenance of each operational limit (never merge "configured" with "measured").
OPERATIONAL_LIMIT_PROVENANCE = dict(P2.OPERATIONAL_LIMIT_PROVENANCE, **{
    WFLEX: {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": False,
            "evidence": "servo config 1.0 rad/s (reduction 1.0, mode 5); W12 probe (1.2 rad/s) aborted at 0.081 s on "
                        "the wrist_roll coupling gate after a 1.23 rad/s transient, no plateau (amendment 1); "
                        "ceiling NOT observed"}})
LIMIT_SOURCE = {j: (("hsrb-operational: servo configuration, saturation measured" if
                     OPERATIONAL_LIMIT_PROVENANCE[j]["hardware_saturation_confirmed"] else
                     "hsrb-operational: servo configuration, saturation NOT hardware-confirmed")
                    if j in OPERATIONAL_VELOCITY_LIMITS_HSRB else "vendor (UNCALIBRATED: not measured on the HSR-B)")
                for j in ARM_JOINTS}
DRIVE_SOURCE = dict(P2.DRIVE_SOURCE, **{WFLEX: "calibrated (wrist-flex-cmdpath-2026-11-11, held-out ACCEPTED, "
                                               "2 wrist postures, Reach-like W11)"})

#: Unresolved, carried in the cfg record (not part of the accepted transient calibration).
STATIC_GRAVITY_HOLD_FIDELITY = dict(P2.STATIC_GRAVITY_HOLD_FIDELITY, **{
    WFLEX: "sim sag -0.5 to -0.6 mrad with k 1500 (about 0.1 mm at the fingertip); hardware steady-state error "
           "<= 0.2 urad"})
JOINT_VELOCITY_OBSERVATION_FIDELITY = dict(P2.JOINT_VELOCITY_OBSERVATION_FIDELITY, **{
    "hardware_wrist_flex_reported_velocity_std_rad_s": {"stationary": 2e-5, "settled_hold": 1.3e-4,
                                                         "slow_0.10": 6.9e-3, "moderate_0.30": 1.14e-2}})
#: Hardware observation, NOT modelled in v3-dev (no wrist_roll calibration, no coupling term).
WRIST_FLEX_WRIST_ROLL_DYNAMIC_COUPLING = {
    "status": "unresolved",
    "observation": "a 1.2 rad/s wrist_flex start dragged wrist_roll (servo mode 7) by +0.0314 rad within 0.081 s "
                   "(W12-up probe abort); wrist_flex reached 1.23 rad/s",
    "modelled": False,
    "relevant_to": "any wrist_roll study; Reach wrist_roll materiality",
}
KNOWN_GAPS = dict(P2.KNOWN_GAPS, **{
    "G1": "static gravity-hold fidelity unresolved: arm_lift sag about -7 mm, arm_flex -1.45 / -2.39 mrad, wrist_flex "
          "-0.5 to -0.6 mrad in sim (hardware ~0)",
    "G4": "wrist_flex calibrated in v3-dev (transient); its 1.0 rad/s ceiling is configuration-only, not "
          "hardware-confirmed; one arm posture (arm vertical) tested",
    "G5": "wrist_roll uncalibrated; wrist_flex -> wrist_roll dynamic coupling (~31 mrad on hardware) unmodelled",
})
WRIST_FLEX_RESIDUALS = {
    "postures": "one arm configuration (arm_lift 0.45, arm_flex 0, arm_roll 0, wrist_roll 0) with two wrist_flex "
                "postures (A q0 -1.10, B q0 -0.75); the wrist under arm_flex extension (as in Reach) untested",
    "ceiling": "1.0 rad/s configuration value; no plateau observed (1.23 rad/s transient)",
    "peak_velocity": "gate 3 passed at 84.8 % (15 % of held-out trials not closer than Physical-v1.1)",
}

STUDY_WFLEX = "experiments/real_sim/2026-11-11-wrist-flex-response"
WFLEX_MANIFEST = "data/hardware/2026-11-11/m20/manifest.json"


def apply(cfg):
    """v2-dev's apply (unchanged), then I + J on wrist_flex only. Asserts every parent value it replaces."""
    P2.apply(cfg)
    arm = cfg.scene.robot.actuators["arm"]
    stiff, damp, vlim = dict(arm.stiffness), dict(arm.damping), dict(arm.velocity_limit_sim)
    for k, have in (("stiffness", stiff.get(WFLEX)), ("damping", damp.get(WFLEX)),
                    ("velocity_limit_sim", vlim.get(WFLEX))):
        if have != PARENT_WRIST_FLEX[k]:
            raise AssertionError(f"wrist_flex {k} {have!r} != parent {PARENT_WRIST_FLEX[k]}")
    if vlim != P2.EFFECTIVE_VELOCITY_LIMITS or damp != dict(damp, **P2.DAMPING):
        raise AssertionError("v2-dev's apply did not leave its own values; refusing")
    if cfg.command_path.get("servo_delay_s") != P2.SERVO_DELAY_S:
        raise AssertionError("v2-dev's servo delay table changed; refusing")
    arm.damping = dict(damp, **{WFLEX: DAMPING[WFLEX]})
    arm.velocity_limit_sim = dict(EFFECTIVE_VELOCITY_LIMITS)
    if list(cfg.actions.__dict__)[-1] != "torso_coupling":
        raise AssertionError("torso_coupling must stay the last action term")
    cp = dict(cfg.command_path)
    cp.update({"profile": NAME, "parent_candidate": PARENT,
               "servo_delay_s": dict(SERVO_DELAY_S),
               "operational_velocity_limits_hsrb": dict(OPERATIONAL_VELOCITY_LIMITS_HSRB),
               "operational_limit_provenance": {j: dict(v) for j, v in OPERATIONAL_LIMIT_PROVENANCE.items()},
               "vendor_velocity_limits": dict(VENDOR_VELOCITY_LIMITS),
               "effective_velocity_limits": dict(EFFECTIVE_VELOCITY_LIMITS),
               "limit_source": dict(LIMIT_SOURCE), "drive_source": dict(DRIVE_SOURCE),
               "calibrated_joints": list(CALIBRATED_JOINTS), "uncalibrated_joints": list(UNCALIBRATED_JOINTS),
               "static_gravity_hold_fidelity": dict(STATIC_GRAVITY_HOLD_FIDELITY),
               "joint_velocity_observation_fidelity": dict(JOINT_VELOCITY_OBSERVATION_FIDELITY),
               "wrist_flex_wrist_roll_dynamic_coupling": dict(WRIST_FLEX_WRIST_ROLL_DYNAMIC_COUPLING),
               "known_gaps": dict(KNOWN_GAPS), "wrist_flex_residuals": dict(WRIST_FLEX_RESIDUALS)})
    cfg.command_path = cp
    return cfg


def build(root: str | None = None):
    """v2-dev's record (wrist_flex entry added to the damping table) + the wrist_flex operational limit."""
    import dataclasses

    C = P0._cands()
    root = root or C.ROOT
    v2 = P2.build(root)
    fit_w, ho_w = P1._ids(WFLEX_MANIFEST, "fit", root), P1._ids(WFLEX_MANIFEST, "heldout", root)
    sc_w = ("scripts/hardware/m20_wrist_flex_response.py",)

    changes = []
    for c in v2.changes:
        if c.key == "arm.actuator.damping":
            e0 = c.evidence
            ev = C.Evidence(fit_datasets=e0.fit_datasets + fit_w, heldout_datasets=e0.heldout_datasets + ho_w,
                            measurement_scripts=e0.measurement_scripts + sc_w, fit_method=e0.fit_method,
                            fit_script=e0.fit_script,
                            notes=e0.notes + f"; wrist_flex: batched sim grid on JTC-emulated references, {STUDY_WFLEX}/"
                                  "score.py; held-out median RMSE 43.8 -> 0.36 mrad (posture B 42.9 -> 0.30, "
                                  "Reach-like W11 30.9 -> 0.50)")
            c = dataclasses.replace(c, proposed_value=dict(c.proposed_value, **{WFLEX: DAMPING[WFLEX]}), evidence=ev)
        elif c.key == "control.arm_command_interpolation":
            e0 = c.evidence
            c = dataclasses.replace(c, evidence=dataclasses.replace(
                e0, notes=e0.notes + "; wrist_flex: same emulator, held-out median 0.0012 mrad"))
        changes.append(c)
    changes.append(C.ParameterChange(
        "arm.operational_velocity_limit.wrist_flex_joint.hsrb", None, OPERATIONAL_VELOCITY_LIMITS_HSRB[WFLEX], "rad/s",
        C.Evidence(fit_datasets=fit_w, heldout_datasets=ho_w, measurement_scripts=sc_w,
                   fit_method="servo configuration value; W12 probe aborted (wrist_roll coupling gate) after a "
                              "1.23 rad/s transient, no plateau",
                   fit_script=f"{STUDY_WFLEX}/results/w12_probe.json",
                   notes="operational_limit_source=servo_configuration; hardware_saturation_confirmed=False; vendor "
                         "arm.velocity_limit.wrist_flex_joint 1.5 unchanged"),
        new_parameter=True))
    return C.CandidateProfile(name=NAME, base_profile=BASE, status="heldout-validated", changes=tuple(changes),
                              apply=apply,
                              proposer="orchestrator (from calibration/hsrb proposal 2026-11-11-hsrb-calibrated-arm-v3-dev)",
                              notes=f"{PARENT} unchanged + wrist_flex ({STUDY_WFLEX}); calibrated: arm_lift, arm_roll, "
                                    "arm_flex, wrist_flex; UNCALIBRATED: wrist_roll; EXPERIMENTAL, not public")
