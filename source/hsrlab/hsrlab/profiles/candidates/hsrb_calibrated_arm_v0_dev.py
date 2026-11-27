# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Candidate profile ``hsrb-candidate-calibrated-arm-v0-dev``: Physical-v1.1 + the HSR-B arm command path.

EXPERIMENTAL. NOT a public profile, NOT Physical-v1.2, no public Gym id. Integrated by the maintainers
from the calibration work's held-out-validated candidate ``hsrb-candidate-arm-lift-command-path``
(internal study 2026-11-10-arm-lift-command-path; docs: ``docs/calibration/hsrb_arm_command_path.md``).

It inherits Physical-v1.1 unchanged and adds ONLY:

A. the HSR-B ``arm_trajectory_controller`` command path (ros2_controllers JTC 2.52.1, 100 Hz, header stamp 0) for the
   five arm joints, with the deployment semantics :data:`hsrlab.command_path.semantics.DEPLOYMENT`
   (``hsrlab.command_path.action.JTCCommandPathAction``, inserted after ``arm_action``, before ``torso_coupling``);
B. the calibrated arm_lift drive: stiffness 1.0e4 (unchanged), damping 4500 -> 900 N*s/m (d/k 0.09 s);
C. the HSR-B arm_lift operational velocity limit 0.15 m/s as the arm_lift ``velocity_limit_sim``.

The vendor declaration (arm_lift 0.2 m/s, ``configs/robot/hsr_physical_v1_provenance.yaml``) is not changed; it is
kept here separately as :data:`VENDOR_VELOCITY_LIMITS`. No other arm joint is calibrated or altered: their drives
and limits stay Physical-v1.1's. The command path (A) is applied to all five joints because they share one
controller; it was validated on hardware for arm_lift only (stated in the docs).

Known, unresolved and deliberately NOT changed here: the arm_lift static sag (sim -6.7 mm vs real 0.0 mm), the joint-
velocity observation fidelity, and every arm joint but arm_lift (arm_roll next).

Pure Python at import (loads the candidate machinery by path); :func:`apply` imports Isaac Lab cfg classes lazily.
"""

from __future__ import annotations

import importlib.util
import os
import sys

NAME = "hsrb-candidate-calibrated-arm-v0-dev"
BASE = "physical-v1.1"
LIFT = "arm_lift_joint"
ARM_JOINTS = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")

#: B. calibrated drive (development fit, study 2 C2; held-out accepted).
STIFFNESS = {LIFT: 1.0e4}
DAMPING = {LIFT: 900.0}
FROZEN_DAMPING = {LIFT: 4500.0}

#: Vendor declarations (Physical-v1 table; unchanged, recorded separately from the operational limits).
VENDOR_VELOCITY_LIMITS = {"arm_lift_joint": 0.2, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
                          "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}
#: C. HSR-B operational limits MEASURED so far (servo config 6.05 rad/s / 40.2739 rad/m; L6 plateau 0.150 m/s).
OPERATIONAL_VELOCITY_LIMITS_HSRB = {"arm_lift_joint": 0.15}
#: The limit per joint this candidate uses (simulated ceiling and the bounded-incremental step): the measured
#: operational value where one exists, otherwise the vendor value (NOT measured on the HSR-B; arm_roll's servo is
#: suspected near 1.0 rad/s, unresolved).
EFFECTIVE_VELOCITY_LIMITS = {j: OPERATIONAL_VELOCITY_LIMITS_HSRB.get(j, VENDOR_VELOCITY_LIMITS[j]) for j in ARM_JOINTS}
LIMIT_SOURCE = {j: ("hsrb-operational (measured)" if j in OPERATIONAL_VELOCITY_LIMITS_HSRB else
                    "vendor (not measured on the HSR-B)") for j in ARM_JOINTS}

#: Unresolved gaps, carried in the cfg record.
KNOWN_GAPS = {
    "arm_lift_static_sag": "sim -6.7 mm vs real 0.0 mm steady-state; not changed",
    "velocity_observation": "simulated joint velocity can carry solver noise with little position motion; Reach "
                            "observes it; unresolved, observation unchanged",
    "uncalibrated_joints": "arm_flex, arm_roll, wrist_flex, wrist_roll: Physical-v1.1 drives (d/k 0.45 s) and vendor "
                           "limits; arm_roll servo suspected ~1.0 rad/s vs 2.0 in sim",
    "command_path_coverage": "JTC semantics validated on hardware for arm_lift only; applied to all five arm joints",
}

STUDY = "experiments/real_sim/2026-11-10-arm-lift-command-path"
STUDY1 = "experiments/real_sim/2026-11-10-arm-lift-response"


def _cands():
    """The candidate machinery: the package module when the hsrlab package is importable (so apply_candidate's
    isinstance checks see the same classes), else loaded by path (pure-Python tests)."""
    pkg = sys.modules.get("hsrlab.profiles.candidates")
    if pkg is not None and hasattr(pkg, "CandidateProfile"):
        return pkg
    try:
        import hsrlab.profiles.candidates as pkg  # noqa: PLC0415
        return pkg
    except Exception:
        pass
    name = "hsrlab_profile_candidates"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "__init__.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _semantics():
    try:
        from hsrlab.command_path import semantics as S  # noqa: PLC0415
        return S
    except Exception:  # pure-Python use (tests): load by path
        name = "hsrlab_cp_semantics"
        if name not in sys.modules:
            path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "command_path", "semantics.py")
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        return sys.modules[name]


def _dataset_ids(root, manifest, split):
    import json

    with open(os.path.join(root, manifest), encoding="utf-8") as fh:
        return tuple(d["id"] for d in json.load(fh)["datasets"] if split in ("*", d["split"]))


def _insert_after(actions, after: str, name: str, term) -> None:
    """Insert ``name`` right after ``after`` in a configclass's attribute order (in place)."""
    items = list(actions.__dict__.items())
    keys = [k for k, _ in items]
    if after not in keys:
        raise AssertionError(f"no actions.{after} to insert {name} after")
    if name in keys:
        raise AssertionError(f"actions.{name} already present: applied twice")
    for k in keys:
        actions.__dict__.pop(k)
    for k, v in items:
        actions.__dict__[k] = v
        if k == after:
            actions.__dict__[name] = term


def apply(cfg):
    """A + B + C on a Physical-v1.1 env cfg, in place. Asserts every frozen value it replaces."""
    from hsrlab.command_path.action import TERM_NAME, JTCCommandPathActionCfg  # noqa: PLC0415

    S = _semantics()
    arm = cfg.scene.robot.actuators["arm"]
    stiff = dict(arm.stiffness)
    damp = dict(arm.damping)
    vlim = dict(arm.velocity_limit_sim) if isinstance(arm.velocity_limit_sim, dict) else arm.velocity_limit_sim
    if stiff.get(LIFT) != STIFFNESS[LIFT]:
        raise AssertionError(f"arm_lift stiffness {stiff.get(LIFT)!r} != {STIFFNESS[LIFT]} (the fit assumed it)")
    if damp.get(LIFT) != FROZEN_DAMPING[LIFT]:
        raise AssertionError(f"arm_lift damping {damp.get(LIFT)!r} != frozen {FROZEN_DAMPING[LIFT]}; parent changed")
    if vlim != VENDOR_VELOCITY_LIMITS:
        raise AssertionError(f"arm velocity_limit_sim {vlim!r} != the Physical-v1 vendor table; parent changed")
    acts = cfg.actions
    keys = list(acts.__dict__)
    if keys[-1] != "torso_coupling" or "arm_action" not in keys:
        raise AssertionError(f"expected Physical-v1.1 actions (arm_action ..., torso_coupling last), got {keys}")
    # B, C: drive and ceiling (full tables: a partial velocity dict would zero the other joints)
    arm.damping = dict(damp, **DAMPING)
    arm.velocity_limit_sim = dict(EFFECTIVE_VELOCITY_LIMITS)
    # A: the controller between the arm action and the servo
    d = S.DEPLOYMENT
    term = JTCCommandPathActionCfg(asset_name=acts.arm_action.asset_name, joint_names=list(ARM_JOINTS),
                                   send_every=d.send_every, time_from_start_s=d.time_from_start_s,
                                   latency_s=d.latency_s, controller_rate_hz=S.CONTROLLER_HZ, semantics=d.name)
    _insert_after(acts, "arm_action", TERM_NAME, term)
    if list(acts.__dict__)[-1] != "torso_coupling":
        raise AssertionError("torso_coupling must stay the last action term")
    cfg.command_path = {"controller": "ros2_controllers joint_trajectory_controller 2.52.1 (emulated)",
                        "controller_rate_hz": S.CONTROLLER_HZ, "semantics": d.name, "send_rate_hz": d.send_rate_hz,
                        "time_from_start_s": d.time_from_start_s, "points": d.points, "velocities": d.velocities,
                        "header_stamp": d.header_stamp, "latency_s": d.latency_s,
                        "vendor_velocity_limits": dict(VENDOR_VELOCITY_LIMITS),
                        "operational_velocity_limits_hsrb": dict(OPERATIONAL_VELOCITY_LIMITS_HSRB),
                        "effective_velocity_limits": dict(EFFECTIVE_VELOCITY_LIMITS),
                        "limit_source": dict(LIMIT_SOURCE), "known_gaps": dict(KNOWN_GAPS)}
    return cfg


def build(root: str | None = None):
    """The candidate record (validated by ``hsrlab.profiles.candidates.validate``)."""
    C = _cands()
    root = root or C.ROOT
    fit = _dataset_ids(root, "data/hardware/2026-11-10/m17/manifest.json", "*")
    ho = _dataset_ids(root, "data/hardware/2026-11-10/m17_h/manifest.json", "heldout")
    scripts = ("scripts/hardware/m17_arm_joint_response.py",)

    def ev(method, script, notes=""):
        return C.Evidence(fit_datasets=fit, heldout_datasets=ho, measurement_scripts=scripts, fit_method=method,
                          fit_script=script, notes=notes)

    frozen_d = {"arm_lift_joint": 4500.0, "arm_flex_joint": 1800.0, "arm_roll_joint": 900.0,
                "wrist_flex_joint": 700.0, "wrist_roll_joint": 700.0}
    changes = (
        C.ParameterChange("arm.actuator.damping", frozen_d, dict(frozen_d, **DAMPING), "N*s/m (arm_lift)",
                          ev("batched sim grid (damping x delay) on JTC-emulated references; PLAN rule",
                             f"{STUDY}/score.py", "held-out: median trajectory RMSE 9.61 -> 0.051 mm")),
        C.ParameterChange("arm.operational_velocity_limit.arm_lift_joint.hsrb", None, 0.15, "m/s",
                          ev("servo config 6.05 rad/s / 40.2739 rad/m; L6 plateau 0.150 m/s",
                             f"{STUDY1}/controller_evidence.md",
                             "vendor arm.velocity_limit.arm_lift_joint = 0.2 m/s kept unchanged"), new_parameter=True),
        C.ParameterChange("control.arm_command_interpolation", None, "jtc-2.52.1-open-loop-100Hz", None,
                          ev("ros2_controllers 2.52.1 source; emulator vs logged reference (held-out median "
                             "0.0003 mm)", "source/hsrlab/hsrlab/calibration/arm/jtc.py"), new_parameter=True),
    )
    # The deployment semantics (S.DEPLOYMENT) is a design choice made with the emulator, not a calibrated parameter:
    # it is recorded on the cfg (cfg.command_path), not as a ParameterChange with hardware evidence.
    return C.CandidateProfile(name=NAME, base_profile=BASE, status="heldout-validated", changes=changes, apply=apply,
                              proposer="orchestrator (from calibration/hsrb hsrb-candidate-arm-lift-command-path)",
                              notes=f"{STUDY}; docs/calibration/hsrb_arm_command_path.md; EXPERIMENTAL, not public; deployment "
                                    "semantics on cfg.command_path (a design choice, not a calibrated parameter)")
