# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Robot profile ``hsrb-calibrated-arm-v1``: the released calibrated HSR-B arm (HSRLab v0.2.0).

**A calibrated ARM, not a calibrated robot.** It is ``physical-v1.1`` plus, for the HSR-B arm:
- the ``arm_trajectory_controller`` command path (emulated ros2_controllers JTC 2.52.1, 100 Hz);
- the calibrated drives of arm_lift, arm_roll, arm_flex and wrist_flex;
- their HSR-B operational velocity ceilings;
- the arm_flex servo delay.

wrist_roll, the gripper, the base and the torso dynamics are NOT calibrated (``NOT_CALIBRATED``).

It is the held-out-validated candidate in ``profiles/candidates/hsrb_calibrated_arm_v3_dev.py``, PROMOTED unchanged.
- :func:`apply` runs that candidate's own ``apply``, then checks the result against the pinned parameter card
  (:data:`STIFFNESS` ..., ``configs/robot/hsrb_calibrated_arm_v1.yaml``) and tags the cfg.
- There is no numeric change from the candidate, so physics is bit-identical to the experiments that applied it.
- The approved release proposal is `an internal record`.
- The user docs are ``docs/robot/calibrated_hsrb.md``.

Supported use: the Gym ids ``HSR-{Reach,Grasp,PickPlace}-CalArm[-Play]-v1`` (``hsrlab.tasks.manager_based.calibrated``)
or ``bin/hsrlab ... --fidelity calibrated``. Calling :func:`apply` on your own cfg is ADVANCED and UNSUPPORTED. It
works only on a cfg built from the Physical-v1.1 HSR cfg, because the candidate asserts every parent value it
replaces.

Pure Python at import (the candidate machinery is loaded by path); :func:`apply` imports Isaac Lab cfg classes lazily.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import os
import sys

NAME = "hsrb-calibrated-arm-v1"
BASE = "physical-v1.1"
VERSION = "0.2.0"
CARD = os.path.join("configs", "robot", "hsrb_calibrated_arm_v1.yaml")
PROMOTED_MODULE = os.path.join("source", "hsrlab", "hsrlab", "profiles", "candidates", "hsrb_calibrated_arm_v3_dev.py")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

ARM_JOINTS = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
CALIBRATED_JOINTS = ("arm_lift_joint", "arm_roll_joint", "arm_flex_joint", "wrist_flex_joint")
UNCALIBRATED_JOINTS = ("wrist_roll_joint",)

#: The pinned card: the values every arm joint carries AFTER apply (all five joints, calibrated or not).
STIFFNESS = {"arm_lift_joint": 1.0e4, "arm_flex_joint": 4000.0, "arm_roll_joint": 2000.0,
             "wrist_flex_joint": 1500.0, "wrist_roll_joint": 1500.0}
DAMPING = {"arm_lift_joint": 900.0, "arm_flex_joint": 640.0, "arm_roll_joint": 30.0,
           "wrist_flex_joint": 18.75, "wrist_roll_joint": 700.0}
VELOCITY_LIMIT_SIM = {"arm_lift_joint": 0.15, "arm_flex_joint": 1.0, "arm_roll_joint": 1.0,
                      "wrist_flex_joint": 1.0, "wrist_roll_joint": 1.5}
VENDOR_VELOCITY_LIMITS = {"arm_lift_joint": 0.2, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
                          "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}
SERVO_DELAY_S = {"arm_flex_joint": 1.0 / 120.0}
CEILING_MEASURED = {"arm_lift_joint": True, "arm_roll_joint": True, "arm_flex_joint": False,
                    "wrist_flex_joint": False, "wrist_roll_joint": False}
#: Physical-v1.1 values the calibrated joints replace (for the docs and the T2 diff).
PHYSICAL_V1_1_DAMPING = {"arm_lift_joint": 4500.0, "arm_flex_joint": 1800.0, "arm_roll_joint": 900.0,
                         "wrist_flex_joint": 700.0, "wrist_roll_joint": 700.0}
#: Action terms, in order, that the profile leaves on a Physical-v1.1 cfg (the JTC path, then the arm_flex delay,
#: between ``arm_action`` and ``torso_coupling``).
COMMAND_PATH_TERM = "arm_command_path"

NOT_CALIBRATED = {
    "wrist_roll": "physical-v1.1 drive (k 1500, d 700), vendor 1.5 rad/s; about 1.7x too slow in sim; the HSR-B servo "
                  "configuration is 1.0 rad/s, unmeasured",
    "gripper": "grip force not physically calibrated",
    "base": "abstract planar base (physical-v1.1); no Navigation / MobilePickPlace ids",
    "torso": "0.5 x arm_lift kinematic coupling (physical-v1.1)",
    "static_gravity_hold": "sim sag arm_lift about -7 mm, arm_flex -1.45 / -2.39 mrad, wrist_flex -0.5 to -0.6 mrad; "
                           "hardware about 0",
    "joint_velocity_observation": "PhysX reported velocity can spike under contact; do not gate safety on it",
    "joint_friction": "zero in sim; measured on hardware (H1), not modelled",
    "wrist_flex_wrist_roll_coupling": "about 31 mrad drag on hardware at a fast wrist_flex start; not modelled",
}

#: Attribute the released profile's record is written under (the candidate's own ``command_path`` record stays).
CARD_ATTR = "hsrlab_profile_card"


def _candidate():
    """The promoted candidate module: the package module when importable, else loaded by path (pure tests)."""
    try:
        from hsrlab.profiles.candidates import hsrb_calibrated_arm_v3_dev as m  # noqa: PLC0415
        return m
    except Exception:
        pass
    name = "hsrlab_cand_calarm_v3"
    if name not in sys.modules:
        path = os.path.join(ROOT, PROMOTED_MODULE)
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def _identities():
    name = "hsrlab_profile_identities"            # the key candidates/__init__.py and the tests use
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                         "identities.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def promoted_candidate_name() -> str:
    return _candidate().NAME


def promotion_record():
    """The candidate record with status ``promoted`` and ``promoted_to`` = :data:`NAME`.

    Built here, not written into the candidate module, so the candidate's source text stays byte-identical to what
    the experiments recorded."""
    P3 = _candidate()
    return dataclasses.replace(P3.build(), status="promoted", promoted_to=NAME,
                               notes=P3.build().notes + f"; PROMOTED to {NAME} (HSRLab v{VERSION})")


def source_sha256() -> dict[str, str]:
    """sha256 of the candidate chain's source files (pinned by tests/test_hsrb_calibrated_arm_v1.py)."""
    out = {}
    base = os.path.join(ROOT, "source", "hsrlab", "hsrlab", "profiles", "candidates")
    for v in range(4):
        rel = f"hsrb_calibrated_arm_v{v}_dev.py"
        with open(os.path.join(base, rel), "rb") as fh:
            out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def _check(cfg) -> None:
    arm = cfg.scene.robot.actuators["arm"]
    have = {"stiffness": dict(arm.stiffness), "damping": dict(arm.damping),
            "velocity_limit_sim": dict(arm.velocity_limit_sim)}
    want = {"stiffness": STIFFNESS, "damping": DAMPING, "velocity_limit_sim": VELOCITY_LIMIT_SIM}
    for k, w in want.items():
        for j in ARM_JOINTS:
            if have[k].get(j) != w[j]:
                raise AssertionError(f"{NAME}: {j} {k} {have[k].get(j)!r} != card {w[j]!r}")
    if dict(cfg.command_path.get("servo_delay_s") or {}) != SERVO_DELAY_S:
        raise AssertionError(f"{NAME}: servo delay {cfg.command_path.get('servo_delay_s')!r} != card {SERVO_DELAY_S}")
    keys = list(cfg.actions.__dict__)
    if keys[-1] != "torso_coupling" or COMMAND_PATH_TERM not in keys or keys.index("arm_action") > keys.index(
            COMMAND_PATH_TERM):
        raise AssertionError(f"{NAME}: unexpected action order {keys}")


def apply(cfg):
    """Apply the released profile to a Physical-v1.1 env cfg in place, and tag it. Returns ``cfg``."""
    I = _identities()
    tag = getattr(cfg, I.PROFILE_ATTR, I.DEFAULT_PROFILE)
    if tag != BASE:
        raise AssertionError(f"{NAME} extends {BASE!r}, got a cfg tagged {tag!r}")
    if getattr(cfg, CARD_ATTR, None) is not None or getattr(cfg, "hsrlab_candidate", None) is not None:
        raise AssertionError(f"{NAME}: a profile or candidate was already applied to this cfg")
    P3 = _candidate()
    P3.apply(cfg)
    _check(cfg)
    cp = dict(cfg.command_path)
    cp.update({"profile": NAME, "promoted_from": P3.NAME})
    cfg.command_path = cp
    setattr(cfg, I.PROFILE_ATTR, NAME)
    setattr(cfg, I.RUN_LABEL_ATTR, NAME)
    setattr(cfg, CARD_ATTR, {"profile": NAME, "base_profile": BASE, "version": VERSION, "card": CARD.replace(os.sep, "/"),
                             "promoted_from": P3.NAME, "calibrated_joints": list(CALIBRATED_JOINTS),
                             "uncalibrated_joints": list(UNCALIBRATED_JOINTS),
                             "not_calibrated": dict(NOT_CALIBRATED)})
    return cfg


__all__ = ["ARM_JOINTS", "BASE", "CALIBRATED_JOINTS", "CARD", "CARD_ATTR", "CEILING_MEASURED", "DAMPING", "NAME",
           "NOT_CALIBRATED", "SERVO_DELAY_S", "STIFFNESS", "UNCALIBRATED_JOINTS", "VELOCITY_LIMIT_SIM",
           "VENDOR_VELOCITY_LIMITS", "VERSION", "apply", "promoted_candidate_name", "promotion_record",
           "source_sha256"]
