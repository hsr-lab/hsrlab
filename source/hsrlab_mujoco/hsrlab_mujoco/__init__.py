# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""hsrlab_mujoco: an Isaac-free MuJoCo model of the HSR-B arm, for a second-simulator calibration study.

MuJoCo backend (2026-11-20). EXPERIMENTAL; not part of v0.2.0.

- :mod:`.build_model`: builds the MJCF from the locally generated HSR-B URDF into the gitignored ``generated/`` dir
  and checks it against the committed sha256 record (``model_record.json``). The model is (c) Toyota, CC BY-NC-ND 4.0,
  and is never committed.
- :mod:`.plant`: per-joint drive parameters (position actuator kp / kv, velocity ceiling, servo delay, armature,
  frictionloss), the two reference parameter sets (the Isaac released numbers copied naively, and the Physical-v1.1
  analogue), and the model loader.
- :mod:`.replay`: replays a held-out or fit trial (the JTC-emulated reference the servo received) through the MuJoCo
  plant, with the same scheme and output sampling as internal file calarm_replay.py (not released).
- :mod:`.cases`: loads the replay cases (release trace bundle; fit cases rebuilt from the studies' own specs) and
  scores them with the studies' own metric (``hsrlab.calibration.arm.response.compare_traces``).
- :mod:`.command_path`: the HSRLab emulated command path (``hsrlab.command_path``, ``hsrlab.calibration.arm.jtc``),
  loaded by file path from ``source/hsrlab``. It is never copied, so it stays byte-identical.

Nothing here imports Isaac, omni or pxr; nothing in ``source/hsrlab`` imports this package. numpy and mujoco at
import time; torch only lazily (batched command path).

The MuJoCo profile is a CANDIDATE: ``hsrb-calibrated-arm-mujoco-v1-dev``. It is not ``hsrb-calibrated-arm-v1``.
"""

from __future__ import annotations

import os

PROFILE_NAME = "hsrb-calibrated-arm-mujoco-v1-dev"
ISAAC_PROFILE = "hsrb-calibrated-arm-v1"
MUJOCO_VERSION_REQUIRED = "3.8.0"

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
#: repository root (this file is source/hsrlab_mujoco/hsrlab_mujoco/__init__.py)
ROOT = os.path.abspath(os.path.join(PKG_DIR, "..", "..", ".."))
GENERATED_DIR = os.path.join(PKG_DIR, "generated")

ARM_JOINTS = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
CALIBRATED_JOINTS = ("arm_lift_joint", "arm_roll_joint", "arm_flex_joint", "wrist_flex_joint")
UNCALIBRATED_JOINTS = ("wrist_roll_joint",)
TORSO_JOINT = "torso_lift_joint"
LIFT_JOINT = "arm_lift_joint"
TORSO_RATIO = 0.5

__all__ = ["ARM_JOINTS", "CALIBRATED_JOINTS", "GENERATED_DIR", "ISAAC_PROFILE", "LIFT_JOINT", "MUJOCO_VERSION_REQUIRED",
           "PKG_DIR", "PROFILE_NAME", "ROOT", "TORSO_JOINT", "TORSO_RATIO", "UNCALIBRATED_JOINTS"]
