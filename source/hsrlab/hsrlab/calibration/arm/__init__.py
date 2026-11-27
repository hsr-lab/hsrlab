# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Arm: joint velocity/range limits, actuator gains and effort, command path and rate.

Provenance keys in ``configs/robot/hsr_physical_v1_provenance.yaml``:
``arm.*`` minus the torso keys (``calibration.torso``), and ``control.*``.

* ``arm.velocity_limit.arm_lift_joint``
* ``arm.velocity_limit.arm_flex_joint``
* ``arm.velocity_limit.arm_roll_joint``
* ``arm.velocity_limit.wrist_flex_joint``
* ``arm.velocity_limit.wrist_roll_joint``
* ``arm.velocity_limit.arm_lift_joint_benchmark_v0_asset``
* ``arm.joint_range.arm_lift_joint``
* ``arm.joint_range.arm_flex_joint``
* ``arm.joint_range.arm_roll_joint.hsrb4s``
* ``arm.joint_range.arm_roll_joint.hsrc``
* ``arm.joint_range.wrist_flex_joint.hsrb4s``
* ``arm.joint_range.wrist_flex_joint.hsrc``
* ``arm.joint_range.wrist_roll_joint``
* ``arm.actuator.stiffness``
* ``arm.actuator.damping``
* ``arm.actuator.effort_limit_sim``
* ``arm.actuator.effort_vendor_declared.hsrb4s``
* ``arm.actuator.effort_vendor_declared.hsrc``
* ``arm.real_arm_lift_tracking_error``
* ``arm.real_peak_speed``
* ``control.policy_rate``
* ``control.physics_dt``
* ``control.real_arm_command_rate``
* ``control.arm_action_ema_alpha``
* ``control.arm_action_delay``

Existing measurement scripts:

* internal file m4_arm_position_iface.py (not released) -- read-only probe: which arm joints expose a position command interface
* internal file m9_arm_lift.py (not released) -- raise arm_lift, hold the rest; tracking and hand rise per unit lift
* internal file m10_kinematics_check.py (not released) -- hand pose at a set of postures, against the simulated asset
* internal file m11_reach.py (not released) -- execute a sim-vetted joint-space reach and measure where the hand lands
* internal file m16_fk_audit.py (not released) -- the robot's own fingertip kinematics (no data recorded yet)

Existing data (all recorded on the lab HSR-C, ``hsrc1s``; NOT HSR-B evidence):

* internal file m4_arm_position_iface.json (not released)
* internal file m9_arm_lift.json (not released)
* internal file m9_raise_20261021.json (not released)
* internal file m10_kinematics_check.json (not released)
* internal file m11_reach.json (not released)
* internal file m12_retract.json (not released)
* internal file reach_ik_solution.json (not released)
* internal file retract_solution.json (not released)
"""

from __future__ import annotations

PROVENANCE_KEYS: tuple[str, ...] = (
    "arm.velocity_limit.arm_lift_joint",
    "arm.velocity_limit.arm_flex_joint",
    "arm.velocity_limit.arm_roll_joint",
    "arm.velocity_limit.wrist_flex_joint",
    "arm.velocity_limit.wrist_roll_joint",
    "arm.velocity_limit.arm_lift_joint_benchmark_v0_asset",
    "arm.joint_range.arm_lift_joint",
    "arm.joint_range.arm_flex_joint",
    "arm.joint_range.arm_roll_joint.hsrb4s",
    "arm.joint_range.arm_roll_joint.hsrc",
    "arm.joint_range.wrist_flex_joint.hsrb4s",
    "arm.joint_range.wrist_flex_joint.hsrc",
    "arm.joint_range.wrist_roll_joint",
    "arm.actuator.stiffness",
    "arm.actuator.damping",
    "arm.actuator.effort_limit_sim",
    "arm.actuator.effort_vendor_declared.hsrb4s",
    "arm.actuator.effort_vendor_declared.hsrc",
    "arm.real_arm_lift_tracking_error",
    "arm.real_peak_speed",
    "control.policy_rate",
    "control.physics_dt",
    "control.real_arm_command_rate",
    "control.arm_action_ema_alpha",
    "control.arm_action_delay",
)

SCRIPTS: tuple[str, ...] = (
    "scripts/hardware/m4_arm_position_iface.py",
    "scripts/hardware/m9_arm_lift.py",
    "scripts/hardware/m10_kinematics_check.py",
    "scripts/hardware/m11_reach.py",
    "scripts/hardware/m16_fk_audit.py",
)

DATA: tuple[str, ...] = (
    "data/hardware/2026-10-14/m4_arm_position_iface.json",
    "data/hardware/2026-10-16/m9_arm_lift.json",
    "data/hardware/2026-10-21/m9_raise_20261021.json",
    "data/hardware/2026-10-16/m10_kinematics_check.json",
    "data/hardware/2026-10-16/m11_reach.json",
    "data/hardware/2026-10-16/m12_retract.json",
    "data/hardware/2026-10-16/reach_ik_solution.json",
    "data/hardware/2026-10-16/retract_solution.json",
)
