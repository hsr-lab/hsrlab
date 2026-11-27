# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Gripper / hand: inertials, joint ranges, command mapping, grip force, contact.

Provenance keys in ``configs/robot/hsr_physical_v1_provenance.yaml``:
``hand.*`` and ``contact.*``.

* ``hand.inertial.hsrb4s.palm``
* ``hand.inertial.hsrb4s.frame_links``
* ``hand.inertial.hsrb4s.finger_links_vendor``
* ``hand.inertial.hsrc_v2.finger_links``
* ``hand.inertial.hsrc_v1.placeholder``
* ``hand.real_hand_mass.hsrc``
* ``hand.joint_range.hand_motor_joint``
* ``hand.joint_range.spring_proximal``
* ``hand.joint_range.distal``
* ``hand.mimic.distal``
* ``hand.command.open_closed_motor``
* ``hand.fingertip_span``
* ``hand.geometry.fingertip_offset.hsrb4s``
* ``hand.geometry.fingertip_offset.hsrc``
* ``hand.geometry.finger_pad_centre.hsrb4s``
* ``hand.actuator.gripper``
* ``hand.grip_force``
* ``hand.motor_stall_torque``
* ``hand.vendor_drive_parameters.hsrc``
* ``hand.release_settling_time``
* ``contact.surface_friction_urdf``
* ``contact.robot_friction_in_physical_v1``
* ``contact.finger_contact_sensing``
* ``contact.bounce_threshold_velocity``
* ``contact.solver_iterations``

Existing measurement scripts:

* internal file m2_gripper.py (not released) -- fingertip_distance against true object width; span-stall premise
* internal file m5_command_distance.py (not released) -- command_distance against the real pad gap, with a ruler
* internal file m6_grasp_detector.py (not released) -- grasp/no-grasp separation at the task's close command
* internal file m14_descend_and_grasp.py (not released) -- descend, close, verify, lift (no data recorded yet)
* internal file m16_fk_audit.py (not released) -- fingertip kinematics and wrist wrench noise floor (no data recorded yet)
* internal file grip_object.py (not released) -- early close-hold-reopen capture
* internal file grip_test.py (not released) -- early empty-hand gripper capture

Existing data (all recorded on the lab HSR-C, ``hsrc1s``; NOT HSR-B evidence):

* internal file hsr_grip.json (not released)
* internal file hsr_gripobj_15mm_over.json (not released)
* internal file hsr_gripobj_35mm.json (not released)
* internal file hsr_gripobj_fullclose_empty.json (not released)
* internal file m2_gripper.json (not released)
* internal file m2_gripper_under15.json (not released)
* internal file m2_empty_under15.json (not released)
* internal file m5_command_distance_attempt1.json (not released)
* internal file m5_command_distance_attempt2.json (not released)
* internal file m6_grasp_detector.json (not released)
"""

from __future__ import annotations

PROVENANCE_KEYS: tuple[str, ...] = (
    "hand.inertial.hsrb4s.palm",
    "hand.inertial.hsrb4s.frame_links",
    "hand.inertial.hsrb4s.finger_links_vendor",
    "hand.inertial.hsrc_v2.finger_links",
    "hand.inertial.hsrc_v1.placeholder",
    "hand.real_hand_mass.hsrc",
    "hand.joint_range.hand_motor_joint",
    "hand.joint_range.spring_proximal",
    "hand.joint_range.distal",
    "hand.mimic.distal",
    "hand.command.open_closed_motor",
    "hand.fingertip_span",
    "hand.geometry.fingertip_offset.hsrb4s",
    "hand.geometry.fingertip_offset.hsrc",
    "hand.geometry.finger_pad_centre.hsrb4s",
    "hand.actuator.gripper",
    "hand.grip_force",
    "hand.motor_stall_torque",
    "hand.vendor_drive_parameters.hsrc",
    "hand.release_settling_time",
    "contact.surface_friction_urdf",
    "contact.robot_friction_in_physical_v1",
    "contact.finger_contact_sensing",
    "contact.bounce_threshold_velocity",
    "contact.solver_iterations",
)

SCRIPTS: tuple[str, ...] = (
    "scripts/hardware/m2_gripper.py",
    "scripts/hardware/m5_command_distance.py",
    "scripts/hardware/m6_grasp_detector.py",
    "scripts/hardware/m14_descend_and_grasp.py",
    "scripts/hardware/m16_fk_audit.py",
    "data/hardware/grip_object.py",
    "data/hardware/grip_test.py",
)

DATA: tuple[str, ...] = (
    "data/hardware/2026-10-09/hsr_grip.json",
    "data/hardware/2026-10-09/hsr_gripobj_15mm_over.json",
    "data/hardware/2026-10-09/hsr_gripobj_35mm.json",
    "data/hardware/2026-10-09/hsr_gripobj_fullclose_empty.json",
    "data/hardware/2026-10-14/m2_gripper.json",
    "data/hardware/2026-10-14/m2_gripper_under15.json",
    "data/hardware/2026-10-14/m2_empty_under15.json",
    "data/hardware/2026-10-15/m5_command_distance_attempt1.json",
    "data/hardware/2026-10-15/m5_command_distance_attempt2.json",
    "data/hardware/2026-10-16/m6_grasp_detector.json",
)
