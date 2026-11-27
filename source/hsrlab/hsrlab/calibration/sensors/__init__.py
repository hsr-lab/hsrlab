# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Sensors and latency: cameras (intrinsics, mounts), joint-state rate/noise, wrist F/T, onsets.

Provenance keys in ``configs/robot/hsr_physical_v1_provenance.yaml``:
``sensors.*`` and ``latency.*``.

* ``latency.base_joint_state_onset``
* ``latency.base_gyro_onset``
* ``latency.base_actuator_onset_recorded_29ms``
* ``latency.first_command_after_startup``
* ``latency.arm_command``
* ``sensors.object_pose_source``
* ``sensors.joint_observation_noise``
* ``sensors.joint_state_rate``
* ``sensors.head_rgbd_camera_in_sim``
* ``sensors.head_rgbd_mount_offset.hsrb4s``
* ``sensors.head_rgbd_mount_offset.hsrc``
* ``sensors.head_rgbd_intrinsics_live``
* ``sensors.hand_camera_in_sim``
* ``sensors.hand_camera_live_intrinsics``
* ``sensors.hand_camera_mount_pose``
* ``sensors.wrist_force_torque``

Existing measurement scripts:

* internal file m1_passive.py (not released) -- passive capture: camera intrinsics, TF, joint_states
* internal file m7_object_pose.py (not released) -- object pose from the head RGBD camera, zero motion
* internal file m8_head_tilt.py (not released) -- head tilt to bring the table into view
* internal file m16_fk_audit.py (not released) -- wrist wrench noise floor (no data recorded yet)

Existing data (all recorded on the lab HSR-C, ``hsrc1s``; NOT HSR-B evidence):

* internal file hsrc_live_camera_info_and_joints.json (not released)
* internal file m1_passive.json (not released)
* internal file m1_passive_final.json (not released)
* internal file m1_passive.json (not released)
* internal file m7_object_pose.json (not released)
* internal file m7_object_pose_armup.json (not released)
* internal file m7_object_pose_validated.json (not released)
* internal file m7_object_pose.json (not released)
* internal file m7_b.json (not released)
* internal file m7_e.json (not released)
* internal file m7_t.json (not released)
* internal file m7_object_pose.json (not released)
* internal file m8_head_tilt.json (not released)
* internal file m8_head_tilt.json (not released)
"""

from __future__ import annotations

PROVENANCE_KEYS: tuple[str, ...] = (
    "latency.base_joint_state_onset",
    "latency.base_gyro_onset",
    "latency.base_actuator_onset_recorded_29ms",
    "latency.first_command_after_startup",
    "latency.arm_command",
    "sensors.object_pose_source",
    "sensors.joint_observation_noise",
    "sensors.joint_state_rate",
    "sensors.head_rgbd_camera_in_sim",
    "sensors.head_rgbd_mount_offset.hsrb4s",
    "sensors.head_rgbd_mount_offset.hsrc",
    "sensors.head_rgbd_intrinsics_live",
    "sensors.hand_camera_in_sim",
    "sensors.hand_camera_live_intrinsics",
    "sensors.hand_camera_mount_pose",
    "sensors.wrist_force_torque",
)

SCRIPTS: tuple[str, ...] = (
    "scripts/hardware/m1_passive.py",
    "scripts/hardware/m7_object_pose.py",
    "scripts/hardware/m8_head_tilt.py",
    "scripts/hardware/m16_fk_audit.py",
)

DATA: tuple[str, ...] = (
    "data/hardware/2026-10-09/hsrc_live_camera_info_and_joints.json",
    "data/hardware/2026-10-14/m1_passive.json",
    "data/hardware/2026-10-16/m1_passive_final.json",
    "data/hardware/2026-10-19/m1_passive.json",
    "data/hardware/2026-10-16/m7_object_pose.json",
    "data/hardware/2026-10-16/m7_object_pose_armup.json",
    "data/hardware/2026-10-16/m7_object_pose_validated.json",
    "data/hardware/2026-10-19/m7_object_pose.json",
    "data/hardware/2026-10-19/m7_b.json",
    "data/hardware/2026-10-19/m7_e.json",
    "data/hardware/2026-10-19/m7_t.json",
    "data/hardware/2026-10-21/m7_object_pose.json",
    "data/hardware/2026-10-16/m8_head_tilt.json",
    "data/hardware/2026-10-21/m8_head_tilt.json",
)
