# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Base: velocity caps, wheel limits, lag/rise/stopping, turntable, odometry.

Provenance keys in ``configs/robot/hsr_physical_v1_provenance.yaml``:
``base.*``.

* ``base.virtual_planar_base``
* ``base.virtual_joint_velocity_caps``
* ``base.virtual_joint_velocity_built_v0``
* ``base.task_velocity_caps``
* ``base.yaw_velocity_limit``
* ``base.wheel_velocity_limit``
* ``base.linear_speed_ceiling_derived``
* ``base.linear_speed_reached``
* ``base.wheel_acceleration_limit``
* ``base.first_order_lag_tau``
* ``base.rise_time_90``
* ``base.stopping_distance``
* ``base.turntable_control_mode``
* ``base.turntable_step_response``
* ``base.drive_wheel_radius.hsrb4s``
* ``base.drive_wheel_radius.hsrc``
* ``base.drive_wheel_effort``
* ``base.base_link_mass``
* ``base.odometry_rate``
* ``base.controller_arrival_tolerance``

Existing measurement scripts:

* internal file m3_speed_ceiling.py (not released) -- forward-speed ceiling above 0.5 m/s, from the wheels
* internal file m13_base_strafe.py (not released) -- guarded rough lateral translation (no data recorded yet)
* internal file m15_turntable_step.py (not released) -- turntable step response (the turntable_lag constant)
* internal file hsr_measure.py (not released) -- early single-manoeuvre capture (Twist, joint_states, wheel_odom, IMU)
* internal file hsr_analyse.py (not released) -- analysis of the hsr_measure captures
* internal file fwd_check.py (not released) -- forward-motion check
* internal file strafe_check.py (not released) -- strafe check
* internal file epoch.py (not released) -- whether a base_footprint number from an earlier power cycle is still valid

Existing data (all recorded on the lab HSR-C, ``hsrc1s``; NOT HSR-B evidence):

* internal file hsr_fwd.json (not released)
* internal file hsr_fwd2.json (not released)
* internal file hsr_back1.json (not released)
* internal file hsr_back2.json (not released)
* internal file hsr_back3.json (not released)
* internal file hsr_fast05.json (not released)
* internal file hsr_fast05b.json (not released)
* internal file hsr_spin.json (not released)
* internal file hsr_spin2.json (not released)
* internal file hsr_strafe.json (not released)
* internal file hsr_strafe2.json (not released)
* internal file m3_r06.json (not released)
* internal file m3_r07.json (not released)
* internal file m3_r08.json (not released)
* internal file m15_turntable_step.json (not released)
* internal file m15_turntable_step_hi.json (not released)
"""

from __future__ import annotations

PROVENANCE_KEYS: tuple[str, ...] = (
    "base.virtual_planar_base",
    "base.virtual_joint_velocity_caps",
    "base.virtual_joint_velocity_built_v0",
    "base.task_velocity_caps",
    "base.yaw_velocity_limit",
    "base.wheel_velocity_limit",
    "base.linear_speed_ceiling_derived",
    "base.linear_speed_reached",
    "base.wheel_acceleration_limit",
    "base.first_order_lag_tau",
    "base.rise_time_90",
    "base.stopping_distance",
    "base.turntable_control_mode",
    "base.turntable_step_response",
    "base.drive_wheel_radius.hsrb4s",
    "base.drive_wheel_radius.hsrc",
    "base.drive_wheel_effort",
    "base.base_link_mass",
    "base.odometry_rate",
    "base.controller_arrival_tolerance",
)

SCRIPTS: tuple[str, ...] = (
    "scripts/hardware/m3_speed_ceiling.py",
    "scripts/hardware/m13_base_strafe.py",
    "scripts/hardware/m15_turntable_step.py",
    "data/hardware/hsr_measure.py",
    "data/hardware/hsr_analyse.py",
    "data/hardware/fwd_check.py",
    "data/hardware/strafe_check.py",
    "scripts/hardware/epoch.py",
)

DATA: tuple[str, ...] = (
    "data/hardware/2026-10-09/hsr_fwd.json",
    "data/hardware/2026-10-09/hsr_fwd2.json",
    "data/hardware/2026-10-09/hsr_back1.json",
    "data/hardware/2026-10-09/hsr_back2.json",
    "data/hardware/2026-10-09/hsr_back3.json",
    "data/hardware/2026-10-09/hsr_fast05.json",
    "data/hardware/2026-10-09/hsr_fast05b.json",
    "data/hardware/2026-10-09/hsr_spin.json",
    "data/hardware/2026-10-09/hsr_spin2.json",
    "data/hardware/2026-10-09/hsr_strafe.json",
    "data/hardware/2026-10-09/hsr_strafe2.json",
    "data/hardware/2026-10-14/m3_r06.json",
    "data/hardware/2026-10-14/m3_r07.json",
    "data/hardware/2026-10-14/m3_r08.json",
    "data/hardware/2026-10-19/m15_turntable_step.json",
    "data/hardware/2026-10-19/m15_turntable_step_hi.json",
)
