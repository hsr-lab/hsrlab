# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Torso: torso_lift limits, the arm_lift mimic coupling, and the N32 target/sag issue.

Provenance keys in ``configs/robot/hsr_physical_v1_provenance.yaml``:
The torso keys under ``arm.*`` (the record has no ``torso.*`` group).

* ``arm.velocity_limit.torso_lift_joint``
* ``arm.velocity_limit.torso_lift_joint_benchmark_v0_asset``
* ``arm.joint_range.torso_lift_joint``
* ``arm.torso_mimic_ratio``
* ``arm.torso_target_written_by_action_path``
* ``arm.n32_sag``

Existing measurement scripts:

* internal file m9_arm_lift.py (not released) -- hand rise per unit arm_lift: a direct hardware test of the torso coupling

Existing data (all recorded on the lab HSR-C, ``hsrc1s``; NOT HSR-B evidence):

* internal file m9_arm_lift.json (not released)
* internal file m9_raise_20261021.json (not released)
"""

from __future__ import annotations

PROVENANCE_KEYS: tuple[str, ...] = (
    "arm.velocity_limit.torso_lift_joint",
    "arm.velocity_limit.torso_lift_joint_benchmark_v0_asset",
    "arm.joint_range.torso_lift_joint",
    "arm.torso_mimic_ratio",
    "arm.torso_target_written_by_action_path",
    "arm.n32_sag",
)

SCRIPTS: tuple[str, ...] = (
    "scripts/hardware/m9_arm_lift.py",
)

DATA: tuple[str, ...] = (
    "data/hardware/2026-10-16/m9_arm_lift.json",
    "data/hardware/2026-10-21/m9_raise_20261021.json",
)
