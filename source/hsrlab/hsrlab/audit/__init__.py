# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Model auditor and policy-compatibility checker (v0.2-dev, EXPERIMENTAL).

Layout
------
``report``     Finding / Report: statuses, level semantics, readable and JSON rendering.
``rules``      Pure-python rule functions (no Isaac, no torch): the N42 / N44 / N45 detectors,
               velocity-table completeness, privileged-term classification, profile detection,
               verdict classification. Unit-tested in ``tests/test_audit_rules.py``.
``config_layer``  Checks on an instantiated env cfg (needs ``isaaclab`` importable, not a running sim).
``built_layer``   Checks on a built PhysX articulation (needs a running SimulationApp).
``provenance``    Lazy bridge to ``hsrlab.profiles`` and ``configs/robot/hsr_physical_v1_provenance.yaml``;
                  degrades to an INFO when they are absent.
``compat``     Checkpoint / run-dir / target-cfg comparison for ``scripts/check_policy_compatibility.py``.

Nothing here imports Isaac Lab at package import time, so the rule tests run without a simulator.
"""

from .report import LEVELS, Finding, Report  # noqa: F401
