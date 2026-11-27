# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Robot profiles: ``benchmark-v0`` (v0.1 dynamics, unchanged) and ``physical-v1`` (v0.2-dev).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

* :mod:`hsrlab.profiles.provenance` -- load and validate ``configs/robot/hsr_physical_v1_provenance.yaml``.
  Pure Python (PyYAML); importable without Isaac Sim.
* :mod:`hsrlab.profiles.physical_v1` -- ``apply_physical_v1(env_cfg)``. Imports Isaac Lab config
  classes, so it is NOT imported here: ``from hsrlab.profiles.physical_v1 import apply_physical_v1``.

This ``__init__`` deliberately imports nothing heavy, so importing the package never pulls in Isaac Lab.
"""

from .provenance import ProvenanceError, entries, load_provenance, summary_counts

__all__ = ["ProvenanceError", "entries", "load_provenance", "summary_counts"]
