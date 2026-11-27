# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Real <-> sim calibration of the HSR-B: what the calibration work covers, and its pipeline.

The session OWNS: this package (one subpackage per subsystem -- :mod:`.arm`, :mod:`.gripper`,
:mod:`.torso`, :mod:`.base`, :mod:`.sensors` -- each listing the provenance keys and the existing
measurement an internal data folder (data) that cover it), its datasets (:mod:`.datasets`), its fit and replay scripts,
and the candidate profiles it registers with :mod:`hsrlab.profiles.candidates`.

It does NOT own, and may not edit: the frozen profiles (``hsrlab.profiles.identities``), the
provenance record ``configs/robot/hsr_physical_v1_provenance.yaml``, any task cfg or Gym id, or any
public track. It may PROPOSE a change to them only as a candidate.

Pipeline:

1. measure on the robot (``scripts/hardware/m*.py``; one JSON per run, ``data/hardware/<date>/``);
2. record the run as a :class:`~.datasets.CalibrationDataset` (id, robot, subsystem, sha256, and a
   split: ``fit`` or ``heldout``, fixed BEFORE fitting);
3. replay the commanded inputs in sim on a cfg of the base profile (``apply_candidate`` for a
   candidate's parameters);
4. fit the sim parameters on the ``fit`` datasets only;
5. validate on the ``heldout`` datasets, never used in the fit;
6. register a candidate profile (``hsrb-candidate-<...>``) whose every change carries that evidence;
7. maintainer decision: reject, or promote into a NEW identity (never an edit of a frozen one).

Robot: measurements from 2026-11-09 on are taken on an HSR-B; the frozen profiles are built on the
HSR-B 4S description (``hsrb4s``), so a dataset's notes state the measured unit's revision. Every dataset recorded before that (``data/hardware/2026-10-*``) is from the lab HSR-C
(``hsrc1s``) and stays labelled ``hsrc``; HSR-C data is not HSR-B evidence.

Pure Python: nothing here imports Isaac Lab or the ``hsrlab`` package; modules are loaded by path.
"""
