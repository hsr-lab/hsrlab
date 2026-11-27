#!/usr/bin/env python3
# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Build leaderboard/README.md from validated benchmark 0.2.0-dev result files.

    python3 scripts/build_leaderboard.py leaderboard/submissions/*.json [--out leaderboard/README.md]

Every file is validated (``hsrlab validate-result``); invalid files are listed as rejected and enter no table.
Entries are grouped by identity key; scripted references get their own table; results that are not on the
reference platform are listed in a separate section and never pooled. Exit 1 if any file was rejected.
Logic: ``source/hsrlab/hsrlab/benchmark/leaderboard.py`` (pure Python, no Isaac).
"""

from __future__ import annotations

import importlib.util
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location(
    "hsrlab_benchmark_leaderboard", os.path.join(ROOT, "source", "hsrlab", "hsrlab", "benchmark", "leaderboard.py"))
L = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = L
_spec.loader.exec_module(L)

if __name__ == "__main__":
    sys.exit(L.main())
