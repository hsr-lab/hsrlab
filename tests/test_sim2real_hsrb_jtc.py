# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Collector for ``source/hsrlab/hsrlab/sim2real/tests/test_hsrb_jtc.py``.

See internal file test_sim2real_obs_layout.py (not released) for why the real test file cannot be collected
from inside the ``hsrlab`` package on a machine without Isaac Lab, and why that specifically
matters for a module whose contract is that it needs no simulator.
"""

from __future__ import annotations

import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TESTS = os.path.join(_REPO, "source", "hsrlab", "hsrlab", "sim2real", "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

from test_hsrb_jtc import *  # noqa: F401,F403,E402  -- re-exported so pytest collects them here
