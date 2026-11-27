# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Collector for ``source/hsrlab/hsrlab/sim2real/tests/test_hardware_bridge.py``.

Same mechanism, and same reason, as internal file test_sim2real_obs_layout.py (not released): pytest imports
every ancestor ``__init__.py`` before collecting, and ``hsrlab/__init__.py`` imports
``isaaclab_tasks``, so a test file inside the package cannot be collected on a machine
without Isaac Lab. ``hardware_bridge`` must be importable exactly there -- on the robot,
which has no Isaac Lab -- so its tests must be runnable there too.
"""

from __future__ import annotations

import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_TESTS = os.path.join(_REPO, "source", "hsrlab", "hsrlab", "sim2real", "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

from test_hardware_bridge import *  # noqa: F401,F403,E402  -- re-exported so pytest collects them here
