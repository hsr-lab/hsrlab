# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures.

The whole suite runs against ONE SimulationApp. Isaac Sim does not support
starting and stopping the app repeatedly within a process, so a session-scoped
fixture is not an optimisation here, it is a requirement.
"""

from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "source", "hsrlab"))


@pytest.fixture(scope="session")
def sim_app():
    """One SimulationApp for the whole session.

    The app is closed at INTERPRETER exit, not at fixture teardown. Isaac Sim
    runs with `/app/fastShutdown`, so `close()` calls `os._exit()` -- and
    fixture teardown happens before pytest writes its summary line and its
    `--junitxml` report. Closing here therefore killed the process mid-run and
    produced a suite that reported nothing at all while exiting 0.
    """
    import atexit

    from isaaclab.app import AppLauncher

    # A plain dict, not a namespace object: AppLauncher calls `.get()` on
    # whatever it is handed before normalising it.
    launcher = AppLauncher({"headless": True, "device": "cuda:0", "enable_cameras": False})
    app = launcher.app
    atexit.register(lambda: app.close(exit_code=0))
    yield app


@pytest.fixture(scope="session")
def hsr_usd_path(sim_app):
    """Path to the generated HSR USD, skipping the suite if assets aren't built."""
    from hsrlab.assets.hsr_usd import default_usd_path

    path = default_usd_path()
    if not os.path.isfile(path):
        pytest.skip(f"HSR USD not built at {path}. Run: ./hsrlab.sh -p scripts/setup_hsr_assets.py")
    return path
