# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the train/play wrapper's exit-code handling.

Isaac Sim runs with ``fast_shutdown``: ``SimulationApp.close()`` calls
``os._exit()`` and throws the exit code away. Isaac Lab's ``train_rsl_rl.py``
does not pass ``exit_code=``, so a training run that dies mid-flight still exits
0. A 512-env Grasp run aborted at iteration 91 of 400 on a NaN observation and
reported success; these tests pin the guard that now catches that.

No Isaac import here on purpose -- this is pure subprocess plumbing and must
stay runnable in a plain pytest process.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from _launcher import _call_and_verify  # noqa: E402


def _sh(script: str) -> int:
    return _call_and_verify(["bash", "-c", script])


def test_clean_run_reports_success():
    assert _sh("echo hello; exit 0") == 0


def test_traceback_with_zero_exit_is_reported_as_failure():
    assert _sh("echo 'Traceback (most recent call last):'; exit 0") == 1


def test_nan_observation_message_with_zero_exit_is_a_failure():
    # The verbatim rsl_rl message from the run that motivated this guard.
    msg = "ValueError: The observation group 'policy' returned by the environment contains NaN values."
    assert _sh(f"echo \"{msg}\"; exit 0") == 1


def test_honest_failure_code_is_passed_through_unchanged():
    assert _sh("echo nope; exit 3") == 3


def test_output_is_still_streamed(capfd):
    _sh("echo streamed-line; exit 0")
    assert "streamed-line" in capfd.readouterr().out


# --- silently-ignored Hydra overrides --------------------------------------

def _reject(argv):
    from _launcher import _reject_unsupported_overrides
    return _reject_unsupported_overrides(argv)


def test_unsupported_hydra_override_is_refused():
    """Isaac Lab 3.0 drops these without warning; a silent default is worse than a crash.

    An entropy-coefficient sweep was launched at 0.001 and 0.005 against a 0.01
    baseline and all three runs used 0.01. It was caught only because two runs
    returned `stage_reached` and `Mean action std` identical to four significant
    figures.
    """
    import pytest

    with pytest.raises(SystemExit) as exc:
        _reject(["--task", "HSR-Grasp-v0", "agent.algorithm.entropy_coef=0.001"])
    assert "entropy_coef" in str(exc.value)


def test_supported_hydra_prefixes_are_allowed():
    _reject(["--task", "HSR-Grasp-v0", "physics=physx", "renderer=rt", "presets=fast"])


def test_ordinary_flags_are_untouched():
    _reject(["--task", "HSR-Grasp-v0", "--num_envs", "512", "--headless", "--resume"])


def test_flag_style_equals_is_not_mistaken_for_an_override():
    _reject(["--task=HSR-Grasp-v0", "--num_envs=512"])


def test_every_offending_token_is_listed():
    import pytest

    with pytest.raises(SystemExit) as exc:
        _reject(["agent.algorithm.gamma=0.97", "env.scene.num_envs=8"])
    msg = str(exc.value)
    assert "gamma" in msg and "num_envs" in msg
