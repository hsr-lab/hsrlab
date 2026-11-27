# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Shared plumbing for HSRLab's train/play wrappers.

These wrappers deliberately do NOT reimplement training. They translate an
HSRLab-flavoured command line into Isaac Lab's own entry point and hand over, so
HSRLab tracks upstream behaviour (checkpointing, logging, distributed launch,
Hydra overrides) instead of maintaining a fork of it.
"""

from __future__ import annotations

import os
import subprocess
import sys

HSRLAB_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTERNAL_CALLBACK = "hsrlab.register_external_tasks"


def isaaclab_path() -> str:
    path = os.environ.get("ISAACLAB_PATH", os.path.join(os.path.expanduser("~"), "Projects", "IsaacLab-3.0.0-beta2"))
    if not os.path.isfile(os.path.join(path, "isaaclab.sh")):
        raise SystemExit(
            f"No isaaclab.sh under ISAACLAB_PATH={path!r}. Set ISAACLAB_PATH to the Isaac Lab "
            "checkout that owns the virtualenv (the one with env_isaaclab/), not the source tree."
        )
    return path


def run(action: str, argv: list[str], rl_library: str = "rsl_rl") -> int:
    """Dispatch to ``hsrlab.sh <action>`` with HSRLab's task registration wired in.

    ``--headless`` is accepted and translated: Isaac Lab 3.0 deprecated the flag
    in favour of the visualizer CLI, where running headless means simply not
    asking for a visualizer. Passing the deprecated flag through would work but
    print a deprecation warning on every run.
    """
    forwarded: list[str] = []
    headless = False
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--headless":
            headless = True
        elif arg in ("--rl_library", "--rl-library"):
            rl_library = argv[i + 1]
            i += 1
        else:
            forwarded.append(arg)
        i += 1

    if not headless and not any(a.startswith("--viz") or a.startswith("--visualizer") for a in forwarded):
        # Default to headless: an unattended training run should not try to open
        # a window, and on this host a viewer is the exception, not the rule.
        headless = True
    if not headless:
        pass  # the caller asked for a visualizer explicitly; leave it in forwarded

    cmd = [
        os.path.join(HSRLAB_ROOT, "hsrlab.sh"), action,
        "--rl_library", rl_library,
        "--external_callback", EXTERNAL_CALLBACK,
        *forwarded,
    ]
    _reject_unsupported_overrides(forwarded)
    print("[hsrlab] " + " ".join(cmd), flush=True)
    return _call_and_verify(cmd)


# Hydra-style ``key=value`` tokens that Isaac Lab 3.0's trainer actually honours.
# Its entry point calls `set_hydra_args(list_intersection(remaining_args, ...))`,
# which passes through only these prefixes. Everything else is dropped SILENTLY.
_SUPPORTED_HYDRA_PREFIXES = ("physics=", "renderer=", "presets=")


def _reject_unsupported_overrides(argv: list[str]) -> None:
    """Fail loudly on ``key=value`` arguments Isaac Lab will silently ignore.

    Isaac Lab 3.0's rsl_rl trainer forwards only `physics=`, `renderer=` and
    `presets=` to Hydra. An override such as
    ``agent.algorithm.entropy_coef=0.001`` is accepted on the command line,
    dropped without warning, and the run proceeds with the default value while
    the log records the flag that was requested.

    That is not theoretical. An entropy-coefficient sweep was launched at 0.001
    and 0.005 against a 0.01 baseline; all three runs used 0.01, and the only
    reason it was caught is that two of them returned `stage_reached` and
    `Mean action std` identical to four significant figures. Comparing three
    identical configurations and reporting a conclusion is a worse outcome than
    any crash, so this refuses to start instead.

    To change an algorithm hyper-parameter, edit the task's
    ``agents/rsl_rl_ppo_cfg.py``; the value is then recorded in the run's own
    ``params/agent.yaml``, which is the ground truth worth checking.
    """
    bad = [
        a for a in argv
        if "=" in a and not a.startswith("-")
        and not a.startswith(_SUPPORTED_HYDRA_PREFIXES)
    ]
    if bad:
        raise SystemExit(
            "[hsrlab] refusing to run: Isaac Lab 3.0 silently ignores these overrides:\n"
            + "".join(f"    {a}\n" for a in bad)
            + "  Only " + ", ".join(_SUPPORTED_HYDRA_PREFIXES) + " reach Hydra.\n"
            "  Edit the task's agents/rsl_rl_ppo_cfg.py instead, and verify the value in\n"
            "  the run's params/agent.yaml -- not the command line you typed."
        )


# Text that means the child died even if it goes on to exit 0.
_CRASH_MARKERS = (
    "Traceback (most recent call last):",
    "contains NaN values",
)


def _call_and_verify(cmd: list[str]) -> int:
    """Run ``cmd``, echo its output, and refuse to report success after a crash.

    Isaac Sim runs with ``fast_shutdown``, under which ``SimulationApp.close()``
    calls ``os._exit()`` and discards the exit code. HSRLab's own scripts work
    around this by passing ``close(exit_code=...)``, but Isaac Lab's
    ``train_rsl_rl.py`` does not -- so a training run that dies mid-flight still
    exits 0.

    That is not theoretical. A 512-env Grasp run aborted at iteration 91 of 400
    with ``ValueError: The observation group 'policy' ... contains NaN values``
    and reported exit code 0. Every downstream check -- CI, a shell ``&&``, a
    background-task notification -- read that as a completed 400-iteration run.
    Treating "the process exited 0" as proof of success is exactly the failure
    this project is meant to avoid, so the output is scanned for a crash
    signature and the exit code corrected.
    """
    proc = subprocess.Popen(
        cmd, cwd=HSRLAB_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    crashed = False
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        if not crashed and any(m in line for m in _CRASH_MARKERS):
            crashed = True
    rc = proc.wait()
    if crashed and rc == 0:
        print(
            "\n[hsrlab] the child process printed a traceback but exited 0 "
            "(Isaac Sim fast_shutdown discards exit codes); reporting failure instead.",
            file=sys.stderr, flush=True,
        )
        return 1
    return rc
