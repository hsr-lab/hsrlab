# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Check that HSRLab is running against an Isaac Lab it was validated on.

HSRLab does not own its Isaac Lab installation. On the development machine the
virtualenv lives in one directory (``IsaacLab-3.0.0-beta2/``) while its editable
``isaaclab*`` packages resolve to a *different* checkout owned by another
project (``mobileBot/IsaacLab``). That checkout can be moved, updated, or
switched to another branch by work that has nothing to do with HSRLab.

Isaac Lab 3.0 is also a beta with real churn: between 2.x and 3.0 quaternions
changed from WXYZ to XYZW, ``.data.*`` became a ProxyArray requiring ``.torch``,
and the MDP packages became lazily exported. A silent version drift would not
produce a clean import error -- it would produce a robot that loads and moves
slightly wrong, which is the failure mode this whole project exists to avoid.

So: report loudly, once, at import. This WARNS rather than raising, because
being pinned to one blessed version is not the same as being unable to run
anywhere else, and a hard failure would make HSRLab unusable on any other
machine. Set ``HSRLAB_STRICT_ENV=1`` to turn the warning into an error.
"""

from __future__ import annotations

import os
import warnings

# The versions HSRLab's measured results were produced on. Update these
# together with a re-run of scripts/validate_robot.py and the baseline.
EXPECTED_ISAACSIM = "6.0.1"
EXPECTED_ISAACLAB = "3.0.0"
EXPECTED_RSL_RL = "5.0.1"

_checked = False


def _installed(package: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _isaaclab_source_dir() -> str | None:
    """Where the `isaaclab` package actually resolves to on this machine."""
    try:
        import isaaclab

        return os.path.dirname(os.path.dirname(os.path.abspath(isaaclab.__file__)))
    except Exception:  # noqa: BLE001 - diagnostic only
        return None


def check_environment(strict: bool | None = None) -> dict[str, str | None]:
    """Compare the installed stack against what HSRLab was validated on.

    Returns:
        A dict of what was found, so callers can log it into a run record.
    """
    global _checked
    if strict is None:
        strict = os.environ.get("HSRLAB_STRICT_ENV", "") == "1"

    found = {
        "isaacsim": _installed("isaacsim"),
        "isaaclab": _installed("isaaclab"),
        "rsl_rl": _installed("rsl-rl-lib"),
        "isaaclab_source": _isaaclab_source_dir(),
    }

    problems: list[str] = []
    # isaacsim's package version carries a trailing component (6.0.1.0), and
    # isaaclab's package version is its own internal number rather than the
    # release, so compare on a prefix instead of demanding equality.
    if found["isaacsim"] and not found["isaacsim"].startswith(EXPECTED_ISAACSIM):
        problems.append(f"Isaac Sim {found['isaacsim']}, validated on {EXPECTED_ISAACSIM}")
    if found["rsl_rl"] and found["rsl_rl"] != EXPECTED_RSL_RL:
        problems.append(f"rsl-rl-lib {found['rsl_rl']}, validated on {EXPECTED_RSL_RL}")
    for name in ("isaacsim", "isaaclab"):
        if found[name] is None:
            problems.append(f"{name} is not installed")

    if problems and not _checked:
        _checked = True
        message = (
            "HSRLab was validated against Isaac Sim "
            f"{EXPECTED_ISAACSIM} / Isaac Lab {EXPECTED_ISAACLAB} / rsl-rl-lib {EXPECTED_RSL_RL}.\n"
            + "\n".join(f"  - {p}" for p in problems)
            + f"\n  isaaclab resolves to: {found['isaaclab_source']}\n"
            "Results may differ. Re-run scripts/validate_robot.py before trusting anything."
        )
        if strict:
            raise RuntimeError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    return found
