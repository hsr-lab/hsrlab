# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Checks that a CLONE of this repository is usable and license-clean.

Two defects inherited from the Isaac Lab project template went unnoticed
because everything worked in the local working copy:

  * ``/tests/`` was ignored, so the entire test suite was untracked -- "30/30
    tests pass" was true on one machine and unreproducible anywhere else.
  * ``**/__*``, meant for ``__pycache__``, matched every ``__init__.py``. The
    ``gym.register`` calls live in ``tasks/*/__init__.py``, so a clone would
    have registered no tasks at all.

Neither is detectable by running the code in place; both are detectable by
asking git what a clone would actually contain. These tests do that.

No Isaac import here -- this must stay runnable in a plain pytest process.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / ".git").exists():  # a `git archive` release package has no repository to ask
    pytest.skip("not a git checkout (release package): these checks ask git what a clone contains",
                allow_module_level=True)


def _git(*args: str) -> list[str]:
    out = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout
    return [ln for ln in out.splitlines() if ln.strip()]


def _tracked() -> set[str]:
    return set(_git("ls-files"))


def test_every_source_file_is_tracked():
    """No Python source may exist on disk but be invisible to a clone."""
    tracked = _tracked()
    on_disk = {
        str(p.relative_to(ROOT))
        for d in ("source", "scripts", "tests")
        for p in (ROOT / d).rglob("*")
        if p.suffix in {".py", ".pyi", ".sh"} and "__pycache__" not in p.parts
    }
    missing = sorted(on_disk - tracked)
    assert not missing, f"present on disk but not tracked by git: {missing}"


def test_task_registrations_are_tracked():
    """The gym.register calls must survive a clone, or HSRLab registers nothing."""
    tracked = _tracked()
    inits = [f for f in tracked if f.endswith("__init__.py") and "/tasks/manager_based/" in f]
    assert inits, "no task __init__.py files are tracked"
    registered = [f for f in inits if any("gym.register" in ln for ln in _git("show", f":{f}"))]
    assert registered, f"none of the tracked task __init__.py files contain gym.register: {inits}"


def test_package_init_files_are_tracked():
    """A package whose __init__.py files are ignored does not import."""
    tracked = _tracked()
    for required in (
        "source/hsrlab/hsrlab/__init__.py",
        "source/hsrlab/hsrlab/mdp/__init__.py",
        "source/hsrlab/hsrlab/mdp/__init__.pyi",
    ):
        assert required in tracked, f"{required} is not tracked; a clone would not import"


def test_no_toyota_assets_are_tracked():
    """The licensing boundary: hsr_meshes is CC BY-NC-ND and must never be committed.

    See docs/assets_and_licenses.md. Meshes and the converted USD that embeds
    them stay in gitignored third_party/ and generated/ directories.
    """
    forbidden_suffix = {".usd", ".usda", ".usdc", ".stl", ".dae", ".obj", ".mtl"}
    offenders = [
        f
        for f in _tracked()
        if Path(f).suffix.lower() in forbidden_suffix
        or f.startswith("third_party/")
        or "/generated/" in f
    ]
    assert not offenders, f"licensed or generated assets are tracked: {offenders}"
