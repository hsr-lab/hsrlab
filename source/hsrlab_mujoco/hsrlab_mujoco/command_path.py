# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""The HSRLab emulated command path (ros2_controllers JTC 2.52.1, 100 Hz), loaded from ``source/hsrlab`` by path.

Never copied: MuJoCo and Isaac run the SAME source text, so the plant is the only difference.
- Phase A (calibration replay) needs no live emulation: the replay cases already carry the JTC-emulated reference the
  real servo received, produced by the studies' emulator (``hsrlab.calibration.arm.jtc``, validated against the
  logged controller reference). Isaac and MuJoCo replay those same arrays.
- Phase B (behaviour comparison, a later PLAN) streams a policy / scripted controller through
  ``hsrlab.command_path.jtc_batched.BatchedJTC`` and ``hsrlab.command_path.semantics``; :func:`jtc_batched` and
  :func:`semantics` give the modules. ``jtc_batched`` needs torch (imported lazily, only by that module).

:func:`source_sha256` is the identity of the code used; it is recorded with every result.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

from hsrlab_mujoco import ROOT

SOURCES = {
    "jtc": os.path.join("source", "hsrlab", "hsrlab", "calibration", "arm", "jtc.py"),
    "jtc_batched": os.path.join("source", "hsrlab", "hsrlab", "command_path", "jtc_batched.py"),
    "semantics": os.path.join("source", "hsrlab", "hsrlab", "command_path", "semantics.py"),
}


def _load(key: str):
    name = f"hsrlab_mujoco_cp_{key}"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, SOURCES[key]))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


def jtc():
    """Single-joint JTC emulator (pure Python)."""
    return _load("jtc")


def jtc_batched():
    """Batched (torch) JTC emulator used by the Isaac action term."""
    return _load("jtc_batched")


def semantics():
    return _load("semantics")


def source_sha256() -> dict[str, str]:
    out = {}
    for k, rel in SOURCES.items():
        with open(os.path.join(ROOT, rel), "rb") as fh:
            out[rel.replace(os.sep, "/")] = hashlib.sha256(fh.read()).hexdigest()
    return out


__all__ = ["SOURCES", "jtc", "jtc_batched", "semantics", "source_sha256"]
