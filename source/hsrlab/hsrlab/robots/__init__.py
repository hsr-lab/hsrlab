# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Robot articulation configurations.

``HSR_CFG`` and ``hsr_articulation_cfg`` are resolved lazily. They come from ``.hsr``, which
imports ``isaaclab.sim`` and therefore pulls in Kit -- so importing them eagerly here made the
whole subpackage unimportable before a ``SimulationApp`` exists.

That mattered once two modules in this package were deliberately simulator-free:
:mod:`hsrlab.robots.base_kinematics` (the HSR base's inverse kinematics, unit-tested under a plain
interpreter) and :mod:`hsrlab.robots.base_spec` (the provenance datasheet loader, which task
configs read while they are being *built*, before the app launches). With an eager import here,
reaching either of them pulled Kit in first.

``__getattr__`` (PEP 562) keeps the public names working unchanged for every existing caller while
deferring the Isaac import to first use.

**This removes the subpackage's barrier, not the package's.** ``hsrlab/__init__.py`` imports
``.tasks`` to register environments on import -- that side effect is the task-discovery contract the
scripts rely on, and making it lazy would be a much larger change than this one. So
``import hsrlab.robots.base_spec`` still needs Isaac Lab present. A genuinely simulator-free
consumer (the unit tests for both modules above) loads them by file path with ``importlib``, the
same pattern ``tests/test_urdf_patch.py`` established. What this fixes is the narrower thing: within
the Isaac environment, touching ``base_spec`` no longer forces ``HSR_CFG`` to be constructed.
"""

from __future__ import annotations

__all__ = ["HSR_CFG", "hsr_articulation_cfg"]


def __getattr__(name: str):
    """Resolve the Isaac-dependent names on first access. See the module docstring."""
    if name in __all__:
        from . import hsr

        return getattr(hsr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
