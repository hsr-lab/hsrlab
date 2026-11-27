# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Simulator-independent HSR command and observation types.

The point of this package is that a trained policy should not import anything
simulator-specific. It consumes :class:`HSRObservation` and emits
:class:`HSRAction`; an adapter turns those into Isaac Lab tensor writes or into
real-robot commands.

No hardware adapter exists yet, and none should be added that has not been
validated in simulation first.
"""

from .interface import HSRAction, HSRObservation, HSRRobotSpec, HSR_SPEC

__all__ = ["HSRAction", "HSRObservation", "HSRRobotSpec", "HSR_SPEC"]
