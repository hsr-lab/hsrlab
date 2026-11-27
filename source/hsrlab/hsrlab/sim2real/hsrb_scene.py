# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""PickPlace fixed-pose object source for G5-style scripted trials on the HSR-B (deployment increment 3).

**STATUS: SOFTWARE ONLY. Never run against the robot.** Maintainer review. It is the estimator
internal note hardware_control_path §3.1 says to write first: for gate G5 the object is PLACED at a MEASURED pose, so
its geometry is known without perception.

:class:`FixedPoseSceneEstimator` implements ``hardware_bridge.SceneEstimator`` (``object_position_base``,
``palm_position_base``, ``target_position_base``) with that protocol's frame contract: x and y in the base frame,
**z = height above the FLOOR**. On the HSR-B, ``base_footprint`` (floor contact) has the same pose as
``base_link`` (``HSR hardware user manual (members-only)`` §5.2, members-only), so a
base_link z is a floor height.

It never invents a value. It refuses:
* a placement record whose sha256 is not the one pinned for the trial;
* a record without a measurement method, or with non-finite or implausible values (outside the box below);
* any query after the record is INVALIDATED: the gripper was commanded closed (the object may be carried), the base
  moved beyond tolerance since the measurement, or :meth:`invalidate` was called.

**Palm.** HSR-B FK of the measured arm joints (``controllers.time_aware_pickplace.fk_chain``, the training robot's
model) by default. ``hardware_bridge`` leaves the choice between the robot's own TF and the training robot's FK to a
reviewer; it is HSR-B on both sides here, but the choice is still recorded in every reading.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence

try:
    from . import hsrb_jtc as JTC
except ImportError:  # top-level import
    import hsrb_jtc as JTC  # type: ignore[no-redef]

PLAUSIBLE_BOX = {"x": (0.10, 1.00), "y": (-0.60, 0.60), "z": (0.0, 1.20)}
"""Object / target positions accepted (base frame x, y; floor height z): in front of the robot, within arm reach,
above the floor. A sanity box against unit or frame errors, not a workspace claim."""

BASE_MOVE_TOL = (0.01, 0.01, math.radians(1.0))
"""Base displacement since the measurement (x, y in m; yaw in rad) beyond which the measured pose no longer holds."""


def _check_point(name: str, p) -> tuple[float, float, float]:
    if p is None:
        raise JTC.Refused(f"placement record: {name} missing")
    v = tuple(float(x) for x in p)
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise JTC.Refused(f"placement record: {name} must be 3 finite values")
    for ax, x in zip("xyz", v):
        lo, hi = PLAUSIBLE_BOX[ax]
        if not (lo <= x <= hi):
            raise JTC.Refused(f"placement record: {name}.{ax} = {x} outside the plausible box {PLAUSIBLE_BOX[ax]}")
    return v


class FixedPoseSceneEstimator:
    """Measured object (and optional target) pose for one trial."""

    def __init__(self, record_path: str, pinned_sha256: str,
                 palm_fk: Callable[[Sequence[float]], tuple[float, float, float]] | None = None):
        got = JTC.file_sha256(record_path)
        if got != str(pinned_sha256).lower():
            raise JTC.Refused(f"placement record sha256 {got} != pinned {pinned_sha256}")
        rec = json.load(open(record_path))
        if not str(rec.get("measurement_method", "")).strip():
            raise JTC.Refused("placement record: measurement_method missing (how was the pose measured?)")
        self.record = rec
        self.object = _check_point("object_position_base", rec.get("object_position_base"))
        self.target = _check_point("target_position_base", rec["target_position_base"]) \
            if rec.get("target_position_base") is not None else None
        bp = rec.get("base_pose_at_measurement")
        self.base0 = tuple(float(x) for x in bp) if bp is not None else None
        if self.base0 is not None and (len(self.base0) != 3 or not all(math.isfinite(x) for x in self.base0)):
            raise JTC.Refused("placement record: base_pose_at_measurement must be (x, y, yaw)")
        self.invalid: str | None = None
        self._palm_fk = palm_fk
        self._q: tuple[float, ...] | None = None

    # -- invalidation -------------------------------------------------------------------------------------------
    def invalidate(self, why: str) -> None:
        self.invalid = self.invalid or why

    def on_gripper_close_command(self) -> None:
        self.invalidate("gripper commanded closed: the object may have moved with the hand")

    def on_base_pose(self, pose: Sequence[float]) -> None:
        if self.base0 is None:
            return
        d = [abs(float(a) - b) for a, b in zip(pose, self.base0)]
        d[2] = abs((float(pose[2]) - self.base0[2] + math.pi) % (2 * math.pi) - math.pi)
        if any(x > t for x, t in zip(d, BASE_MOVE_TOL)):
            self.invalidate(f"base moved {d} beyond {BASE_MOVE_TOL} since the measurement")

    def on_arm_state(self, q: Sequence[float]) -> None:
        self._q = tuple(float(x) for x in q)

    def _guard(self, what: str) -> None:
        if self.invalid:
            raise JTC.Refused(f"{what}: the measured pose is no longer valid ({self.invalid})")

    # -- SceneEstimator protocol ------------------------------------------------------------------------------------
    def object_position_base(self) -> tuple[float, float, float]:
        self._guard("object_position_base")
        return self.object

    def target_position_base(self) -> tuple[float, float, float]:
        self._guard("target_position_base")
        if self.target is None:
            raise JTC.Refused("target_position_base: the placement record has no target")
        return self.target

    def palm_position_base(self) -> tuple[float, float, float]:
        if self._q is None:
            raise JTC.Refused("palm_position_base: no arm state yet")
        if self._palm_fk is None:
            raise JTC.Refused("palm_position_base: no FK supplied (reviewer choice: robot TF or training-robot FK)")
        return tuple(float(x) for x in self._palm_fk(self._q))

    def describe(self) -> dict:
        return {"object": self.object, "target": self.target, "invalid": self.invalid,
                "measurement_method": self.record.get("measurement_method"), "palm_source": "hsrb4s fk_chain (training robot)"
                if self._palm_fk is not None else None}


def hsrb_palm_fk() -> Callable[[Sequence[float]], tuple[float, float, float]]:
    """The training robot's palm FK (``fk_chain`` ``palm_pos``, base_link = floor frame on the HSR-B), read-only."""
    try:
        from . import hsrb_reach as R
    except ImportError:
        import hsrb_reach as R  # type: ignore[no-redef]
    R._ensure_controllers_importable()
    import torch  # noqa: PLC0415
    from hsrlab.controllers.time_aware_pickplace import fk_chain  # noqa: PLC0415

    def palm(q):
        return tuple(float(x) for x in fk_chain(torch.tensor([list(q)], dtype=torch.float64))["palm_pos"][0])

    return palm
