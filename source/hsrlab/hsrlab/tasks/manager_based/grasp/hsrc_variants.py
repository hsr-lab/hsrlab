# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Grasp on the HSR-C (``hsrc1s``) plant, for the robot-swap gap measurement.

A separate file on purpose. ``grasp_env_cfg.py`` defines the frozen G5 baseline
(0.78 +/- 0.17 at checkpoint 999, sha256-pinned, frozen 2026-09-16, **never retrain**); nothing
here edits it, so no existing task id, config or number can move.

Why it exists
-------------
The lab robot is an HSR-C and every HSRLab result was measured on an HSR-B (**N22**). The
pre-registered response is a measurement: run the frozen HSR-B checkpoints on the HSR-C plant.
Zero GPU-hours, no training, no tuning of any constant to improve the number.

Only the G5 arm gets a variant. G0-G6 were a stabilisation experiment and G5 is the arm that
passed its gate, so it is the one the benchmark publishes and the only one whose checkpoints are
pinned. An HSR-C copy of a superseded arm would be a number nobody can place.

What the hand swap does and does not cover
------------------------------------------
Grasp is the task where the plant difference reaches furthest into the reward, so the limits are
worth stating before the figure is read:

* The grasp criterion reads the **distal links' body positions with no offset**
  (``mdp/rewards.py``), which is the robot-portable choice and needs no HSR-C constant. That is
  why ``hsr_c`` can leave ``LEFT/RIGHT_FINGER_PAD_OFFSET`` un-exported without breaking anything.
* The **span constants** (``grasp_min_span`` and friends) are keyed to HSR-B's hand and are
  inherited unchanged. Measured finger separation at the home pose is 0.137847 m on HSR-C against
  0.138894 m on HSR-B -- 1.0 mm apart, so inheriting them is defensible, and it is still an
  inheritance rather than a measurement. A hardware calibration against the 5 cm task cube is
  owed (`the lab hardware record` 10.3) and needs the robot.
* HSR-C's fingers are 3.3 mm wider per side and 3.0 mm longer, and its distal links sit 16.0 mm
  further along the wrist axis (``hsrlab.robots.hsr_c``). The gap figure includes all of that; it
  does not separate the arm's geometry from the hand's.

The swap itself is shared -- see :mod:`hsrlab.tasks.manager_based.hsrc_plant`.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from .. import hsrc_plant as _plant
from .grasp_env_cfg import HSRGraspSmoothLateEnvCfg, HSRGraspSmoothLateEnvCfg_PLAY


@configclass
class HSRGraspSmoothLateHSRCEnvCfg(HSRGraspSmoothLateEnvCfg):
    """G5's training config on the HSR-C plant. Not used by the gap measurement.

    Present so the plant is trainable without a second edit once the gap figure justifies it. The
    frozen G5 checkpoints are **never** retrained (``configs/frozen_baselines.yaml``); anything
    trained here is a new arm with a new name, not a replacement.
    """

    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc1s(self)


@configclass
class HSRGraspSmoothLateHSRCEnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    """Evaluation variant -- this is what the gap measurement runs.

    Pairs with ``HSR-Grasp-G5-Play-v0`` on HSR-B: same episodes, same scoring, same pinned
    protocol (100 episodes, 16 envs, seed 1000), one plant apart.
    """

    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc1s(self)


# --------------------------------------------------------------------------------------------
# B2c: geometry and joint window as separate factors (evaluation only)
# --------------------------------------------------------------------------------------------
# With the two configs above these make a 2 x 2: links {B, C} x window {B, C}. B2a measured the
# diagonal (B/B, C/C); these are the off-diagonal cells. See the internal benchmark plan, B2c.


@configclass
class HSRGraspSmoothLateBGeomCWindowEnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    """HSR-B links, HSR-C joint window: the window's share of the swap on its own."""

    def __post_init__(self):
        super().__post_init__()
        _plant.use_arm_window(self, _plant.ARM_WINDOW_C)


@configclass
class HSRGraspSmoothLateCGeomBWindowEnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    """HSR-C links, HSR-B joint window: the geometry's share of the swap on its own."""

    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc1s(self)
        _plant.use_arm_window(self, _plant.ARM_WINDOW_B)


# --------------------------------------------------------------------------------------------
# B2d: body x hand, and HSR-C with HSR-B's hand inertials (evaluation only)
# --------------------------------------------------------------------------------------------
# See the internal benchmark plan, B2d. The hybrids are instruments, never plants.


@configclass
class HSRGraspSmoothLateBBodyCHandEnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _plant.use_hybrid(self, "hyb_bbody_chand")


@configclass
class HSRGraspSmoothLateCBodyBHandEnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _plant.use_hybrid(self, "hyb_cbody_bhand")


@configclass
class HSRGraspSmoothLateCBHandInertiaEnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _plant.use_hybrid(self, "hyb_c_bhandinertia")


# --------------------------------------------------------------------------------------------
# B2e: HSR-C-v2, the hand's placeholder inertials corrected (N44)
# --------------------------------------------------------------------------------------------
# See the internal benchmark plan, B2e. A plant, not an instrument: HSR-C-v2 is the HSR-C model
# for physical-fidelity claims from 2026-10-30. The v1 configs above are unchanged.


@configclass
class HSRGraspSmoothLateHSRCv2EnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc_v2(self)
