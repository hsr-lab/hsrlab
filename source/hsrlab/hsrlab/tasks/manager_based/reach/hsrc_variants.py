# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Reach on the HSR-C (``hsrc1s``) plant, for the robot-swap gap measurement.

A separate file on purpose. ``reach_env_cfg.py`` defines the published Reach baseline
(0.870 +/- 0.036 at checkpoint 150, ``configs/frozen_baselines.yaml``); nothing here edits it, so
no existing task id, config or number can move.

Why it exists
-------------
The lab robot is an HSR-C and every HSRLab result was measured on an HSR-B (**N22**,
`the lab hardware record`). The pre-registered first response is a measurement, not a retrain:
run the frozen HSR-B checkpoints on the HSR-C plant and see what the swap costs. Zero GPU-hours.

PickPlace had HSR-C variants from 2026-10-12; Reach, Grasp and Navigation had none, so the gap
figure existed for one task out of four. These three close that, and the swap itself is shared --
see :mod:`hsrlab.tasks.manager_based.hsrc_plant`.

The command ranges stay HSR-B's, and that is the point
------------------------------------------------------
:data:`hsrlab.robots.hsr_c` deliberately does not re-export ``REACH_COMMAND_RANGES``: HSR-B's box
came from a measured reachable envelope, HSR-C's hand sits ~24 mm further out with a narrower
``arm_roll`` window, so the box does not transfer and has to be re-measured **before training**
Reach on this robot.

For the *gap measurement* the opposite is true. Changing the target distribution at the same time
as the robot would measure two things, and the frozen checkpoints were trained against this box.
So the evaluation variant keeps it, and the number it produces is "what HSR-B's reach task costs
on HSR-C", not "what Reach on HSR-C scores".

That carries one confound worth stating rather than discovering: if part of HSR-B's command box is
unreachable for HSR-C, some of the loss is unreachable targets rather than degraded control. The
two are separable without the robot and without a GPU -- an IK sweep of the box on both plants --
and that measurement is owed alongside the gap figure, not after it. The training variant below
does NOT silently pick a different box either; it inherits HSR-B's, so whoever trains on HSR-C
has to choose the box deliberately.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from .. import hsrc_plant as _plant
from .reach_env_cfg import HSRReachEnvCfg, HSRReachEnvCfg_PLAY


@configclass
class HSRReachHSRCEnvCfg(HSRReachEnvCfg):
    """Training variant. Not used by the gap measurement, which trains nothing.

    Present so the HSR-C plant is trainable without a second edit once the gap figure justifies
    it, and so ``scripts/train.py --task`` has a target that is not a Play config. Read the module
    docstring on ``REACH_COMMAND_RANGES`` before using it: this inherits HSR-B's box.
    """

    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc1s(self)


@configclass
class HSRReachHSRCEnvCfg_PLAY(HSRReachEnvCfg_PLAY):
    """Evaluation variant -- this is what the gap measurement runs.

    Pairs with ``HSR-Reach-Play-v0`` on HSR-B: same episodes, same scoring, same pinned protocol
    (100 episodes, 16 envs, seed 1000), one plant apart.
    """

    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc1s(self)
