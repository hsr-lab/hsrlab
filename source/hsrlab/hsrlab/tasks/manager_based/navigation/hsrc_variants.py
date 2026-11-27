# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Navigation on the HSR-C (``hsrc1s``) plant, for the robot-swap gap measurement.

A separate file on purpose. ``navigation_env_cfg.py`` defines the published Navigation baseline
(0.750 +/- 0.020 at checkpoint 999, ``configs/frozen_baselines.yaml``); nothing here edits it.

Why this one is the weakest of the four, stated up front
--------------------------------------------------------
Navigation's plant is ``abstract_planar_base``: three virtual joints, **not sim-to-real
validated**. The 2026-10-09 hardware session measured the real base to be a first-order lag with
tau ~= 150 ms where the simulation models an acceleration limit, the turntable to be
velocity-commanded where ``ConstrainedPlanarBaseV2`` commands a position, and lateral motion to
rotate the body by ~23 degrees where the simulation assumes zero
(`the lab hardware record`). None of that is what this variant changes.

So the honest reading of a Navigation gap figure is narrow: it is **the cost of HSR-C's mass,
inertia and collision geometry** on a base model that is wrong about its own dynamics for either
robot. It is worth measuring because it is free and because the robot swap is the one variable
this file isolates, and it is NOT evidence about navigating with the real base. The base-model
corrections are a separate, larger change, pre-registered in
internal note sim_to_real_critical_path.

What actually changes here
--------------------------
Less than in the manipulation tasks: Navigation declares no ``ee_frame``, so the end-effector
offset and the wrist body never come up. The asset changes, the base-contact sensor's path is
re-derived, and that is all -- which is itself the result that HSR-C's base_link chain is
identical to HSR-B's. The swap is shared; see :mod:`hsrlab.tasks.manager_based.hsrc_plant`.

The mass difference the figure is measuring is **+35.8 g** on a 47.886 kg robot (47.9218 vs
47.886 kg, both inspected through one Isaac build on ``reference-node``). Expect no detectable
effect. Recording that expectation before the run is the point: a Navigation gap figure that
moves more than the 0.020 seed SD would mean something other than mass is in play, and that would
be the finding.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from .. import hsrc_plant as _plant
from .navigation_env_cfg import HSRNavigationEnvCfg, HSRNavigationEnvCfg_PLAY


@configclass
class HSRNavigationHSRCEnvCfg(HSRNavigationEnvCfg):
    """Training variant. Not used by the gap measurement, which trains nothing."""

    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc1s(self)


@configclass
class HSRNavigationHSRCEnvCfg_PLAY(HSRNavigationEnvCfg_PLAY):
    """Evaluation variant -- this is what the gap measurement runs.

    Pairs with ``HSR-Navigation-Play-v0`` on HSR-B: same episodes, same scoring, same pinned
    protocol (100 episodes, 16 envs, seed 1000), one plant apart.
    """

    def __post_init__(self):
        super().__post_init__()
        _plant.use_hsrc1s(self)
