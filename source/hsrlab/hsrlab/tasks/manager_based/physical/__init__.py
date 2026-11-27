# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Gym registration for the six Physical-v1 task ids.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Every run and checkpoint on these ids carries that
label. They are the canonical v0 tasks on the ``physical-v1`` robot profile (``hsrlab.profiles``); the
``-v0`` ids are untouched.

Agents are the parent ids' own: each registration copies the parent's kwargs (rsl_rl and any other
library entry points) and replaces only ``env_cfg_entry_point``. The parents are imported first so the
copy never depends on package discovery order.
"""

import gymnasium as gym

from .. import grasp as _grasp  # noqa: F401  (registers the parent ids)
from .. import pickplace as _pickplace  # noqa: F401
from .. import reach as _reach  # noqa: F401

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"

#: Physical-v1 id -> (parent v0 id whose agent is reused, cfg class in physical_env_cfg).
PHYSICAL_V1_TASKS = {
    "HSR-Reach-Physical-v1": ("HSR-Reach-v0", "HSRReachPhysicalV1EnvCfg"),
    "HSR-Reach-Physical-Play-v1": ("HSR-Reach-Play-v0", "HSRReachPhysicalV1EnvCfg_PLAY"),
    "HSR-Grasp-Physical-v1": ("HSR-Grasp-G5-DR-v0", "HSRGraspPhysicalV1EnvCfg"),
    "HSR-Grasp-Physical-Play-v1": ("HSR-Grasp-G5-DR-Play-v0", "HSRGraspPhysicalV1EnvCfg_PLAY"),
    "HSR-PickPlace-Physical-v1": ("HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0", "HSRPickPlacePhysicalV1EnvCfg"),
    "HSR-PickPlace-Physical-Play-v1": ("HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0", "HSRPickPlacePhysicalV1EnvCfg_PLAY"),
}

for _id, (_parent, _cfg) in PHYSICAL_V1_TASKS.items():
    if _id in gym.registry:
        continue
    _kwargs = dict(gym.registry[_parent].kwargs)
    _kwargs["env_cfg_entry_point"] = f"{__name__}.physical_env_cfg:{_cfg}"
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=_kwargs,
    )


#: DEV02-RELACT (internal plan), v0.2-dev only: Physical-v1 PickPlace with
#: ONLY the arm action replaced by bounded relative joint targets. Kept out of :data:`PHYSICAL_V1_TASKS` (the six
#: profile ids); same agent kwargs as the Physical-v1 PickPlace ids, i.e. their parents'.
PHYSICAL_V1_RELATIVE_TASKS = {
    "HSR-PickPlace-Physical-Relative-v1": ("HSR-PickPlace-Physical-v1", "HSRPickPlacePhysicalRelativeV1EnvCfg"),
    "HSR-PickPlace-Physical-Relative-Play-v1": ("HSR-PickPlace-Physical-Play-v1",
                                                "HSRPickPlacePhysicalRelativeV1EnvCfg_PLAY"),
}

for _id, (_parent, _cfg) in PHYSICAL_V1_RELATIVE_TASKS.items():
    if _id in gym.registry:
        continue
    _kwargs = dict(gym.registry[_parent].kwargs)
    _kwargs["env_cfg_entry_point"] = f"{__name__}.physical_env_cfg:{_cfg}"
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=_kwargs,
    )


#: DEV02-V11 (internal plan), v0.2-dev only: Physical-v1.1 = each Physical-v1 cfg + the torso-coupling
#: control-path fix (N32). Kept out of :data:`PHYSICAL_V1_TASKS`; agents are the Physical-v1 parents' kwargs (i.e. the
#: v0 parents'). Gymnasium parses "-v1.1" as an unversioned name, distinct from the HSR-*-Physical v1 family.
PHYSICAL_V1_1_TASKS = {
    "HSR-Reach-Physical-v1.1": ("HSR-Reach-Physical-v1", "HSRReachPhysicalV1_1EnvCfg"),
    "HSR-Reach-Physical-Play-v1.1": ("HSR-Reach-Physical-Play-v1", "HSRReachPhysicalV1_1EnvCfg_PLAY"),
    "HSR-Grasp-Physical-v1.1": ("HSR-Grasp-Physical-v1", "HSRGraspPhysicalV1_1EnvCfg"),
    "HSR-Grasp-Physical-Play-v1.1": ("HSR-Grasp-Physical-Play-v1", "HSRGraspPhysicalV1_1EnvCfg_PLAY"),
    "HSR-PickPlace-Physical-v1.1": ("HSR-PickPlace-Physical-v1", "HSRPickPlacePhysicalV1_1EnvCfg"),
    "HSR-PickPlace-Physical-Play-v1.1": ("HSR-PickPlace-Physical-Play-v1", "HSRPickPlacePhysicalV1_1EnvCfg_PLAY"),
}

for _id, (_parent, _cfg) in PHYSICAL_V1_1_TASKS.items():
    if _id in gym.registry:
        continue
    _kwargs = dict(gym.registry[_parent].kwargs)
    _kwargs["env_cfg_entry_point"] = f"{__name__}.physical_env_cfg:{_cfg}"
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=_kwargs,
    )


#: DEV02-LSC (internal plan), v0.2-dev only: Physical-v1.1 Grasp + the link-specific safety cost
#: (arm B). Training id only (evaluation is on the unchanged HSR-Grasp-Physical-Play-v1.1). Kept out of
#: :data:`PHYSICAL_V1_1_TASKS` (the six profile ids); agent kwargs are the HSR-Grasp-Physical-v1.1 parent's.
PHYSICAL_V1_1_LINK_COST_TASKS = {
    "HSR-Grasp-Physical-LinkCost-v1.1": ("HSR-Grasp-Physical-v1.1", "HSRGraspPhysicalLinkCostV1_1EnvCfg"),
}

for _id, (_parent, _cfg) in PHYSICAL_V1_1_LINK_COST_TASKS.items():
    if _id in gym.registry:
        continue
    _kwargs = dict(gym.registry[_parent].kwargs)
    _kwargs["env_cfg_entry_point"] = f"{__name__}.physical_env_cfg:{_cfg}"
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=_kwargs,
    )
