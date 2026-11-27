"""PickPlace ``-v1`` must differ from its ``-v0`` parent in the arm_lift speed limit and nothing else.

Written 2026-10-31 for N45: the ``-v0`` speed-limited configurations carry arm_lift = 11.459, which
is 0.2 m/s converted as if it were radians. ``-v0`` is kept because results are recorded against it;
``-v1`` is the corrected plant. These tests pin both halves of that: ``-v0`` is unchanged, and
``-v1`` changes exactly one number.
"""

from __future__ import annotations

import importlib

import pytest

gym = pytest.importorskip("gymnasium")

V1 = "hsrlab.tasks.manager_based.pickplace.physical_limits_v1"
V0 = "hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg"

PAIRS = [
    ("HSRPickPlaceEMAVelLimitV1EnvCfg", "HSRPickPlaceEMAVelLimitEnvCfg"),
    ("HSRPickPlaceEMAVelLimitV1EnvCfg_PLAY", "HSRPickPlaceEMAVelLimitEnvCfg_PLAY"),
    ("HSRPickPlaceDeployableV1EnvCfg", "HSRPickPlaceDeployableEnvCfg"),
    ("HSRPickPlaceDeployableV1EnvCfg_PLAY", "HSRPickPlaceDeployableEnvCfg_PLAY"),
    ("HSRPickPlaceDeployableStagedV1EnvCfg", "HSRPickPlaceDeployableStagedEnvCfg"),
    ("HSRPickPlaceDeployableStagedV1EnvCfg_PLAY", "HSRPickPlaceDeployableStagedEnvCfg_PLAY"),
    ("HSRPickPlaceFullyDeployableV1EnvCfg", "HSRPickPlaceFullyDeployableEnvCfg"),
    ("HSRPickPlaceFullyDeployableV1EnvCfg_PLAY", "HSRPickPlaceFullyDeployableEnvCfg_PLAY"),
]

V1_IDS = [
    "HSR-PickPlace-EMA-VelLimit-v1", "HSR-PickPlace-EMA-VelLimit-Play-v1",
    "HSR-PickPlace-Deployable-v1", "HSR-PickPlace-Deployable-Play-v1",
    "HSR-PickPlace-DeployableStaged-v1", "HSR-PickPlace-DeployableStaged-Play-v1",
    "HSR-PickPlace-FullyDeployable-v1", "HSR-PickPlace-FullyDeployable-Play-v1",
]


def _pair(v1_name, v0_name):
    return getattr(importlib.import_module(V1), v1_name)(), getattr(importlib.import_module(V0), v0_name)()


@pytest.mark.parametrize("v1_name,v0_name", PAIRS)
def test_v1_corrects_arm_lift_to_the_urdf_value(v1_name, v0_name):
    new, old = _pair(v1_name, v0_name)
    assert old.scene.robot.actuators["arm"].velocity_limit_sim["arm_lift_joint"] == 11.459
    assert new.scene.robot.actuators["arm"].velocity_limit_sim["arm_lift_joint"] == 0.2


@pytest.mark.parametrize("v1_name,v0_name", PAIRS)
def test_v1_changes_nothing_else(v1_name, v0_name):
    new, old = _pair(v1_name, v0_name)
    a, b = new.to_dict(), old.to_dict()
    a["scene"]["robot"]["actuators"]["arm"]["velocity_limit_sim"].pop("arm_lift_joint")
    b["scene"]["robot"]["actuators"]["arm"]["velocity_limit_sim"].pop("arm_lift_joint")
    assert a == b, f"{v1_name} differs from {v0_name} beyond the arm_lift speed limit"


def test_the_correction_refuses_to_apply_twice():
    mod = importlib.import_module(V1)
    cfg = mod.HSRPickPlaceEMAVelLimitV1EnvCfg()
    with pytest.raises(AssertionError, match="applied twice"):
        mod.use_physical_arm_lift_limit(cfg)


@pytest.mark.parametrize("task_id", V1_IDS)
def test_v1_ids_are_registered_and_share_the_v0_agent(task_id):
    import hsrlab.tasks  # noqa: F401

    assert task_id in gym.registry, task_id
    v0 = gym.registry[task_id.replace("-v1", "-v0")].kwargs
    v1 = gym.registry[task_id].kwargs
    assert "physical_limits_v1" in v1["env_cfg_entry_point"]
    assert v1["rsl_rl_cfg_entry_point"] == v0["rsl_rl_cfg_entry_point"]


# --- Reach and Grasp -v1 eval variants (N45 exposure) -------------------------------------------

ARM_LIFT_V1 = "hsrlab.tasks.manager_based.arm_lift_v1"


@pytest.mark.parametrize("v1_name,v0_mod,v0_name", [
    ("HSRReachArmLiftV1EnvCfg_PLAY", "hsrlab.tasks.manager_based.reach.reach_env_cfg", "HSRReachEnvCfg_PLAY"),
    ("HSRGraspSmoothLateArmLiftV1EnvCfg_PLAY", "hsrlab.tasks.manager_based.grasp.grasp_env_cfg",
     "HSRGraspSmoothLateEnvCfg_PLAY"),
])
def test_reach_grasp_v1_change_only_the_arm_velocity_limits(v1_name, v0_mod, v0_name):
    mod = importlib.import_module(ARM_LIFT_V1)
    new = getattr(mod, v1_name)()
    old = getattr(importlib.import_module(v0_mod), v0_name)()
    lim = new.scene.robot.actuators["arm"].velocity_limit_sim
    assert old.scene.robot.actuators["arm"].velocity_limit_sim is None
    # The full table, not {arm_lift: 0.2} alone: a partial dict zeroes the revolute joints (measured).
    assert lim == {"arm_lift_joint": 0.2, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
                   "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}
    a, b = new.to_dict(), old.to_dict()
    a["scene"]["robot"]["actuators"]["arm"]["velocity_limit_sim"] = None
    assert a == b


@pytest.mark.parametrize("task_id", ["HSR-Reach-Play-v1", "HSR-Grasp-G5-Play-v1"])
def test_reach_grasp_v1_ids_share_the_v0_agent(task_id):
    import hsrlab.tasks  # noqa: F401

    v0 = gym.registry[task_id.replace("-v1", "-v0")].kwargs
    v1 = gym.registry[task_id].kwargs
    assert "arm_lift_v1" in v1["env_cfg_entry_point"]
    assert v1["rsl_rl_cfg_entry_point"] == v0["rsl_rl_cfg_entry_point"]
