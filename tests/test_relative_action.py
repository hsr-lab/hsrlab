# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-RELACT: bounded relative arm targets (the internal DEV02-RELACT plan).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. The plan's unit tests 1-8: 1-4, 6, 7 on the pure update
and the term's state object (synthetic tensors), 5 and 8 at config level (Isaac Lab importable, no app).
"""

from __future__ import annotations

import importlib

import pytest
import torch

pytest.importorskip("isaaclab")

from hsrlab.profiles.physical_v1 import ARM_VELOCITY_LIMITS  # noqa: E402
from hsrlab.tasks.manager_based.physical import relative_action as RA  # noqa: E402

JOINTS = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
DT = 1.0 / 60.0
#: The plan's tables.
PLAN_DELTA = {"arm_lift_joint": 0.003333, "arm_flex_joint": 0.020000, "arm_roll_joint": 0.033333,
              "wrist_flex_joint": 0.025000, "wrist_roll_joint": 0.025000}
SOFT = {"arm_lift_joint": (0.0, 0.69), "arm_flex_joint": (-2.62, 0.0), "arm_roll_joint": (-2.09, 3.84),
        "wrist_flex_joint": (-1.92, 1.22), "wrist_roll_joint": (-1.92, 3.67)}
PLAN_MARGIN = {"arm_lift_joint": 0.0069, "arm_flex_joint": 0.0262, "arm_roll_joint": 0.0593,
               "wrist_flex_joint": 0.0314, "wrist_roll_joint": 0.0559}
N = 4


def _state(q0=None):
    lo = torch.tensor([SOFT[j][0] for j in JOINTS]).expand(N, -1).clone()
    hi = torch.tensor([SOFT[j][1] for j in JOINTS]).expand(N, -1).clone()
    if q0 is None:
        q0 = 0.5 * (lo + hi)
    delta = torch.tensor(RA.delta_table(JOINTS, ARM_VELOCITY_LIMITS, DT))
    return RA.RelativeCommand(q0.clone(), delta, lo, hi), q0


def test_tables_match_the_plan():
    d = RA.delta_table(JOINTS, ARM_VELOCITY_LIMITS, DT)
    for j, v in zip(JOINTS, d):
        assert v == pytest.approx(PLAN_DELTA[j], abs=5e-7), j
    st, _ = _state()
    for k, j in enumerate(JOINTS):
        assert float(st.margin[0, k]) == pytest.approx(PLAN_MARGIN[j], abs=5e-5), j
    assert RA.MARGIN_FRACTION == 0.01


# 1
def test_zero_action_holds_and_reset_has_no_jump():
    st, q0 = _state()
    assert torch.equal(st.q_cmd, q0)                       # q_cmd = q at construction (reset)
    for _ in range(50):
        st.step(torch.zeros(N, 5))
    assert torch.equal(st.q_cmd, q0)
    q_new = q0 + 0.1
    st.reset(q_new[1:2], env_ids=[1])
    assert torch.equal(st.q_cmd[1], q_new[1]) and torch.equal(st.q_cmd[0], q0[0])
    st.reset(q0)
    assert torch.equal(st.q_cmd, q0)


# 2, 3
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_unit_action_moves_exactly_delta(sign):
    st, q0 = _state()
    st.step(torch.full((N, 5), sign))
    assert torch.allclose(st.q_cmd - q0, sign * st.delta.expand(N, -1), atol=1e-6)


# 4
def test_never_leaves_commandable_bounds():
    st, _ = _state()
    g = torch.Generator().manual_seed(0)
    for k in range(4000):
        if k < 1000:
            a = torch.full((N, 5), 1.0)
        elif k < 2000:
            a = torch.full((N, 5), -1.0)
        elif k < 3000:
            a = torch.full((N, 5), 7.0) * torch.sign(torch.randn(N, 5, generator=g))   # |a| > 1
        else:
            a = 5.0 * torch.randn(N, 5, generator=g)
        before = st.q_cmd.clone()
        st.step(a)
        assert (st.q_cmd >= st.cmd_lo - 1e-6).all() and (st.q_cmd <= st.cmd_hi + 1e-6).all()
        assert ((st.q_cmd - before).abs() <= st.delta + 1e-6).all()          # per-step change <= delta
    # saturates exactly on lo + m / hi - m, never on the soft limit
    for _ in range(400):
        st.step(torch.full((N, 5), 1.0))
    assert torch.allclose(st.q_cmd, st.cmd_hi)
    lo = torch.tensor([SOFT[j][0] for j in JOINTS])
    hi = torch.tensor([SOFT[j][1] for j in JOINTS])
    assert torch.allclose(st.cmd_hi[0], hi - 0.01 * (hi - lo)) and torch.allclose(st.cmd_lo[0], lo + 0.01 * (hi - lo))


def test_pure_update_clips_action_and_bound():
    q = torch.tensor([[0.0]])
    out = RA.relative_update(q, torch.tensor([[3.0]]), torch.tensor([0.1]), torch.tensor([[-1.0]]),
                             torch.tensor([[0.05]]))
    assert float(out) == pytest.approx(0.05)
    out = RA.relative_update(q, torch.tensor([[-3.0]]), torch.tensor([0.1]), torch.tensor([[-1.0]]),
                             torch.tensor([[1.0]]))
    assert float(out) == pytest.approx(-0.1)


# Amendment 1 (A1.1): reset inside the margin
def _margin_reset_state():
    """Every joint reset ON its soft lower limit (arm_lift's real reset: q = 0 = soft lo, inside lo + m)."""
    lo = torch.tensor([SOFT[j][0] for j in JOINTS]).expand(N, -1).clone()
    return _state(lo.clone())


@pytest.mark.parametrize("a", [-1.0, 0.0, 1.0])
def test_reset_inside_margin_first_step_bounded(a):
    st, q0 = _margin_reset_state()
    assert (q0 < st.cmd_lo).all()                                   # inside the margin
    st.step(torch.full((N, 5), a))
    assert ((st.q_cmd - q0).abs() <= st.delta + 1e-7).all()         # never the old jump of m (2.07 delta)
    if a <= 0.0:
        assert torch.equal(st.q_cmd, q0)                            # 0 holds; -1 cannot go further out
    else:
        assert torch.allclose(st.q_cmd - q0, st.delta.expand(N, -1), atol=1e-7)   # +1 moves inward by delta


def test_reset_inside_margin_zero_action_holds_at_zero():
    st, q0 = _margin_reset_state()
    for _ in range(100):
        st.step(torch.zeros(N, 5))
    assert torch.equal(st.q_cmd, q0)
    assert float(st.q_cmd[0, 0]) == 0.0                             # arm_lift stays at 0


def test_inside_margin_moves_only_inward_then_never_leaves():
    st, q0 = _margin_reset_state()
    g = torch.Generator().manual_seed(1)
    inside = torch.zeros(N, 5, dtype=torch.bool)
    for k in range(3000):
        a = torch.full((N, 5), 1.0) if k < 50 else 3.0 * torch.randn(N, 5, generator=g)
        before = st.q_cmd.clone()
        st.step(a)
        assert ((st.q_cmd - before).abs() <= st.delta + 1e-6).all()
        assert (st.q_cmd >= q0 - 1e-7).all()                        # never further out than the reset pose
        inside |= (st.q_cmd >= st.cmd_lo - 1e-7) & (st.q_cmd <= st.cmd_hi + 1e-7)
        ok = (st.q_cmd >= st.cmd_lo - 1e-6) & (st.q_cmd <= st.cmd_hi + 1e-6)
        assert ok[inside].all()                                     # once inside, never leaves
    assert inside.all()


# 6
def test_increments_accumulate():
    st, q0 = _state()
    k = 10
    for _ in range(k):
        st.step(torch.full((N, 5), 1.0))
    assert torch.allclose(st.q_cmd - q0, k * st.delta.expand(N, -1), atol=1e-5)
    for _ in range(k):
        st.step(torch.full((N, 5), 0.5))
    assert torch.allclose(st.q_cmd - q0, 1.5 * k * st.delta.expand(N, -1), atol=1e-5)


def test_controller_encoding_round_trip():
    """The time-aware encoding a = clip((q_t - q_cmd) / delta) reaches q_t whenever |q_t - q_cmd| <= delta."""
    st, q0 = _state()
    q_t = q0 + 0.7 * st.delta * torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0])
    a = ((q_t - st.q_cmd) / st.delta).clamp(-1.0, 1.0)
    st.step(a)
    assert torch.allclose(st.q_cmd, q_t, atol=1e-6)


# 7
def test_missing_joint_raises():
    table = dict(ARM_VELOCITY_LIMITS)
    table.pop("wrist_roll_joint")
    with pytest.raises(ValueError, match="wrist_roll_joint"):
        RA.delta_table(JOINTS, table, DT)
    with pytest.raises(ValueError, match="non-positive"):
        RA.delta_table(JOINTS, {**ARM_VELOCITY_LIMITS, "arm_roll_joint": 0.0}, DT)


def test_cfg_defaults_are_the_profile_table():
    cfg = RA.BoundedRelativeJointPositionActionCfg(asset_name="robot", joint_names=list(JOINTS))
    assert cfg.velocity_limits == ARM_VELOCITY_LIMITS and cfg.margin_fraction == 0.01
    assert cfg.class_type.endswith("relative_action:BoundedRelativeJointPositionAction")
    assert not hasattr(cfg, "alpha")                    # no EMA on this term


# =============================================================================================
# 5, 8: config level
# =============================================================================================
PAIRS = [("HSR-PickPlace-Physical-Relative-v1", "HSR-PickPlace-Physical-v1"),
         ("HSR-PickPlace-Physical-Relative-Play-v1", "HSR-PickPlace-Physical-Play-v1")]


def _cfg(task_id):
    gym = pytest.importorskip("gymnasium")
    import hsrlab.tasks  # noqa: F401

    mod, cls = gym.registry[task_id].kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


# 5
@pytest.mark.parametrize("rel,ref", PAIRS)
def test_velocity_limit_sim_and_provenance_unchanged(rel, ref):
    from hsrlab.profiles import physical_v1 as PV

    a, b = _cfg(rel), _cfg(ref)
    for g in ("arm", "base", "torso"):
        assert a.scene.robot.actuators[g].velocity_limit_sim == b.scene.robot.actuators[g].velocity_limit_sim
    assert a.scene.robot.actuators["arm"].velocity_limit_sim == PV.ARM_VELOCITY_LIMITS
    assert a.actions.arm_action.velocity_limits == PV.ARM_VELOCITY_LIMITS
    assert PV.provenance_mismatches() == []
    assert a.robot_profile == b.robot_profile == "physical-v1"


# 8
@pytest.mark.parametrize("rel,ref", PAIRS)
def test_only_the_arm_action_differs(rel, ref):
    gym = pytest.importorskip("gymnasium")
    a, b = _cfg(rel), _cfg(ref)
    assert type(a.actions.arm_action).__name__ == "BoundedRelativeJointPositionActionCfg"
    assert type(b.actions.arm_action).__name__ == "EMAJointPositionToLimitsActionCfg"
    assert type(a.actions.arm_action) is not type(b.actions.arm_action)
    assert a.actions.arm_action.asset_name == b.actions.arm_action.asset_name
    assert list(a.actions.arm_action.joint_names) == list(b.actions.arm_action.joint_names)
    da, db = a.to_dict(), b.to_dict()
    assert da["actions"]["gripper_action"] == db["actions"]["gripper_action"]
    assert type(a.actions.gripper_action) is type(b.actions.gripper_action)
    for k in ("observations", "rewards", "terminations", "events", "commands", "curriculum", "pickplace_criteria",
              "episode_length_s", "sim", "decimation", "scene"):
        assert da[k] == db[k], k
    assert a.sim.dt == b.sim.dt and a.decimation == b.decimation and a.episode_length_s == b.episode_length_s == 24.0
    for g, act in a.scene.robot.actuators.items():
        o = b.scene.robot.actuators[g]
        for f in ("stiffness", "damping", "effort_limit_sim", "velocity_limit_sim"):
            assert getattr(act, f) == getattr(o, f), (g, f)
    da["actions"].pop("arm_action")
    db["actions"].pop("arm_action")
    assert da == db, "beyond actions.arm_action"
    ka, kb = gym.registry[rel].kwargs, gym.registry[ref].kwargs
    assert {k: v for k, v in ka.items() if k != "env_cfg_entry_point"} == \
           {k: v for k, v in kb.items() if k != "env_cfg_entry_point"}
    assert ka["rsl_rl_cfg_entry_point"] == kb["rsl_rl_cfg_entry_point"]
    assert ka["env_cfg_entry_point"].endswith(
        "HSRPickPlacePhysicalRelativeV1EnvCfg" + ("_PLAY" if "Play" in rel else ""))
