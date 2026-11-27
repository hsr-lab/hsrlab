# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Behavioural tests for the two terms that keep a diverging env from killing a run.

Both exist because of a specific, measured failure. A 512-env HSR-Grasp-v0 run
diverged with ~0.4% of episodes unstable; the `joint_vel_l2` penalty reached
-1.4e19, PPO's value loss went to 2.2e32 and then `inf`, and training aborted on
a NaN observation at iteration 91 of 400 -- twice, at the same iteration.

The stock guard did not catch it, and the reason is worth testing explicitly:
`joint_vel_out_of_manual_limit` tests `abs(v) > max_velocity`, and that is False
for NaN. These tests pin the NaN cases specifically.

No SimulationApp needed: both terms take the asset through `env.scene[...]`, so
a stub with the same `.data.joint_vel.torch` shape exercises the real code.
"""

from __future__ import annotations

import torch
from isaaclab.managers import SceneEntityCfg

from hsrlab.mdp.rewards import joint_vel_l2_bounded
from hsrlab.mdp.terminations import robot_state_unstable


class _Arr:
    def __init__(self, t): self.torch = t


class _Data:
    def __init__(self, vel, pos):
        self.joint_vel, self.joint_pos = _Arr(vel), _Arr(pos)
        n = vel.shape[0]
        self.root_pos_w = _Arr(torch.zeros((n, 3)))
        self.root_quat_w = _Arr(torch.zeros((n, 4)))


class _Asset:
    def __init__(self, vel, pos): self.data = _Data(vel, pos)


class _Env:
    def __init__(self, vel, pos): self.scene = {"robot": _Asset(vel, pos)}


def _env(vel, pos=None):
    vel = torch.tensor(vel, dtype=torch.float32)
    pos = torch.zeros_like(vel) if pos is None else torch.tensor(pos, dtype=torch.float32)
    return _Env(vel, pos)


CFG = SceneEntityCfg("robot")
CFG.joint_ids = slice(None)


# --- the termination -------------------------------------------------------

def test_healthy_state_does_not_terminate():
    done = robot_state_unstable(_env([[1.1, -0.8, 2.0]]), max_velocity=50.0, asset_cfg=CFG)
    assert not bool(done[0])


def test_excessive_velocity_terminates():
    done = robot_state_unstable(_env([[1.0, 900.0, 0.0]]), max_velocity=50.0, asset_cfg=CFG)
    assert bool(done[0])


def test_nan_velocity_terminates():
    """The case the stock term misses: `abs(nan) > 50` is False."""
    assert not bool((torch.tensor(float("nan")).abs() > 50.0).item()), "premise of this test"
    done = robot_state_unstable(_env([[1.0, float("nan"), 0.0]]), max_velocity=50.0, asset_cfg=CFG)
    assert bool(done[0]), "a NaN joint velocity must terminate the environment"


def test_inf_velocity_terminates():
    done = robot_state_unstable(_env([[1.0, float("inf"), 0.0]]), max_velocity=50.0, asset_cfg=CFG)
    assert bool(done[0])


def test_nan_position_terminates():
    done = robot_state_unstable(_env([[1.0, 1.0]], pos=[[0.0, float("nan")]]),
                                max_velocity=50.0, asset_cfg=CFG)
    assert bool(done[0])


def test_only_the_diverging_env_terminates():
    done = robot_state_unstable(_env([[1.0, 1.0], [float("nan"), 1.0], [2.0, 3.0]]),
                                max_velocity=50.0, asset_cfg=CFG)
    assert [bool(x) for x in done] == [False, True, False]


# --- the bounded penalty ---------------------------------------------------

def test_bounded_penalty_matches_plain_l2_when_healthy():
    vel = [[1.1, -0.8, 2.0]]
    got = joint_vel_l2_bounded(_env(vel), max_velocity=20.0, asset_cfg=CFG)
    expected = torch.tensor(vel).pow(2).sum()
    assert torch.allclose(got[0], expected, atol=1e-6)


def test_bounded_penalty_caps_a_diverging_joint():
    """The measured failure: 2.6e11 rad/s must not become a 1e22 penalty."""
    got = joint_vel_l2_bounded(_env([[2.6e11, 0.0]]), max_velocity=20.0, asset_cfg=CFG)
    assert float(got[0]) == 400.0


def test_bounded_penalty_is_finite_for_nan_and_inf():
    got = joint_vel_l2_bounded(_env([[float("nan"), float("inf"), -float("inf")]]),
                               max_velocity=20.0, asset_cfg=CFG)
    assert torch.isfinite(got).all()
    assert float(got[0]) == 3 * 400.0


def test_bounded_penalty_cannot_dominate_a_batch():
    """512 envs, one diverging: the batch mean must stay in a sane range."""
    vel = torch.full((512, 5), 1.1)
    vel[7] = float("nan")
    got = joint_vel_l2_bounded(_Env(vel, torch.zeros_like(vel)), max_velocity=20.0, asset_cfg=CFG)
    assert torch.isfinite(got).all()
    # At weight -1e-4 this is a mean penalty of well under 0.1 per step.
    assert float(got.mean()) * 1e-4 < 0.1


# --- the observation sanitiser ---------------------------------------------

def test_finite_modifier_is_identity_on_healthy_data():
    from hsrlab.mdp.observations import finite
    x = torch.tensor([[1.5, -2.0, 0.0]])
    assert torch.equal(finite(x), x)


def test_finite_modifier_removes_nan_and_inf():
    from hsrlab.mdp.observations import finite
    x = torch.tensor([[float("nan"), float("inf"), -float("inf"), 1.0]])
    out = finite(x)
    assert torch.isfinite(out).all()
    assert float(out[0, 0]) == 0.0


def test_finite_modifier_clamps_extreme_values():
    from hsrlab.mdp.observations import finite
    out = finite(torch.tensor([[2.6e11]]), bound=1.0e6)
    assert float(out[0, 0]) == 1.0e6


# --- the object guard ------------------------------------------------------

class _ObjData:
    def __init__(self, pos, quat, vel):
        self.root_pos_w, self.root_quat_w, self.root_lin_vel_w = _Arr(pos), _Arr(quat), _Arr(vel)


class _Obj:
    def __init__(self, pos, quat, vel): self.data = _ObjData(pos, quat, vel)


def _obj_env(pos, quat=None, vel=None):
    pos = torch.tensor(pos, dtype=torch.float32)
    quat = torch.zeros((pos.shape[0], 4)) if quat is None else torch.tensor(quat, dtype=torch.float32)
    vel = torch.zeros_like(pos) if vel is None else torch.tensor(vel, dtype=torch.float32)
    e = _Env(torch.zeros((pos.shape[0], 1)), torch.zeros((pos.shape[0], 1)))
    e.scene["object"] = _Obj(pos, quat, vel)
    return e


def test_object_guard_passes_healthy_object():
    from hsrlab.mdp.terminations import object_state_unstable
    cfg = SceneEntityCfg("object")
    assert not bool(object_state_unstable(_obj_env([[0.45, 0.08, 0.625]]), asset_cfg=cfg)[0])


def test_object_guard_catches_nan_position():
    """A NaN cube reaches the policy through object_position_b just as a joint would."""
    from hsrlab.mdp.terminations import object_state_unstable
    cfg = SceneEntityCfg("object")
    assert bool(object_state_unstable(_obj_env([[0.45, float("nan"), 0.625]]), asset_cfg=cfg)[0])


def test_object_guard_catches_nan_velocity():
    from hsrlab.mdp.terminations import object_state_unstable
    cfg = SceneEntityCfg("object")
    env = _obj_env([[0.45, 0.08, 0.625]], vel=[[float("inf"), 0.0, 0.0]])
    assert bool(object_state_unstable(env, asset_cfg=cfg)[0])


def test_robot_guard_sees_joints_excluded_from_the_velocity_threshold():
    """The bug that let a second run die: finiteness must cover ALL joints.

    The velocity threshold is scoped to driven joints (wheels spin at 189 rad/s
    legitimately), but a NaN in an excluded joint still propagates into body
    poses and observations.
    """
    vel = torch.tensor([[1.0, 1.0, float("nan")]])   # index 2 = an excluded joint
    cfg = SceneEntityCfg("robot")
    cfg.joint_ids = [0, 1]                            # threshold covers only 0 and 1
    env = _Env(vel, torch.zeros_like(vel))
    env.scene["robot"].data.root_pos_w = _Arr(torch.zeros((1, 3)))
    env.scene["robot"].data.root_quat_w = _Arr(torch.zeros((1, 4)))
    assert bool(robot_state_unstable(env, max_velocity=50.0, asset_cfg=cfg)[0])


# --- the reward-side sanitiser ---------------------------------------------

def test_reward_sanitiser_is_identity_on_healthy_state():
    from hsrlab.mdp.rewards import _f
    x = torch.tensor([[0.45, 0.08, 0.625]])
    assert torch.equal(_f(x), x)


def test_reward_sanitiser_removes_non_finite_state():
    from hsrlab.mdp.rewards import _f
    out = _f(torch.tensor([[float("nan"), float("inf"), -float("inf")]]))
    assert torch.isfinite(out).all()


def test_a_distance_built_from_sanitised_state_is_finite():
    """The actual failure mode: norm() of a NaN position poisoned the reward.

    rsl_rl checks observations, rewards AND dones -- sanitising the observation
    group alone just moved the crash from one message to the other.
    """
    from hsrlab.mdp.rewards import _f
    obj = _f(torch.tensor([[float("nan"), 0.08, 0.625]]))
    ref = torch.tensor([[0.45, 0.08, 0.625]])
    d = torch.norm(obj - ref, dim=1)
    assert torch.isfinite(d).all()
    assert torch.isfinite(1.0 - torch.tanh(d / 0.3)).all()


# --- the grasp-gated lift rewards ------------------------------------------

def test_lift_rewards_are_gated_on_the_grasp(monkeypatch):
    """The lift reward must be zero when the object is not held.

    The ungated form let a policy be paid for height achieved any way at all --
    a correctness gap against `grasp_success`, the metric, which has always
    required reached AND lifted. Tested as a composition contract rather than
    through a full scene: what matters is that the gate multiplies.
    """
    from hsrlab.mdp import rewards

    height = torch.tensor([0.9, 0.9, 0.9])
    grasp = torch.tensor([1.0, 0.0, 1.0])
    monkeypatch.setattr(rewards, "object_lift_height", lambda *a, **k: height)
    monkeypatch.setattr(rewards, "object_is_lifted", lambda *a, **k: torch.ones(3))
    monkeypatch.setattr(rewards, "object_grasped", lambda *a, **k: grasp)

    graded = rewards.object_lift_height_while_grasped(
        None, minimal_height=0.61, max_height=0.68, threshold=0.07, max_span=0.105
    )
    binary = rewards.object_is_lifted_while_grasped(
        None, minimal_height=0.68, threshold=0.07, max_span=0.105
    )
    # Environment 1 is high but NOT holding: both terms must pay nothing.
    assert float(graded[1]) == 0.0
    assert float(binary[1]) == 0.0
    # Environments 0 and 2 are holding: both terms pay.
    assert float(graded[0]) > 0.0 and float(binary[0]) == 1.0
    assert torch.allclose(graded, height * grasp)


def test_grasp_reward_matches_the_measured_best_configuration():
    """Pins the reward weights that actually produced 0.42 success.

    An earlier version of this test asserted the OPPOSITE -- that lifting must
    outweigh holding by at least 10x -- on the theory that `grasped` at weight
    10 created a hold-still local optimum. A full A/B refuted it: same seed,
    same schedule, evaluated at the pinned protocol,

        grasped 10, lift terms ungated -> 0.42 success (reached 0.97)
        grasped  3, lift terms gated   -> 0.06 success (reached 0.91)

    `grasped` is not only a hold-still incentive; it is the signal that teaches
    the policy to close on the object at all. This test now guards the working
    configuration against being "fixed" again by the same reasoning.
    """
    import re

    cfg = open("source/hsrlab/hsrlab/tasks/manager_based/grasp/grasp_env_cfg.py").read()

    def weight_of(term: str) -> float:
        m = re.search(rf"{term} = RewTerm\(\s*func=[^,]+,\s*weight=(-?[\d.]+)", cfg)
        assert m, f"could not read the weight of {term}"
        return float(m.group(1))

    assert weight_of("grasped") == 10.0, "lowering `grasped` cost 7x success in an A/B"
    assert weight_of("lifting") == 15.0
    assert weight_of("lift_height") == 5.0
