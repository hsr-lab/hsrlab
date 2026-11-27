"""Unit tests of the time-aware Reach reference (DEV02-REFS). No Isaac Sim, no environment.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Covers what the reference's compliance rests on: the IK hits
the scored point (palm origin) for commands across the Reach command box, the planned target never moves a joint
faster than 90 % of its Physical-v1 limit, a changed command triggers a replan (on a stub environment), and the
v1 / v1.1 arm_lift servo gain is selected from the action manager (0.889 vs 1.0).
"""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from hsrlab.controllers import time_aware_pickplace as T
from hsrlab.controllers import time_aware_reach as R

DT = 1.0 / 60.0
VMAX = torch.tensor([[0.2, 1.2, 2.0, 1.5, 1.5]])
TAU = torch.tensor([[0.422, 0.45, 0.45, 0.467, 0.467]])
LO = torch.tensor([[0.0, -2.62, -2.09, -1.92, -1.92]])
HI = torch.tensor([[0.613, 0.0, 3.84, 1.22, 3.67]])
HOME = torch.tensor([[0.0, -0.05, 0.0, -1.57, 0.0]])
# corners and centre of hsrlab.robots.hsr.REACH_COMMAND_RANGES (x, y, z), restated (no Isaac import here)
BOX = {"x": (0.285, 0.562), "y": (0.01, 0.158), "z": (0.394, 1.087)}
POINTS = [list(p) for p in itertools.product(BOX["x"], BOX["y"], BOX["z"])] + [[0.42, 0.08, 0.74]]


def test_scored_point_is_the_palm_origin():
    q = torch.tensor([[0.2, -1.0, 0.3, -0.5, 0.4]])
    assert R.palm_point(q)[0].tolist() == pytest.approx(T.fk_chain(q)["palm_pos"][0].tolist())
    gp, _ = T.fk_grasp_point(q, R.REACH_POINT_PALM)
    assert gp[0].tolist() == pytest.approx(R.palm_point(q)[0].tolist(), abs=1e-6)


def test_ik_reaches_commands_in_the_box():
    p = torch.tensor(POINTS)
    n = p.shape[0]
    q, perr = R.reach_ik(p, HOME.expand(n, 5), LO.expand(n, 5), HI.expand(n, 5), 0.9 * VMAX.expand(n, 5))
    hit = R.palm_point(q)
    err = torch.linalg.norm(hit - p, dim=-1)
    assert torch.allclose(err, perr, atol=1e-5)
    # the Reach success threshold is 5 cm; the IK must be essentially exact on the reachable box
    assert (err < 0.01).float().mean().item() >= 0.85, err
    assert err.median().item() < 3e-3
    assert bool(((q >= LO - 1e-6) & (q <= HI + 1e-6)).all())


def test_reach_seeds_start_with_the_current_posture():
    p = torch.tensor([[0.4, 0.08, 0.8]])
    s = R.reach_seeds(HOME, p)
    assert s.shape == (1, 1 + len(T.FLEX_SEEDS), 5)
    assert s[0, 0].tolist() == pytest.approx(HOME[0].tolist())
    assert (s[0, 1:, 4] == HOME[0, 4]).all()


@pytest.mark.parametrize("target", [[0.30, 0.15, 1.05], [0.55, 0.02, 0.40], [0.42, 0.08, 0.74]])
def test_planned_reach_trapezoid_within_90_percent(target):
    p = torch.tensor([target])
    q1, _ = R.reach_ik(p, HOME, LO, HI, 0.9 * VMAX)
    seg = T.plan_segment(HOME, q1, VMAX, VMAX / 0.2, TAU, DT, 0.9)
    n = int(seg.steps[0])
    assert n > 0
    tgt = torch.stack([T.segment_target(seg, torch.tensor([k]))[0] for k in range(0, n + 3)])
    rate = tgt.diff(dim=0).abs() / DT
    assert (rate <= 0.9 * VMAX[0] * (1 + 1e-3) + 1e-6).all()
    acc = rate.diff(dim=0).abs() / DT
    assert (acc <= VMAX[0] / 0.2 * (1 + 1e-2) + 1e-4).all()          # acceleration limit = vmax / 0.2 s
    assert tgt[n].tolist() == pytest.approx(q1[0].tolist(), abs=1e-6)  # all joints done together, on the goal


def test_command_changed():
    a = torch.tensor([[0.4, 0.1, 0.8], [0.4, 0.1, 0.8]])
    b = a.clone()
    b[1, 2] += 0.01
    assert R.command_changed(a, b).tolist() == [False, True]
    assert R.command_changed(a, a + 5e-6).tolist() == [False, False]


def test_floor_obstacle_flags_a_hand_below_the_floor():
    obs = R.floor_obstacles(0.0)
    up = torch.tensor([[0.3, -0.5, 0.0, -1.0, 0.0]])
    down = torch.tensor([[0.0, -2.6, 0.0, 0.0, 0.0]])  # arm pointing down at the bottom of the lift
    assert T.min_clearance(T.hand_points(up)[:, None], obs).item() > 0
    assert T.min_clearance(T.hand_points(down)[:, None], obs).item() > -1.0  # finite: an infinite "table"
    obs_hi = R.floor_obstacles(1.5)                                           # a floor above the robot
    assert T.min_clearance(T.hand_points(up)[:, None], obs_hi).item() < 0


# ------------------------------------------------------------------------------------------------ stub plant
class _Data(SimpleNamespace):
    pass


def _t(x):
    return SimpleNamespace(torch=x)


class _StubRobot:
    """Just what TimeAwarePickPlace._init_joint_model / TimeAwareReach read; base at the origin, identity."""

    joint_names = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint",
                   "torso_lift_joint"]

    def __init__(self, n):
        self.q = HOME.expand(n, 5).clone()
        self.target = self.q.clone()
        k = torch.tensor([[1e4, 1e3, 1e3, 3e2, 3e2, 5e3]]).expand(n, 6).clone()
        d = torch.tensor([[4.5e3, 450.0, 450.0, 140.0, 140.0, 1e3]]).expand(n, 6).clone()
        lim = torch.stack([torch.cat([LO, torch.zeros(1, 1)], 1), torch.cat([HI, torch.full((1, 1), 0.345)], 1)], -1)
        self._k, self._d, self._lim, self.n = k, d, lim.expand(n, 6, 2).clone(), n

    @property
    def data(self):
        n = self.n
        jp = torch.cat([self.q, 0.5 * self.q[:, :1]], 1)
        jt = torch.cat([self.target, torch.zeros(n, 1)], 1)
        return _Data(joint_pos=_t(jp), joint_pos_target=_t(jt), soft_joint_pos_limits=_t(self._lim),
                     joint_vel_limits=_t(torch.cat([VMAX, torch.full((1, 1), 0.1)], 1).expand(n, 6)),
                     joint_stiffness=_t(self._k), joint_damping=_t(self._d),
                     body_pos_w=_t(torch.zeros(n, 1, 3)),
                     body_quat_w=_t(torch.tensor([[[0.0, 0, 0, 1.0]]]).expand(n, 1, 4)),
                     root_pos_w=_t(torch.zeros(n, 3)), root_quat_w=_t(torch.tensor([[0.0, 0, 0, 1.0]]).expand(n, 4)))

    def find_joints(self, names, preserve_order=False):
        names = [names] if isinstance(names, str) else list(names)
        return [self.joint_names.index(x) for x in names], names

    def find_bodies(self, name):
        return [0], [name]


class _StubEnv:
    def __init__(self, n, cmd, coupled=False):
        from hsrlab.tasks.manager_based.physical.torso_coupling import COUPLING_TERM

        self.device, self.num_envs, self.step_dt = "cpu", n, DT
        self.robot = _StubRobot(n)
        self.cmd = cmd
        ee = SimpleNamespace(prim_path="{ENV_REGEX_NS}/Robot/x/wrist_roll_link")
        self.cfg = SimpleNamespace(scene=SimpleNamespace(ee_frame=SimpleNamespace(target_frames=[ee])))
        terms = {"arm_action": SimpleNamespace(cfg=SimpleNamespace())}
        if coupled:
            terms[COUPLING_TERM] = SimpleNamespace(is_torso_lift_coupling=True)
        self.action_manager = SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__)
        self.command_manager = SimpleNamespace(get_command=lambda name: torch.cat([self.cmd, torch.zeros(n, 4)], 1))

    @property
    def scene(self):
        r = self.robot

        class _S(dict):
            pass

        s = _S(robot=r)
        palm = R.palm_point(r.q)
        s["ee_frame"] = SimpleNamespace(data=SimpleNamespace(
            target_pos_w=_t(palm[:, None]), target_quat_w=_t(torch.tensor([[[0.0, 0, 0, 1.0]]]).expand(r.n, 1, 4))))
        s.env_origins = torch.zeros(r.n, 3)
        return s


def _reach_or_skip():
    try:
        return R._time_aware_reach_class()
    except Exception as e:  # noqa: BLE001  (the lazy class imports isaaclab.utils.math)
        pytest.skip(f"TimeAwareReach integration class unavailable here: {e}")


def _run(env, ctrl, steps):
    """Advance the stub plant: applied target = decoded action; joint = first-order lag (ideal, gain 1)."""
    for _ in range(steps):
        a = ctrl.step()
        lo, hi = ctrl.lo, ctrl.hi
        env.robot.target = lo + (a[:, :5] + 1.0) * 0.5 * (hi - lo)
        env.robot.q = env.robot.q + (env.robot.target - env.robot.q) * (1 - math.exp(-DT / 0.45))


def test_reach_controller_plans_moves_within_rate_and_replans_on_a_new_command():
    Cls = _reach_or_skip()
    cmd = torch.tensor([[0.42, 0.08, 0.74], [0.50, 0.12, 0.60]])
    env = _StubEnv(2, cmd.clone())
    ctrl = Cls(env)
    assert ctrl.phase.tolist() == [R.MOVE, R.MOVE]
    assert int(ctrl.replans.sum()) == 0
    prev = env.robot.target.clone()
    for _ in range(60):
        _run(env, ctrl, 1)
        rate = (env.robot.target - prev).abs() / DT
        assert (rate <= 0.95 * VMAX * (1 + 1e-4) + 1e-6).all()
        prev = env.robot.target.clone()
    assert int(ctrl.replans.sum()) == 0
    env.cmd = cmd.clone()
    env.cmd[1, 2] = 0.9                       # env 1 gets a new goal mid-motion
    _run(env, ctrl, 1)
    assert ctrl.replans.tolist() == [0, 1]
    assert ctrl.p_goal[1, 2].item() == pytest.approx(0.9, abs=1e-5)
    assert ctrl.phase[1].item() == R.MOVE


def test_lift_gain_is_selected_from_the_action_manager_v1_vs_v1_1():
    Cls = _reach_or_skip()
    cmd = torch.tensor([[0.42, 0.08, 0.74]])
    v1 = Cls(_StubEnv(1, cmd))
    v11 = Cls(_StubEnv(1, cmd, coupled=True))
    assert not v1.torso_target_coupled and v11.torso_target_coupled
    assert v1.gain[0, 0].item() == pytest.approx(1e4 / (1e4 + 0.25 * 5e3))   # 0.889
    assert v11.gain[0, 0].item() == pytest.approx(1.0)
    assert v1.gain[0, 1:].tolist() == [1.0] * 4 and v11.gain[0, 1:].tolist() == [1.0] * 4
    assert v1.tau[0, 0].item() == pytest.approx(v11.tau[0, 0].item())         # same tau on both plants


def test_phase_lists():
    assert R.PHASE_NAMES == ["move", "correct", "hold"]
    assert R.TIMED_PHASES == ["move", "correct"]
