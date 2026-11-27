"""physical-v1: the profile function, the six task ids, the PickPlace actor split, and ReleaseRetreat.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Config-level tests (no SimulationApp), plus pure
torch unit tests of the release-retreat state machine on synthetic tensors.
"""

from __future__ import annotations

import importlib

import pytest
import torch

from hsrlab.controllers.release_retreat import (
    ARM_JOINT_ORDER,
    ARM_LIFT_VELOCITY_LIMIT,
    CONFIRM_CLEARANCE,
    CONFIRM_RELEASE,
    FAIL_CLEARANCE_TIMEOUT,
    FAIL_OPEN_TIMEOUT,
    FAIL_RELEASE_TIMEOUT,
    HOLD,
    OPEN,
    PLACE,
    RETREAT,
    ReleaseRetreatCfg,
    ReleaseRetreatController,
    box_distance,
)

PHYS_IDS = ["HSR-Reach-Physical-v1", "HSR-Reach-Physical-Play-v1", "HSR-Grasp-Physical-v1",
            "HSR-Grasp-Physical-Play-v1", "HSR-PickPlace-Physical-v1", "HSR-PickPlace-Physical-Play-v1"]
FULL_TABLE = {"arm_lift_joint": 0.2, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
              "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}
BASE_TABLE = {"odom_x_joint": 2.0, "odom_y_joint": 2.0, "odom_t_joint": 3.0}
TORSO_TABLE = {"torso_lift_joint": 0.1}


def _assert_tables(cfg):
    acts = cfg.scene.robot.actuators
    assert acts["arm"].velocity_limit_sim == FULL_TABLE
    assert acts["base"].velocity_limit_sim == BASE_TABLE
    assert acts["torso"].velocity_limit_sim == TORSO_TABLE
    # full tables: every joint of each group is named
    assert sorted(acts["base"].joint_names_expr) == sorted(BASE_TABLE)
    assert sorted(acts["torso"].joint_names_expr) == sorted(TORSO_TABLE)


# =============================================================================================
# Profile + task configs (need Isaac Lab importable, not a running app)
# =============================================================================================
def _isaac():
    pytest.importorskip("isaaclab")
    return pytest.importorskip("gymnasium")


def _cfg(task_id):
    gym = _isaac()
    import hsrlab.tasks  # noqa: F401

    mod, cls = gym.registry[task_id].kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


def test_profile_table_equals_provenance():
    _isaac()
    from hsrlab.profiles import physical_v1 as PV
    from hsrlab.profiles.provenance import entries
    from hsrlab.tasks.manager_based.arm_lift_v1 import ARM_VELOCITY_LIMITS_V1

    assert PV.ARM_VELOCITY_LIMITS == FULL_TABLE == ARM_VELOCITY_LIMITS_V1
    assert PV.provenance_mismatches() == []
    enc = {e.key.split(".")[-1]: e.value for e in entries(set_by_physical_v1=True)}
    assert enc == {**PV.ARM_VELOCITY_LIMITS, "torso_lift_joint": 0.1,
                   "virtual_joint_velocity_caps": {"linear": 2.0, "angular": 3.0}}
    assert PV.BASE_VELOCITY_LIMITS == BASE_TABLE and PV.TORSO_VELOCITY_LIMITS == TORSO_TABLE
    assert ARM_LIFT_VELOCITY_LIMIT == PV.ARM_VELOCITY_LIMITS["arm_lift_joint"]


def test_controller_joint_order_matches_robot():
    _isaac()
    from hsrlab.robots import hsr

    assert tuple(hsr.ARM_CHAIN_JOINTS) == ARM_JOINT_ORDER


@pytest.mark.parametrize("parent_mod,parent_cls", [
    ("hsrlab.tasks.manager_based.reach.reach_env_cfg", "HSRReachEnvCfg_PLAY"),
    ("hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg", "HSRPickPlaceEMAVelLimitEnvCfg_PLAY"),
])
def test_apply_accepts_none_or_v0_table(parent_mod, parent_cls):
    _isaac()
    from hsrlab.profiles.physical_v1 import apply_physical_v1, profile_of

    cfg = getattr(importlib.import_module(parent_mod), parent_cls)()
    assert profile_of(cfg) == "benchmark-v0"
    apply_physical_v1(cfg)
    _assert_tables(cfg)
    assert profile_of(cfg) == "physical-v1"


def test_apply_refuses_other_tables_and_double_application():
    _isaac()
    from hsrlab.profiles.physical_v1 import apply_physical_v1
    from hsrlab.tasks.manager_based.reach.reach_env_cfg import HSRReachEnvCfg_PLAY

    cfg = HSRReachEnvCfg_PLAY()
    apply_physical_v1(cfg)
    with pytest.raises(AssertionError):
        apply_physical_v1(cfg)
    cfg2 = HSRReachEnvCfg_PLAY()
    cfg2.scene.robot.actuators["arm"].velocity_limit_sim = {"arm_lift_joint": 0.5}
    with pytest.raises(AssertionError, match="accepts only None"):
        apply_physical_v1(cfg2)
    cfg3 = HSRReachEnvCfg_PLAY()
    cfg3.scene.robot.actuators["base"].velocity_limit_sim = {"odom_x_joint": 1.0}
    with pytest.raises(AssertionError, match="base actuator already carries"):
        apply_physical_v1(cfg3)


def test_six_ids_registered_with_parent_agents():
    gym = _isaac()
    import hsrlab.tasks  # noqa: F401
    from hsrlab.tasks.manager_based.physical import PHYSICAL_V1_RELATIVE_TASKS, PHYSICAL_V1_TASKS

    assert sorted(PHYSICAL_V1_TASKS) == sorted(PHYS_IDS)
    # DEV02-RELACT (Amendment 1, A1.3): the separately registered relative variants are not profile ids.
    registered = sorted(i for i in gym.registry if "Physical" in i and i.endswith("-v1")
                        and i not in PHYSICAL_V1_RELATIVE_TASKS)
    assert registered == sorted(PHYS_IDS)
    for tid, (parent, _) in PHYSICAL_V1_TASKS.items():
        kw, pk = gym.registry[tid].kwargs, gym.registry[parent].kwargs
        assert "physical.physical_env_cfg" in kw["env_cfg_entry_point"]
        assert {k: v for k, v in kw.items() if k != "env_cfg_entry_point"} == \
               {k: v for k, v in pk.items() if k != "env_cfg_entry_point"}, tid


@pytest.mark.parametrize("task_id", PHYS_IDS)
def test_each_id_is_its_parent_plus_the_table(task_id):
    gym = _isaac()
    from hsrlab.tasks.manager_based.physical import PHYSICAL_V1_TASKS

    cfg = _cfg(task_id)
    parent = _cfg(PHYSICAL_V1_TASKS[task_id][0])
    _assert_tables(cfg)
    for g in ("arm", "base", "torso"):
        assert parent.scene.robot.actuators[g].velocity_limit_sim is None
    assert cfg.robot_profile == "physical-v1"
    a, b = cfg.to_dict(), parent.to_dict()
    for g in ("arm", "base", "torso"):
        a["scene"]["robot"]["actuators"][g]["velocity_limit_sim"] = None
    for extra in ("robot_profile", "physical_v1_moved_to_critic"):
        a.pop(extra, None)
    from hsrlab.tasks.manager_based.physical.physical_env_cfg import BODY_RESET_EVENT

    assert BODY_RESET_EVENT in a["events"] and BODY_RESET_EVENT not in b["events"]
    a["events"].pop(BODY_RESET_EVENT)                                   # N47, documented addition
    if "PickPlace" in task_id:
        from hsrlab.tasks.manager_based.physical.physical_env_cfg import GRIPPER_ACTION_CHANGES

        ga, gb = a["actions"]["gripper_action"], b["actions"]["gripper_action"]
        assert gb["grasp_gate"] == "privileged" and gb["freeze_joint_names"]
        for k, val in GRIPPER_ACTION_CHANGES.items():
            assert ga[k] == val
            ga[k] = gb[k]
    assert a == b, f"{task_id} differs from its parent beyond the documented changes"
    assert gym.registry[task_id].kwargs["rsl_rl_cfg_entry_point"] == \
        gym.registry[PHYSICAL_V1_TASKS[task_id][0]].kwargs["rsl_rl_cfg_entry_point"]


@pytest.mark.parametrize("task_id", PHYS_IDS)
def test_body_joints_reset_before_target_resync(task_id):
    """N47: torso (mimic-coupled to arm_lift), head and planar base are restored at every reset, and the
    joint-target re-sync, when the task has one, runs AFTER that restore (declaration order = run order)."""
    _isaac()
    from hsrlab.tasks.manager_based.physical import physical_env_cfg as PE

    cfg = _cfg(task_id)
    names = [k for k, v in vars(cfg.events).items() if not k.startswith("_") and v is not None]
    term = getattr(cfg.events, PE.BODY_RESET_EVENT)
    assert term.mode == "reset"
    assert term.func is PE.mdp.reset_joints_by_scale
    assert term.params["position_range"] == (1.0, 1.0) and term.params["velocity_range"] == (0.0, 0.0)
    assert list(term.params["asset_cfg"].joint_names) == list(PE.BODY_RESET_JOINTS)
    assert "torso_lift_joint" in PE.BODY_RESET_JOINTS
    if PE.TARGET_RESYNC_EVENT in names:
        assert names.index(PE.BODY_RESET_EVENT) < names.index(PE.TARGET_RESYNC_EVENT)
        assert names[-1] == PE.TARGET_RESYNC_EVENT
    with pytest.raises(AssertionError):
        PE.restore_body_joints_on_reset(cfg)                            # refuses double application


def test_v0_parents_keep_no_body_reset():
    """v0 stays as is: the parents carry no body-joint reset (the leak is recorded there, not fixed)."""
    _isaac()
    from hsrlab.tasks.manager_based.physical import PHYSICAL_V1_TASKS
    from hsrlab.tasks.manager_based.physical import physical_env_cfg as PE

    for tid, (parent, _) in PHYSICAL_V1_TASKS.items():
        assert getattr(_cfg(parent).events, PE.BODY_RESET_EVENT, None) is None, parent


@pytest.mark.parametrize("task_id", ["HSR-PickPlace-Physical-v1", "HSR-PickPlace-Physical-Play-v1"])
def test_pickplace_actor_has_no_privileged_term(task_id):
    _isaac()
    from isaaclab.managers import ObservationTermCfg

    from hsrlab.tasks.manager_based.physical import physical_env_cfg as PE

    cfg = _cfg(task_id)
    actor = {k: v for k, v in vars(cfg.observations.policy).items()
             if not k.startswith("_") and isinstance(v, ObservationTermCfg)}
    critic = {k: v for k, v in vars(cfg.observations.privileged).items()
              if not k.startswith("_") and isinstance(v, ObservationTermCfg)}
    assert tuple(actor) == tuple(PE.DEPLOYABLE_ACTOR_TERMS)
    for name, term in actor.items():
        assert term.func is PE.DEPLOYABLE_ACTOR_TERMS[name], name
        assert term.func not in PE.PRIVILEGED_OBS_FUNCS, name
    assert set(PE.CRITIC_PRIVILEGED_TERMS) <= set(critic)
    assert any(t.func is PE.mdp.finger_object_forces for t in critic.values())


@pytest.mark.parametrize("task_id", ["HSR-PickPlace-Physical-v1", "HSR-PickPlace-Physical-Play-v1"])
def test_pickplace_release_path_is_deployable_and_unfrozen(task_id):
    _isaac()
    cfg = _cfg(task_id)
    g = cfg.actions.gripper_action
    assert g.grasp_gate == "proprioceptive"
    assert g.freeze_joint_names is None
    assert g.permanent_after_grasp and not g.latch_before_grasp       # canonical one-way latch kept
    assert type(cfg.actions.arm_action).__name__ == "EMAJointPositionToLimitsActionCfg"


def test_pickplace_agent_critic_is_explicit():
    gym = _isaac()
    from hsrlab.tasks.manager_based.physical import physical_env_cfg as PE

    for tid in ("HSR-PickPlace-Physical-v1", "HSR-PickPlace-Physical-Play-v1"):
        mod, cls = gym.registry[tid].kwargs["rsl_rl_cfg_entry_point"].split(":")
        agent = getattr(importlib.import_module(mod), cls)()
        assert agent.obs_groups == {"actor": list(PE.ACTOR_OBS_GROUPS), "critic": list(PE.CRITIC_OBS_GROUPS)}


def test_restriction_moves_a_privileged_term_to_the_critic():
    _isaac()
    import hsrlab.mdp as mdp
    from isaaclab.managers import ObservationTermCfg as ObsTerm

    from hsrlab.tasks.manager_based.physical import physical_env_cfg as PE
    from hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg import HSRPickPlaceFreeGraspEMAEnvCfg_PLAY

    cfg = HSRPickPlaceFreeGraspEMAEnvCfg_PLAY()
    cfg.observations.policy.leak = ObsTerm(func=mdp.finger_object_forces)
    cfg.observations.policy.target_position.func = mdp.target_position_b_after_grasp
    with pytest.raises(AssertionError):  # target_position removed -> actor no longer the deployable set
        PE.restrict_actor_to_deployable(cfg)
    cfg = HSRPickPlaceFreeGraspEMAEnvCfg_PLAY()
    cfg.observations.policy.leak = ObsTerm(func=mdp.finger_object_forces)
    moved = PE.restrict_actor_to_deployable(cfg)
    assert moved == ["leak"]
    assert cfg.observations.policy.leak is None
    assert cfg.observations.privileged.leak.func is mdp.finger_object_forces


# =============================================================================================
# ReleaseRetreatController: pure torch, synthetic tensors
# =============================================================================================
N = 3
Q0 = torch.tensor([[0.30, -1.0, 0.0, -1.57, 0.0]]).repeat(N, 1)


def _ctrl(**kw):
    cfg = ReleaseRetreatCfg(**{"place_hold_steps": 1, "release_confirm_steps": 3, "clearance_confirm_steps": 2,
                               "retreat_dz": 0.02, **kw})
    c = ReleaseRetreatController(N, "cpu", cfg)
    c.engage(torch.ones(N, dtype=torch.bool), Q0)
    return c


def _run(c, steps, span=0.1, dist=0.05, force=0.0, obj=None, target=None):
    obj = obj if obj is not None else torch.zeros(N, 3)
    out = None
    for _ in range(steps):
        out = c.step(Q0, torch.full((N,), span), torch.full((N,), dist), obj,
                     contact_force=torch.full((N, 2), force), target_pos=target)
    return out


def test_rr_full_success_sequence_and_lift_rate():
    c = _ctrl()
    q, opened = c.step(Q0, torch.full((N,), 0.05), torch.zeros(N), torch.zeros(N, 3))
    assert (c.state == PLACE).all() and not opened.any()
    _run(c, 1, span=0.05)
    assert (c.state == OPEN).all()
    q, opened = _run(c, 1, span=0.1)
    assert (c.state == CONFIRM_RELEASE).all() and opened.all()
    _run(c, 3, span=0.1)
    assert (c.state == RETREAT).all() and c.released.all()
    lifts = []
    for _ in range(20):
        q, _ = _run(c, 1)
        lifts.append(q[0, 0].item())
        if c.state[0] != RETREAT:
            break
    steps = torch.diff(torch.tensor([Q0[0, 0].item()] + lifts))
    assert (steps <= ARM_LIFT_VELOCITY_LIMIT / 60.0 + 1e-6).all()       # never faster than 0.2 m/s
    assert lifts[-1] == pytest.approx(Q0[0, 0].item() + 0.02, abs=1e-6)
    assert (c.state == CONFIRM_CLEARANCE).all()
    _run(c, 2, dist=0.05)
    assert (c.state == HOLD).all() and c.cleared.all()
    m = c.metrics()
    assert m["success"].all() and (m["failure"] == 0).all()
    assert torch.allclose(q[:, 1:], Q0[:, 1:])                          # only arm_lift moved


def test_rr_contact_blocks_release_confirmation():
    c = _ctrl()
    _run(c, 3, span=0.1)                     # PLACE -> OPEN -> CONFIRM_RELEASE
    assert (c.state == CONFIRM_RELEASE).all()
    for _ in range(10):
        _run(c, 2, force=2.0)                # contact keeps resetting the counter
        _run(c, 1, force=0.0)
    assert (c.state == CONFIRM_RELEASE).all() and not c.released.any()
    m = c.metrics()
    assert (m["fingertip_contact_duration_s"] > 0).all()
    assert torch.allclose(m["fingertip_peak_force"], torch.full((N,), 2.0))


def test_rr_timeouts_go_to_hold_with_reason():
    c = _ctrl(open_timeout_s=0.1)
    _run(c, 2, span=0.05)
    _run(c, 10, span=0.05)                   # never opens
    assert (c.state == HOLD).all() and (c.fail == FAIL_OPEN_TIMEOUT).all()
    c = _ctrl(release_timeout_s=0.1)
    _run(c, 3, span=0.1)
    _run(c, 10, span=0.1, force=5.0)
    assert (c.state == HOLD).all() and (c.fail == FAIL_RELEASE_TIMEOUT).all()
    c = _ctrl(clearance_timeout_s=0.1)
    _run(c, 3 + 3 + 10, span=0.1, dist=0.0)  # releases and retreats, but never clears
    _run(c, 10, dist=0.0)
    assert (c.state == HOLD).all() and (c.fail == FAIL_CLEARANCE_TIMEOUT).all()
    assert not c.metrics()["success"].any()


def test_rr_metrics_displacement_and_placement():
    c = _ctrl()
    target = torch.tensor([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.0, 0.0]])
    _run(c, 6, span=0.1, target=target)
    assert c.released.all()
    moved = torch.zeros(N, 3)
    moved[2, 0] = 0.03                       # env 2's object is dragged 3 cm after release
    _run(c, 20, span=0.1, dist=0.05, obj=moved, target=target)
    m = c.metrics()
    assert (c.state == HOLD).all()
    assert m["object_displacement_after_release"][2] == pytest.approx(0.03)
    assert m["placement_error"][1] == pytest.approx(0.05)
    assert m["success"].tolist() == [True, False, False]


def test_rr_retreat_rebases_on_measured_lift():
    c = _ctrl()
    _run(c, 3, span=0.1)
    q_meas = Q0.clone()
    q_meas[:, 0] += 0.05                     # arm resting 5 cm above its held command (pressing down)
    for _ in range(3):
        c.step(q_meas, torch.full((N,), 0.1), torch.full((N,), 0.05), torch.zeros(N, 3),
               contact_force=torch.zeros(N, 2))
    assert (c.state == RETREAT).all()
    assert torch.allclose(c.lift_goal, q_meas[:, 0] + 0.02)
    q_low = Q0.clone()
    q_low[:, 0] -= 0.05                      # measured below the command: never rebased downward
    c2 = _ctrl()
    _run(c2, 3, span=0.1)
    for _ in range(3):
        c2.step(q_low, torch.full((N,), 0.1), torch.full((N,), 0.05), torch.zeros(N, 3),
                contact_force=torch.zeros(N, 2))
    assert torch.allclose(c2.lift_goal, Q0[:, 0] + 0.02)


def test_rr_rejects_speed_above_vendor_limit():
    with pytest.raises(ValueError):
        ReleaseRetreatController(1, "cpu", ReleaseRetreatCfg(retreat_speed=0.25))


def test_rr_engage_is_per_env_and_reset():
    c = ReleaseRetreatController(N, "cpu", ReleaseRetreatCfg(place_hold_steps=0))
    c.engage(torch.tensor([True, False, False]), Q0)
    q, opened = c.step(Q0, torch.full((N,), 0.1), torch.ones(N), torch.zeros(N, 3))
    assert c.engaged.tolist() == [True, False, False]
    assert opened.tolist() == [True, False, False]
    c.reset(torch.tensor([0]))
    assert not c.engaged.any()


def test_box_distance():
    pts = torch.tensor([[[0.10, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.05, 0.05]]])
    pos = torch.zeros(1, 3)
    yaw45 = torch.tensor([[0.0, 0.0, 0.3826834, 0.9238795]])     # XYZW, 45 deg about z
    d = box_distance(pts, pos, torch.tensor([[0.0, 0.0, 0.0, 1.0]]), 0.025)
    assert d[0, 0] == pytest.approx(0.075) and d[0, 1] == 0.0
    assert d[0, 2] == pytest.approx((2 * 0.025 ** 2) ** 0.5)
    d45 = box_distance(torch.tensor([[0.10, 0.0, 0.0]]), pos, yaw45, 0.025)
    assert d45[0] == pytest.approx(0.10 - 0.025 * 2 ** 0.5, abs=1e-6)  # corner faces +x


# =============================================================================================
# Interface shaping used by ScriptedPickPlaceReleaseRetreat (pure torch)
# =============================================================================================
def test_ema_alpha_is_read_from_the_cfg():
    from types import SimpleNamespace

    from hsrlab.controllers.release_retreat import ema_alpha_from_cfg

    names = list(ARM_JOINT_ORDER)
    assert ema_alpha_from_cfg(SimpleNamespace(), names) is None                      # not an EMA term
    assert torch.allclose(ema_alpha_from_cfg(SimpleNamespace(alpha=0.42), names), torch.full((5,), 0.42))
    a = ema_alpha_from_cfg(SimpleNamespace(alpha={"arm_.*": 0.5, "wrist_flex_joint": 0.2}), names)
    assert a.tolist() == pytest.approx([0.5, 0.5, 0.5, 0.2, 1.0])                   # unmatched -> 1.0


def test_ema_alpha_matches_the_canonical_task_cfg():
    _isaac()
    from hsrlab.controllers.release_retreat import ema_alpha_from_cfg
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

    cfg = _cfg("HSR-PickPlace-Physical-Play-v1")
    a = ema_alpha_from_cfg(cfg.actions.arm_action, list(ARM_JOINT_ORDER))
    assert torch.allclose(a, torch.full((5,), float(G.ARM_ACTION_EMA_ALPHA)))


def test_ema_inverse_makes_the_applied_target_the_command():
    from hsrlab.controllers.release_retreat import ema_inverse

    torch.manual_seed(0)
    prev, q_des = torch.randn(4, 5), torch.randn(4, 5)
    alpha = torch.tensor([0.3, 0.3, 0.5, 0.3, 1.0])
    x = ema_inverse(q_des, prev, alpha)
    assert torch.allclose(alpha * x + (1 - alpha) * prev, q_des, atol=1e-6)


def test_rate_limit_caps_the_commanded_step_per_joint():
    from hsrlab.controllers.release_retreat import rate_limit

    prev = torch.zeros(2, 5)
    q = torch.tensor([[1.0, -1.0, 0.001, 0.5, -0.5], [0.0, 0.0, 0.0, 0.0, 0.0]])
    step = torch.tensor([0.2, 1.2, 2.0, 1.5, 1.5]) / 60.0
    out = rate_limit(q, prev, step)
    assert torch.all((out - prev).abs() <= step + 1e-9)
    d = out[0] - prev[0]                                                             # direction preserved
    assert torch.allclose(d / d.norm(), q[0] / q[0].norm(), atol=1e-6)
    assert d[0] == pytest.approx(0.2 / 60.0)                                         # arm_lift is binding
    assert torch.equal(out[1], prev[1])
    small = torch.full((1, 5), 1e-4)
    assert torch.allclose(rate_limit(small, torch.zeros(1, 5), step), small)          # within caps: unchanged


def test_encode_decode_roundtrip():
    from hsrlab.controllers.release_retreat import decode_from_limits, encode_to_limits

    lo, hi = torch.tensor([0.0, -2.6]), torch.tensor([0.69, 0.0])
    q = torch.tensor([[0.3, -1.0]])
    assert torch.allclose(decode_from_limits(encode_to_limits(q, lo, hi), lo, hi), q)
    assert encode_to_limits(torch.tensor([[2.0, -9.0]]), lo, hi).tolist() == [[1.0, -1.0]]  # clamped
