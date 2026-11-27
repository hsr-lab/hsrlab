# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Behavioural tests for HSR-Reach-v0.

Smoke tests in the sense of "fast", not "shallow": each one exercises real
environment behaviour -- stepping, resetting, seeded determinism, reward and
termination values -- rather than checking that an import succeeded.
"""

from __future__ import annotations

import pytest
import torch

NUM_ENVS = 4
TASK = "HSR-Reach-v0"


@pytest.fixture(scope="module")
def env(sim_app, hsr_usd_path):
    import gymnasium as gym

    from isaaclab_tasks.utils import parse_env_cfg

    import hsrlab  # noqa: F401  -- registers tasks

    cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=NUM_ENVS)
    cfg.seed = 7
    e = gym.make(TASK, cfg=cfg)
    yield e
    e.close()


def test_tasks_are_registered(sim_app):
    import gymnasium as gym

    import hsrlab  # noqa: F401

    ids = set(gym.registry.keys())
    assert "HSR-Reach-v0" in ids
    assert "HSR-Reach-Play-v0" in ids


def test_agent_entry_points_resolve(sim_app):
    """The scaffolding template emits a key the trainer never looks up, and a
    module name whose case does not match the file it wrote. Both would only
    surface at train time."""
    import gymnasium as gym

    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    spec = gym.registry["HSR-Reach-v0"]
    assert "rsl_rl_cfg_entry_point" in spec.kwargs
    cfg = load_cfg_from_registry("HSR-Reach-v0", "rsl_rl_cfg_entry_point")
    assert cfg.experiment_name == "hsr_reach"


def test_observation_groups_are_split(env):
    obs, _ = env.reset()
    assert "policy" in obs and "privileged" in obs
    # policy: 5 joint pos + 5 joint vel + 7 pose command + 5 actions = 22
    assert obs["policy"].shape == (NUM_ENVS, 22)
    # privileged: 7 ee pose + 3 error vector = 10
    assert obs["privileged"].shape == (NUM_ENVS, 10)


def test_action_space_is_the_arm_chain(env):
    from hsrlab.robots import hsr as H

    assert env.unwrapped.action_manager.total_action_dim == len(H.ARM_CHAIN_JOINTS) == 5


def test_step_produces_finite_values(env):
    env.reset()
    act = torch.zeros((NUM_ENVS, 5), device=env.unwrapped.device)
    for _ in range(20):
        obs, rew, term, trunc, _ = env.step(act)
    assert torch.isfinite(obs["policy"]).all()
    assert torch.isfinite(rew).all()
    assert not term.any(), "a zero-action rollout should not terminate early"


def test_all_reward_terms_are_logged_separately(env):
    """Ablation requires per-term logging; a fused scalar cannot be ablated."""
    env.reset()
    act = torch.zeros((NUM_ENVS, 5), device=env.unwrapped.device)
    for _ in range(5):
        env.step(act)
    terms = set(env.unwrapped.reward_manager.active_terms)
    assert {
        "ee_position_tracking", "ee_position_tracking_coarse", "ee_position_tracking_fine",
        "success_bonus", "action_rate", "joint_vel", "joint_limits",
    } <= terms
    # HSR-Reach-v0 is a position task: a 5-DOF arm cannot satisfy an arbitrary
    # orientation, and rewarding one measurably degraded performance.
    assert "ee_orientation_tracking" not in terms


def test_episode_truncates_at_the_time_limit(env):
    env.reset()
    act = torch.zeros((NUM_ENVS, 5), device=env.unwrapped.device)
    horizon = int(env.unwrapped.max_episode_length)
    trunc_seen = False
    for _ in range(horizon + 2):
        _, _, term, trunc, _ = env.step(act)
        trunc_seen |= bool(trunc.any())
    assert trunc_seen, "time_out termination never fired within the episode length"


def test_seeded_reset_is_deterministic(env):
    """Two seeded resets of the same environment must match exactly.

    Reproducibility is a stated requirement of this benchmark, so it is checked
    rather than assumed. The check reuses the existing environment instead of
    building a second one: Isaac Sim permits exactly one SimulationContext per
    process, and a second `gym.make` raises "Simulation context already exists"
    and poisons every test that follows.
    """
    a, _ = env.reset(seed=4242)
    a = a["policy"].clone()
    b, _ = env.reset(seed=4242)
    assert torch.allclose(a, b["policy"], atol=1e-6)

    c, _ = env.reset(seed=9999)
    assert not torch.allclose(a, c["policy"], atol=1e-6), "different seeds gave identical resets"


def test_parallel_envs_reset_independently(env):
    """Resetting a subset must not disturb the others."""
    env.reset()
    act = torch.zeros((NUM_ENVS, 5), device=env.unwrapped.device)
    for _ in range(10):
        env.step(act)
    robot = env.unwrapped.scene["robot"]
    before = robot.data.joint_pos.torch.clone()
    ids = torch.tensor([0, 2], device=env.unwrapped.device)
    env.unwrapped._reset_idx(ids)
    after = robot.data.joint_pos.torch
    assert not torch.allclose(after[0], before[0]), "env 0 should have been reset"
    assert torch.allclose(after[1], before[1]), "env 1 must be untouched"


def test_commands_stay_inside_the_configured_box(env):
    from hsrlab.robots import hsr as H

    env.reset()
    act = torch.zeros((NUM_ENVS, 5), device=env.unwrapped.device)
    lo = torch.tensor([H.REACH_COMMAND_RANGES[f"pos_{a}"][0] for a in "xyz"],
                      device=env.unwrapped.device)
    hi = torch.tensor([H.REACH_COMMAND_RANGES[f"pos_{a}"][1] for a in "xyz"],
                      device=env.unwrapped.device)
    for _ in range(60):
        env.step(act)
        cmd = env.unwrapped.command_manager.get_command("ee_pose")[:, :3]
        assert (cmd >= lo - 1e-4).all() and (cmd <= hi + 1e-4).all()


def test_grasp_tasks_are_registered(sim_app):
    import gymnasium as gym

    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    assert "HSR-Grasp-v0" in gym.registry
    assert "HSR-Grasp-Play-v0" in gym.registry
    cfg = load_cfg_from_registry("HSR-Grasp-v0", "rsl_rl_cfg_entry_point")
    assert cfg.experiment_name == "hsr_grasp"


def test_grasp_command_geometry_is_reachable(sim_app):
    """The table and object must sit inside the arm's MEASURED envelope.

    A task whose objects cannot be reached is unsolvable by construction, and
    the failure looks identical to an RL failure. The y check matters most: the
    arm mounts 0.078 m off the base centreline, so the reachable y band is
    [-0.063, +0.219] and is not centred on the robot.
    """
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

    x, y, _ = G.TABLE_CENTRE
    half_x, half_y = G.TABLE_SIZE[0] / 2, G.TABLE_SIZE[1] / 2
    # Object reset range, added on top of the table centre.
    for dx, dy in ((-0.10, -0.12), (0.10, 0.12)):
        ox, oy = x + dx, y + dy
        assert 0.012 <= ox <= 0.627, f"object x={ox:.3f} outside the measured envelope"
        assert -0.063 <= oy <= 0.219, f"object y={oy:.3f} outside the measured envelope"
        assert abs(dx) <= half_x and abs(dy) <= half_y, "object can start off the table"
    assert 0.043 <= G.LIFT_HEIGHT <= 1.418, "lift height outside the measured envelope"


def test_every_task_declares_its_observation_sets(sim_app):
    """`obs_groups` must be declared, not left for rsl-rl to guess.

    This test exists because the guess was wrong for the entire project and
    nothing caught it. rsl-rl 5.0.1 wants two observation SETS, `actor` and
    `critic`. Left unset, `rsl_rl.utils.resolve_obs_groups()` looks for
    environment groups with those literal names, does not find them (HSRLab
    publishes `policy` and `privileged`), and assigns `["policy"]` to both --
    emitting a warning that is invisible among Isaac Sim's startup output.

    Every run in logs/ recorded `obs_groups: {}` as a result, and the stored
    checkpoints prove the consequence: `critic_state_dict["mlp.0.weight"]` is
    (128, 22) on Reach and (256, 23) on Grasp, identical to the actor's input,
    where policy+privileged would be 32-D and 33-D.

    `test_observation_groups_are_split` asserts the environment PRODUCES the
    privileged group. It passed throughout. Nothing asserted that the learner
    CONSUMES it, so a group that was computed every step and thrown away looked
    exactly like a group that was being used.
    """
    import gymnasium as gym

    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    tasks = [t for t in gym.registry if t.startswith("HSR-")]
    assert tasks, "no HSR tasks registered"

    for task in tasks:
        spec = gym.registry[task]
        if "rsl_rl_cfg_entry_point" not in spec.kwargs:
            continue
        cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        groups = cfg.obs_groups
        assert isinstance(groups, dict) and groups, (
            f"{task}: obs_groups is {groups!r}. Declare it explicitly -- rsl-rl "
            "silently falls back to {'actor': ['policy'], 'critic': ['policy']} "
            "and the privileged group is computed and discarded."
        )
        for required in ("actor", "critic"):
            assert groups.get(required), f"{task}: obs_groups has no non-empty {required!r} set"

        # The named groups must actually exist on the environment, or the run
        # dies at construction rather than at import.
        env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        available = {
            name for name in vars(type(env_cfg.observations)) if not name.startswith("_")
        } | {name for name in vars(env_cfg.observations) if not name.startswith("_")}
        for group in {g for sets in groups.values() for g in sets}:
            assert group in available, (
                f"{task}: obs_groups names observation group {group!r}, which the "
                f"environment does not publish. Available: {sorted(available)}"
            )


def test_the_critic_receives_the_privileged_group(sim_app):
    """The shipped critic must see `privileged`; the shipped actor must not.

    The actor half is not a detail. It is the part that has to run on real HSR
    hardware, where `ee_pose` and `ee_position_error_vec` are not measurable, so
    widening its input would quietly make the benchmark undeployable.
    """
    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    for task in ("HSR-Reach-v0", "HSR-Reach-Play-v0"):
        cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        assert cfg.obs_groups["critic"] == ["policy", "privileged"], task
        assert cfg.obs_groups["actor"] == ["policy"], task


def test_the_diagnostic_variant_actually_differs(sim_app):
    """Each A/B's two arms must differ in the one field they claim to differ in.

    A diagnostic variant that silently resolves to the same configuration as its
    baseline is worse than no experiment: it produces two numbers that look like
    a comparison. That has already happened here -- an entropy-coefficient sweep
    ran three identical configurations because Hydra overrides were dropped (see
    scripts/_launcher.py).
    """
    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    base = load_cfg_from_registry("HSR-Reach-v0", "rsl_rl_cfg_entry_point")

    policy_only = load_cfg_from_registry(
        "HSR-Reach-PolicyOnlyCritic-v0", "rsl_rl_cfg_entry_point")
    assert "privileged" in base.obs_groups["critic"]
    assert "privileged" not in policy_only.obs_groups["critic"]
    assert policy_only.obs_groups["actor"] == base.obs_groups["actor"]

    # The shipped critic does not normalise; the superseded variant does. Both
    # keep the actor normalised, which is the field the A/B is NOT about.
    superseded = load_cfg_from_registry(
        "HSR-Reach-CriticObsNorm-v0", "rsl_rl_cfg_entry_point")
    assert base.critic.obs_normalization is False
    assert superseded.critic.obs_normalization is True
    assert base.actor.obs_normalization is True
    assert superseded.actor.obs_normalization is True
    assert superseded.algorithm.entropy_coef == base.algorithm.entropy_coef


def test_the_actor_keeps_its_normalisation(sim_app):
    """The deployable half of the network must stay normalised.

    The observation-normalisation fix is deliberately confined to the critic: the
    actor is what has to run on real HSR hardware, so changing it would mean
    re-validating the deployed artefact. The actor-only arm also measured worse
    than leaving both on, so there is nothing to gain by moving it.
    """
    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    for task in ("HSR-Reach-v0", "HSR-Reach-Play-v0"):
        cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        assert cfg.actor.obs_normalization is True, task
        assert cfg.critic.obs_normalization is False, task


def test_grasp_evaluator_scores_what_the_grasp_trainer_optimises(sim_app):
    """The evaluator's grasp criterion must be the trainer's, not its own copy.

    `GraspEpisodeCollector` carried literal defaults of 0.06 m / 0.09 m while the
    reward terms used GRASP_THRESHOLD 0.07 and GRASP_MAX_SPAN 0.105 -- the values
    internal file validate_grasp.py (not released) measured from a grasp that actually lifts the cube
    (the fingers stall at 0.085-0.087 m on a 5 cm object). A 0.09 m span bound is
    below that stall, so evaluation was scoring a criterion the trainer was not
    optimising, and in the direction that under-reports success.

    The repo already fixed this once for geometry, by having the collector import
    the reward's own `_pad_positions`. The thresholds were left behind. This test
    is what makes them stay together.
    """
    from hsrlab.evaluation.episode_stats import make_collector
    from hsrlab.tasks.manager_based.grasp.grasp_env_cfg import (
        GRASP_MAX_SPAN,
        GRASP_THRESHOLD,
        LIFT_HEIGHT,
    )

    c = make_collector("HSR-Grasp-Play-v0", num_envs=1, target_episodes=1, step_dt=1.0 / 60.0)
    assert c.grasp_threshold == GRASP_THRESHOLD
    assert c.max_span == GRASP_MAX_SPAN
    assert c.lift_height == LIFT_HEIGHT


def test_the_no_obs_norm_variant_actually_differs(sim_app):
    """The obs-normalisation A/B's two arms must differ in the one field they claim.

    Same reason as `test_the_diagnostic_variant_actually_differs`: a variant that
    silently resolves to its baseline produces two numbers that look like a
    comparison and are not one.
    """
    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    base = load_cfg_from_registry("HSR-Reach-v0", "rsl_rl_cfg_entry_point")
    variant = load_cfg_from_registry("HSR-Reach-NoObsNorm-v0", "rsl_rl_cfg_entry_point")

    assert base.actor.obs_normalization is True
    assert base.critic.obs_normalization is False
    assert variant.actor.obs_normalization is False
    assert variant.critic.obs_normalization is False

    # Everything the comparison is NOT about must be identical, including the
    # privileged critic -- this A/B sits on top of that fix, not beside it.
    assert variant.obs_groups == base.obs_groups
    assert variant.algorithm.entropy_coef == base.algorithm.entropy_coef
    assert variant.actor.hidden_dims == base.actor.hidden_dims
    assert variant.critic.hidden_dims == base.critic.hidden_dims


def test_every_variant_with_its_own_agent_cfg_has_a_play_counterpart(sim_app):
    """A trained variant must be loadable by the evaluator.

    `scripts/evaluate.py` and internal file diagnose_critic.py (not released) rebuild the runner from
    the TASK's registered agent config before loading a checkpoint. A variant that
    brings its own agent config can therefore differ in network shape from the
    shipped one, and evaluating its checkpoints against `HSR-Reach-Play-v0` dies in
    `load_state_dict`. That is not hypothetical: it was discovered only after nine
    600-iteration training runs had already finished.

    The rule is derived rather than listed, so a variant added later is covered
    without anyone remembering to update this test. A variant that REUSES the
    shipped agent config (`HSR-Reach-NoCurriculum-v0`,
    `HSR-Reach-NullSpaceAnchor-v0`) needs no counterpart: its networks are the
    shipped shape, and `HSR-Reach-Play-v0` loads them.
    """
    import gymnasium as gym

    import hsrlab  # noqa: F401

    ids = set(gym.registry)
    shipped = gym.registry["HSR-Reach-v0"].kwargs["rsl_rl_cfg_entry_point"]

    checked = 0
    for task in sorted(t for t in ids if t.startswith("HSR-Reach-") and "-Play-" not in t):
        entry = gym.registry[task].kwargs.get("rsl_rl_cfg_entry_point")
        if entry is None or entry == shipped:
            continue
        checked += 1
        play = task.replace("-v0", "-Play-v0")
        assert play in ids, (
            f"{task} brings its own agent config ({entry.split(':')[-1]}) but has no {play}. "
            "Its checkpoints cannot be evaluated: the evaluator rebuilds the runner from the "
            "task's agent config, and the shipped Play task would build differently-shaped "
            "networks."
        )
        assert gym.registry[play].kwargs["rsl_rl_cfg_entry_point"] == entry, (
            f"{play} must resolve to the same agent config as {task}, or it builds a "
            "different network than the one that was trained"
        )
    assert checked >= 2, "expected at least the two obs-normalisation variants"


def test_the_null_space_anchor_variant_adds_exactly_one_term(sim_app):
    """The anchor variant must differ from the shipped task by one reward term.

    It exists to test whether the late unlearning starts as a random walk through
    a direction the reward barely constrains, so it has to be that change and
    nothing else -- and it has to act on `wrist_roll_joint` specifically, which is
    the joint with the weakest lever on end-effector position (a 12 mm radius
    circle, and no z at all).
    """
    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab  # noqa: F401

    base = load_cfg_from_registry("HSR-Reach-v0", "env_cfg_entry_point")
    variant = load_cfg_from_registry("HSR-Reach-NullSpaceAnchor-v0", "env_cfg_entry_point")

    def terms(cfg):
        return {n for n in vars(cfg.rewards) if not n.startswith("_")
                and getattr(cfg.rewards, n) is not None}

    added = terms(variant) - terms(base)
    assert added == {"wrist_roll_anchor"}, f"expected one added term, got {added}"
    assert terms(base) - terms(variant) == set(), "the variant must not remove a term"

    term = variant.rewards.wrist_roll_anchor
    assert term.weight < 0, "an anchor is a penalty"
    assert term.params["asset_cfg"].joint_names == ["wrist_roll_joint"]
