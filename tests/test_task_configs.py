# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Config-level tests that need no simulator: import safety, registration, agent and task invariants.

Run in the Isaac Lab interpreter (``./hsrlab.sh -p -m pytest``) but never start
the app. That is the point of the first test: task configs are imported by the
trainer BEFORE ``SimulationApp`` exists.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "source", "hsrlab")
sys.path.insert(0, SRC)

TASK_CFG_MODULES = [
    "hsrlab.tasks.manager_based.reach.reach_env_cfg",
    "hsrlab.tasks.manager_based.grasp.grasp_env_cfg",
    "hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg",
    "hsrlab.tasks.manager_based.navigation.navigation_env_cfg",
    "hsrlab.tasks.manager_based.mobile_pickplace.mobile_pickplace_env_cfg",
]


def test_task_configs_import_without_pxr():
    """Importing HSRLab and every task config must not load USD bindings.

    The trainer registers external tasks before it launches the app. A config
    that imports ``pxr`` then -- here via ``@sim_utils.clone`` at module level in
    hsrlab.robots.hsr -- aborts the trainer with ``free(): invalid pointer``
    before the first iteration. Scripted validation cannot catch it, because it
    launches the app first. Run in a fresh interpreter so nothing this test
    process already imported can hide it.
    """
    code = textwrap.dedent(f"""
        import importlib, sys
        sys.path.insert(0, {SRC!r})
        import hsrlab
        for m in {TASK_CFG_MODULES!r}:
            importlib.import_module(m)
        bad = sorted(k for k in sys.modules if k == "pxr" or k.startswith("pxr."))
        print("PXR:" + ",".join(bad[:5]))
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("PXR:")]
    assert lines, f"import probe did not complete:\n{out.stdout[-2000:]}\n{out.stderr[-2000:]}"
    assert lines[-1] == "PXR:", f"pxr imported before app launch: {lines[-1]}"


def _registry():
    import gymnasium as gym

    import hsrlab  # noqa: F401

    return gym.registry


def test_pickplace_tasks_registered_with_play_and_demo():
    reg = _registry()
    for tid in ("HSR-PickPlace-v0", "HSR-PickPlace-Play-v0", "HSR-PickPlace-Demo-v0"):
        assert tid in reg


def test_grasp_stabilisation_arms_have_play_counterparts():
    reg = _registry()
    for arm in ("G1", "G2", "G3", "G4", "G5", "G6"):
        assert f"HSR-Grasp-{arm}-v0" in reg and f"HSR-Grasp-{arm}-Play-v0" in reg
        assert reg[f"HSR-Grasp-{arm}-v0"].kwargs["rsl_rl_cfg_entry_point"] == \
            reg[f"HSR-Grasp-{arm}-Play-v0"].kwargs["rsl_rl_cfg_entry_point"]


def test_pickplace_agent_uses_privileged_unnormalised_critic_from_day_one():
    from hsrlab.tasks.manager_based.pickplace.agents.rsl_rl_ppo_cfg import HSRPickPlacePPORunnerCfg

    cfg = HSRPickPlacePPORunnerCfg()
    assert cfg.obs_groups["actor"] == ["policy"]
    assert cfg.obs_groups["critic"] == ["policy", "privileged"]
    assert cfg.critic.obs_normalization is False
    assert cfg.actor.obs_normalization is True


def test_pickplace_marker_tolerance_matches_success_detector():
    """The drawn target disc must be exactly what the tracker accepts (cf. the Reach wrist marker)."""
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    cmd = P.CommandsCfg().place_target
    assert cmd.tolerance == P.PICKPLACE_CRITERIA["place_xy_tolerance"]
    assert cmd.z == P.PICKPLACE_CRITERIA["rest_z"]
    assert cmd.x_range == P.PICK_REGION["x"] and cmd.y_range == P.PICK_REGION["y"]


def test_pickplace_grasp_thresholds_are_graspss_own():
    """PickPlace's secure-grasp geometry is imported from Grasp, never restated (the 0.06/0.09 lesson)."""
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    assert P.PICKPLACE_CRITERIA["grasp_threshold"] == G.GRASP_THRESHOLD
    assert P.PICKPLACE_CRITERIA["grasp_max_span"] == G.GRASP_MAX_SPAN


def test_pickplace_success_does_not_terminate_training_episodes():
    """See PickPlace TerminationsCfg: a success termination made holding pay more than placing."""
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    assert not hasattr(P.TerminationsCfg(), "success")


def test_pickplace_base_is_held_and_published_tasks_are_not_changed():
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    pp = P.HSRPickPlaceEnvCfg()
    assert pp.scene.robot.actuators["base"].stiffness == P.BASE_HOLD_STIFFNESS
    assert G.HSRGraspEnvCfg().scene.robot.actuators["base"].stiffness == 0.0
    assert pp.scene.robot.spawn.contact_report_bodies == ["hand_l_distal_link", "hand_r_distal_link"]
    assert not hasattr(G.HSRGraspEnvCfg().scene.robot.spawn, "contact_report_bodies")


def test_navigation_and_mobile_tasks_registered():
    reg = _registry()
    for tid in ("HSR-Navigation-v0", "HSR-Navigation-Play-v0", "HSR-MobilePickPlace-v0", "HSR-MobilePickPlace-Play-v0"):
        assert tid in reg


def test_every_new_task_agent_uses_privileged_critic():
    from hsrlab.tasks.manager_based.mobile_pickplace.agents.rsl_rl_ppo_cfg import HSRMobilePickPlacePPORunnerCfg
    from hsrlab.tasks.manager_based.navigation.agents.rsl_rl_ppo_cfg import HSRNavigationPPORunnerCfg

    for cls in (HSRNavigationPPORunnerCfg, HSRMobilePickPlacePPORunnerCfg):
        cfg = cls()
        assert cfg.obs_groups == {"actor": ["policy"], "critic": ["policy", "privileged"]}


def test_mobile_task_reuses_pickplace_criteria_and_regions():
    """The mobile task must place under exactly PickPlace's detector, with the dexterous box as its base-frame goal."""
    from hsrlab.tasks.manager_based.mobile_pickplace import mobile_pickplace_env_cfg as M
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    cfg = M.HSRMobilePickPlaceEnvCfg()
    assert cfg.pickplace_criteria == P.PICKPLACE_CRITERIA
    assert cfg.mobile["dexterous_x"] == P.PICK_REGION["x"] and cfg.mobile["dexterous_y"] == P.PICK_REGION["y"]
    assert cfg.actions.base_velocity.hold_position is True
    half = (M.OBJECT_STRIP["x"][1] - M.OBJECT_STRIP["x"][0]) / 2
    assert cfg.events.reset_object.params["pose_range"]["x"] == (-half, half)
    assert not hasattr(cfg.terminations, "success")


def test_navigation_headings_stay_inside_the_base_yaw_joint_limit():
    from hsrlab.tasks.manager_based.navigation import navigation_env_cfg as N

    cfg = N.HSRNavigationEnvCfg()
    lo, hi = cfg.commands.nav_goal.yaw_range
    assert -1.5709 <= lo and hi <= 1.5709
    ylo, yhi = cfg.events.reset_base.params["yaw_range"]
    assert -1.5709 <= ylo and yhi <= 1.5709


def test_pickplace_family_uses_grasp_gate_smoothing():
    """PickPlace and MobilePickPlace inherit the Grasp gate winner's action-rate scheme (G5), not G1's."""
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G
    from hsrlab.tasks.manager_based.mobile_pickplace import mobile_pickplace_env_cfg as M
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    g5 = G.HSRGraspSmoothLateEnvCfg()
    for cfg in (P.HSRPickPlaceEnvCfg(), M.HSRMobilePickPlaceEnvCfg()):
        assert cfg.rewards.action_rate.weight == g5.rewards.action_rate.weight == G.ACTION_RATE_WEIGHT
        assert cfg.curriculum.action_rate.params == g5.curriculum.action_rate.params


def test_pickplace_grasped_reward_needs_something_between_the_fingers():
    """An empty closed hand (0.029-0.05 m span) must not earn `grasped`; a stall on the cube (0.085 m) must."""
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    lo = P.PICKPLACE_CRITERIA["grasp_min_span"]
    assert 0.05 < lo < 0.085 < P.PICKPLACE_CRITERIA["grasp_max_span"]
    assert lo < G.OBJECT_SIZE + 0.03


def test_release_stop_freeze_depends_on_gripper_term_being_declared_last():
    """The arm freeze after a one-way release works only because the gripper term applies AFTER the arm term.

    `LatchedOpenBinaryJointPositionAction.apply_actions` rewrites the frozen joints' position targets, so an
    ActionsCfg that declared another joint term after `gripper_action` would silently disable the freeze: the arm
    would move again after releasing and knock the placed object off the target (measured effect, 1/16 successes
    against 15/16 from placed starts). Nothing else in the codebase enforces the order.
    """
    from isaaclab_tasks.utils import parse_env_cfg

    for tid in ("HSR-PickPlace-DGCN-ReleaseStop-v0", "HSR-PickPlace-DGCN-ReleaseStopRC30-v0"):
        cfg = parse_env_cfg(tid, device="cpu", num_envs=1)
        terms = [n for n in vars(cfg.actions) if not n.startswith("_") and getattr(cfg.actions, n) is not None]
        assert terms[-1] == "gripper_action", f"{tid}: gripper_action must be declared last, got {terms}"
        assert cfg.actions.gripper_action.freeze_joint_names, f"{tid}: the freeze is not configured"


def test_discrete_gripper_is_the_last_action_dimension():
    """`scripts/evaluate.py --stochastic_gripper` and the Bernoulli distribution both address the gripper as
    `actions[..., -1]`. If the gripper stopped being the last dimension, sampling would drive an arm joint."""
    from hsrlab.tasks.manager_based.pickplace.agents.rsl_rl_ppo_cfg import (
        HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg,
    )
    from isaaclab_tasks.utils import parse_env_cfg

    cfg = parse_env_cfg("HSR-PickPlace-DGCN-ReleaseStop-v0", device="cpu", num_envs=1)
    terms = [n for n in vars(cfg.actions) if not n.startswith("_") and getattr(cfg.actions, n) is not None]
    assert terms[-1] == "gripper_action"
    # The distribution splits mean (arm) from the gripper logit at the last output; the agent must agree with it.
    agent = HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg()
    assert agent.actor.distribution_cfg.class_name.endswith("GaussianBernoulliDistribution")


def test_evaluation_refuses_release_curriculum_tasks():
    """A placed-start curriculum must never score a benchmark number: those episodes start with the object on the
    target and the pick-and-carry stages pre-latched, and succeed ~0.97. `curriculum = None` does not remove it."""
    src = open(os.path.join(os.path.dirname(__file__), "..", "scripts", "evaluate.py")).read()
    assert 'getattr(env_cfg.events, "release_start", None)' in src
    assert "Refusing to evaluate a release-curriculum task" in src


def test_deployable_gate_actually_reaches_the_gripper_term():
    """A task named FullyDeployable must not be silently gated on the privileged detector.

    This is the failure the code cannot otherwise expose. `_deployable_grasp_gate` writes one
    attribute; the first version wrote `actions.gripper` where this config calls the term
    `gripper_action`, and jobs 445-447 died in 60 s. The dangerous variant is not that crash -- it is a
    later rename leaving the write silently ineffective, which would train and evaluate perfectly well
    while measuring the privileged gate under a deployable name.

    Asserting the resulting VALUE, not that the helper ran, is the whole point.
    """
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    for name in ("HSRPickPlaceFullyDeployableEnvCfg", "HSRPickPlaceFullyDeployableEnvCfg_PLAY"):
        cfg = getattr(P, name)()
        term = getattr(cfg.actions, "gripper_action", None)
        assert term is not None, f"{name}: no gripper_action term to gate"
        assert term.grasp_gate == "proprioceptive", (
            f"{name}: grasp_gate is {term.grasp_gate!r}, so the release is NOT gated on a detector a "
            f"real HSR can compute"
        )

    # And the configurations it is built on must stay privileged, or the comparison they anchor is void.
    for name in ("HSRPickPlaceDeployableStagedEnvCfg", "HSRPickPlaceDeployableEnvCfg",
                 "HSRPickPlaceFreeGraspEMAEnvCfg"):
        cfg = getattr(P, name)()
        assert cfg.actions.gripper_action.grasp_gate == "privileged", (
            f"{name} must keep the privileged gate: every published PickPlace number was measured "
            f"with it"
        )


def test_grasp_gate_rejects_an_unknown_mode():
    """An unrecognised gate must raise, not fall back to privileged.

    A typo that silently selects the privileged detector is the same silent-success failure as above,
    reached by a different route.
    """
    import torch

    from hsrlab.mdp.actions import LatchedOpenBinaryJointPositionAction

    class _Cfg:
        grasp_gate = "propriocpetive"  # deliberate typo

    class _T:
        secure_grasp = torch.zeros(1, dtype=torch.bool)
        secure_grasp_proprioceptive = torch.ones(1, dtype=torch.bool)
        secure_grasp_deployable = torch.zeros(1, dtype=torch.bool)

    stub = object.__new__(LatchedOpenBinaryJointPositionAction)
    stub.cfg = _Cfg()
    try:
        stub._grasp_flag(_T())
    except ValueError as exc:
        assert "propriocpetive" in str(exc)
    else:
        raise AssertionError("an unknown grasp_gate silently fell back instead of raising")


def test_asset_stem_is_keyed_on_the_robot_model():
    """A different robot must not resolve to V1's asset directory.

    The stem used to be the literal ``f"hsrb4s_hsrlab_{tag}"`` with no robot parameter, so building
    an HSR-C asset -- which `the lab hardware record` establishes is the deployment target, N22 --
    would have overwritten the frozen MobilePickPlace V1 asset under a filename claiming HSR-B.
    """
    from hsrlab.assets.hsr_usd import KNOWN_ROBOT_MODELS, default_usd_path, usd_filename

    v1 = dict(use_real_base_mass=True, fix_inertias=True, add_planar_base=True,
              merge_fixed_joints=True)

    # V1's stem is unchanged by adding the key. test_v1_frozen.py pins this too; it is repeated
    # here because this is the test that would fail if the default were ever changed.
    assert usd_filename(**v1) == "hsrb4s_hsrlab_mipj"
    assert usd_filename(**v1, robot="hsrb4s") == "hsrb4s_hsrlab_mipj"

    # A different robot gets a different directory, which is the entire point.
    assert usd_filename(**v1, robot="hsrc1s") != usd_filename(**v1, robot="hsrb4s")
    assert usd_filename(**v1, robot="hsrc1s").startswith("hsrc1s_")
    assert default_usd_path(robot="hsrc1s") != default_usd_path()

    assert "hsrc1s" in KNOWN_ROBOT_MODELS, "HSR-C must stay nameable; see N22"


def test_unknown_robot_raises_instead_of_falling_back_to_hsrb4s():
    """A typo must not silently resolve to the frozen V1 stem.

    Falling back is the dangerous direction: ``robot="hsrb4S"`` quietly producing V1's path is how
    the asset gets overwritten. Mirrors ``test_grasp_gate_rejects_an_unknown_mode``.
    """
    import pytest

    from hsrlab.assets.hsr_usd import usd_filename

    v1 = dict(use_real_base_mass=True, fix_inertias=True, add_planar_base=True,
              merge_fixed_joints=True)
    for bad in ("hsrb4S", "hsrb", "hsrc", "", "hsrb4s_hsrlab"):
        with pytest.raises(ValueError, match="robot must be one of"):
            usd_filename(**v1, robot=bad)


def test_converter_rejects_a_robot_that_disagrees_with_the_urdf_name():
    """The output directory comes from the URDF's basename, so the two must agree.

    Also pins that ``usd_stem`` is gone: it was declared and documented but never read, so passing
    it looked like it redirected the output and did nothing.
    """
    import inspect

    import pytest

    from hsrlab.assets import hsr_usd

    params = inspect.signature(hsr_usd.convert_hsr_urdf_to_usd).parameters
    assert "usd_stem" not in params, "dead parameter that appeared to control the output path"
    assert "robot" in params

    # Fails before Isaac Lab is imported, so this runs without Kit.
    with pytest.raises(ValueError, match="not a hsrc1s stem"):
        hsr_usd.convert_hsr_urdf_to_usd("/tmp/hsrb4s_hsrlab_mipj.urdf", robot="hsrc1s")
    with pytest.raises(ValueError, match="robot must be one of"):
        hsr_usd.convert_hsr_urdf_to_usd("/tmp/hsrb4s_hsrlab_mipj.urdf", robot="nope")


def test_each_robot_gets_its_own_converter_cache_directory():
    """Isaac Lab's converter cache is per-``usd_dir``, so the robots must not share one.

    ``AssetConverterBase`` writes ``.asset_hash`` and ``config.yaml`` to ``usd_dir`` itself, not
    to the per-stem subdirectory the USD lands in, and reconverts on a mismatch. With one shared
    directory, building hsrc1s rewrites that cache and the next hsrb4s build reconverts V1's asset
    in place -- the asset ``configs/frozen_baselines.yaml`` now pins by sha256. The ``robot`` key
    in ``usd_filename`` isolates the stem, which is one layer above this.
    """
    import os

    from hsrlab.assets.hsr_usd import (
        GENERATED_DIR,
        default_usd_path,
        generated_dir_for,
    )

    # hsrb4s stays at the root so V1's pinned path is untouched.
    assert generated_dir_for("hsrb4s") == GENERATED_DIR
    assert generated_dir_for() == GENERATED_DIR
    assert default_usd_path().endswith(
        os.path.join("generated", "hsrb4s_hsrlab_mipj", "hsrb4s_hsrlab_mipj.usda")
    )
    assert os.path.join("generated", "hsrb4s", "") not in default_usd_path()

    # Any other robot is isolated, so it cannot touch V1's cache slot.
    assert generated_dir_for("hsrc1s") == os.path.join(GENERATED_DIR, "hsrc1s")
    assert generated_dir_for("hsrc1s") != generated_dir_for("hsrb4s")
    assert os.path.join("generated", "hsrc1s", "hsrc1s_hsrlab_mipj") in default_usd_path(
        robot="hsrc1s"
    )


def test_the_v1_asset_hash_is_actually_recorded():
    """The drift guard must not be inert.

    ``tests/test_v1_frozen.py::test_v1_asset_hash_matches_the_frozen_record`` SKIPS when no hash
    is recorded, which is how the strongest guard in the repo sat disabled from 2026-09-29 to
    2026-10-09. This test fails rather than skips, so the absence is visible.
    """
    import os

    import yaml

    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(repo, "configs", "frozen_baselines.yaml")) as f:
        frozen = yaml.safe_load(f) or {}

    recorded = (frozen.get("mobile_pickplace_v1") or {}).get("asset_sha256")
    assert recorded, "V1's asset_sha256 is unrecorded, so the drift guard silently skips"
    assert len(recorded) == 64 and all(c in "0123456789abcdef" for c in recorded)

    # Every entry states its plant: a success rate is a property of policy AND plant.
    for name, entry in frozen.items():
        assert entry.get("plant"), f"frozen_baselines entry {name!r} does not state its plant"


# ------------------------------------------------------------------------------------------
# The control-rate 2x2 (internal note sim_to_real_critical_path 0h)
# ------------------------------------------------------------------------------------------


def test_the_30hz_arms_score_the_same_task_in_seconds_as_the_60hz_arms():
    """The 30 Hz arms must differ from the 60 Hz arms in the control rate and NOTHING ELSE.

    This is the guard the control-rate experiment depends on. Four of PickPlace's quantities are
    specified in **steps**, not seconds -- ``secure_steps``, ``stable_steps``,
    ``open_hold_steps`` and the episode length -- so halving the control rate without converting
    them changes the task. Left alone, ``stable_steps`` would make the success detector demand a
    1.0 s rest instead of 0.5 s, the 30 Hz arms would be scored on a stricter task, and the loss
    would be misread as the control rate rather than as the detector.

    ``use_30hz`` converts them and asserts its inputs, so this test is the second line: it checks
    the OUTPUT in milliseconds rather than the conversion arithmetic, which means it still fails
    if someone changes a constant and the assertion inside ``use_30hz`` at the same time.
    """
    from hsrlab.tasks.manager_based.pickplace import hsrc_variants as V

    import math

    from hsrlab.mdp.pickplace import SPAN_STALL_EPS

    def timings(cfg):
        step_dt = cfg.sim.dt * cfg.decimation
        gripper = cfg.actions.gripper_action
        arm = cfg.actions.arm_action
        inner = getattr(arm, "wrapped", arm)   # the latency arms wrap the EMA term
        eps = cfg.pickplace_criteria.get("span_stall_eps", SPAN_STALL_EPS)
        return {
            "rate_hz": round(1.0 / step_dt, 6),
            "secure_s": round(cfg.pickplace_criteria["secure_steps"] * step_dt, 9),
            "stable_s": round(cfg.pickplace_criteria["stable_steps"] * step_dt, 9),
            "open_hold_s": round(gripper.open_hold_steps * step_dt, 9),
            "episode_s": cfg.episode_length_s,
            # The arm filter's TIME CONSTANT, not its coefficient. alpha is per control step, so
            # an unconverted alpha doubles tau at 30 Hz -- on the interface this project's records
            # call its biggest lever. This is what cost the first launch's 18 runs.
            "ema_tau_s": round(-step_dt / math.log(1.0 - inner.alpha), 9),
            # The settled-grip threshold as a span SPEED, not per step (N23).
            "span_stall_mm_s": round(eps / step_dt * 1000.0, 6),
            # The action-rate penalty in physical terms: w * |da|^2 * dt against a per-second
            # penalty on |da/dt|^2 means w scales as 1/dt^2.
            "action_rate_phys": round(cfg.rewards.action_rate.weight * step_dt**2, 12),
            "action_rate_late_phys": round(
                cfg.curriculum.action_rate.params["weight"] * step_dt**2, 12),
        }

    sixty = timings(V.HSRPickPlaceFullyDeployableHSRCEnvCfg())
    thirty = timings(V.HSRPickPlaceFullyDeployableHSRC30HzEnvCfg())
    assert sixty["rate_hz"] == 60.0, sixty
    assert thirty["rate_hz"] == 30.0, thirty
    for key in ("secure_s", "stable_s", "open_hold_s", "episode_s", "ema_tau_s",
                "span_stall_mm_s", "action_rate_phys", "action_rate_late_phys"):
        assert sixty[key] == thirty[key], (
            f"{key} differs between the 60 Hz and 30 Hz arms: {sixty[key]} vs {thirty[key]}. "
            "The control-rate comparison is only valid if the task is identical in SECONDS; fix "
            "the conversion in hsrc_variants.use_30hz, do not relax this test."
        )
    # Every cell of the 2x2 must agree, PLAY configs included -- the PLAY ones are what the
    # evaluation runs, so a conversion that reached only the training configs would be invisible
    # until the numbers were already published.
    for name in ("HSRPickPlaceFullyDeployableHSRC30HzEnvCfg_PLAY",
                 "HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg",
                 "HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg_PLAY"):
        assert timings(getattr(V, name)()) == thirty, name


def test_the_30hz_delay_brackets_the_same_wall_clock_delay_as_the_60hz_one():
    """Both latency arms must model the SAME measured 29-57 ms, in their own step units.

    The whole question is whether the latency cost is the delay or its step count, so if the two
    arms bracketed different millisecond ranges the comparison would answer nothing.
    ``hardware_facts.md`` 9.1/10.6: ~29 ms at the actuator, ~57 ms at the body.
    """
    from hsrlab.tasks.manager_based.pickplace import hsrc_variants as V

    def delay_ms(cfg):
        step_ms = cfg.sim.dt * cfg.decimation * 1000.0
        lo, hi = cfg.actions.arm_action.delay_steps
        return lo * step_ms, hi * step_ms

    lo60, hi60 = delay_ms(V.HSRPickPlaceFullyDeployableHSRCLatencyEnvCfg())
    lo30, hi30 = delay_ms(V.HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg())
    # (2, 4) at 60 Hz is 33.3-66.7 ms; (1, 2) at 30 Hz is 33.3-66.7 ms. Identical by construction,
    # which is the point: same wall-clock delay, half the steps.
    assert (lo60, hi60) == (lo30, hi30), (
        f"the two latency arms model different delays: 60 Hz {lo60:.1f}-{hi60:.1f} ms vs "
        f"30 Hz {lo30:.1f}-{hi30:.1f} ms. They must bracket the same measurement."
    )
    # The bracket must cover the 57 ms body onset. Note it does NOT reach the 29 ms actuator
    # onset: one step at 30 Hz is already 33.3 ms, so the integer grid cannot represent 29 ms at
    # either rate. That is a stated limitation of both committed latency arms, asserted here so it
    # stays visible rather than being quietly assumed away.
    assert hi60 >= 57.0, f"the upper bound {hi60:.1f} ms must cover the 57 ms body onset"
    assert lo60 > 29.0, (
        "if the lower bound now reaches the 29 ms actuator onset, the published arms changed and "
        "this comment is stale"
    )


def test_the_60hz_arms_are_unchanged_by_the_30hz_ones_existing():
    """Building the 30 Hz configs must not mutate the module constants the 60 Hz arms share.

    ``use_30hz`` mutates ``pickplace_criteria``, which the parent builds by copying
    ``PICKPLACE_CRITERIA``. If that copy were ever dropped, converting one config would silently
    convert every PickPlace task in the process -- including the published ones.
    """
    from hsrlab.tasks.manager_based.pickplace import hsrc_variants as V
    from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

    V.HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg()
    assert P.PICKPLACE_CRITERIA["secure_steps"] == 10
    assert P.PICKPLACE_CRITERIA["stable_steps"] == 30
    assert P.GRIPPER_OPEN_HOLD_STEPS == 30
    after = V.HSRPickPlaceFullyDeployableHSRCLatencyEnvCfg()
    assert after.decimation == 2
    assert after.pickplace_criteria["secure_steps"] == 10
    assert after.pickplace_criteria["stable_steps"] == 30
    assert after.actions.gripper_action.open_hold_steps == 30
    assert tuple(after.actions.arm_action.delay_steps) == (2, 4)


def test_the_30hz_agent_discounts_over_the_same_physical_horizon():
    """`gamma` and `lam` are per control step, so an unconverted gamma doubles the horizon at 30 Hz.

    This is the confound that pointed the OTHER way from all the rest, and it is the reason the
    first launch of the 2x2 was discarded rather than reported with caveats: this project's own
    analysis names the discount "the dominant speed incentive" and the reason the policy is "hasty
    by construction", so a 2x2 that let the horizon double alongside the rate would mostly have
    measured the horizon.
    """
    from isaaclab_tasks.utils import load_cfg_from_registry

    import hsrlab.tasks  # noqa: F401
    from isaaclab_tasks.utils import parse_env_cfg

    def horizon_s(task_id):
        env = parse_env_cfg(task_id, device="cpu", num_envs=2)
        agent = load_cfg_from_registry(task_id, "rsl_rl_cfg_entry_point")
        step_dt = env.sim.dt * env.decimation
        return (
            round(step_dt / (1.0 - agent.algorithm.gamma), 3),
            round(step_dt / (1.0 - agent.algorithm.gamma * agent.algorithm.lam), 4),
            agent.num_steps_per_env,
        )

    sixty = horizon_s("HSR-PickPlace-FullyDeployable-HSRC-v0")
    for task_id in ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-v0",
                    "HSR-PickPlace-FullyDeployable-HSRC-30Hz-Latency-v0"):
        thirty = horizon_s(task_id)
        assert abs(thirty[0] - sixty[0]) <= 0.01, (
            f"{task_id}: discount horizon {thirty[0]} s against the 60 Hz arm's {sixty[0]} s. "
            "gamma is per control step; convert it as gamma**2, do not relax this test."
        )
        assert abs(thirty[1] - sixty[1]) <= 0.01, (
            f"{task_id}: GAE horizon {thirty[1]} s against {sixty[1]} s; convert lam as lam**2."
        )
        # Sample budget is the thing that must NOT be converted: both rates get the same number
        # of policy samples per update, which is the right control for an RL comparison.
        assert thirty[2] == sixty[2], f"{task_id}: num_steps_per_env moved, {thirty[2]} vs {sixty[2]}"


def test_the_scripted_controller_picks_hsr_bs_own_body_and_grasp_point():
    """The HSR-B path through `ScriptedPickPlace` must be unchanged by the HSR-C port.

    `ScriptedPickPlace` used to read its Jacobian body from `hsr.EE_PARENT_BODY` and its controlled
    point from `GRASP_POINT_PALM`. Both are now resolved -- the body from the scene's own
    `ee_frame`, the grasp point from a lookup keyed by that body -- so that HSR-C, which merges
    `wrist_roll_link` away, can run the scripted reference at all.

    That refactor is only safe if HSR-B resolves to exactly what the constants said. There is no
    stored bit-exact baseline for this task and protocol to diff against, so the equivalence is
    asserted here instead of argued: same body name, and the *same list object* for the grasp
    point, which is stronger than equal values.
    """
    from isaaclab_tasks.utils import parse_env_cfg

    import hsrlab.tasks  # noqa: F401
    from hsrlab.robots import hsr as H
    from hsrlab.robots import hsr_c as C
    from hsrlab.validation.scripted_pickplace import (
        GRASP_POINT_PALM,
        GRASP_POINT_PALM_BY_EE_BODY,
        GRASP_POINT_PALM_HSRC,
        _ee_parent_body_from_scene,
    )

    class _Env:
        def __init__(self, cfg):
            self.cfg = cfg

    b = _ee_parent_body_from_scene(_Env(parse_env_cfg(
        "HSR-PickPlace-FullyDeployable-Play-v0", device="cpu", num_envs=2)))
    assert b == H.EE_PARENT_BODY == "wrist_roll_link", (
        f"HSR-B's ee_frame now hangs off {b!r}, not {H.EE_PARENT_BODY!r}. Every published scripted "
        "number was produced with the latter; do not relax this test."
    )
    # Identity, not equality: the HSR-B path must reach the very same constant.
    assert GRASP_POINT_PALM_BY_EE_BODY[b] is GRASP_POINT_PALM

    c = _ee_parent_body_from_scene(_Env(parse_env_cfg(
        "HSR-PickPlace-FullyDeployable-HSRC-Play-v0", device="cpu", num_envs=2)))
    assert c == C.EE_PARENT_BODY == "wrist_ft_sensor_mount_link", c
    assert GRASP_POINT_PALM_BY_EE_BODY[c] is GRASP_POINT_PALM_HSRC
    assert c != b, "the two plants must resolve to different bodies, or the port did nothing"

    # The derived HSR-C grasp point, pinned against the two sources it came from: the x component
    # is each URDF's hand_l_proximal_joint x, and the z shift is +1.0 mm on both sources.
    assert GRASP_POINT_PALM_HSRC == [-0.031, 0.0, 0.046], GRASP_POINT_PALM_HSRC
    assert round(GRASP_POINT_PALM_HSRC[2] - GRASP_POINT_PALM[2], 6) == 0.001


def test_surface_friction_is_off_by_default_and_complete_when_on():
    """The published plant must bind no physics material; the friction variant must bind the map.

    Every published PickPlace number was measured on an asset that carries **no** physics material
    at all — verified in the converted USD, where `staticFriction` and `PhysicsMaterial` each
    appear zero times across the root layer and all four payloads. So `surface_friction` defaulting
    to `None` is load-bearing, not a convenience.

    This is a config-level guard only: it cannot see the live stage, so it checks that the default
    path carries no map and the variant carries the full one. The stage-level check — that all 21
    colliders resolve to the right material, including the four instanced finger meshes — needs a
    running app and lives in `scripts/measure_grasp_point.py`'s sibling verification.
    """
    from isaaclab_tasks.utils import parse_env_cfg

    import hsrlab.tasks  # noqa: F401
    from hsrlab.robots import hsr as H

    published = parse_env_cfg("HSR-PickPlace-Play-v0", device="cpu", num_envs=2)
    assert getattr(published.scene.robot.spawn, "surface_friction", None) is None, (
        "the published PickPlace plant must spawn with no physics material. Binding one changes "
        "every contact in the task; use a separate task id."
    )

    variant = parse_env_cfg("HSR-PickPlace-Friction-Play-v0", device="cpu", num_envs=2)
    got = variant.scene.robot.spawn.surface_friction
    assert got == H.URDF_SURFACE_FRICTION, f"friction variant map differs: {got}"

    # The values are the robot's own, so pin the three the URDFs actually specify. Both hsrb4s and
    # hsrc1s agree: 1.0 on every hand link and both drive wheels, 0.9 on the shell, 0.1 on the
    # passive caster rollers.
    assert set(H.URDF_SURFACE_FRICTION.values()) == {1.0, 0.9, 0.1}, H.URDF_SURFACE_FRICTION
    for body in ("hand_l_distal_link", "hand_r_distal_link",
                 "base_l_drive_wheel_link", "base_r_drive_wheel_link"):
        assert H.URDF_SURFACE_FRICTION[body] == 1.0, body
    for body in ("base_l_passive_wheel_z_link", "base_r_passive_wheel_z_link"):
        assert H.URDF_SURFACE_FRICTION[body] == 0.1, body
    assert H.URDF_SURFACE_FRICTION["base_link"] == 0.9

    # Bodies absent from the asset would raise at spawn, which is far too late to notice. The
    # listed names must all be ones that survive fixed-joint merging.
    merged_away = {"hand_palm_link", "hand_l_finger_tip_frame", "hand_r_finger_tip_frame",
                   "wrist_roll_link", "base_imu_frame", "base_range_sensor_link"}
    assert not (set(H.URDF_SURFACE_FRICTION) & merged_away), (
        "URDF_SURFACE_FRICTION lists a body that fixed-joint merging removes; its collision "
        "geometry is absorbed by the body that merged it, which carries its own value."
    )
