# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Policy-compatibility checker on SYNTHETIC inputs: checkpoint shape reading, env summaries,
structure / dynamics comparison and the verdict classification. Pure python (no simulator, no
torch) except the last tests, which read real local checkpoints/run dirs when present and skip
otherwise.
"""

from __future__ import annotations

import copy
import importlib
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(ROOT, "source", "hsrlab", "hsrlab", "audit")


def _load(name):
    if "_hsrlab_audit" not in sys.modules:
        pkg = types.ModuleType("_hsrlab_audit")
        pkg.__path__ = [AUDIT]
        sys.modules["_hsrlab_audit"] = pkg
    return importlib.import_module(f"_hsrlab_audit.{name}")


R = _load("rules")
C = _load("compat")

ARM = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
GRIP = ["hand_motor_joint", "hand_l_proximal_joint", "hand_r_proximal_joint", "hand_l_distal_joint", "hand_r_distal_joint"]
NOISE = {"func": "isaaclab.utils.noise.noise_model:uniform_noise", "operation": "add", "n_min": -0.01, "n_max": 0.01}


class _T:  # a tensor stand-in: only .shape is read
    def __init__(self, *shape):
        self.shape = shape


def _ckpt(obs=29, act=6, std=5, norm=True, layout="v3"):
    if layout == "v3":
        a = {"mlp.0.weight": _T(256, obs), "mlp.2.weight": _T(128, 256), "mlp.4.weight": _T(64, 128),
             "mlp.6.weight": _T(act, 64), "distribution.std_param": _T(std)}
        if norm:
            a["obs_normalizer._mean"] = _T(1, obs)
        return {"actor_state_dict": a, "critic_state_dict": {"mlp.0.weight": _T(256, 56)}, "iter": 2999}
    m = {"actor.0.weight": _T(256, obs), "actor.2.weight": _T(128, 256), "actor.4.weight": _T(act, 128),
         "critic.0.weight": _T(256, obs), "std": _T(act)}
    return {"model_state_dict": m, "iter": 10}


def _env(table=None, ema=True, delay=None, corruption=True, usd="/x/hsrb4s_hsrlab_mipj/hsrb4s_hsrlab_mipj.usda",
         dt=1 / 120, decimation=2, profile=None):
    arm = {"class_type": "isaaclab.envs.mdp.actions.joint_actions_to_limits:"
                         + ("EMAJointPositionToLimitsAction" if ema else "JointPositionToLimitsAction"),
           "joint_names": list(ARM), "alpha": 0.3 if ema else None, "scale": 1.0}
    if delay:
        arm = {"class_type": "hsrlab.mdp.actions:DelayedAction", "wrapped": arm, "delay_steps": delay, "joint_names": None}
    jt = lambda f: {"func": f"isaaclab.envs.mdp.observations:{f}", "params": {"asset_cfg": {"joint_names": list(ARM)}},  # noqa: E731
                    "noise": dict(NOISE)}
    d = {
        "sim": {"dt": dt}, "decimation": decimation, "episode_length_s": 24.0,
        "scene": {"robot": {"spawn": {"usd_path": usd}, "actuators": {
            "arm": {"joint_names_expr": list(ARM), "stiffness": 1e4, "damping": 4.5e3, "effort_limit_sim": 1.5e3,
                    "velocity_limit_sim": table, "armature": None},
            "base": {"joint_names_expr": ["odom_.*"], "stiffness": 1e6, "damping": 1e4, "effort_limit_sim": 2e3,
                     "velocity_limit_sim": None, "armature": None}}}},
        "actions": {"arm_action": arm,
                    "gripper_action": {"class_type": "hsrlab.mdp.actions:LatchedOpenBinaryJointPositionAction",
                                       "joint_names": list(GRIP)}},
        "observations": {"policy": {
            "enable_corruption": corruption,
            "joint_pos": jt("joint_pos_rel"), "joint_vel": jt("joint_vel_rel"),
            "object_position": {"func": "hsrlab.mdp.observations:object_position_b", "noise": dict(NOISE)},
            "object_ee_offset": {"func": "hsrlab.mdp.observations:object_ee_offset", "noise": dict(NOISE)},
            "fingertip_span": {"func": "hsrlab.mdp.observations:fingertip_span", "noise": None},
            "target_position": {"func": "hsrlab.mdp.observations:target_position_b", "noise": None},
            "object_target_offset": {"func": "hsrlab.mdp.observations:object_target_offset", "noise": dict(NOISE)},
            "actions": {"func": "isaaclab.envs.mdp.observations:last_action", "noise": None}},
            "privileged": {"finger_forces": {"func": "hsrlab.mdp.observations:finger_object_forces"}}},
    }
    if profile:
        d["robot_profile"] = profile
    return d


V01_ASSET = {"arm_lift_joint": 11.459156, "arm_flex_joint": 68.75494, "arm_roll_joint": 114.59156,
             "wrist_flex_joint": 85.94367, "wrist_roll_joint": 85.94367}


def _verdict(train, target, ck=None, asset=V01_ASSET, norm=True):
    ck = ck or C.checkpoint_info(_ckpt())
    a, b = C.summarize_env(train), C.summarize_env(target)
    return C.verdict(C.compare_structure(ck, a, b, None, norm), C.compare_dynamics(a, b, asset, asset))


# --------------------------------------------------------------------------------- checkpoint
def test_checkpoint_info_rsl_rl_3_layout():
    info = C.checkpoint_info(_ckpt(obs=29, act=6, std=5))
    assert (info["actor_in"], info["actor_out"], info["std_dim"], info["actor_normalizer"]) == (29, 6, 5, True)
    assert info["critic_in"] == 56 and info["iter"] == 2999


def test_checkpoint_info_rsl_rl_2_layout():
    info = C.checkpoint_info(_ckpt(obs=23, act=6, layout="v2"))
    assert (info["actor_in"], info["actor_out"], info["actor_normalizer"]) == (23, 6, False)


def test_checkpoint_info_rejects_unknown_layouts():
    with pytest.raises(ValueError):
        C.checkpoint_info({"weights": {}})


# --------------------------------------------------------------------------------- summaries
def test_summary_static_dims_match_the_pickplace_network():
    s = C.summarize_env(_env())
    assert s["action_dim"] == 6 and s["actor_obs_dim"] == 29   # 5+5+3+3+1+3+3+6, as the real checkpoints
    assert s["plant"] == "hsrb4s" and s["control_hz"] == pytest.approx(60.0)


def test_summary_unwraps_delayed_actions():
    s = C.summarize_env(_env(delay=(1, 2)))
    assert s["actions"]["arm_action"]["delay_steps"] == (1, 2)
    assert s["actions"]["arm_action"]["class_type"] == "EMAJointPositionToLimitsAction"
    assert s["action_dim"] == 6


def test_summary_counts_the_v11_torso_coupling_as_zero_dim():
    """DEV02-V11: the zero-dimension torso-coupling term leaves the action dimension at 6."""
    d = _env(profile="physical-v1.1")
    d["actions"]["torso_coupling"] = {
        "class_type": "hsrlab.tasks.manager_based.physical.torso_coupling:TorsoLiftCouplingAction",
        "asset_name": "robot"}
    s = C.summarize_env(d)
    assert s["actions"]["torso_coupling"]["dim"] == 0
    assert s["action_dim"] == 6 == C.summarize_env(_env())["action_dim"]


def test_yaml_loader_survives_python_tags(tmp_path):
    p = tmp_path / "env.yaml"
    p.write_text("a:\n  ids: !!python/object/apply:builtins.slice\n  - null\n  - null\n  - null\nb: 1\n")
    d = C.load_yaml(str(p))
    assert d["b"] == 1 and "slice" in d["a"]["ids"]


# --------------------------------------------------------------------------------- verdicts
def test_same_profile_when_only_play_disables_noise():
    v = _verdict(_env(corruption=True), _env(corruption=False))
    assert v["result_class"] == R.RESULT_SAME and v["exit_code"] == 0


def test_transfer_when_the_arm_lift_limit_is_corrected():
    v = _verdict(_env(table=None), _env(table=dict(R.PHYSICAL_V1_ARM_TABLE), corruption=False))
    assert v["structural"] and not v["dynamics"]
    assert v["result_class"] == R.RESULT_TRANSFER and v["exit_code"] == 0


def test_v0_declared_table_equals_the_v01_asset_limits():
    """VelLimit-v0's table restates the asset's own (N45) limits, so it is the same arm."""
    v = _verdict(_env(table=None), _env(table=dict(R.BENCHMARK_V0_VELLIMIT_TABLE), corruption=False))
    assert v["result_class"] == R.RESULT_SAME


@pytest.mark.parametrize("change", [
    dict(delay=2), dict(ema=False), dict(usd="/x/hsrc_v2_hsrlab_mipj/hsrc_v2_hsrlab_mipj.usda"), dict(decimation=4),
])
def test_transfer_on_each_dynamics_change(change):
    v = _verdict(_env(), _env(corruption=False, **change))
    assert v["result_class"] == R.RESULT_TRANSFER, change


def test_evaluation_noise_the_policy_never_saw_is_a_dynamics_change():
    train = _env(corruption=False)
    v = _verdict(train, _env(corruption=True))
    assert v["result_class"] == R.RESULT_TRANSFER


def test_incompatible_on_action_or_observation_dim():
    ck = C.checkpoint_info(_ckpt(obs=22, act=5))
    v = _verdict(_env(), _env(corruption=False), ck=ck)
    assert v["result_class"] == R.RESULT_INCOMPATIBLE and v["exit_code"] == 2


def test_incompatible_on_layout_with_equal_dims():
    target = _env(corruption=False)
    pol = target["observations"]["policy"]
    pol["object_position"], pol["object_ee_offset"] = pol["object_ee_offset"], pol["object_position"]
    target["observations"]["policy"] = {k: pol[k] for k in ["enable_corruption", "joint_pos", "joint_vel",
                                                            "object_ee_offset", "object_position", "fingertip_span",
                                                            "target_position", "object_target_offset", "actions"]}
    v = _verdict(_env(), target)
    assert v["result_class"] == R.RESULT_INCOMPATIBLE


def test_incompatible_on_normaliser_mismatch():
    v = _verdict(_env(), _env(corruption=False), norm=False)
    assert v["result_class"] == R.RESULT_INCOMPATIBLE


def test_incompatible_dominates_dynamics():
    ck = C.checkpoint_info(_ckpt(obs=22, act=5))
    v = _verdict(_env(), _env(table=dict(R.PHYSICAL_V1_ARM_TABLE)), ck=ck)
    assert v["result_class"] == R.RESULT_INCOMPATIBLE


def test_classify_verdict_table():
    assert R.classify_verdict(True, True) == (R.RESULT_SAME, 0)
    assert R.classify_verdict(True, False) == (R.RESULT_TRANSFER, 0)
    assert R.classify_verdict(False, True) == (R.RESULT_INCOMPATIBLE, 2)
    assert R.classify_verdict(False, False) == (R.RESULT_INCOMPATIBLE, 2)
    assert "NOT A BASELINE" in R.RESULT_TRANSFER


def test_profiles():
    assert C.profile_of_summary(C.summarize_env(_env()), V01_ASSET) == "benchmark-v0"
    assert C.profile_of_summary(C.summarize_env(_env(table=dict(R.PHYSICAL_V1_ARM_TABLE)))) == "physical-v1"
    assert C.profile_of_summary(C.summarize_env(_env(profile="physical-v1"))) == "physical-v1"


def test_arm_table_text_expresses_effectively_unlimited():
    t = C.arm_table_text(C.summarize_env(_env()), V01_ASSET)
    assert "asset limits" in t and "effectively unlimited" in t and "arm_flex 1.2" in t


def test_inputs_are_not_mutated():
    a, b = _env(), _env(corruption=False)
    a0, b0 = copy.deepcopy(a), copy.deepcopy(b)
    _verdict(a, b)
    assert a == a0 and b == b0


# --------------------------------------------------------------------- real local artefacts
PHYSX = os.path.join(ROOT, "source", "hsrlab", "hsrlab", "assets", "hsr", "generated", "hsrb4s_hsrlab_mipj",
                     "hsrb4s_hsrlab_mipj.usda")
FROZEN_G5 = os.path.join(ROOT, "logs", "rsl_rl", "hsr_grasp", "2026-09-15_22-55-30_g5_s42", "model_999.pt")
RUN_FG2 = os.path.join(ROOT, "logs", "rsl_rl", "hsr_pickplace", "2026-09-19_03-01-20_fg2_s42")


def test_asset_layer_carries_the_n45_value():
    if not os.path.isfile(PHYSX):
        pytest.skip("generated asset not built")
    lim = C.asset_max_velocities(PHYSX)
    assert lim["arm_lift_joint"] == pytest.approx(11.459156)
    assert lim["arm_flex_joint"] / R.RAD2DEG == pytest.approx(1.2, rel=1e-5)


def test_real_frozen_checkpoint_shapes():
    if not os.path.isfile(FROZEN_G5):
        pytest.skip("frozen G5 checkpoint not on this machine")
    torch = pytest.importorskip("torch")
    info = C.checkpoint_info(torch.load(FROZEN_G5, map_location="cpu", weights_only=False))
    assert (info["actor_in"], info["actor_out"], info["actor_normalizer"]) == (23, 6, True)


def test_real_run_dir_env_yaml_matches_its_checkpoint():
    env, agent = C.run_params(os.path.join(RUN_FG2, "model_2999.pt"))
    if env is None:
        pytest.skip("run dir not on this machine")
    pytest.importorskip("yaml")
    s = C.summarize_env(C.load_yaml(env))
    assert s["actor_obs_dim"] == 29 and s["action_dim"] == 6 and s["actor_corruption"] is True
    assert C.load_yaml(agent)["actor"]["obs_normalization"] is True
