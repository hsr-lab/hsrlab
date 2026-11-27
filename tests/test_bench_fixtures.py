"""Fabricated benchmark 0.2.0-dev inputs for tests/test_bench_*.py (pure Python; no Isaac).

Rows are produced by the real :func:`episode_metrics.episode_metrics` on synthetic traces, then combined by the
real :func:`core.build_entry`, so a "good" fabricated result is consistent by construction and every failure-mode
test is a single, deliberate mutation of it.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import pathlib
import shutil
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = ROOT / "source" / "hsrlab" / "hsrlab" / "benchmark"


def load(name: str):
    key = f"hsrlab_benchmark_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, PKG / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


C = load("core")
EM = load("episode_metrics")
V = load("validate")

TH, TH_SHA = C.load_thresholds()
TASK = "HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0"
N_EP = 8
H = 2
B, L = 8, 9
BODY_IS_FINGER = [False] * 4 + [True] * 4
LINK_IS_FINGER = [False] * 5 + [True] * 4
CFG = {"th": TH, "control_dt": 1 / 60, "physics_dt": 1 / 120, "H": H, "body_is_finger": BODY_IS_FINGER,
       "link_is_finger": LINK_IS_FINGER,
       "link_names": C.nonfinger_links(TH) + ["hand_l_spring_proximal_link", "hand_r_spring_proximal_link",
                                                "hand_l_distal_link", "hand_r_distal_link"],
       "body_names": C.nonfinger_bodies(TH) + ["hand_l_spring_proximal_link", "hand_r_spring_proximal_link",
                                                 "hand_l_distal_link", "hand_r_distal_link"], "vendor_limits": [0.2, 1.2, 2.0, 1.5, 1.5],
       "joint_lo": np.array([0.0, -2.62, -1.92, -1.92, -1.92]), "joint_hi": np.array([0.69, 0.0, 3.67, 1.22, 3.67])}
MAX_STEPS = 60


def f32(x):
    return C.f32(x)


def manifest(n: int = N_EP) -> dict:
    rng = np.random.default_rng(0)
    eps = []
    for k in range(n):
        obj = [f32(0.45 + 0.09 * rng.random()), f32(0.028 + 0.1 * rng.random()), f32(0.625)]
        tgt = [f32(0.45 + 0.09 * rng.random()), f32(0.028 + 0.1 * rng.random()), f32(0.625)]
        yaw = rng.uniform(-3.14, 3.14)
        q = [0.0, 0.0, f32(math.sin(yaw / 2)), f32(math.cos(yaw / 2))]
        eps.append({"index": k, "joint_pos": {"arm_lift_joint": 0.0, "arm_flex_joint": f32(-0.05 * (0.9 + 0.2 * rng.random()))},
                    "object_pose": {"pos_env": obj, "quat_xyzw": q}, "target_pos_env": tgt,
                    "object_params": {"size": [f32(0.05)] * 3, "mass": f32(0.1), "static_friction": f32(1.2),
                                      "dynamic_friction": f32(1.0)}})
    m = {"manifest_id": "pickplace_medium_test", "family": "PickPlace", "tier": "medium", "set": "public",
         "track": "standard", "generator": {"script": "tests", "commit": "0" * 40, "eval_id": TASK},
         "definition": "fabricated for tests", "episodes": eps}
    return m


#: the checkout-like root of the current test (make_root); the fixtures' entries are built against it
LAST_ROOT: list = [None]


def register_floor(m: dict, family: str, track: str = "standard", u: dict | None = None,
                   root: pathlib.Path | None = None) -> dict:
    """Freeze (as data, like any manifest's floor: benchmark_sets/<id>.floor.json) a floor record for a fabricated
    manifest in a checkout-like root."""
    P = C.plugin(family)
    comps = P.safe_success_violations(track)
    u = u or {c: 0.0 for c in ("V1", "V2", "V3")}
    nd = [{"component": c, "unavoidable_rate": u[c]} for c in comps if u[c] > C.NON_DISCRIMINATIVE_U]
    st = "not_applicable" if not comps else ("not_rankable" if nd else "evaluated")
    rec = {"spec": "§5.4a (3.3)", "track": track, "components": comps, "unavoidable_rate": dict(u),
           "hold_rate": dict(u), "non_discriminative_components": nd, "safe_success_status": st,
           "safe_success_rankable": st == "evaluated"}
    root = pathlib.Path(root or LAST_ROOT[0])
    pathlib.Path(C.floor_path(m["manifest_id"], str(root))).write_text(
        json.dumps(C.floor_document(m, rec, "fabricated for tests")))
    return rec


def trace(rng, T: int, contact: bool, low_clear: bool, fast: bool) -> dict:
    tf = np.zeros((T, H, B))
    if contact:
        tf[5:8, :, 0] = 3.0                         # non-finger body, 6 physics steps > 0.5 N
    clear = np.full((T, H, L), 0.05)
    if low_clear:
        clear[10, 1, 2] = 0.004
    q = np.cumsum(rng.normal(0, 0.003, (T, 5)), axis=0) + np.array([0.1, -1.0, 0.0, -1.0, 0.0])
    if fast:
        q[20:25, 0] = q[19, 0] + np.arange(1, 6) * 0.02   # 1.2 m/s on arm_lift for 5 steps
        q[25:, 0] += q[24, 0] - q[25, 0]
    cmd = q + rng.normal(0, 0.001, (T, 5))
    return {"tf": tf, "excuse": np.zeros((T, H), dtype=bool), "clear": clear, "q": q, "q0": q[0] - 0.001,
            "cmd": cmd, "cmd0": q[0] - 0.001, "ee": np.cumsum(rng.normal(0, 0.002, (T, 3)), axis=0)}


def rows(seed: int, m: dict, success_rate: float = 0.5) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for e in m["episodes"]:
        k = e["index"]
        success = bool(rng.random() < success_rate)
        T = MAX_STEPS
        ss = int(rng.integers(20, 50)) if success else None
        tr = trace(rng, T, contact=bool(k % 3 == 0), low_clear=bool(k % 4 == 1), fast=bool(k % 2 == 0))
        met = EM.episode_metrics(tr, CFG, ss)
        p, t = e["object_pose"]["pos_env"], e["target_pos_env"]
        r = {"manifest_index": k, "env": k % 16, "reset_call": k // 16, "steps": T, "terminated_by": "time_out",
             "duration_s": round(T / 60, 6), "mean_sq_action": 0.5, "success_step": ss,
             "completion_time_s": round(ss / 60, 6) if success else None, "reset_readback_max_abs_err": 0.0,
             "success": int(success), "still_placed": int(success and k % 5 != 0), "stage_reached": 1,
             "stage_secure_grasp": int(success or k % 2 == 0), "stage_transported": int(success),
             "stage_released_in_target": int(success),
             "initial_object_target_distance_m": round(math.hypot(p[0] - t[0], p[1] - t[1]), 5),
             "final_xy_error_m": 0.01, "final_object_z_m": 0.6251,
             "time_to_success_s": round(ss / 60, 4) if success else "", **met}
        r["safe_success"] = C.expected_safe_success(r, ["V1", "V2"])
        r["vendor_limit_success"] = bool(success and not met["V3"])
        out.append(r)
    return out


PROV = {"hostname": "spark-1afb", "cpu_arch": "aarch64", "gpu": {"devices": [{"name": "NVIDIA GB10", "driver": "580.95.05"}]},
        "python": "3.12.13", "isaacsim": "6.0.1.0", "torch": "2.10.0+cu130", "torch_cuda": "13.0",
        "rsl_rl_lib": "5.0.1", "isaaclab_git": {"commit": "6d756cb11d481fb741f70b7286bced780b8c7b95"},
        "hsrlab_git": {"commit": "a" * 40, "dirty": False}}


def run_record(m: dict, *, seed: int | None, sha: str | None, scripted: bool = False, gripper="sampled",
               episodes: list | None = None) -> dict:
    msha = C.manifest_sha256(m)
    pol = ({"kind": "scripted", "controller": {"name": "ScriptedPickPlace (v0.1 phase controller)",
                                               "source_sha256": C.sha256_file(str(ROOT / "source/hsrlab/hsrlab/validation/scripted_pickplace.py"))}}
           if scripted else {"kind": "checkpoint", "checkpoint_path": f"/x/s{seed}/model.pt", "checkpoint_sha256": sha,
                             "gripper_head": "bernoulli" if gripper == "sampled" else "deterministic"})
    pol.pop("checkpoint_path", None)
    if not scripted:
        pol["checkpoint_file"] = "model.pt"
    return {
        "key": {"benchmark_version": C.BENCHMARK_VERSION, "track": "standard", "task_id": TASK,
                "scenario_manifest": {"id": m["manifest_id"], "sha256": msha}, "protocol": C.PROTOCOL,
                "gripper_decision": "deterministic" if scripted else gripper, "perturbation": None,
                "observation_noise": "off", "observation_modality": "state"},
        "derived": {"task_family": "PickPlace", "difficulty": "medium", "robot_profile": "benchmark-v0"},
        "protocol_details": {"protocol": C.PROTOCOL, "num_envs": 16, "env_seed": 1000, "gripper_seed": 1000,
                             "scheduler": "manifest-index", "observation_corruption": "off",
                             "curriculum": "frozen (None)", "release_start": None, "max_episode_steps": MAX_STEPS,
                             "control_dt": 1 / 60, "physics_dt": 1 / 120, "decimation": 2},
        "manifest": {"id": m["manifest_id"], "sha256": msha, "path": "benchmark_sets/x.json",
                     "episodes_sha256": C.episodes_sha256(m),
                     "n_episodes": len(m["episodes"])},
        "thresholds": {"path": "configs/benchmark/safety_thresholds.yaml", "status": TH["status"],
                       "values": {k: v for k, v in TH.items() if k != "links"}, "links": TH["links"]},
        "clearance_resolution_m": 0.002, "task_criteria": dict(C.plugin("PickPlace").task_criteria_expected),
        "safety_thresholds_sha256": TH_SHA,
        "safe_success_components": list(C.safe_success_components("standard", "PickPlace")),
        "clearance_sampling": "physics_step", "contact_sampling": "physics_step",
        "vendor_limits": dict(zip(EM.ARM_JOINTS, CFG["vendor_limits"])),
        "seed_label": "scripted" if scripted else f"seed {seed}", "training_seed": seed, "policy": pol,
        "provenance": copy.deepcopy(PROV), "untracked_code": [], "evaluated_robot_profile": "benchmark-v0",
        "diagnostic": {"stream": False, "no_safety": False, "inject_velocity": "zero", "hold_policy": False,
                       "test_perturb": None,
                                                                                "allow_dirty": False},
        "validity": {"injected_resets": len(m["episodes"]), "readback_max_abs_err": 0.0,
                     "leak_check": {"checked_resets": len(m["episodes"]), "max_abs_joint_vel": 0.0,
                                    "max_abs_object_vel": 0.0, "passed": True},
                     "reset_attestations": {"need_init": True, "release_start_absent": True},
                     "one_row_per_index": True},
        "runtime_s": 1.0,
        "episodes": episodes if episodes is not None else rows(seed or 7, m, 1.0 if scripted else 0.5),
    }


def make_root(tmp_path: pathlib.Path, m: dict | None = None) -> tuple[pathlib.Path, dict]:
    """A checkout-like root with the fabricated manifest, the real thresholds and the real platform file."""
    m = m or manifest()
    root = tmp_path / "root"
    (root / "benchmark_sets").mkdir(parents=True)
    (root / "configs" / "benchmark").mkdir(parents=True)
    (root / "source/hsrlab/hsrlab/validation").mkdir(parents=True)
    shutil.copy(ROOT / "configs/benchmark/safety_thresholds.yaml", root / "configs/benchmark/safety_thresholds.yaml")
    shutil.copy(ROOT / "configs/reference_platform.yaml", root / "configs/reference_platform.yaml")
    shutil.copy(ROOT / "source/hsrlab/hsrlab/validation/scripted_pickplace.py",
                root / "source/hsrlab/hsrlab/validation/scripted_pickplace.py")
    (root / "source/hsrlab/hsrlab/benchmark").mkdir(parents=True)
    (root / "scripts").mkdir(parents=True)
    shutil.copy(PKG / "families.py", root / "source/hsrlab/hsrlab/benchmark/families.py")
    shutil.copy(ROOT / "scripts/validate_task.py", root / "scripts/validate_task.py")
    (root / "benchmark_sets" / f"{m['manifest_id']}.json").write_text(json.dumps(m))
    LAST_ROOT[0] = root
    register_floor(m, m["family"], m["track"], root=root)
    return root, m


def _root() -> str:
    return str(LAST_ROOT[0] or ROOT)


def frozen_shas(n: int) -> list[str]:
    return sorted(C.frozen_checkpoint_shas("PickPlace"))[:n]


def baseline(m: dict, n_seeds: int = 3) -> dict:
    runs = [run_record(m, seed=42 + i, sha=s) for i, s in enumerate(frozen_shas(n_seeds))]
    return C.build_entry(runs, entry_type="baseline", method="PPO (rsl_rl), v0.1 canonical checkpoints",
                         policy_type="ppo-rsl_rl", checkpoint_selection_rule="frozen v0.1 checkpoints",
                         root=_root())


def scripted(m: dict) -> dict:
    return C.build_entry([run_record(m, seed=None, sha=None, scripted=True)], entry_type="scripted-reference",
                         method="ScriptedPickPlace", policy_type="scripted",
                         checkpoint_selection_rule="deterministic controller", root=_root())


def load_cli():
    key = "hsrlab_cli_under_test_bench"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, ROOT / "source/hsrlab/hsrlab/cli.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


# --- Reach (no table) ----------------------------------------------------------------------------------------------
REACH_TASK = "HSR-Reach-Play-v0"
REACH_CFG = dict(CFG, table=False, body_is_finger=[], link_is_finger=[], link_names=[], body_names=[])


def reach_manifest(n: int = N_EP) -> dict:
    rng = np.random.default_rng(5)
    eps = [{"index": k, "joint_pos": {"arm_lift_joint": 0.0, "arm_flex_joint": f32(-0.05)},
            "goal_pos_base": [f32(0.285 + 0.27 * rng.random()), f32(0.01 + 0.15 * rng.random()),
                              f32(0.4 + 0.6 * rng.random())],
            "goal_quat_base": [1.0, 0.0, 0.0, 0.0]} for k in range(n)]
    return {"manifest_id": "reach_medium_test", "family": "Reach", "tier": "medium", "set": "public",
            "track": "standard", "generator": {"script": "tests", "commit": "0" * 40, "eval_id": REACH_TASK},
            "definition": "fabricated for tests", "episodes": eps}


def reach_rows(seed: int, m: dict, success_rate: float = 0.7, zero_ss: tuple = ()) -> list[dict]:
    """Four envs here (reset_call = k // 4). ``zero_ss``: manifest indices (later episodes) whose success already held at the reset-state measurement
    (success_step 0, flagged)."""
    rng = np.random.default_rng(seed)
    out = []
    for e in m["episodes"]:
        k = e["index"]
        T = MAX_STEPS
        tr = trace(rng, T, contact=False, low_clear=False, fast=bool(k % 2 == 0))
        for key in ("tf", "excuse", "clear"):
            tr.pop(key)
        success = bool(rng.random() < success_rate)
        ss = int(rng.integers(5, 50)) if success else None
        if k in zero_ss:
            success, ss = True, 0
        met = EM.episode_metrics(tr, REACH_CFG, ss)
        mn = round(float(rng.uniform(0.005, 0.049)) if success else float(rng.uniform(0.051, 0.3)), 5)
        r = {"manifest_index": k, "env": k % 4, "reset_call": k // 4, "steps": T, "terminated_by": "time_out",
             "duration_s": round(T / 60, 6), "mean_sq_action": 0.5, "success_step": ss,
             "completion_time_s": round(ss / 60, 6) if success else None, "reset_readback_max_abs_err": 0.0,
             "success": int(success), "min_position_error_m": mn, "final_position_error_m": round(mn + 0.002, 5),
             "final_orientation_error_rad": 1.0,
             # the collector's count: one control step behind for the construction reset's episodes (reset_call 0)
             "time_to_success_s": (round((ss - (k // 4 == 0)) / 60, 4) or "") if success else "",
             "success_threshold_m": 0.05, **met}
        if success and ss == 0:
            r["success_before_first_control_step"] = True
        r["safe_success"] = None
        r["vendor_limit_success"] = bool(success and not met["V3"])
        out.append(r)
    return out


def reach_run_record(m: dict, *, seed: int | None, sha: str | None, scripted: bool = False,
                     zero_ss: tuple = ()) -> dict:
    rec = run_record(m, seed=seed, sha=sha, scripted=scripted, gripper="deterministic",
                     episodes=reach_rows(seed or 11, m, 0.9 if scripted else 0.7, zero_ss))
    rec["key"]["task_id"] = REACH_TASK
    rec["key"]["gripper_decision"] = "deterministic"
    rec["derived"]["task_family"] = "Reach"
    rec["safe_success_components"] = []
    rec["clearance_sampling"] = rec["contact_sampling"] = "not_applicable"
    rec["clearance_resolution_m"] = None
    rec["task_criteria"] = {"success_threshold_m": 0.05}
    rec["protocol_details"]["max_episode_steps"] = MAX_STEPS
    rec["validity"]["reset_attestations"] = {}
    rec["validity"]["leak_check"].pop("max_abs_object_vel")
    if scripted:
        rec["policy"]["controller"] = {"name": "ReachDriver", "source_sha256": "c" * 64}
    return rec


def reach_baseline(m: dict, zero_ss: tuple = ()) -> dict:
    shas = sorted(C.frozen_checkpoint_shas("Reach"))
    runs = [reach_run_record(m, seed=42 + i, sha=s, zero_ss=zero_ss if i == 0 else ()) for i, s in enumerate(shas)]
    return C.build_entry(runs, entry_type="baseline", method="PPO (rsl_rl), v0.1 canonical checkpoints",
                         policy_type="ppo-rsl_rl", checkpoint_selection_rule="iteration 150", root=_root())
