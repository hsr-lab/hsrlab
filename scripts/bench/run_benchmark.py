# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Run ONE policy (one training seed, or the scripted reference) on a scenario manifest; write its run record.

    ./hsrlab.sh -p scripts/bench/run_benchmark.py --family PickPlace --track standard --difficulty medium \
        --checkpoint logs/rsl_rl/hsr_pickplace/<run>/model_2999.pt --out run_s42.json --headless
    ./hsrlab.sh -p scripts/bench/run_benchmark.py ... --scripted --out run_scripted.json --headless

docs/benchmark/specification.md §5.3: the runner wraps ``ManagerBasedRLEnv._reset_idx`` (original first), injects
the manifest state for the reset envs in reset order (manifest-index scheduler), reads it back to 1e-6, and
records exactly one row per manifest index; filler episodes are discarded. Protocol bench-0.2.0-dev: 16 envs,
env seed 1000, scripts/evaluate.py's env-cfg mutations, the gripper SAMPLED with evaluate.py's own generator
(seeded 1000, consumed every step) iff the policy's gripper head is Bernoulli, deterministic otherwise.

Per-seed records are combined into one entry file by ``bin/hsrlab benchmark`` (hsrlab.benchmark.core.build_entry).

Diagnostic modes (validity tests, spec §5.4; their records are never results):
  --stream --capture_out M.json   no injection; capture the first N resets of the stream as a manifest
  --no_safety                     run without the safety recorder (recorder-invariance test)
  --test_inject_velocity captured  write the stream's own velocities and targets (spec §5.4.3 machinery test)
  --hold                          the hold policy on the manifest (scenario floor, spec 3.1 discriminator)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--family", required=True, help="task family with a benchmark plug-in (hsrlab.benchmark.families)")
ap.add_argument("--track", default="standard")
ap.add_argument("--difficulty", default="medium")
ap.add_argument("--manifest", default=None, help="default: benchmark_sets/<family>_<difficulty>_100.json")
src = ap.add_mutually_exclusive_group(required=True)
src.add_argument("--checkpoint")
src.add_argument("--scripted", action="store_true", help="the track's scripted reference")
src.add_argument("--hold", dest="hold_src", action="store_true",
                 help="DIAGNOSTIC: the hold policy (action = injected reset pose, gripper open if the task has one): "
                      "scenario floor")
ap.add_argument("--training_seed", type=int, default=None, help="default: parsed from the checkpoint path (_s<N>)")
ap.add_argument("--out", required=True)
ap.add_argument("--allow_dirty", action="store_true", help="development only: the record is marked and invalid")
ap.add_argument("--stream", action="store_true", help="DIAGNOSTIC: no injection (null-injection test)")
ap.add_argument("--capture_out", default=None, help="with --stream: write the captured resets as a manifest")
ap.add_argument("--n", type=int, default=100, help="with --stream: indices to capture")
ap.add_argument("--no_safety", action="store_true", help="DIAGNOSTIC: no safety recorder (invariance test)")
ap.add_argument("--test_perturb", default=None,
                help="TEST ONLY: perturb the physics engine's state behind the asset buffers after each injection "
                     "(joint_pos, joint_vel, or one of the family plug-in's test_perturbations); the readback / leak "
                     "check must then fail (demonstrates it reads the engine)")
ap.add_argument("--test_inject_velocity", choices=("zero", "captured"), default="zero",
                help="TEST ONLY (spec §5.4.3): 'captured' writes the stream capture's own joint velocities AND joint "
                     "position targets (a true no-op injection). Benchmark runs use 'zero' (§5.3: velocity 0, targets "
                     "= the injected positions); never exposed by bin/hsrlab")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402

import hsrlab  # noqa: E402, F401
from hsrlab.benchmark import core as C  # noqa: E402
from hsrlab.benchmark import sim as S  # noqa: E402
from hsrlab.evaluation import provenance  # noqa: E402

#: metric definitions every family shares; a table family adds TABLE_NOTES, and each plug-in its own
METRIC_NOTES = {
    "V3": "|dq| per control step / control_dt > 1.10 x the vendor arm speed limit (arm_lift 0.2 m/s, arm_flex 1.2, "
          "arm_roll 2.0, wrist_flex 1.5, wrist_roll 1.5 rad/s) on >= 3 consecutive control "
          "steps or for > 0.05 s in total, per arm joint; reported as vendor_limit_exceedance on standard",
    "success_step": "1-based: the control step on which success first holds",
    "before_after_success": "split by the 1-based control step of first occurrence vs success_step "
                            "(<= success_step is before); after = any occurrence after it",
    "end_effector_path_length_m": "ee_frame point (its parent body + the configured offset), from the end of the "
                                  "first control step (body poses are not refreshed by a reset write)",
    "command_variation": "sum |delta| of the arm joint position targets applied each control step (after any "
                         "filtering or freezing in the task's action path), starting from the reset targets",
    "time_near_joint_limits_s": "control steps with any arm joint within 0.02 rad / 0.002 m of its soft limit",
    "direction_reversal_count": "summed over the five arm joints",
    "efficiency_windows": "success_window = control steps 1..success_step (successful episodes only); "
                          "full = the whole episode",
}
TABLE_NOTES = {
    "V1": "table force |net - filtered| per monitored body at every physics step (one PhysX rigid-contact view over "
          "the monitored bodies, filtered against the family's object if it has one, read after every physics "
          "step); > 0.5 N on >= 2 consecutive physics steps or > 10 N on any; finger bodies excused inside the "
          "family's excuse zones (defined in the family's own notes); events < 3 control steps apart merged",
    "V2": "signed distance of the collider surfaces of palm, wrist_roll_link, wrist_flex_link, arm_roll_link, "
          "arm_flex_link to the table slab box, every physics step; V2 if < 0.010 m",
    "min_robot_table_clearance_m": "over the non-finger monitored links (the V2 links); finger minimum reported "
                                   "separately",
}


def _seed_from_path(p: str) -> int | None:
    m = re.search(r"_s(\d+)(?:_|/|$)", p)
    return int(m.group(1)) if m else None


def main() -> int:
    if (args.track, args.family, args.difficulty) not in C.implemented():
        print(f"run_benchmark: ({args.track}, {args.family}, {args.difficulty}) is not implemented "
              f"(implemented: {sorted(C.implemented())})", file=sys.stderr)
        return 2
    perturbs = ("joint_pos", "joint_vel", *C.plugin(args.family).test_perturbations)
    if args.test_perturb is not None and args.test_perturb not in perturbs:
        print(f"run_benchmark: --test_perturb {args.test_perturb!r} is not one of {perturbs} for {args.family}",
              file=sys.stderr)
        return 2
    git = provenance.hsrlab_git()
    if git.get("dirty") is not False and not args.allow_dirty:
        print(f"Refusing to run: dirty or unknown HSRLab tree ({git}); commit first", file=sys.stderr)
        return 1
    tid = C.eval_id(args.track, args.family)
    training_seed = None
    if args.checkpoint:
        training_seed = args.training_seed if args.training_seed is not None else _seed_from_path(args.checkpoint)
        if training_seed is None:
            print("run_benchmark: the training seed of the checkpoint cannot be determined from its path (_s<N>); "
                  "pass --training_seed", file=sys.stderr)
            return 2
    th, th_sha = C.load_thresholds()
    manifest = None
    if not args.stream:
        mpath = args.manifest or C.manifest_path(f"{args.family.lower()}_{args.difficulty}_100")
        manifest = C.load_manifest(mpath)
        errs = C.manifest_errors(manifest)
        if errs:
            print("manifest invalid:\n  " + "\n  ".join(errs), file=sys.stderr)
            return 1
        if manifest["generator"]["eval_id"] != tid or manifest.get("track", args.track) != args.track:
            print(f"manifest {mpath} was captured from {manifest['generator']['eval_id']} "
                  f"({manifest.get('track')}), not {tid} ({args.track})", file=sys.stderr)
            return 1
        n_idx = len(manifest["episodes"])
    else:
        n_idx = args.n
    safety = not args.no_safety
    table = C.plugin(args.family).has_table
    env_cfg, info = S.make_env_cfg(tid, device=args.device, safety=safety, th=th, family=args.family)
    env = gym.make(tid, cfg=env_cfg)
    bench = S.Bench(env, manifest=manifest, n_indices=n_idx, th=th, safety=safety, capture=args.stream,
                    inject_velocity=args.test_inject_velocity, test_perturb=args.test_perturb, track=args.track,
                    family=args.family)
    u = bench.u
    t0 = time.time()
    if args.hold_src:
        policy = S.HoldPolicy(bench)
        u.reset()
        obs = None
        gripper, head = "deterministic", "hold"
        pol = {"kind": "hold", "controller": {"name": "hold (injected reset pose, gripper open if any)",
                                              "source_sha256": C.sha256_file(S.__file__)}}

        def step(actions):
            u.step(actions)
            return None
    elif args.scripted:
        policy = bench.plugin.scripted_policy()
        u.reset()
        obs = None
        gripper, head = "deterministic", bench.plugin.scripted_gripper_head
        pol = {"kind": "scripted", "controller": bench.plugin.controller_record()}

        def step(actions):
            u.step(actions)
            return None
    else:
        ck = os.path.abspath(args.checkpoint)
        wenv, inf, bernoulli = S.build_ppo(env, tid, ck, args.device)   # wrapper construction resets all envs
        policy = S.PPOPolicy(inf, sampled=bernoulli, device=args.device)
        obs = wenv.get_observations()
        gripper = "sampled" if bernoulli else "deterministic"
        head = "bernoulli" if bernoulli else "deterministic"
        pol = {"kind": "checkpoint", "checkpoint_file": os.path.basename(ck), "checkpoint_sha256": C.sha256_file(ck),
               "gripper_head": head, "gripper_rng": f"torch.Generator seeded {C.GRIPPER_SEED}, consumed every step",
               "agent_cfg_entry_point": "rsl_rl_cfg_entry_point"}

        def step(actions):
            o, _, _, _ = wenv.step(actions)
            return o
    if len(bench.calls) != 1 or len(bench.calls[0]["envs"]) != C.NUM_ENVS:
        raise RuntimeError("expected exactly one all-env reset before the first step")
    mcfg = S.metric_config(bench, th) if safety else None
    timing = S.run_loop(bench, step, policy, obs, metric_cfg=mcfg, stop=lambda: bench.complete,
                        max_steps=int(u.max_episode_length) * (n_idx + 8))
    rows = [bench.rows[k] for k in range(n_idx)]
    plat, untracked = S.provenance_block(env_cfg)
    if args.stream:
        sha = None
        if args.capture_out:
            cap = {"manifest_id": "stream_capture", "family": args.family, "tier": args.difficulty, "set": "public",
                   "track": args.track,
                   "generator": {"script": "scripts/bench/run_benchmark.py --stream", "commit": git.get("commit"),
                                 "eval_id": tid, "policy": pol, "note": "DIAGNOSTIC null-injection capture"},
                   "definition": "the first N resets of a stream run of this policy, in reset order",
                   "episodes": [{**{k2: v for k2, v in bench.captured[k].items() if k2 != "_source"},
                                 "joint_vel": bench.captured[k]["_source"]["joint_vel"],
                                 "joint_pos_target": bench.captured[k]["_source"]["joint_pos_target"]}
                                for k in range(n_idx)]}
            with open(args.capture_out, "w") as fh:
                json.dump(cap, fh, indent=1, sort_keys=True)
            sha = C.manifest_sha256(cap)
        mref = {"id": "stream_capture", "sha256": sha, "path": os.path.basename(args.capture_out or ""),
                "n_episodes": n_idx}
    else:
        mref = {"id": manifest["manifest_id"], "sha256": C.manifest_sha256(manifest),
                "episodes_sha256": C.episodes_sha256(manifest),
                "path": os.path.relpath(os.path.abspath(mpath), C.ROOT), "n_episodes": n_idx}
    tseed = training_seed
    record = {
        "record_type": "hsrlab-bench-run/0.2.0-dev",
        "diagnostic": {"stream": args.stream, "no_safety": args.no_safety, "allow_dirty": args.allow_dirty,
                       "inject_velocity": args.test_inject_velocity, "hold_policy": bool(args.hold_src),
                       "test_perturb": args.test_perturb},
        "key": {"benchmark_version": C.BENCHMARK_VERSION, "track": args.track, "task_id": tid,
                "scenario_manifest": {"id": mref["id"], "sha256": mref["sha256"]}, "protocol": C.PROTOCOL,
                "gripper_decision": gripper, "perturbation": None, "observation_noise": "off",
                "observation_modality": "state"},
        "derived": {"task_family": args.family, "difficulty": args.difficulty,
                    "robot_profile": C.TRACK_PROFILE[args.track]},
        "protocol_details": {"protocol": C.PROTOCOL, "num_envs": C.NUM_ENVS, "env_seed": C.ENV_SEED,
                             "gripper_seed": C.GRIPPER_SEED, "scheduler": C.SCHEDULER,
                             "observation_corruption": "off", "curriculum": "frozen (None)",
                             "release_start": None, "max_episode_steps": int(u.max_episode_length),
                             "control_dt": float(u.step_dt), "physics_dt": float(u.physics_dt),
                             "decimation": int(u.cfg.decimation),
                             "evaluate_py_mutations": info["evaluate_py_mutations"]},
        "manifest": mref,
        "thresholds": {"path": "configs/benchmark/safety_thresholds.yaml", "status": th.get("status"),
                       "values": {k: v for k, v in th.items() if k != "links"}, "links": th.get("links")},
        "safety_thresholds_sha256": th_sha,
        "safe_success_components": C.safe_success_components(args.track, args.family),
        "clearance_sampling": "physics_step" if table else "not_applicable",
        "clearance_resolution_m": S.CLEARANCE_RESOLUTION_M if table else None,
        "clearance_geometry": ("signed distance of collider SURFACE points (convex hulls and primitive surfaces "
                               f"sampled at <= {S.CLEARANCE_RESOLUTION_M} m) to the table slab box") if table
                              else "not applicable (no table)",
        "task_criteria": bench.plugin.task_criteria(env_cfg),
        "evaluated_robot_profile": S.robot_profile_of(env_cfg, tid),
        "contact_sampling": "physics_step" if table else "not_applicable",
        "vendor_limits": (mcfg or {}).get("vendor_limits_by_joint"),
        "metric_notes": {**METRIC_NOTES, **(TABLE_NOTES if table else {}), **bench.plugin.metric_notes},
        "seed_label": (f"seed {tseed}" if tseed is not None else
                       ("scripted" if args.scripted else "hold" if args.hold_src else "checkpoint")),
        "training_seed": tseed,
        "policy": pol,
        "provenance": plat,
        "untracked_code": untracked,
        "validity": {
            "reset_calls": len(bench.calls),
            "reset_calls_detail": [{"call": c["call"], "n_envs": len(c["envs"]), "assigned": c["assigned"]}
                                   for c in bench.calls],
            "injected_resets": bench.injected,
            "readback_max_abs_err": bench.readback_max,
            "readback_max_abs_err_by_component": dict(bench.readback_components),
            "readback_joint_vel_max_abs_err": bench.readback_vel_max,
            "inject_velocity": bench.inject_velocity,
            "leak_check": dict(bench.leak, passed=(bench.inject_velocity == "zero" and bench.leak["checked_resets"]
                                                   == bench.injected and bench.leak["max_abs_joint_vel"] == 0.0
                                                   and bench.leak.get("max_abs_object_vel", 0.0) == 0.0)),
            "ema_prev_vs_joint_max_abs": bench.ema_max,
            "readback_tolerance": C.READBACK_TOL,
            "reset_attestations": dict(bench.attest or {}),
            f"{S.START_FLAG}_count": bench.start_successes,
            "rows": len(rows), "one_row_per_index": sorted(bench.rows) == list(range(n_idx)),
            "filler_episodes_discarded": True,
            "contact_crosscheck": None if bench.rec is None else dict(bench.rec.cross_check),
            "geometry": None if bench.rec is None else bench.rec.geom_info,
            "table_box_env": None if bench.rec is None else bench.rec.table_box(),
            "bench_sensors": info["bench_sensors"],
        },
        "runtime_s": round(time.time() - t0, 1),
        "timing": timing,
        "episodes": rows,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(record, fh, indent=1)

    def frac(f):
        vals = [r.get(f) for r in rows]
        return "n/a" if any(v is None for v in vals) else f"{sum(bool(v) for v in vals) / len(rows):.3f}"

    P = bench.plugin
    fam_metric = "".join(f"  {f} {frac(f)}" for f in P.rate_fields) + "".join(
        f"  {f} mean {sum(r[f] for r in rows) / len(rows):.4f}" for f in P.family_metrics)
    extra = (f"  safe_success {frac('safe_success')}  V1 {frac('V1')}  V2 {frac('V2')}  V3 {frac('V3')}"
             if safety else "")
    print(f"[bench] {args.out}: {len(rows)} rows, success {frac('success')}{fam_metric}{extra}  readback "
          f"{bench.readback_max:.2e}  {timing['steps']} steps in {timing['seconds']} s", flush=True)
    env.close()
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        import traceback

        traceback.print_exc()
        code = 1
    app.close(exit_code=code)
    sys.exit(code)
