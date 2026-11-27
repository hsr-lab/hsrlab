# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Capture a scenario manifest (docs/benchmark/specification.md §5.1-§5.2).

    ./hsrlab.sh -p scripts/bench/capture_manifest.py --family PickPlace --track standard --tier medium \
        --out benchmark_sets/pickplace_medium_100.json --headless

``<family>_medium_100`` is built from the family's standard eval id with exactly ``scripts/evaluate.py``'s
env-cfg mutations, ``env_cfg.seed`` = 1000 and ``num_envs`` = 16, stepping a HOLD policy (action = the episode's
reset pose, gripper open) under which only ``time_out`` fires. It takes the first N resets in (reset call, env
ascending) order, read from sim data at the end of ``_reset_idx``, and asserts that every reset call contains
all 16 envs, so manifest index k is (call k // 16, env k % 16). Every joint is recorded, so the manifest's
initial states are leak-free and policy-independent.

Refuses to run on a dirty tree (the generator commit must be the code that produced the file) unless
``--allow_dirty``, which marks the file as a development capture.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--family", required=True, help="task family with a benchmark plug-in (hsrlab.benchmark.families)")
ap.add_argument("--track", default="standard")
ap.add_argument("--tier", default="medium")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--out", required=True)
ap.add_argument("--allow_dirty", action="store_true")
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402

import hsrlab  # noqa: E402, F401
from hsrlab.benchmark import core as C  # noqa: E402
from hsrlab.benchmark import sim as S  # noqa: E402
from hsrlab.evaluation import provenance  # noqa: E402

DEFINITION = (
    "{fam}_{tier}_{n}: the first {n} resets of the {track} eval id {tid} under scripts/evaluate.py's env-cfg "
    "mutations, env_cfg.seed = 1000, num_envs = 16, stepped by a hold policy (arm action = the episode's reset "
    "pose, gripper open) under which only time_out fires; read from sim data at the end of "
    "ManagerBasedRLEnv._reset_idx; index k = (reset call k // 16, env k % 16). Every joint position is "
    "recorded (velocity 0 on injection), so the initial states are leak-free and policy-independent. "
    "{family_state} Values are float32 stored as float64 "
    "decimal; sha256 over json.dumps(sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)."
)


def main() -> int:
    if (args.track, args.family, args.tier) not in C.implemented():
        print(f"capture: ({args.track}, {args.family}, {args.tier}) is not implemented by this runner", file=sys.stderr)
        return 2
    git = provenance.hsrlab_git()
    if git.get("dirty") is not False and not args.allow_dirty:
        print(f"Refusing to capture: dirty or unknown tree ({git})", file=sys.stderr)
        return 1
    tid = C.eval_id(args.track, args.family)
    th, _ = C.load_thresholds()
    env_cfg, info = S.make_env_cfg(tid, device=args.device, safety=False, th=th,
                                   family=args.family)
    env = gym.make(tid, cfg=env_cfg)
    bench = S.Bench(env, manifest=None, n_indices=args.n, th=th, safety=False, capture=True,
                    require_full_calls=True, family=args.family)
    hold = S.HoldPolicy(bench)
    env.unwrapped.reset()
    u = bench.u

    def step(actions):
        u.step(actions)
        return None

    timing = S.run_loop(bench, step, hold, None, metric_cfg=None, stop=lambda: len(bench.captured) >= args.n,
                        max_steps=int(u.max_episode_length) * (args.n // C.NUM_ENVS + 2), forbid_termination=True)
    fallback = bench.plugin.reset_fallbacks()
    live_fp = S.task_fingerprint(tid)
    rec_fp = S.recorded_fingerprint(tid)
    if rec_fp is not None and live_fp != rec_fp:
        print(f"eval id fingerprint {live_fp} != recorded {rec_fp}: the id has changed", file=sys.stderr)
        return 1
    plat = provenance.collect(env_cfg)
    episodes = []
    for k in range(args.n):
        e = dict(bench.captured[k])
        e.pop("_source")
        episodes.append(e)
    leaked = sorted({n for n in episodes[0]["joint_pos"]
                     if len({e["joint_pos"][n] for e in episodes}) > 1} - set(
        n for n in episodes[0]["joint_pos"] if n.startswith(("arm_", "wrist_", "hand_"))))
    m = {
        "manifest_id": f"{args.family.lower()}_{args.tier}_{args.n}",
        "family": args.family,
        "tier": args.tier,
        "set": "public",
        "track": args.track,
        "generator": {
            "script": "scripts/bench/capture_manifest.py",
            "commit": git.get("commit"),
            "dirty": bool(git.get("dirty")),
            "eval_id": tid,
            "eval_id_fingerprint": live_fp,
            "eval_id_fingerprint_recorded": rec_fp,
            "eval_id_fingerprint_portable": S.portable_fingerprint(tid),
            "env_seed": C.ENV_SEED,
            "num_envs": C.NUM_ENVS,
            "policy": "hold: arm action = the episode's reset pose (rescaled to soft limits), gripper +1 (open)",
            "evaluate_py_mutations": info["evaluate_py_mutations"],
            "reset_calls_used": len(bench.calls),
            "every_reset_call_had_all_envs": all(len(c["envs"]) == C.NUM_ENVS for c in bench.calls),
            "terminations_other_than_time_out": 0,
            **bench.plugin.generator_extras(env_cfg, episodes),
            "captured_on": {k: plat.get(k) for k in ("hostname", "cpu_arch", "isaacsim", "isaaclab", "torch",
                                                     "evaluated_at")},
            "joints_left_by_the_v0_reset_and_recorded_anyway": leaked,
            "steps": timing["steps"],
        },
        "definition": DEFINITION.format(fam=args.family.lower(), tier=args.tier, n=args.n, track=args.track, tid=tid,
                                        family_state=bench.plugin.manifest_state_text),
        "episodes": episodes,
    }
    errs = C.manifest_errors(m)
    if errs:
        print("manifest fails its own structural check:\n  " + "\n  ".join(errs), file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(m, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"[capture] {args.out}: {args.n} episodes from {len(bench.calls)} reset calls, "
          + (f"target fallbacks {fallback}, " if fallback is not None else "") + f"sha256 {C.manifest_sha256(m)}")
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
