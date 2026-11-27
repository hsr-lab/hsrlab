# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Measure HSRLab simulation throughput against environment count.

    ./hsrlab.sh -p scripts/benchmark.py --task HSR-Reach-v0 --envs 1,16,64,256,1024

Writes ``outputs/benchmark.json`` and prints a table. Each configuration runs in
its OWN process: Isaac Sim does not reliably support tearing down and rebuilding
a SimulationContext in-process, and a benchmark that silently measures a
degraded second run is worse than no benchmark.

This exists because scalability claims should be measured on the machine in
question, not inherited from someone else's. The HSR is not a cheap
articulation -- roughly 30 rigid bodies and 29 DOFs per robot, with 16 mesh
colliders and raised solver iteration counts -- so its per-environment cost is
substantially higher than the 7-DOF arms most Isaac Lab benchmarks use.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# ---------------------------------------------------------------------------
# Worker mode: measured inside its own process.
# ---------------------------------------------------------------------------
if "--worker" in sys.argv:
    sys.path.insert(0, os.path.join(ROOT, "source", "hsrlab"))

    from isaaclab.app import AppLauncher

    wparser = argparse.ArgumentParser()
    wparser.add_argument("--worker", action="store_true")
    wparser.add_argument("--task", default="HSR-Reach-v0")
    wparser.add_argument("--num_envs", type=int, required=True)
    wparser.add_argument("--steps", type=int, default=300)
    wparser.add_argument("--warmup", type=int, default=50)
    AppLauncher.add_app_launcher_args(wparser)
    wargs = wparser.parse_args()

    app = AppLauncher(wargs).app

    import time

    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    import hsrlab  # noqa: F401  -- registers tasks

    result = {"num_envs": wargs.num_envs}
    try:
        cfg = parse_env_cfg(wargs.task, device=wargs.device, num_envs=wargs.num_envs)
        env = gym.make(wargs.task, cfg=cfg)
        env.reset()
        act = torch.zeros((wargs.num_envs, env.unwrapped.action_manager.total_action_dim), device=wargs.device)

        for _ in range(wargs.warmup):
            env.step(act)
        torch.cuda.synchronize()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        for _ in range(wargs.steps):
            env.step(act)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        # One "env step" is `decimation` physics steps, so report both: policy
        # steps/s is what training throughput depends on, physics steps/s is
        # what the solver actually did.
        env_steps = wargs.steps * wargs.num_envs
        result.update({
            "ok": True,
            "wall_time_s": round(dt, 3),
            "policy_steps_per_s": round(wargs.steps / dt, 2),
            "env_steps_per_s": round(env_steps / dt, 1),
            "physics_steps_per_s": round(env_steps * env.unwrapped.cfg.decimation / dt, 1),
            # TORCH allocations only. PhysX, Kit and the RTX renderer hold
            # their memory outside the torch allocator, so this is NOT the
            # simulator's footprint and reads near zero for a rollout that
            # allocates no policy tensors. Reported anyway because it is the
            # part a training run adds on top; use `nvidia-smi` for the total.
            "peak_torch_gpu_mem_gb": (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                                      if torch.cuda.is_available() else None),
        })
        env.close()
    except Exception as exc:  # noqa: BLE001 - the failure IS the datum here
        import traceback
        traceback.print_exc()
        result.update({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    print("HSRLAB_BENCHMARK_JSON " + json.dumps(result), flush=True)
    app.close(exit_code=0)
    sys.exit(0)

# ---------------------------------------------------------------------------
# Maintainer mode.
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="HSR-Reach-v0")
parser.add_argument("--envs", default="1,16,64,256,1024", help="Comma-separated environment counts.")
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--out", default="outputs/benchmark.json")
oargs = parser.parse_args()

counts = [int(x) for x in oargs.envs.split(",")]
rows = []
for n in counts:
    print(f"\n=== benchmarking num_envs={n} ===", flush=True)
    cmd = [os.path.join(ROOT, "hsrlab.sh"), "-p", os.path.abspath(__file__),
           "--worker", "--task", oargs.task, "--num_envs", str(n), "--steps", str(oargs.steps)]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=3600)
    line = next((l for l in proc.stdout.splitlines() if l.startswith("HSRLAB_BENCHMARK_JSON ")), None)
    if line is None:
        # A configuration that will not run is a real measurement, not an
        # excuse to omit the row.
        rows.append({"num_envs": n, "ok": False, "error": "worker produced no result (see log)"})
        print(proc.stdout[-1500:]); print(proc.stderr[-1500:])
    else:
        rows.append(json.loads(line[len("HSRLAB_BENCHMARK_JSON "):]))
    print(f"  -> {rows[-1]}", flush=True)

hdr = f"{'num_envs':>9} {'policy st/s':>12} {'env steps/s':>13} {'phys steps/s':>14} {'peak GPU GB':>12}"
print("\n" + hdr)
print("-" * len(hdr))
for r in rows:
    if r.get("ok"):
        print(f"{r['num_envs']:>9} {r['policy_steps_per_s']:>12.1f} {r['env_steps_per_s']:>13.0f} "
              f"{r['physics_steps_per_s']:>14.0f} {str(r['peak_torch_gpu_mem_gb']):>12}")
    else:
        print(f"{r['num_envs']:>9} {'FAILED':>12} {r.get('error', '')[:50]}")

out = os.path.join(ROOT, oargs.out)
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump({"task": oargs.task, "steps_per_config": oargs.steps, "results": rows}, f, indent=2)
print("\nNote: 'peak GPU GB' counts TORCH allocations only. PhysX, Kit and the")
print("renderer allocate outside the torch allocator, so this is not the")
print("simulator's footprint -- use nvidia-smi for the process total.")
print(f"\nbenchmark -> {out}")
