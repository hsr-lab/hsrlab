# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Policy compatibility checker: may this checkpoint be evaluated on that task, and what IS the result?

    ./hsrlab.sh -p scripts/check_policy_compatibility.py --checkpoint logs/rsl_rl/<exp>/<run>/model_2999.pt \\
        --task HSR-PickPlace-Physical-Play-v1
    ./hsrlab.sh -p scripts/check_policy_compatibility.py --checkpoint <model.pt> --task <eval id> \\
        --train-task HSR-Grasp-G5-v0          # when the run dir has no params/env.yaml
    ... --build                               # also build the target env (num_envs 1) to read real dims

The training side is read from ``params/env.yaml`` / ``params/agent.yaml`` next to the checkpoint
(rsl_rl writes them at train time), so it is what was actually trained, whatever the code says
today; ``--train-task`` is the fallback. The evaluation side is the target id's env cfg.

Prints STRUCTURE and DYNAMICS comparisons and a VERDICT block:
  STRUCTURAL COMPATIBILITY PASS/FAIL; DYNAMICS MATCH PASS/FAIL;
  RESULT CLASS: same-profile evaluation | TRANSFER / PHYSICAL-FIDELITY EVALUATION — NOT A BASELINE | INCOMPATIBLE
Exit 2 on INCOMPATIBLE, 1 on a tool error, else 0. See internal note policy_compatibility.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "source", "hsrlab"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", required=True, help="evaluation task id")
parser.add_argument("--train-task", default=None, help="training task id (fallback when the run dir has no params/)")
parser.add_argument("--json", default=None)
parser.add_argument("--build", action="store_true", help="build the target env (num_envs 1) to read obs/action dims")

if "--build" in sys.argv:
    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    simulation_app = AppLauncher(vars(args)).app
else:
    args = parser.parse_args()
    simulation_app = None


def _cfg_class(task_id, key="env_cfg_entry_point"):
    import gymnasium as gym

    ep = gym.registry[task_id].kwargs[key]
    if callable(ep):
        return ep
    mod, cls = ep.split(":")
    return getattr(importlib.import_module(mod), cls)


def _agent_normalizer(agent) -> bool | None:
    """obs normalisation flag of an rsl_rl agent cfg (object or dict), across rsl_rl layouts."""
    get = (lambda o, k: o.get(k) if isinstance(o, dict) else getattr(o, k, None))  # noqa: E731
    actor = get(agent, "actor")
    if actor is not None and get(actor, "obs_normalization") is not None:
        return bool(get(actor, "obs_normalization"))
    pol = get(agent, "policy")
    if pol is not None and get(pol, "actor_obs_normalization") is not None:
        return bool(get(pol, "actor_obs_normalization"))
    if get(agent, "empirical_normalization") is not None:
        return bool(get(agent, "empirical_normalization"))
    return None


def _reward_terms(d):
    return sorted(k for k, v in (d.get("rewards") or {}).items() if isinstance(v, dict) and "func" in v)


def identify_train_task(env_dict, agent_dict):
    """Registered non-Play ids whose CURRENT cfg matches the run's env.yaml on the policy-relevant
    fields (actions, actor obs layout, actuators, plant, control rate, reward terms)."""
    import gymnasium as gym

    from hsrlab.audit import compat as C

    exp = (agent_dict or {}).get("experiment_name")
    s0 = C.summarize_env(env_dict)
    r0 = _reward_terms(env_dict)
    key = lambda s: (json.dumps(s["actions"], sort_keys=True, default=str),  # noqa: E731
                     [(t["name"], t["func"], t["joint_names"]) for t in s["actor_terms"]],
                     json.dumps(s["actuators"], sort_keys=True, default=str), s["plant"], s["control_hz"])
    k0 = key(s0)
    exact, near = [], []
    for tid in sorted(t for t in gym.registry if t.startswith("HSR-") and "-Play-" not in t):
        kw = gym.registry[tid].kwargs
        try:
            if exp:
                ag = _cfg_class(tid, "rsl_rl_cfg_entry_point")()
                if getattr(ag, "experiment_name", None) != exp:
                    continue
            d = _cfg_class(tid)().to_dict()
        except Exception:
            continue
        s = C.summarize_env(d)
        if key(s) == k0:
            (exact if _reward_terms(d) == r0 else near).append(tid)
        del kw
    if agent_dict and len(exact) > 1:
        dist = ((agent_dict.get("actor") or {}).get("distribution_cfg") or {}).get("class_name")
        gamma = (agent_dict.get("algorithm") or {}).get("gamma")
        keep = []
        for tid in exact:
            ag = _cfg_class(tid, "rsl_rl_cfg_entry_point")().to_dict()
            d2 = ((ag.get("actor") or {}).get("distribution_cfg") or {}).get("class_name")
            g2 = (ag.get("algorithm") or {}).get("gamma")
            if (dist is None or str(d2) == str(dist)) and (gamma is None or g2 == gamma):
                keep.append(tid)
        exact = keep or exact
    return exact, near


def frozen_lookup(ckpt, digest=None):
    """configs/frozen_baselines.yaml entries listing this checkpoint path:
    ``[(entry, task, eval_task, classification, sha256 matches)]``."""
    import yaml

    rel = os.path.relpath(os.path.abspath(ckpt), ROOT)
    hits = []
    try:
        data = yaml.safe_load(open(os.path.join(ROOT, "configs", "frozen_baselines.yaml")))
    except Exception:
        return hits
    for name, e in (data or {}).items():
        if not isinstance(e, dict):
            continue
        for c in e.get("checkpoints") or []:
            if isinstance(c, dict) and c.get("path") == rel:
                ok = None if digest is None or not c.get("sha256") else (c["sha256"] == digest)
                hits.append((f"frozen_baselines.{name}", e.get("task"), e.get("eval_task"), e.get("classification"), ok))
    # an internal record (generated from the two registries): matched by sha256,
    # so a checkpoint copied to another path is still recognised.
    try:
        meta = yaml.safe_load(open(os.path.join(ROOT, "configs", "pretrained_checkpoints.yaml")))
    except Exception:
        meta = None
    for c in (meta or {}).get("checkpoints") or []:
        if not isinstance(c, dict):
            continue
        if (digest and c.get("sha256") == digest) or (not hits and c.get("local_path") == rel):
            ok = None if digest is None or not c.get("sha256") else (c["sha256"] == digest)
            hits.append((f"pretrained_checkpoints.{c.get('id')}", c.get("train_task"), c.get("eval_task"),
                         c.get("class"), ok))
    return hits


def main() -> int:
    import gymnasium as gym
    import torch

    import hsrlab.tasks  # noqa: F401
    from hsrlab.audit import compat as C
    from hsrlab.audit import rules as R

    ck = os.path.abspath(args.checkpoint)
    if not os.path.isfile(ck):
        print(f"checkpoint not found: {ck}", file=sys.stderr)
        return 1
    if args.task not in gym.registry:
        print(f"task id not registered: {args.task}", file=sys.stderr)
        return 1
    info = C.checkpoint_info(torch.load(ck, map_location="cpu", weights_only=False))
    env_yaml, agent_yaml = C.run_params(ck)
    out = {"checkpoint": ck, "sha256": C.sha256(ck), "checkpoint_info": info, "eval_task": args.task}
    lines = ["HSRLab policy compatibility (EXPERIMENTAL / V0.2-DEV tool output)",
             f"  checkpoint: {os.path.relpath(ck, ROOT)} (iter {info['iter']}, sha256 {out['sha256'][:12]}, {info['format']})",
             f"  network: actor {info['actor_in']} -> {info['actor_out']}, std {info['std_dim']}, "
             f"obs normaliser {'yes' if info['actor_normalizer'] else 'no'}; critic in {info['critic_in']}"]
    # --- training side --------------------------------------------------------------------------
    agent_dict = None
    if env_yaml:
        train_dict = C.load_yaml(env_yaml)
        agent_dict = C.load_yaml(agent_yaml) if agent_yaml else None
        exact, near = identify_train_task(train_dict, agent_dict)
        src = f"run dir params/env.yaml ({os.path.relpath(env_yaml, ROOT)})"
        ident = (f"identified as {exact[0]}" if len(exact) == 1 else
                 f"matches {exact}" if exact else
                 (f"no exact match (reward terms differ from today's code); same env structure as "
                  f"{len(near)} ids, e.g. {near[:4]}") if near else
                 "no registered id matches the current code (cfg changed since training?)")
        train_label = exact[0] if len(exact) == 1 else (args.train_task or "(from env.yaml)")
        if args.train_task and exact and args.train_task not in exact:
            ident += f"; WARNING --train-task {args.train_task} does not match the run's env.yaml"
        train_norm = _agent_normalizer(agent_dict) if agent_dict else None
    elif args.train_task or [h for h in frozen_lookup(ck, out["sha256"]) if h[1]]:
        if not args.train_task:
            h = [h for h in frozen_lookup(ck, out["sha256"]) if h[1]][0]
            args.train_task = h[1]
            how = f"registry `{h[0]}` (run dir has no params/)"
        else:
            how = "--train-task (run dir has no params/)"
        if args.train_task not in gym.registry:
            print(f"--train-task not registered: {args.train_task}", file=sys.stderr)
            return 1
        train_dict = _cfg_class(args.train_task)().to_dict()
        src = how + "; the CURRENT cfg of that id is assumed to be what was trained"
        ident, train_label = "", args.train_task
        train_norm = _agent_normalizer(_cfg_class(args.train_task, "rsl_rl_cfg_entry_point")())
    else:
        print("run dir has no params/env.yaml; pass --train-task <id>", file=sys.stderr)
        return 1
    fb = frozen_lookup(ck, out["sha256"])
    lines.append(f"  training task: {train_label} -- from {src}" + (f"; {ident}" if ident else ""))
    if fb:
        lines.append("  registry: " + "; ".join(
            f"{n}: task {t}, eval {e}, class {c}, sha256 "
            f"{'matches' if ok else ('MISMATCH' if ok is False else 'not recorded')}" for n, t, e, c, ok in fb))
    lines.append(f"  evaluation task: {args.task}")
    train = C.summarize_env(train_dict)
    tcls = _cfg_class(args.task)
    tcfg = tcls()
    target_dict = tcfg.to_dict()
    target = C.summarize_env(target_dict)
    if getattr(tcfg, "robot_profile", None):
        target["robot_profile"] = tcfg.robot_profile
    target_norm = _agent_normalizer(_cfg_class(args.task, "rsl_rl_cfg_entry_point")())
    t_asset, e_asset = C.asset_max_velocities(train["usd_path"]), C.asset_max_velocities(target["usd_path"])
    if not t_asset and train["plant"] == target["plant"]:
        t_asset = e_asset  # train asset path from another machine: same plant, same generated asset
    dims = None
    if args.build:
        cfg = tcls()
        cfg.scene.num_envs = 1
        env = gym.make(args.task, cfg=cfg).unwrapped
        dims = {"action_dim": env.action_manager.total_action_dim,
                "actor_obs_dim": int(env.observation_manager.group_obs_dim["policy"][0])}
        env.close()
    srows = C.compare_structure(info, train, target, dims, target_norm)
    if train_norm is not None and train_norm != info["actor_normalizer"]:
        srows.append({"check": "train agent normaliser == checkpoint", "ok": None,
                      "detail": f"agent.yaml obs_normalization={train_norm}, checkpoint normaliser={info['actor_normalizer']}"})
    drows = C.compare_dynamics(train, target, t_asset, e_asset)
    v = C.verdict(srows, drows)
    tp, ep = C.profile_of_summary(train, t_asset), C.profile_of_summary(target, e_asset)
    lines.append("")
    lines.append("[Structure]")
    for r in srows:
        st = "PASS" if r["ok"] else ("FAIL" if r["ok"] is False else "INFO")
        lines.append(f"{st} {r['check']}: {r['detail']}")
    lines.append("")
    lines.append("[Dynamics]  (train | evaluation)")
    for r in drows:
        st = "SAME" if r["ok"] else "DIFF"
        extra = f"  -- {r['detail']}" if r["detail"] else ""
        if r["ok"] and r["train"] == r["target"]:
            lines.append(f"{st} {r['check']}: {r['train']}{extra}")
        else:
            lines.append(f"{st} {r['check']}: {r['train']} | {r['target']}{extra}")
    lines.append(f"INFO profile: train {tp} | evaluation {ep}")
    lines.append(f"INFO HSR-C variant: train {C.PLANT_LABEL.get(train['plant'], train['plant'])} | "
                 f"evaluation {C.PLANT_LABEL.get(target['plant'], target['plant'])}")
    lines += ["", "VERDICT",
              f"  STRUCTURAL COMPATIBILITY: {'PASS' if v['structural'] else 'FAIL'}",
              f"  DYNAMICS MATCH: {'PASS' if v['dynamics'] else 'FAIL'}",
              f"  RESULT CLASS: {v['result_class']}",
              f"  registry class: {C.REGISTRY_CLASS[v['result_class']]}"]
    if v["result_class"] != R.RESULT_INCOMPATIBLE and ep == "physical-v1":
        lines.append("  label: EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE")
    print("\n".join(lines))
    out.update({"train_task": train_label, "train_source": src, "train_identification": ident, "frozen_baselines": fb,
                "train_profile": tp, "eval_profile": ep, "structure": srows, "dynamics": drows, "verdict": v})
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2, default=str)
            fh.write("\n")
        print(f"json -> {args.json}")
    return v["exit_code"]


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        import traceback

        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    if simulation_app is not None:
        simulation_app.close(exit_code=code)
    sys.exit(code)
