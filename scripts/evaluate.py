# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate a trained HSRLab checkpoint over N independent episodes.

    ./hsrlab.sh -p scripts/evaluate.py \
        --task HSR-Reach-Play-v0 \
        --checkpoint logs/rsl_rl/hsr_reach/<run>/model_399.pt \
        --episodes 100 --seed 1000

Writes ``results.json`` and ``results.csv`` next to the checkpoint (or to
``--out_dir``). Deliberately separate from training: training-time statistics
are collected under exploration noise, with a curriculum in flight and reward
weights that may still be changing, so they are not a clean measure of what the
policy does. Evaluation runs the deterministic policy from a fixed seed.

Reported per episode, not just in aggregate, so the distribution can be
inspected rather than only its mean -- a 60% success rate made of "reliable in
half the workspace" and one made of "unreliable everywhere" are different
results and should not look identical in a table.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="HSR-Reach-Play-v0")
parser.add_argument("--checkpoint", required=True, help="Path to a trained rsl-rl checkpoint (.pt).")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument(
    "--num_envs", type=int, default=16,
    help="Parallel envs used for evaluation. This is part of the PROTOCOL, not a "
         "performance knob: the episodes are distributed across the parallel envs, so "
         "a different value samples a different episode set. The same checkpoints "
         "score 0.70 at 16 and 0.76 at 32. 16 is what an internal record pins "
         "and what every published HSRLab number was measured at; the default used to "
         "be 32, which silently produced non-conformant results.",
)
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--success_threshold", type=float, default=0.05, help="Position error counted as success (m).")
parser.add_argument("--out_dir", default=None)
parser.add_argument(
    "--stochastic_gripper", action="store_true",
    help="Discrete-gripper policies only: SAMPLE the open/close decision from its Bernoulli (arm stays deterministic). "
         "The deterministic gripper opens only where P(open) > 0.5; a policy that learned to release by opening with "
         "moderate per-step probability (one-way release makes a single open final) needs its decision sampled. "
         "Reported in results.json; never mix with deterministic numbers.",
)
parser.add_argument(
    "--allow_dirty", action="store_true",
    help="Run even though the HSRLab tree has uncommitted changes. Refused by default: the result would record "
         "a commit that is not the code that produced it. Recorded in results.json; never quote such a result.",
)
parser.add_argument(
    "--protocol", choices=("paper-v0.1",), default=None,
    help="Enforce the frozen v0.1 evaluation protocol: refuse anything but 100 episodes / 16 envs / seed 1000 on an eval id, the "
         "gripper mode the task family requires, a clean tree with no untracked code, on the reference machine. "
         "Every v0.1 reference number was produced this way.",
)
parser.add_argument(
    "--keep_policy_observation_noise", action="store_true",
    help="Keep the `policy` group's observation corruption at evaluation, for configs whose noise stands for a "
         "deployment property (the perception arms). OFF by default, so every v0.1 evaluation is unchanged. "
         "Added for known issue N46 (internal note n46_perception_eval_plan); recorded in results.json when set.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import hsrlab  # noqa: E402, F401  -- registers the tasks
from hsrlab.evaluation import provenance  # noqa: E402
from hsrlab.evaluation.episode_stats import make_collector, summarise  # noqa: E402


def main() -> int:
    if not os.path.isfile(args.checkpoint):
        print(f"No checkpoint at {args.checkpoint}", file=sys.stderr)
        return 1
    refusal = provenance.dirty_tree_refusal(provenance.hsrlab_git(), args.allow_dirty)
    if refusal:
        print(f"Refusing to evaluate: {refusal}", file=sys.stderr)
        return 1
    if args.protocol:
        import socket

        from hsrlab.evaluation import paper_protocol as pp

        bad = pp.violations(
            task=args.task, episodes=args.episodes, num_envs=args.num_envs, seed=args.seed,
            success_threshold=args.success_threshold, stochastic_gripper=args.stochastic_gripper,
            allow_dirty=args.allow_dirty, git=provenance.hsrlab_git(),
            untracked=pp.untracked_code(provenance.HSRLAB_ROOT), hostname=socket.gethostname(),
            reference=pp.reference_hostname(provenance.HSRLAB_ROOT))
        if bad:
            print(f"Refusing to evaluate under {args.protocol}:\n  - " + "\n  - ".join(bad), file=sys.stderr)
            return 1

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.seed = args.seed
    # Evaluation must not see training-time observation noise, and must not have
    # the curriculum still moving reward weights underneath it.
    # Robustness configs (hsrlab.randomization, e.g. HSR-Grasp-G5-Perturbed-Play-v0) evaluate WITH their noise.
    if not getattr(env_cfg, "evaluation_keeps_observation_noise", False):
        env_cfg.observations.policy.enable_corruption = False
    for _group in vars(env_cfg.observations):
        # Every group, not just `policy`: the camera arms carry a `depth` group whose corruption (sensor noise and
        # dropout) would otherwise stay on when a training id is evaluated (found in review, 2026-09-18).
        _g = getattr(env_cfg.observations, _group, None)
        if hasattr(_g, "enable_corruption"):
            _g.enable_corruption = False
    if args.keep_policy_observation_noise:
        # N46: opt-in only. The loop above disables corruption in every group regardless of the config's
        # `evaluation_keeps_observation_noise`; this restores it for `policy` alone and refuses a config that
        # has no policy noise to keep, so the flag can never silently do nothing.
        if not hasattr(env_cfg.observations.policy, "enable_corruption"):
            raise SystemExit("--keep_policy_observation_noise: env_cfg.observations.policy has no corruption switch")
        _noisy = [n for n, t in vars(env_cfg.observations.policy).items()
                  if getattr(t, "noise", None) is not None]
        if not _noisy:
            raise SystemExit(f"--keep_policy_observation_noise: {args.task} declares no policy observation noise")
        env_cfg.observations.policy.enable_corruption = True
    # A release-curriculum task starts a share of episodes with the object already placed and gripped, with the
    # pick-and-carry stages pre-latched: those episodes succeed ~0.97 and would inflate a benchmark number with no
    # trace in results.json. `curriculum = None` above does NOT remove it (it is an EventTerm, not a curriculum term).
    _release_start = getattr(env_cfg.events, "release_start", None)
    if _release_start is not None:
        raise SystemExit(
            "Refusing to evaluate a release-curriculum task: `events.release_start` is set, so episodes would start "
            "with the object already placed. Evaluate the matching non-curriculum `-Play-` task instead "
            "(e.g. HSR-PickPlace-DGCN-ReleaseStop-Play-v0)."
        )
    env_cfg.curriculum = None
    if hasattr(env_cfg, "commands") and getattr(env_cfg.commands, "ee_pose", None) is not None:
        # One goal per episode, sampled at reset and never resampled, so the
        # terminal measurement is against the goal the policy actually had time
        # to reach. See HSRReachEnvCfg_PLAY for what happens otherwise.
        env_cfg.commands.ee_pose.resampling_time_range = (1.0e6, 1.0e6)

    from isaaclab_tasks.utils import load_cfg_from_registry

    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    # Required, not optional: rsl-rl 5.0.1 renamed several config fields, and a
    # config built for the older schema reaches the runner as
    # `MLPModel.__init__() got an unexpected keyword argument 'stochastic'`.
    # Isaac Lab's own train/play entry points apply this same shim.
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))

    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=args.device)
    if args.stochastic_gripper and not hasattr(getattr(policy, "distribution", None), "_logit"):
        raise SystemExit("--stochastic_gripper needs a discrete-gripper (GaussianBernoulli) policy.")

    # Per-task, chosen explicitly: Reach measures error against a pose command,
    # Grasp measures staged contact outcomes against an object, and the grasp
    # environment has no command manager at all -- a single collector that
    # assumed one would simply crash on it.
    collector = make_collector(
        args.task,
        num_envs=args.num_envs,
        target_episodes=args.episodes,
        step_dt=env.unwrapped.step_dt,
        success_threshold=args.success_threshold,
    )

    # RslRlVecEnvWrapper.get_observations() returns a TensorDict, not a
    # (obs, extras) pair, and step() returns four values, not gymnasium's five.
    # The gripper draw gets its OWN generator, seeded from --seed: on the global generator it would consume the same
    # stream as the environment's reset randomisation, so a sampled run and a deterministic run of one checkpoint
    # would see different episode sequences and could not be compared episode by episode (audit, 2026-09-18).
    _gripper_rng = torch.Generator(device=args.device)
    _gripper_rng.manual_seed(args.seed)

    obs = env.get_observations()
    print(f"\nEvaluating {args.task} for {args.episodes} episodes "
          f"({args.num_envs} parallel envs, seed {args.seed})\n")
    with torch.inference_mode():
        while not collector.done:
            actions = policy(obs)
            if args.stochastic_gripper:
                policy(obs, stochastic_output=True)  # updates the distribution; sample discarded
                gripper_open = torch.bernoulli(torch.sigmoid(policy.distribution._logit), generator=_gripper_rng)
                actions = actions.clone()
                actions[:, -1] = gripper_open * 2.0 - 1.0
            obs, _, dones, _ = env.step(actions)
            collector.record(env.unwrapped, dones)
    env.close()

    summary, episodes = summarise(collector)
    print(summary.report())

    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.checkpoint))
    os.makedirs(out_dir, exist_ok=True)
    payload = {
        "task": args.task,
        "checkpoint": os.path.abspath(args.checkpoint),
        # The path names a run directory, not its contents; the hash is what a frozen baseline pins.
        "checkpoint_sha256": hashlib.sha256(open(args.checkpoint, "rb").read()).hexdigest(),
        "allow_dirty": args.allow_dirty,
        # Set only when every v0.1-protocol check passed before the run (hsrlab.evaluation.paper_protocol).
        "protocol": args.protocol,
        "episodes_requested": args.episodes,
        "episodes_collected": len(episodes),
        "seed": args.seed,
        "num_envs": args.num_envs,
        "success_threshold_m": args.success_threshold,
        "gripper_decision": "sampled" if args.stochastic_gripper else "deterministic",
        "release_curriculum": None,  # enforced above: evaluation never runs a placed-start curriculum
        **({"policy_observation_noise_kept": True} if args.keep_policy_observation_noise else {}),
        "summary": summary.as_dict(),
        "platform": provenance.collect(env_cfg),
    }
    # Record the criterion the collector actually applied, not the one requested.
    # For Grasp, `--success_threshold` is discarded and the thresholds come from
    # the task config; a stored result that does not say which numbers scored it
    # cannot be compared against a later one. Two published Grasp figures were
    # scored at 0.06/0.09 while the trainer optimised 0.07/0.105.
    for field in ("grasp_threshold", "max_span", "lift_height"):
        if hasattr(collector, field):
            payload[f"{field}_m"] = getattr(collector, field)
    json_path = os.path.join(out_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    csv_path = os.path.join(out_dir, "results.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(episodes[0].keys()))
        w.writeheader()
        w.writerows(episodes)
    print(f"\nresults -> {json_path}\n            {csv_path}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    simulation_app.close(exit_code=code)
    sys.exit(code)
