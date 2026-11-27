# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The enforced v0.1 protocol: ``scripts/evaluate.py --protocol paper-v0.1``.

Until 2026-10-31 the evaluator *recorded* the protocol and refused only a dirty tree; episodes,
envs, seed, gripper mode, eval id and machine were defaults that an audit had to check afterwards
(an internal record §2.3). In v0.1-protocol mode every one of them is a refusal instead, checked
before the simulator starts, so a result that says ``protocol: paper-v0.1`` cannot have been produced
any other way. Development runs keep the old behaviour by leaving ``--protocol`` unset.

Pure functions, so the rules are tested without Isaac Sim (``tests/test_paper_protocol.py``).
"""

from __future__ import annotations

import os
import subprocess

PROTOCOL_ID = "paper-v0.1"

EPISODES = 100
NUM_ENVS = 16
SEED = 1000
SUCCESS_THRESHOLD_M = 0.05  # the evaluator's default; Grasp and PickPlace score from their task config

#: Task families whose policies decide the gripper by a Bernoulli and are scored with it SAMPLED.
SAMPLED_GRIPPER_PREFIXES = ("HSR-PickPlace-", "HSR-MobilePickPlace-")

#: Directories whose untracked files can change what runs. ``git status --untracked-files=no``
#: (the default dirty check) cannot see a new, unimported-by-git module that the code imports.
CODE_DIRS = ("source", "scripts", "configs")


def is_eval_id(task: str) -> bool:
    return "-Play-" in task or "-EvalPlay-" in task


def needs_sampled_gripper(task: str) -> bool:
    return task.startswith(SAMPLED_GRIPPER_PREFIXES)


def reference_hostname(root: str) -> str:
    import yaml

    with open(os.path.join(root, "configs", "reference_platform.yaml")) as fh:
        return yaml.safe_load(fh)["reference"]["name"]


def untracked_code(root: str) -> list[str] | None:
    """Untracked files under the code directories, or None if git cannot answer."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *CODE_DIRS],
                             cwd=root, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return [line[3:] for line in out.stdout.splitlines() if line.startswith("??")]


def violations(*, task: str, episodes: int, num_envs: int, seed: int, success_threshold: float,
               stochastic_gripper: bool, allow_dirty: bool, git: dict, untracked: list[str] | None,
               hostname: str, reference: str) -> list[str]:
    """Every way this invocation departs from the v0.1 protocol. Empty means it may run."""
    v = []
    if (episodes, num_envs, seed) != (EPISODES, NUM_ENVS, SEED):
        v.append(f"--episodes/--num_envs/--seed must be {EPISODES}/{NUM_ENVS}/{SEED}, "
                 f"got {episodes}/{num_envs}/{seed}")
    if success_threshold != SUCCESS_THRESHOLD_M:
        v.append(f"--success_threshold must stay at {SUCCESS_THRESHOLD_M}, got {success_threshold}")
    if not is_eval_id(task):
        v.append(f"{task} is not an eval id (-Play- / -EvalPlay-); training ids keep training-time events")
    if needs_sampled_gripper(task) and not stochastic_gripper:
        v.append(f"{task} is PickPlace-family: --stochastic_gripper is required")
    if not needs_sampled_gripper(task) and stochastic_gripper:
        v.append(f"{task} is not PickPlace-family: --stochastic_gripper is not allowed")
    if allow_dirty:
        v.append("--allow_dirty is never allowed in v0.1-protocol mode")
    if git.get("dirty") is not False:
        v.append(f"the HSRLab tree is dirty or unknown (commit {git.get('commit')})")
    if untracked is None:
        v.append("could not check for untracked code files")
    elif untracked:
        v.append(f"untracked files under {'/'.join(CODE_DIRS)}: {untracked[:5]}")
    if hostname != reference:
        v.append(f"running on {hostname}, not the reference machine {reference}")
    return v
