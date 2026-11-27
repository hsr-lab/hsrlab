# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The tunable PickPlace task: HSR-PickPlace-DGCN-FreeGraspFloor-v0 with patched reward weights.

Why a task variant and not a command-line override
--------------------------------------------------
``scripts/train.py`` refuses Hydra overrides on purpose: Isaac Lab 3.0's rsl_rl entry
point forwards only ``physics=``, ``renderer=`` and ``presets=`` to Hydra and drops
everything else **silently** (an entropy sweep was once launched at three values and
ran three identical configurations). So the reward weights cannot travel on the
command line at all. They travel in a JSON file whose path is in the environment
variable ``HSRLAB_TUNING_PATCH``, read in ``__post_init__`` of a task config that
exists only for the study. Nothing in the benchmark's own task configs is touched.

Read-back
---------
Writing the weights into the config is not proof the environment ran with them. A
curriculum term, :func:`report_progress`, runs on the first reset -- after every
manager is built -- and dumps what ``env.reward_manager`` actually holds to
``HSRLAB_TUNING_READBACK``'s path (and to stdout, prefixed ``[tuning] effective``).
internal file tune_rewards.py (not released) refuses a trial whose read-back does not match the patch
it asked for, so a silently dropped override cannot produce a scored trial.
"""

from __future__ import annotations

import json
import os

import gymnasium as gym

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils.configclass import configclass

from hsrlab.tasks.manager_based.pickplace.agents.rsl_rl_ppo_cfg import (
    HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg,
)
from hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg import (
    HSRPickPlaceFreeGraspEMAEnvCfg,
    HSRPickPlaceFreeGraspEnvCfg,
    HSRPickPlaceReleaseStopRC30EnvCfg,
)

from . import space

PATCH_ENV_VAR = "HSRLAB_TUNING_PATCH"
"""Path to the JSON patch produced by :func:`hsrlab.tuning.space.build_patch`."""

READBACK_ENV_VAR = "HSRLAB_TUNING_READBACK"
"""Path the effective weights, read from the BUILT environment, are written to."""

TASK_ID = "HSR-PickPlace-Tuned-v0"
PLAY_TASK_ID = "HSR-PickPlace-Tuned-Play-v0"
EMA_TASK_ID = "HSR-PickPlace-Tuned-EMA-v0"
EMA_PLAY_TASK_ID = "HSR-PickPlace-Tuned-EMA-Play-v0"
"""The patched rewards on the EMA-filtered action interface -- the interface the
2026-09-25 measurement found to be the one that works."""

RELEASE_CURRICULUM_TASK_ID = "HSR-PickPlace-Tuned-ReleaseCurriculum-v0"
"""Patched rewards on a task that starts from the recorded placed states, so
internal file validate_release_curriculum.py (not released) can measure a tuned configuration's reward
ordering in simulation. Only used to confirm the best trial (see confirm_ordering.py)."""


def load_patch() -> dict:
    """Read the patch file named by ``HSRLAB_TUNING_PATCH``, validating the ordering."""
    path = os.environ.get(PATCH_ENV_VAR)
    if not path:
        raise RuntimeError(
            f"{PATCH_ENV_VAR} is not set. {TASK_ID} exists only for internal file tune_rewards.py (not released); "
            "train the benchmark arm through HSR-PickPlace-DGCN-FreeGraspFloor-v0 instead."
        )
    with open(path) as f:
        patch = json.load(f)
    space.check_ordering(patch)  # never start a run that teaches the policy not to let go
    return patch


def apply_patch(env_cfg, patch: dict) -> None:
    """Apply a patch to a built ``HSRPickPlaceFreeGraspEnvCfg``. Unknown terms are an error."""
    for name, spec in patch.get("rewards", {}).items():
        term = getattr(env_cfg.rewards, name, None)
        if term is None:
            raise KeyError(f"reward term {name!r} is not on this task (terms: "
                           f"{sorted(k for k in env_cfg.rewards.__dict__ if not k.startswith('_'))})")
        if "weight" in spec:
            term.weight = float(spec["weight"])
        for key, value in spec.get("params", {}).items():
            if key not in term.params:
                raise KeyError(f"reward term {name!r} has no parameter {key!r} (has {sorted(term.params)})")
            term.params[key] = float(value)
    for name, spec in patch.get("curriculum", {}).items():
        term = getattr(env_cfg.curriculum, name, None)
        if term is None:
            raise KeyError(f"curriculum term {name!r} is not on this task")
        term.params["weight"] = float(spec["weight"])


METRICS_EVERY_ENV_VAR = "HSRLAB_TUNING_METRICS_EVERY"
"""Environment steps between ``[tuning] metrics`` lines (32 = one PPO iteration here)."""


def report_progress(env, env_ids, path: str) -> float:
    """Curriculum term: dump the built environment's weights once, then its stage rates.

    A curriculum term is used because it is the only manager hook that runs with every
    other manager already constructed, on the very first ``_reset_idx``, without
    touching any task config the benchmark owns.

    The stage rates are re-emitted from ``env.extras["log"]`` -- the very numbers
    ``pickplace_progress`` writes -- rather than read off the trainer's console, because
    rsl-rl's logger only prints the keys that happen to be in an iteration's FIRST
    extras dict (``for key in self.ep_extras[0]``), so ``Metrics/pickplace_*`` silently
    disappears from the console in any iteration that starts without a reset. Emitting
    them here makes the driver's view independent of that.
    """
    _maybe_emit_metrics(env)
    if getattr(env, "_tuning_readback_done", False):
        return 0.0
    env._tuning_readback_done = True
    rm = env.reward_manager
    effective = {}
    for name in rm.active_terms:
        cfg = rm.get_term_cfg(name)
        effective[name] = {
            "weight": float(cfg.weight),
            "params": {k: v for k, v in cfg.params.items() if isinstance(v, (int, float))},
        }
    payload = {
        "task": getattr(env.cfg, "_tuning_task_id", TASK_ID),
        "num_envs": int(env.num_envs),
        "step_dt": float(env.step_dt),
        "episode_length_s": float(env.cfg.episode_length_s),
        "rewards": effective,
        "curriculum": {
            name: {"weight": float(getattr(env.cfg.curriculum, name).params.get("weight", float("nan")))}
            for name in ("action_rate", "joint_vel")
            if getattr(env.cfg.curriculum, name, None) is not None
        },
    }
    payload["hold_rate_per_s"] = space.hold_rate(payload)
    payload["release_rate_per_s"] = space.release_rate(payload)
    payload["release_premium"] = payload["release_rate_per_s"] / payload["hold_rate_per_s"]
    print("[tuning] effective " + json.dumps(payload["rewards"], sort_keys=True), flush=True)
    print(f"[tuning] hold {payload['hold_rate_per_s']:.2f}/s  release {payload['release_rate_per_s']:.2f}/s  "
          f"premium {payload['release_premium']:.3f}", flush=True)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        os.replace(tmp, path)  # atomic: the driver may be polling for it
    return 0.0


def _maybe_emit_metrics(env) -> None:
    """Print ``[tuning] metrics {...}`` at most once every ``METRICS_EVERY_ENV_VAR`` steps.

    Runs before this batch's managers reset, so the values are the ones the previous
    reset published: one reset batch of lag on a 1024-episode rolling window, which is
    nothing. Environments in their first episode are excluded by ``pickplace_progress``
    itself, so nothing here can invent a rate.
    """
    every = int(os.environ.get(METRICS_EVERY_ENV_VAR, "32"))
    step = int(getattr(env, "common_step_counter", 0))
    if step < getattr(env, "_tuning_next_metrics_step", 0):
        return
    env._tuning_next_metrics_step = step + max(1, every)
    log = env.extras.get("log", {})
    stages = {k.removeprefix("Metrics/pickplace_"): float(v)
              for k, v in log.items() if k.startswith("Metrics/pickplace_")}
    if not stages:
        return
    print("[tuning] metrics " + json.dumps({"step": step, **stages}, sort_keys=True), flush=True)


@configclass
class HSRPickPlaceTunedEnvCfg(HSRPickPlaceFreeGraspEnvCfg):
    """HSR-PickPlace-DGCN-FreeGraspFloor-v0's environment with reward weights from a JSON patch.

    Single change against :class:`HSRPickPlaceFreeGraspEnvCfg`: the reward weights (and
    the two curricula that overwrite two of them). Action interface, observations,
    success detector, terminations, episode length and scene are untouched, so a
    configuration found here transfers to the benchmark task by copying weights.
    """

    def __post_init__(self):
        super().__post_init__()
        apply_patch(self, load_patch())
        self.curriculum.tuning_readback = CurrTerm(
            func=report_progress, params={"path": os.environ.get(READBACK_ENV_VAR, "")}
        )


@configclass
class HSRPickPlaceTuningPPORunnerCfg(HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg):
    """The benchmark arm's agent, unchanged except for where it logs and how often it saves.

    Two changes, neither of which touches learning: a separate ``experiment_name`` so a
    study cannot be mistaken for a benchmark run in ``logs/rsl_rl``, and a save interval
    larger than any trial budget so a 60-trial study does not write 1500 checkpoints
    (rsl-rl always saves the final model regardless).
    """

    experiment_name = "hsr_pickplace_tune"
    save_interval = 100000


@configclass
class HSRPickPlaceTunedEnvCfg_PLAY(HSRPickPlaceTunedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceTunedEMAEnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The EMA arm-target filter with reward weights from a JSON patch.

    Why this exists, when the 2026-09-25 confirmation found the tuned rewards do not beat
    the validated ones: the confirmation ran on the UNFILTERED interface, and the arm that
    actually works is the filtered one (mean success 0.59 against 0.39, and the only arm
    whose seed spread is not enormous). The approach penalties are the one reward block
    aimed at the behaviour the user objected to -- the plunge into the table -- and on the
    unfiltered interface they cut the knock rate (0.70 against 0.82) while wrecking the
    score. Whether they cut it on the interface that works is a different question, and
    this config is the only way to ask it.

    Single change against :class:`HSRPickPlaceFreeGraspEMAEnvCfg`: the reward weights and
    the two curricula that overwrite two of them.
    """

    def __post_init__(self):
        super().__post_init__()
        apply_patch(self, load_patch())
        self.curriculum.tuning_readback = CurrTerm(
            func=report_progress, params={"path": os.environ.get(READBACK_ENV_VAR, "")}
        )


@configclass
class HSRPickPlaceTunedEMAEnvCfg_PLAY(HSRPickPlaceTunedEMAEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceTunedReleaseCurriculumEnvCfg(HSRPickPlaceReleaseStopRC30EnvCfg):
    """Release-and-stop + linear descent + 30 % placed starts, with the patched weights.

    The nearest task to the tuned one that internal file validate_release_curriculum.py (not released)
    can drive (it needs the recorded placed-state bank). It differs from
    :class:`HSRPickPlaceTunedEnvCfg` only in ``latch_before_grasp`` and the start-state
    distribution, neither of which enters the hold-versus-release comparison.
    """

    def __post_init__(self):
        super().__post_init__()
        apply_patch(self, load_patch())
        self.curriculum.tuning_readback = CurrTerm(
            func=report_progress, params={"path": os.environ.get(READBACK_ENV_VAR, "")}
        )


def register_tuning_tasks() -> list[str]:
    """``--external_callback`` entry point: register every HSRLab task plus the tuned pair.

    Mirrors ``hsrlab.register_external_tasks`` (which ``scripts/train.py`` uses) and adds
    the two ids above. Returns the arguments it did not consume, i.e. none.
    """
    import hsrlab  # registers the benchmark tasks

    hsrlab.register_tasks()
    for task_id, cfg in (
        (TASK_ID, "HSRPickPlaceTunedEnvCfg"),
        (PLAY_TASK_ID, "HSRPickPlaceTunedEnvCfg_PLAY"),
        (EMA_TASK_ID, "HSRPickPlaceTunedEMAEnvCfg"),
        (EMA_PLAY_TASK_ID, "HSRPickPlaceTunedEMAEnvCfg_PLAY"),
        (RELEASE_CURRICULUM_TASK_ID, "HSRPickPlaceTunedReleaseCurriculumEnvCfg"),
    ):
        if task_id in gym.registry:
            continue
        gym.register(
            id=task_id,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}:{cfg}",
                "rsl_rl_cfg_entry_point": f"{__name__}:HSRPickPlaceTuningPPORunnerCfg",
            },
        )
    return []
