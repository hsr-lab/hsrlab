#!/usr/bin/env python3
# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Train an HSRLab policy.

    python scripts/train.py --task HSR-Reach-v0 --num_envs 1024 --seed 42
    python scripts/train.py --task HSR-Reach-v0 --num_envs 16 --max_iterations 5 --headless
    python scripts/train.py --task HSR-Reach-v0 --rl_library skrl

Any argument not listed above is forwarded verbatim to Isaac Lab's trainer, so
its full CLI -- ``--resume``, ``--checkpoint``, ``--logger wandb``, ``--video``,
``--distributed`` -- works unchanged.

Hydra overrides do NOT work. Isaac Lab 3.0's rsl_rl entry point forwards only
``physics=``, ``renderer=`` and ``presets=`` to Hydra; anything else, including
``agent.algorithm.entropy_coef=0.001``, is dropped silently and the run uses the
default. The wrapper now refuses to start rather than let that happen. To change
a hyper-parameter, edit the task's ``agents/rsl_rl_ppo_cfg.py`` and confirm the
value in the run's ``params/agent.yaml``.
Logs and checkpoints land in Isaac Lab's usual ``logs/<library>/<experiment>``.
"""

import sys

from _launcher import run

if __name__ == "__main__":
    sys.exit(run("train", sys.argv[1:]))
