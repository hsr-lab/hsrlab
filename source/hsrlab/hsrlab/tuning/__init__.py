# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Reward-weight tuning for HSR-PickPlace (see internal note reward_tuning).

Two halves that must not be merged:

- :mod:`hsrlab.tuning.space` -- the search space, the patch format and the reward
  ordering constraint. Pure Python, no Isaac Lab, no optuna: the Optuna driver
  (internal file tune_rewards.py (not released)) loads it by path from a plain venv.
- :mod:`hsrlab.tuning.env_cfg` -- the task variant that applies a patch. Imports
  Isaac Lab, so it is only importable inside the simulator's interpreter and is
  NOT imported here.

``register_tuning_tasks`` is the ``--external_callback`` Isaac Lab's trainer is given;
importing it pulls in Isaac Lab, which is why it is imported lazily.
"""

from __future__ import annotations

__all__ = ["register_tuning_tasks", "space"]

from . import space  # noqa: F401  (dependency-free, always safe to import)


def register_tuning_tasks() -> list[str]:
    """Entry point for ``--external_callback``. See :mod:`hsrlab.tuning.env_cfg`."""
    from .env_cfg import register_tuning_tasks as _register

    return _register()
