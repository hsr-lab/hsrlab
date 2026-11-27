# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""DEV02-LSC: link-specific safety cost on Physical-v1.1 Grasp (the internal DEV02-LSC plan, section 4).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Dev-only training id ``HSR-Grasp-Physical-LinkCost-v1.1``.

The cost reuses the DEV02-SAFE definitions (``hsrlab.validation.safe_motion``) by import, so it cannot drift from
the stage-2 evaluator:

* **links** -- the monitored links that are not fingers (``safe_motion.LINKS`` minus ``FINGER_LINKS``): palm,
  wrist_roll, wrist_flex, arm_roll, arm_flex. Contact sensing is per articulation BODY and fixed-joint merging folds
  hand_palm_link into wrist_roll_link, so the five links are FOUR sensed bodies (wrist_roll_link, wrist_flex_link,
  arm_roll_link, arm_flex_link). As in the U3 detector (``summarise_episode``: ``contact_link_of_body`` defaults to
  the first link of each body), a wrist_roll_link contact is counted ONCE, under ``palm``; ``wrist_roll`` itself
  never carries a contact. The term's value is therefore in {0, 1, 2, 3, 4}.
* **table force** -- per body and physics substep, ``|net - object-filtered|`` of the ``sm_link_<body>`` sensor,
  exactly as ``SafeMotionProbe._vecs`` / ``_geom_forces`` compute it (sum over the sensor's bodies and filter
  shapes, then the norm of the difference). The GPU filter cannot target the static table (see
  ``safe_motion.add_diagnostic_sensors``).
* **thresholds** -- ``contact_force`` and ``contact_min_physics_steps`` read from
  ``configs/safety/thresholds_stage2.yaml`` (the public copy of the DEV02-SAFE stage-2 thresholds) with
  ``safe_motion.load_thresholds`` when the cfg is built,
  and stored in the term's params (so they appear in the run's ``params/env.yaml``).

Per control step t and body b (``step_contact``)::

    c_b,t = 1  iff  the residual exceeds contact_force on >= contact_min_physics_steps CONSECUTIVE physics
                    substeps INSIDE step t's window (the decimation substeps of step t)

* The window is the sensor history: ``history_length = decimation`` (``add_diagnostic_sensors``), Isaac Lab
  history index 0 = most recent (verified in DEV02-SAFE stage 2: ``sensor_history_check``
  ``max_abs_diff_if_history_newest_first = 0.0``); the term flips it to oldest-first.
* **Substep sampling.** The scene's sensors are LAZY (``InteractiveSceneCfg.lazy_sensor_update = True``): a contact
  sensor pushes a history entry only when its data is read. Nothing reads these sensors between physics substeps
  in a plain env, so without help the "history" would hold one sample per CONTROL step. The term therefore wraps
  ``env.scene.update`` (called once per physics substep inside ``env.step``, after ``sim.step``) and reads its four
  sensors there -- the same read-only refresh ``SafeMotionProbe.install_substep_hook`` performs in stage 2. It only
  reads sensor data; it writes no sim state and draws no random numbers.
* **Step boundary.** Only substeps of step t are seen. A run that straddles the boundary between steps t and t+1
  counts at step t only if >= contact_min_physics_steps of its substeps lie in step t (likewise at t+1). With the
  Grasp plant's decimation 2 and contact_min_physics_steps 2, c_b,t = 1 iff BOTH substeps of step t exceed the
  force. This is the U3 detector applied to each control step's window in isolation; U3 on a whole episode
  (``summarise_episode``) additionally marks a step whose part of a qualifying cross-boundary run is shorter than
  the minimum (e.g. the last substep of t + the first of t+1). The reward cannot see step t+1 when step t is
  rewarded, so it never marks those steps (tests/test_link_safety_cost.py enumerates the cases).
* No event merging (an evaluation construct). Fingers are never read.
* **Reset exemption.** c_b,t = 0 on the first control step of every episode. The term keeps its own per-env flag,
  set in ``reset()`` (``RewardManager.reset`` -> every class term, called from ``_reset_idx``) and cleared after the
  next computation. In ``ManagerBasedRLEnv.step`` the reward is computed after ``episode_length_buf += 1``, so the
  first post-reset computation sees ``episode_length_buf == 1``; the flag is used instead of that test because
  rsl_rl's ``learn(init_at_random_ep_len=True)`` overwrites ``episode_length_buf`` with random values after the
  initial reset, which would leave the first step of every env's first episode unexempted.

Reward: ``weight * sum_b c_b,t`` with weight -10, scaled by ``step_dt`` by the reward manager like every term.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

from hsrlab.validation import safe_motion as sm

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"
PLAN = "DEV02-LSC plan (internal record)"

TERM_NAME = "nonfinger_table_contact"
WEIGHT = -10.0
FAMILY = "grasp"

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 6)))
#: The DEV02-SAFE stage-2 thresholds (unchanged; read, never retyped): the public, byte-identical copy of the
#: DEV02-SAFE evidence file (tests/test_link_safety_cost.py checks the two are equal where both exist).
THRESHOLDS_FILE = os.path.join(_ROOT, "configs", "safety", "thresholds_stage2.yaml")

#: The five non-finger monitored links, in safe_motion order.
NONFINGER_LINKS: tuple[str, ...] = tuple(k for k in sm.LINKS if k not in sm.FINGER_LINKS)
#: Their contact bodies (one sensor each; palm and wrist_roll share wrist_roll_link).
NONFINGER_BODIES: tuple[str, ...] = tuple(dict.fromkeys(sm.LINK_BODY[k] for k in NONFINGER_LINKS))
#: The link each body's contact is reported under (U3: the first monitored link of that body).
REPORTING_LINK: dict[str, str] = {b: next(k for k in sm.LINKS if sm.LINK_BODY[k] == b) for b in NONFINGER_BODIES}
SENSOR_PREFIX = "sm_link_"


def stage2_contact_params(path: str = THRESHOLDS_FILE) -> dict:
    """``contact_force`` (N) and ``min_physics_steps`` from the stage-2 thresholds file (``safe_motion`` loader)."""
    th = sm.load_thresholds(path)
    # summarise_episode: nmin = max(1, int(th.get("contact_min_physics_steps", 1)))
    return {"contact_force": float(th["contact_force"]),
            "min_physics_steps": max(1, int(th.get("contact_min_physics_steps", 1)))}


def step_contact(resid: torch.Tensor, contact_force: float, min_physics_steps: int) -> torch.Tensor:
    """(..., H) per-substep residual table force, OLDEST FIRST -> (...) bool: a run of >= ``min_physics_steps``
    consecutive substeps with force > ``contact_force`` lies inside the window."""
    above = resid > contact_force
    run = torch.zeros(above.shape[:-1], dtype=torch.int64, device=resid.device)
    hit = torch.zeros(above.shape[:-1], dtype=torch.bool, device=resid.device)
    for h in range(above.shape[-1]):
        run = torch.where(above[..., h], run + 1, torch.zeros_like(run))
        hit |= run >= int(min_physics_steps)
    return hit


def residual_history(sensor) -> torch.Tensor:
    """(n, H) residual |net - object-filtered| per substep, OLDEST FIRST, from one ``sm_link_<body>`` sensor's
    history (Isaac Lab history index 0 = most recent). Same reduction as ``SafeMotionProbe._vecs``: sum over the
    sensor's bodies (and filter shapes), then the norm of the difference."""
    d = sensor.data
    net = sm._t(d.net_forces_w_history).float()
    net = net.reshape(net.shape[0], net.shape[1], -1, 3).sum(dim=2)
    fm = sm._t(d.force_matrix_w_history).float()
    fm = fm.reshape(fm.shape[0], fm.shape[1], -1, 3).sum(dim=2)
    return torch.norm(net - fm, dim=-1).flip(-1)


class nonfinger_table_contact(ManagerTermBase):
    """Number of non-finger bodies in table contact during this control step (see the module docstring)."""

    def __init__(self, cfg: RewardTermCfg, env):
        super().__init__(cfg, env)
        if getattr(env, "_physics_handles_decimation", False):
            raise RuntimeError("nonfinger_table_contact samples every physics substep via scene.update; this physics "
                               "backend steps the decimation internally (no per-substep update)")
        self._sensors = [env.scene[SENSOR_PREFIX + b] for b in NONFINGER_BODIES]
        dec = int(env.cfg.decimation)
        for b, s in zip(NONFINGER_BODIES, self._sensors):
            if int(s.cfg.history_length) != dec or not s.cfg.filter_prim_paths_expr:
                raise RuntimeError(f"{SENSOR_PREFIX}{b}: expected the DEV02-SAFE sensor (history_length = decimation "
                                   f"= {dec}, object filter); got {s.cfg.history_length}, {s.cfg.filter_prim_paths_expr}")
        self._first = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.last_contact = torch.zeros(env.num_envs, len(NONFINGER_BODIES), dtype=torch.bool, device=env.device)
        self.last_resid = None
        self._install_substep_refresh(env.scene)

    def _install_substep_refresh(self, scene) -> None:
        orig = scene.update
        sensors = self._sensors

        def update(dt, *a, **k):
            out = orig(dt, *a, **k)
            for s in sensors:
                s.data  # noqa: B018  -- lazy sensor: reading pushes this substep's sample into its history
            return out

        scene.update = update

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._first[env_ids] = True

    def __call__(self, env, contact_force: float, min_physics_steps: int) -> torch.Tensor:
        resid = torch.stack([residual_history(s) for s in self._sensors], dim=1)   # (n, B, H), oldest first
        c = step_contact(resid, contact_force, min_physics_steps)
        c &= ~self._first[:, None]
        self._first[:] = False
        self.last_resid = resid
        self.last_contact = c
        return c.float().sum(dim=1)


def apply_link_cost(env_cfg, weight: float = WEIGHT) -> dict:
    """Cfg B's two additions (in place): the DEV02-SAFE instrumentation and the one reward term. Returns the
    sensor description from ``add_diagnostic_sensors``."""
    if getattr(env_cfg.rewards, TERM_NAME, None) is not None:
        raise AssertionError(f"rewards.{TERM_NAME} already present: applied twice or parent changed")
    info = sm.add_diagnostic_sensors(env_cfg, FAMILY)
    setattr(env_cfg.rewards, TERM_NAME, RewardTermCfg(func=nonfinger_table_contact, weight=float(weight),
                                                      params=stage2_contact_params()))
    return info
