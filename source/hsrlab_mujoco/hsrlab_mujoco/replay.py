# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Replay a trial (the JTC-emulated reference the real servo received) through the MuJoCo plant.

Mirrors internal file calarm_replay.py (not released) (the Isaac half of release test T4) and the studies' ``sim_batch.py``:
- one independent simulation per trial (Isaac: one env per trial);
- the replayed joint's target = the JTC-emulated reference at the last 100 Hz tick at or before (t - delay), else the
  trial's start value. Isaac evaluates it at each 1/120 s physics step's start; MuJoCo evaluates it at each MuJoCo
  step's start (1/4800 s), the same reference stream sampled at this simulator's step;
- the other arm joints are held at the trial's values, and the torso target is 0.5 x the arm_lift target;
- initial state: the held values, the trial's start value, torso 0.5 x lift, zero velocity; then settle 2.0 s and a
  1.0 s pre-hold before t = 0;
- OUTPUT sampling identical to Isaac: ``t = (k + 1) / 120 - prehold`` for k = 0 .. n_run - 1, with
  ``n_run = round((prehold + max t_end) * 120) + 1``. Q, V are the joint position and velocity at those instants.

:func:`save_npz` writes the same keys the Isaac replay writes (``t``, ``Q``, ``V``, ``trials``, ``joint``, ``plant``),
so internal file test_release_calarm.py (not released)::score`` scores a MuJoCo replay unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from hsrlab_mujoco import ARM_JOINTS, LIFT_JOINT, TORSO_JOINT, TORSO_RATIO
from hsrlab_mujoco import plant as P

OUT_DT = 1.0 / 120.0          # the Isaac task physics step = the replay's output sample period
SETTLE_S = 2.0
PREHOLD_S = 1.0


def reference_on_grid(case: dict, times: np.ndarray, delay: float) -> np.ndarray:
    """ZOH of the 100 Hz reference at ``times - delay`` (the Isaac replay's rule, ``searchsorted(..., 'right') - 1``)."""
    rt, rq = np.asarray(case["ref_t"], float), np.asarray(case["ref_q"], float)
    idx = np.searchsorted(rt, times - delay + 1e-9, side="right") - 1
    return np.where(idx >= 0, rq[np.clip(idx, 0, None)], float(case["q_start"]))


def output_grid(t_end_max: float, prehold_s: float = PREHOLD_S, out_dt: float = OUT_DT) -> tuple[np.ndarray, int]:
    n_run = int(round((prehold_s + t_end_max) / out_dt)) + 1
    return (np.arange(n_run) + 1) * out_dt - prehold_s, n_run


def replay_case(model, idx: dict, plant: P.Plant, joint: str, case: dict, n_run: int,
                settle_s: float = SETTLE_S, prehold_s: float = PREHOLD_S, out_dt: float = OUT_DT):
    """(Q, V) of ``joint`` on the output grid for one trial."""
    import mujoco  # noqa: PLC0415

    dt = model.opt.timestep
    sub = int(round(out_dt / dt))
    if abs(sub * dt - out_dt) > 1e-12:
        raise ValueError(f"MuJoCo timestep {dt} does not divide the output period {out_dt}")
    n_settle = int(round(settle_s / dt))
    n_steps = n_run * sub
    t_start = np.arange(n_steps) * dt - prehold_s                 # start time of each MuJoCo step
    u = reference_on_grid(case, t_start, plant.drives[joint].delay)
    d = mujoco.MjData(model)
    held = {j: float(case["held"][j]) for j in ARM_JOINTS if j != joint}
    q0 = dict(held)
    q0[joint] = float(case["q_start"])
    q0[TORSO_JOINT] = TORSO_RATIO * q0[LIFT_JOINT]
    for j, v in q0.items():
        d.qpos[idx[j]["qadr"]] = v
    d.qvel[:] = 0.0
    ctrl = np.zeros(model.nu)
    for j, v in q0.items():
        ctrl[idx[j]["aid"]] = v
    a_j, a_t = idx[joint]["aid"], idx[TORSO_JOINT]["aid"]
    qa, da = idx[joint]["qadr"], idx[joint]["dof"]
    d.ctrl[:] = ctrl
    mujoco.mj_forward(model, d)
    for j, jd in plant.drives.items():
        if jd.gravity_ff:
            if j != LIFT_JOINT:
                raise ValueError(f"gravity_ff is defined for {LIFT_JOINT} only (constant load), not {j}")
            k = idx[j]["dof"]
            d.qfrc_applied[k] = float(d.qfrc_bias[k])     # zero velocity: qfrc_bias = the gravity load
    for _ in range(n_settle):
        mujoco.mj_step(model, d)
        P.clamp_velocity(d, idx, plant)
    Q = np.empty(n_run)
    V = np.empty(n_run)
    lift = joint == LIFT_JOINT
    for k in range(n_steps):
        d.ctrl[a_j] = u[k]
        if lift:
            d.ctrl[a_t] = TORSO_RATIO * u[k]
        mujoco.mj_step(model, d)
        P.clamp_velocity(d, idx, plant)
        if (k + 1) % sub == 0:
            i = (k + 1) // sub - 1
            Q[i] = d.qpos[qa]
            V[i] = d.qvel[da]
    if not (np.all(np.isfinite(Q)) and np.all(np.isfinite(V))):
        raise FloatingPointError(f"{case.get('id')}: non-finite replay under plant {plant.label}")
    return Q, V


def replay(cases: list[dict], joint: str, plant: P.Plant, mjcf_path: str | None = None,
           settle_s: float = SETTLE_S, prehold_s: float = PREHOLD_S) -> dict:
    """Replay every case; returns the Isaac-replay-shaped result (t, Q[n_run, N], V, trials, joint, plant, ...)."""
    import mujoco  # noqa: PLC0415

    if joint not in ARM_JOINTS:
        raise ValueError(joint)
    model, idx = P.load_model(plant, mjcf_path)
    tgrid, n_run = output_grid(max(c["t_end"] for c in cases), prehold_s)
    Q = np.zeros((n_run, len(cases)))
    V = np.zeros((n_run, len(cases)))
    for e, c in enumerate(cases):
        Q[:, e], V[:, e] = replay_case(model, idx, plant, joint, c, n_run, settle_s, prehold_s)
    return {"t": tgrid, "Q": Q, "V": V, "trials": [c["id"] for c in cases], "joint": joint, "plant": plant.label,
            "plant_json": P.dumps(plant), "delay": plant.drives[joint].delay, "physics_dt": model.opt.timestep,
            "output_dt": OUT_DT, "mujoco_version": mujoco.__version__}


def save_npz(result: dict, out: str, cases_sha256: str | None = None) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(out, t=result["t"], Q=result["Q"], V=result["V"], trials=json.dumps(result["trials"]),
                        joint=result["joint"], plant=result["plant"], plant_json=result["plant_json"],
                        delay=result["delay"], physics_dt=result["physics_dt"], output_dt=result["output_dt"],
                        mujoco_version=result["mujoco_version"], cases_sha256=cases_sha256 or "")
    return out


def result_sha256(result: dict) -> str:
    h = hashlib.sha256()
    for k in ("t", "Q", "V"):
        h.update(np.ascontiguousarray(result[k], dtype=np.float64).tobytes())
    h.update(json.dumps(result["trials"]).encode())
    return h.hexdigest()


__all__ = ["OUT_DT", "PREHOLD_S", "SETTLE_S", "output_grid", "reference_on_grid", "replay", "replay_case",
           "result_sha256", "save_npz"]
