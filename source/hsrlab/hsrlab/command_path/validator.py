# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Command-path safety validator. Pure numpy.

EXPERIMENTAL / V0.2-DEV. It reports two kinds of limit violation SEPARATELY, because they mean different things:

* ``REF_OVER_OPERATIONAL`` -- the emulated JTC reference (what the controller writes to the servo, per 100 Hz tick)
  moves faster than the joint's operational limit. On the HSR-B this is what a robot-side safety cap on commands
  sees; it can happen while the joint itself stays within its limit (the servo saturates and the lead grows).
* ``JOINT_OVER_OPERATIONAL`` / ``JOINT_OVER_VENDOR`` -- the measured (simulated) joint velocity exceeds the
  operational / vendor limit.

Diagnostics (per joint): reference speed (max, p99, median of the moving ticks), measured joint speed (max, p99),
command-state lead |q_cmd - q| and |ref - q| (median, p95, max), ``ref_speed / operational`` (max), and per env: the
controller's pickup count, preemption rate (pickups that cut an unfinished trajectory short) and dropped messages,
and the effective interpolation duration (time between pickups, bounded by the message's time_from_start).
"""

from __future__ import annotations

import numpy as np

#: Tolerance on a speed ratio before a flag is raised (float noise only).
RATIO_TOL = 1e-6


def _stats(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return {"median": None, "p95": None, "p99": None, "max": None}
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "p99": float(np.percentile(x, 99)),
            "max": float(x.max())}


def reference_speed(ref_q, tick_dt: float, valid=None):
    """|Δref| / tick_dt between consecutive ticks; ``ref_q`` (T, ...) per tick; ``valid`` (T-1, ...) masks pairs."""
    r = np.asarray(ref_q, dtype=np.float64)
    s = np.abs(np.diff(r, axis=0)) / tick_dt
    if valid is not None:
        s = np.where(np.asarray(valid, dtype=bool), s, 0.0)
    return s


def check(ref_q, tick_dt: float, joint_vel, names, operational: dict, vendor: dict, q=None, q_cmd=None,
          ref_at_step=None, ref_valid=None, step_valid=None, jtc_counters=None, time_from_start_s=None) -> dict:
    """Validate one recorded run.

    ref_q: (T_tick, [E,] J) JTC reference per controller tick. joint_vel: (T_step, [E,] J) measured joint velocity.
    q, q_cmd, ref_at_step: (T_step, [E,] J) measured q, policy command and the reference at the same instants (for
    the lead). ref_valid / step_valid mask out pairs across an env reset. jtc_counters: dict of per-env arrays
    ``pickups``, ``preemptions``, ``dropped`` and the scalar ``seconds``.
    """
    names = list(names)
    rs = reference_speed(ref_q, tick_dt, ref_valid)
    jv = np.abs(np.asarray(joint_vel, dtype=np.float64))
    if step_valid is not None:
        jv = np.where(np.asarray(step_valid, dtype=bool), jv, 0.0)
    per = {}
    flags = {"REF_OVER_OPERATIONAL": False, "JOINT_OVER_OPERATIONAL": False, "JOINT_OVER_VENDOR": False}
    for j, n in enumerate(names):
        rj = rs[..., j].ravel()
        vj = jv[..., j].ravel()
        op, ve = operational.get(n), vendor.get(n)
        row = {"operational_limit": op, "vendor_limit": ve,
               "ref_speed_max": float(rj.max()) if rj.size else 0.0,
               "ref_speed_p99": float(np.percentile(rj, 99)) if rj.size else 0.0,
               "ref_speed_median_moving": float(np.median(rj[rj > 1e-6])) if (rj > 1e-6).any() else 0.0,
               "joint_speed_max": float(vj.max()) if vj.size else 0.0,
               "joint_speed_p99": float(np.percentile(vj, 99)) if vj.size else 0.0}
        if op:
            row["ref_speed_over_operational_max"] = row["ref_speed_max"] / op
            row["ref_ticks_over_operational_frac"] = float((rj > op * (1 + RATIO_TOL)).mean()) if rj.size else 0.0
            row["joint_speed_over_operational_max"] = row["joint_speed_max"] / op
            row["joint_steps_over_operational_frac"] = float((vj > op * (1 + RATIO_TOL)).mean()) if vj.size else 0.0
            row["REF_OVER_OPERATIONAL"] = row["ref_speed_max"] > op * (1 + RATIO_TOL)
            row["JOINT_OVER_OPERATIONAL"] = row["joint_speed_max"] > op * (1 + RATIO_TOL)
            flags["REF_OVER_OPERATIONAL"] |= row["REF_OVER_OPERATIONAL"]
            flags["JOINT_OVER_OPERATIONAL"] |= row["JOINT_OVER_OPERATIONAL"]
        if ve:
            row["joint_speed_over_vendor_max"] = row["joint_speed_max"] / ve
            row["JOINT_OVER_VENDOR"] = row["joint_speed_max"] > ve * (1 + RATIO_TOL)
            flags["JOINT_OVER_VENDOR"] |= row["JOINT_OVER_VENDOR"]
        if q is not None and q_cmd is not None:
            lead = np.abs(np.asarray(q_cmd, dtype=np.float64)[..., j] - np.asarray(q, dtype=np.float64)[..., j])
            row["command_state_lead"] = _stats(lead)
        if q is not None and ref_at_step is not None:
            lead = np.abs(np.asarray(ref_at_step, dtype=np.float64)[..., j] - np.asarray(q, dtype=np.float64)[..., j])
            row["reference_state_lead"] = _stats(lead)
        if q_cmd is not None and ref_at_step is not None:
            lag = np.abs(np.asarray(q_cmd, dtype=np.float64)[..., j] - np.asarray(ref_at_step, dtype=np.float64)[..., j])
            row["command_reference_lag"] = _stats(lag)
        per[n] = row
    out = {"per_joint": per, "flags": {k: bool(v) for k, v in flags.items()}}
    if jtc_counters is not None:
        p = np.asarray(jtc_counters["pickups"], dtype=np.float64)
        pre = np.asarray(jtc_counters["preemptions"], dtype=np.float64)
        dr = np.asarray(jtc_counters.get("dropped", np.zeros_like(p)), dtype=np.float64)
        secs = float(jtc_counters["seconds"])
        out["controller"] = {
            "pickups_per_s": float(p.sum() / max(secs * p.size, 1e-9)),
            "preemption_rate": float(pre.sum() / max(p.sum(), 1.0)),
            "dropped_messages": int(dr.sum()),
            "effective_interpolation_duration_s": (min(time_from_start_s, 1.0 / max(p.sum() / max(secs * p.size, 1e-9), 1e-9))
                                                   if time_from_start_s is not None else None),
        }
    return out
