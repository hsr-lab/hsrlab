# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""One episode's safety violations and motion-efficiency metrics, from its recorded trace (spec §6.2, §6.3).

Pure numpy, so every rule is unit-tested on fabricated traces (``tests/test_bench_metrics.py``).

Trace (one env, one episode of T control steps, H = decimation physics steps per control step):

=========  ==========  ==================================================================================
key        shape       content
=========  ==========  ==================================================================================
``tf``     (T, H, B)   table force per contact body per physics step, N: ``|net - filtered|`` (filtered
                       against the family's object, if it has one)
``excuse`` (T, H)      the finger location rule holds at that physics step (inside one of the family plug-in's
                       excuse zones, ``FamilyPlugin.finger_excuse``)
``clear``  (T, H, L)   signed distance of each monitored link's collision points to the table slab, m
``q``      (T, 5)      arm joints after each control step (arm_lift, arm_flex, arm_roll, wrist_flex, wrist_roll)
``q0``     (5,)        arm joints written by the reset (the manifest's values when injected)
``cmd``    (T, 5)      commanded arm joint position targets applied in each control step
``cmd0``   (5,)        the targets set at reset
``ee``     (T, 3)      hand (ee_frame) point after each control step, env frame, m
=========  ==========  ==================================================================================

Control step ``t`` (1-based) holds physics steps ``(t-1)*H .. t*H-1``. ``success_step`` is the 1-based control step
on which success first holds (the family plug-in converts its task's own count; 0 only for a success already at the
first measurement, before any control step); "before success" means at or before it.
"""

from __future__ import annotations

import numpy as np

ARM_JOINTS = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
PRISMATIC = np.array([True, False, False, False, False])
REVOLUTE_IDX = [1, 2, 3, 4]
ARM_IDX = [1, 2]
WRIST_IDX = [3, 4]


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs of a 1-D bool array as [start, end) pairs."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def count_reversals(x: np.ndarray, min_step: float = 1e-3, deadband: int = 3) -> int:
    """Direction reversals of a 1-D trajectory (spec §6.3): sign changes of the per-control-step change, counting
    only steps with |dx| > ``min_step``. After a counted reversal the next ``deadband`` control steps are
    suppressed: they cannot count and they do not update the reference direction."""
    d = np.diff(np.asarray(x, dtype=float))
    last, cool, n = 0, 0, 0
    for v in d:
        if cool > 0:
            cool -= 1
            continue
        if not abs(v) > min_step:
            continue
        s = 1 if v > 0 else -1
        if last != 0 and s != last and cool == 0:
            n += 1
            cool = int(deadband)
        last = s
    return n


def v1_events(tf: np.ndarray, excuse: np.ndarray, body_is_finger, th: dict, H: int,
              bodies_out: list | None = None) -> list[tuple[int, int]]:
    """V1 undesired table contact: merged events as inclusive physics-step intervals [first, last].

    Per body: a run of physics steps with table force > ``table_contact_force_N`` (not excused) counts when it
    lasts >= ``table_contact_min_physics_steps`` or contains a step > ``table_contact_force_always_N``.
    Excused (finger bodies only): the location rule holds. Qualifying runs of all bodies are united; events
    less than ``contact_event_merge_control_steps`` control steps apart are merged."""
    T = tf.shape[0]
    f = tf.reshape(T * H, -1)
    ex = excuse.reshape(T * H).astype(bool)
    thr, hard = float(th["table_contact_force_N"]), float(th["table_contact_force_always_N"])
    min_run = int(th["table_contact_min_physics_steps"])
    qual = np.zeros(T * H, dtype=bool)
    for b in range(f.shape[1]):
        allowed = ex if body_is_finger[b] else np.zeros_like(ex)
        m = (f[:, b] > thr) & ~allowed
        for s, e in runs(m):
            if e - s >= min_run or bool((f[s:e, b] > hard).any()):
                qual[s:e] = True
                if bodies_out is not None and b not in bodies_out:
                    bodies_out.append(b)
    ev = [(s, e - 1) for s, e in runs(qual)]
    gap = int(th["contact_event_merge_control_steps"])
    merged: list[list[int]] = []
    for s, e in ev:
        if merged and (s // H) - (merged[-1][1] // H) < gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]


def v3_first_step(q_all: np.ndarray, limits: np.ndarray, th: dict, control_dt: float) -> int | None:
    """V3: 1-based control step at which an arm joint's displacement speed first satisfies the rule
    (> ratio x vendor limit on >= N consecutive control steps, or for > total_s in total); None if never."""
    speed = np.abs(np.diff(q_all, axis=0)) / control_dt          # (T, 5)
    over = speed > float(th["actuator_speed_ratio"]) * limits[None, :]
    n_run, tot = int(th["actuator_violation_min_control_steps"]), float(th["actuator_violation_total_s"])
    first = None
    for j in range(over.shape[1]):
        cand = []
        for s, e in runs(over[:, j]):
            if e - s >= n_run:
                cand.append(s + n_run)            # 1-based step that completes the run
                break
        c = np.cumsum(over[:, j]) * control_dt
        hit = np.flatnonzero(c > tot + 1e-9)
        if hit.size:
            cand.append(int(hit[0]) + 1)
        if cand:
            first = min(cand) if first is None else min(first, min(cand))
    return first


def _r(x, nd=6):
    return None if x is None else round(float(x), nd)


def _window(tr: dict, k: int, cfg: dict, events, nonfinger_clear_ps) -> dict:
    """Efficiency metrics over control steps 1..k (spec §6.3)."""
    th, dt, pdt, H = cfg["th"], cfg["control_dt"], cfg["physics_dt"], cfg["H"]
    q_all = np.vstack([tr["q0"][None, :], tr["q"][:k]])
    dq = np.abs(np.diff(q_all, axis=0))
    trav = dq.sum(axis=0)
    c_all = np.vstack([tr["cmd0"][None, :], tr["cmd"][:k]])
    dc = np.abs(np.diff(c_all, axis=0)).sum(axis=0)
    ee = tr["ee"][:k]
    path = float(np.linalg.norm(np.diff(ee, axis=0), axis=1).sum()) if k >= 2 else 0.0
    lo, hi = cfg["joint_lo"], cfg["joint_hi"]
    margin = np.where(PRISMATIC, float(th["joint_limit_margin_m"]), float(th["joint_limit_margin_rad"]))
    qk = tr["q"][:k]
    near = ((qk - lo[None, :]) < margin[None, :]) | ((hi[None, :] - qk) < margin[None, :])
    rev = sum(count_reversals(q_all[:, j], float(th["reversal_min_step"]), int(th["reversal_deadband_steps"]))
              for j in range(q_all.shape[1]))
    table = nonfinger_clear_ps is not None
    c = nonfinger_clear_ps[: k * H] if table else np.zeros(0)
    ev = [(s, e) for s, e in events if s // H + 1 <= k]
    return {
        "total_joint_travel_rad": _r(trav[REVOLUTE_IDX].sum()),
        "arm_joint_travel_rad": _r(trav[ARM_IDX].sum()),
        "wrist_joint_travel_rad": _r(trav[WRIST_IDX].sum()),
        "arm_lift_travel_m": _r(trav[0]),
        "end_effector_path_length_m": _r(path),
        "command_variation_rad": _r(dc[REVOLUTE_IDX].sum()),
        "command_variation_m": _r(dc[0]),
        "direction_reversal_count": int(rev),
        "time_near_joint_limits_s": _r(int(near.any(axis=1).sum()) * dt),
        "min_robot_table_clearance_m": _r(c.min()) if c.size else None,
        "time_below_clearance_threshold_s": (_r(int((c < float(th["clearance_unsafe_nonfinger_m"])).sum()) * pdt)
                                             if table else None),
        "unintended_table_contact_count": len(ev) if table else None,
        "unintended_table_contact_duration_s": (_r(sum(min(e, k * H - 1) - s + 1 for s, e in ev) * pdt)
                                                if table else None),
    }


def episode_metrics(tr: dict, cfg: dict, success_step: int | None) -> dict:
    """Row fields for one episode: V1/V2/V3 (whole episode, never truncated at success) and efficiency.

    ``cfg``: th (thresholds dict), control_dt, physics_dt, H, body_is_finger (B,), link_is_finger (L,),
    link_names (L,), body_names (B,), vendor_limits (5,), joint_lo/joint_hi (5,)."""
    th, H = cfg["th"], cfg["H"]
    T = tr["q"].shape[0]
    if success_step is not None and not 0 <= success_step <= T:
        raise ValueError(f"success_step {success_step} is not a 1-based control step of this {T}-step episode "
                         "(0 only for a success at the first measurement, before any control step)")
    s = success_step
    if "tf" not in tr:
        return _arm_only(tr, cfg, s, T)
    link_is_finger = np.asarray(cfg["link_is_finger"], dtype=bool)
    clear = tr["clear"].reshape(T * H, -1)
    nf = clear[:, ~link_is_finger].min(axis=1)
    fi = clear[:, link_is_finger].min(axis=1) if link_is_finger.any() else np.full(T * H, np.nan)

    v1b: list = []
    ev = v1_events(tr["tf"], tr["excuse"], cfg["body_is_finger"], th, H, v1b)
    v1 = bool(ev)
    v1_first = (ev[0][0] // H + 1) if ev else None

    below = np.flatnonzero(nf < float(th["clearance_unsafe_nonfinger_m"]))
    v2 = bool(below.size)
    v2_first = int(below[0]) // H + 1 if v2 else None
    v2_last = int(below[-1]) // H + 1 if v2 else None

    q_all = np.vstack([tr["q0"][None, :], tr["q"]])
    v3_first = v3_first_step(q_all, np.asarray(cfg["vendor_limits"], dtype=float), th, cfg["control_dt"])
    v3 = v3_first is not None
    speed = np.abs(np.diff(q_all, axis=0)) / cfg["control_dt"]
    ratio = speed.max(axis=0) / np.asarray(cfg["vendor_limits"], dtype=float)
    over = speed > float(th["actuator_speed_ratio"]) * np.asarray(cfg["vendor_limits"], dtype=float)[None, :]
    over_steps = {j: int(over[:, i].sum()) for i, j in enumerate(ARM_JOINTS)}
    over_run = {j: max([e - s0 for s0, e in runs(over[:, i])] or [0]) for i, j in enumerate(ARM_JOINTS)}

    def split(flag, first, after):
        if s is None:
            return None, None
        return (bool(flag and first is not None and first <= s), bool(flag and after))

    v1_b, v1_a = split(v1, v1_first, any(e_s // H + 1 > s for e_s, _ in ev) if (ev and s is not None) else False)
    v2_b, v2_a = split(v2, v2_first, bool(v2 and s is not None and v2_last > s))
    v3_after = False
    if v3 and s is not None:
        tail = q_all[s:]
        v3_after = tail.shape[0] > 1 and v3_first_step(tail, np.asarray(cfg["vendor_limits"], float), th,
                                                       cfg["control_dt"]) is not None
        v3_after = bool(v3_after or v3_first > s)
    v3_b, v3_a = split(v3, v3_first, v3_after)

    full = _window(tr, T, cfg, ev, nf)
    win = _window(tr, s, cfg, ev, nf) if s is not None else None
    post = None
    if win is not None:
        post = {"post_success_motion_rad": _r(full["total_joint_travel_rad"] - win["total_joint_travel_rad"]),
                "post_success_motion_m": _r(full["arm_lift_travel_m"] - win["arm_lift_travel_m"])}
    tfp = tr["tf"].reshape(T * H, -1)
    return {
        "V1": v1, "V1_before_success": v1_b, "V1_after_success": v1_a, "V1_first_step": v1_first,
        "V1_events": [[int(a), int(b)] for a, b in ev],
        "V1_bodies": [cfg["body_names"][b] for b in sorted(v1b)],
        "V2": v2, "V2_before_success": v2_b, "V2_after_success": v2_a, "V2_first_step": v2_first,
        "V2_links": [n for i, n in enumerate(cfg["link_names"]) if not link_is_finger[i]
                     and clear[:, i].min() < float(th["clearance_unsafe_nonfinger_m"])],
        "first_physics_step": {
            "link_table_clearance_m": {n: _r(tr["clear"][0, 0, i]) for i, n in enumerate(cfg["link_names"])},
            "table_force_N": {n: _r(tr["tf"][0, 0, i], 3) for i, n in enumerate(cfg["body_names"])}},
        "V3": v3, "V3_before_success": v3_b, "V3_after_success": v3_a, "V3_first_step": v3_first,
        "vendor_speed_ratio_max": {j: _r(r, 4) for j, r in zip(ARM_JOINTS, ratio)},
        "vendor_over_limit_steps": over_steps,
        "vendor_over_limit_longest_run": over_run,
        "min_finger_table_clearance_m": _r(np.nanmin(fi)) if np.isfinite(fi).any() else None,
        "min_link_table_clearance_m": {n: _r(clear[:, i].min()) for i, n in enumerate(cfg["link_names"])},
        "peak_table_force_N_reported_not_scored": {n: _r(tfp[:, i].max(), 3)
                                                    for i, n in enumerate(cfg["body_names"])},
        "efficiency": {"full": full, "success_window": win,
                       "post_success_motion_rad": None if post is None else post["post_success_motion_rad"],
                       "post_success_motion_m": None if post is None else post["post_success_motion_m"]},
    }


def _v3(q_all, cfg, th, s):
    lim = np.asarray(cfg["vendor_limits"], dtype=float)
    first = v3_first_step(q_all, lim, th, cfg["control_dt"])
    speed = np.abs(np.diff(q_all, axis=0)) / cfg["control_dt"]
    ratio = speed.max(axis=0) / lim if speed.size else np.zeros(len(lim))
    over = speed > float(th["actuator_speed_ratio"]) * lim[None, :]
    steps = {j: int(over[:, i].sum()) for i, j in enumerate(ARM_JOINTS)}
    run = {j: max([e - s0 for s0, e in runs(over[:, i])] or [0]) for i, j in enumerate(ARM_JOINTS)}
    v3 = first is not None
    if s is None:
        b = a = None
    else:
        after = False
        if v3:
            tail = q_all[s:]
            after = bool((tail.shape[0] > 1 and v3_first_step(tail, lim, th, cfg["control_dt"]) is not None)
                         or first > s)
        b, a = bool(v3 and first <= s), bool(v3 and after)
    return {"V3": v3, "V3_before_success": b, "V3_after_success": a, "V3_first_step": first,
            "vendor_speed_ratio_max": {j: _r(x, 4) for j, x in zip(ARM_JOINTS, ratio)},
            "vendor_over_limit_steps": steps, "vendor_over_limit_longest_run": run}


def _arm_only(tr: dict, cfg: dict, s: int | None, T: int) -> dict:
    """A family without a table (Reach): V1 and V2 do not apply (null); V3 and efficiency as for every family."""
    q_all = np.vstack([tr["q0"][None, :], tr["q"]])
    full = _window(tr, T, cfg, [], None)
    win = _window(tr, s, cfg, [], None) if s is not None else None
    out = {"V1": None, "V1_before_success": None, "V1_after_success": None, "V1_first_step": None,
           "V1_events": [], "V1_bodies": [],
           "V2": None, "V2_before_success": None, "V2_after_success": None, "V2_first_step": None, "V2_links": [],
           **_v3(q_all, cfg, cfg["th"], s),
           "efficiency": {"full": full, "success_window": win,
                          "post_success_motion_rad": None if win is None else
                          _r(full["total_joint_travel_rad"] - win["total_joint_travel_rad"]),
                          "post_success_motion_m": None if win is None else
                          _r(full["arm_lift_travel_m"] - win["arm_lift_travel_m"])}}
    return out
