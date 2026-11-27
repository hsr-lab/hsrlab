# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic logs of a complete commanded HSR-B arm session in the RUNBOOK layout, for ``analyse_session.py`` tests.

Everything is fabricated for TESTS ONLY (never a session record): runner trial dirs, m-script summaries + raw logs,
m21 logs, the operator attestation. Each failure mode is a switch. With the default switches the session passes every
PLAN §9 item; the palm FK used with these logs is :func:`fake_fk` (palm = the first three joint values).
"""

from __future__ import annotations

import json
import math
import os

ARM = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
START = [0.30, -0.60, 0.0, -1.10, 0.0]
V_OP = (0.15, 1.0, 1.0, 1.0, 1.0)
DAY = "2026-11-16"
GOALS = {"C1-G1": [0.40, -0.65, 0.05], "C1-G2": [0.32, -0.55, 0.10], "C1-G3": [0.26, -0.62, -0.04]}
B_SCRIPTS = {"LIFT": ("m17", "L1", 0, 0.06), "FLEX": ("m19", "F10", 1, 0.15), "ROLL": ("m18", "R8", 2, 0.20),
             "WFLEX": ("m20", "W10", 3, 0.15), "WROLL1": ("m23", "X1", 4, 0.15), "WROLL3": ("m23", "X3", 4, 0.30)}


def fake_fk(q):
    return [float(q[0]), float(q[1]), float(q[2])]


class _Clock:
    def __init__(self):
        self.t, self.hms = 5000.0, 90000

    def next_stamp(self):
        self.hms += 100
        return f"{self.hms:06d}"


def _w(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _runner(root, ck, trial, execute, *, outcome="done", exit_code=0, clamp=0, t1=0, episode=None, abort=None):
    d = os.path.join(root, "scripts", "hardware", DAY, f"c1_{trial}_{ck.next_stamp()}")
    os.makedirs(d, exist_ok=True)
    summ = {"trial": trial, "execute": execute, "outcome": outcome, "exit_code": exit_code, "messages": 240,
            "clamp_hit_messages": clamp, "t1_scaled_messages": t1, "rate_limited_messages": 0,
            "rates": {"joint_states": 101.0, "controller_state": 39.0, "sent": 20.0}}
    if abort:
        summ["abort"] = abort
    json.dump(summ, open(os.path.join(d, "summary.json"), "w"))
    _w(os.path.join(d, "commands.jsonl"), [{"type": "meta"}])
    _w(os.path.join(d, "session.jsonl"), episode or [{"type": "goto", "t": ck.t}])
    ck.t += 20.0
    return d


def _episode_rows(ck, goal, *, end_offset=0.0, oscillate=False):
    """720 steps: an exponential approach (τ 0.25 s) from START to a q whose fake-FK palm is the goal."""
    target = list(goal) + START[3:]
    target[0] += end_offset
    t0 = ck.t
    rows = [{"type": "episode", "t": t0, "goal_b": goal, "q0": START, "steps": 720}]
    qs, ts = [], []
    for k in range(720):
        t = t0 + (k + 1) / 60.0
        a = 1.0 - math.exp(-(k + 1) / 60.0 / 0.25)
        q = [s + a * (g - s) for s, g in zip(START, target)]
        if oscillate and k > 120:
            q[0] += 0.02 * math.sin(2 * math.pi * 1.5 * (k / 60.0))
        rows.append({"type": "step", "k": k, "t": t, "q": q, "q_cmd": target, "send": (k + 1) % 3 == 0})
        qs.append(q)
        ts.append(t)
    return rows, ts, qs


def _m21(root, ck, label, *, ts=None, qs=None, r2_peak=None):
    rows = [{"type": "meta", "label": label}]
    if ts:
        t_a, t_b = ts[0] - 0.05, ts[-1] + 0.05
        n = int((t_b - t_a) * 100)
        for i in range(n):
            t = t_a + i / 100.0
            v = [0.5 * x for x in V_OP]
            if r2_peak is not None and i == n // 2:
                v[1] = r2_peak * V_OP[1]
            rows.append({"type": "cs", "t_mono": t, "joint_names": list(ARM), "reference": {"p": START, "v": v}})
            k = min(int((t - ts[0]) * 60), len(qs) - 1)
            k = max(k, 0)
            k1 = min(k + 1, len(qs) - 1)
            vel = [(b - a) * 60.0 for a, b in zip(qs[k], qs[k1])]
            js = {"type": "js", "t_mono": t}
            for j, p, vv in zip(ARM, qs[k], vel):
                js[j] = [p, vv, 0.0]
            rows.append(js)
    _w(os.path.join(root, DAY, f"m21_{label}_{ck.next_stamp()}.jsonl"), rows)


def _mscript(root, ck, jid, direction, rep, *, exit_code=0, outcome="done", bumper=False):
    script, prof, ji, dq = B_SCRIPTS[jid]
    s = 1.0 if direction == "up" else -1.0
    q0 = START[ji]
    knots = [[0.0, q0], [1.0, q0 + s * dq]]
    stamp = ck.next_stamp()
    tid = f"{prof}-T-{direction}-r{rep}"
    raw = f"{script}_{tid}_{stamp}.jsonl"
    t0 = ck.t
    rows = [{"type": "meta", "trial": tid, "profile": prof, "ideal_knots": knots, "t0_mono": t0, "hold_s": 3.0}]
    for i in range(-100, 400):
        t = i / 100.0
        c = q0 if t < 0.05 else q0 + s * dq * min(1.0, (t - 0.05) / 1.0)
        js = {"type": "js", "t_mono": t0 + t}
        for j, p in zip(ARM, START):
            js[j] = [p, 0.0, 0.0]
        js[ARM[ji]] = [c, 0.0, 0.0]
        rows.append(js)
    if bumper:
        rows.append({"type": "event", "kind": "abort", "reason": "bumper contact on /base_f_bumper_sensor"})
    _w(os.path.join(root, DAY, raw), rows)
    json.dump({"trial": tid, "profile": prof, "mode": "T", "direction": direction, "repeat": rep, "outcome": outcome,
               "exit_code": exit_code, "raw_file": raw},
              open(os.path.join(root, DAY, f"{script}_{tid}_{stamp}.summary.json"), "w"))
    _m21(root, ck, f"B-{jid}-{direction}-r{rep}")
    ck.t += 15.0


def write_session(root, *, abort_b=None, clamp_c=None, r2_peak=None, palm_bad=(), unstable=(), contact=False,
                  operator=True, drop_episode=None, drop_m21=None, bumper_b=None):
    ck = _Clock()
    _runner(root, ck, "GOTO-START", False)
    _m21(root, ck, "A-DRY-GOTO-START")
    rows, ts, qs = _episode_rows(ck, GOALS["C1-G1"])
    _runner(root, ck, "C1-G1", False, episode=rows)
    _m21(root, ck, "A-DRY-C1-G1")
    _runner(root, ck, "GOTO-START", True)
    for jid in B_SCRIPTS:
        for d in ("up", "down"):
            for r in (1, 2):
                wid = f"B-{jid}-{d}-r{r}"
                _mscript(root, ck, jid, d, r, exit_code=4 if wid == abort_b else 0,
                         outcome="aborted" if wid == abort_b else "done", bumper=(wid == bumper_b))
    for g in (1, 2, 3):
        for r in (1, 2):
            wid = f"C-G{g}-r{r}"
            _runner(root, ck, "GOTO-START", True)
            if wid == drop_episode:
                continue
            rows, ts, qs = _episode_rows(ck, GOALS[f"C1-G{g}"], end_offset=0.08 if wid in palm_bad else 0.0,
                                         oscillate=wid in unstable)
            _runner(root, ck, f"C1-G{g}", True, episode=rows, clamp=1 if wid == clamp_c else 0)
            if wid != drop_m21:
                _m21(root, ck, wid, ts=ts, qs=qs, r2_peak=r2_peak if wid == "C-G2-r1" else None)
    _runner(root, ck, "GOTO-REST", True)
    op = os.path.join(root, "operator_log.json")
    if operator:
        json.dump({"contact": contact, "unexpected_motion": False, "operator": "Operator Test"}, open(op, "w"))
    return op
