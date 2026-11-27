# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""m20: deterministic wrist_flex response to position commands (HSR-B), with raw time-series logging.

Pre-registration: internal study 2026-11-11-wrist-flex-response. A copy of ``m19_arm_flex_response.py``
(left unchanged; its sha256 is recorded in the arm_flex data), configured for ``wrist_flex_joint``. Same command path,
logging, JTC-emulator caps and watchdog structure.

Posture: arm_lift 0.45, arm_flex 0 (vertical), arm_roll 0 (hand forward), wrist_roll 0. wrist_flex pitches the hand in
the forward plane; -1.57 = hand horizontal forward; "up" = + = hand rising toward vertical.

SAFETY (PLAN.md): caps on the emulated reference before any ROS node (|delta| <= 0.45 rad, reference speed <= 0.6 rad/s,
1.2 rad/s only for W12 with --clamp_probe, targets in [-1.55, -0.50] rad, >= 0.10 rad inside live limits). Watchdog:
|velocity| > min(1.6 v_ref,max + 0.10, 1.0) rad/s (probe 1.3 x 1.2 + 0.10); envelope +- 0.02 rad; |reference - measured|
> 0.10 + 0.5 v; arm_lift > 5 mm or arm_flex / arm_roll / wrist_roll > 0.03 rad from start; joint_states stale > 50 ms;
controller state silent > 0.25 s; runstop; foreign command. Abort = hold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import sys
import time

CYCLONEDDS_URI_PATH = "/etc/opt/tmc/robot/cyclonedds_profile.xml"
TRAJ_TOPIC = "/arm_trajectory_controller/joint_trajectory"
STATE_TOPIC_CANDIDATES = ("/arm_trajectory_controller/controller_state", "/arm_trajectory_controller/state")
JOINT_STATES_TOPIC = "/joint_states"
DESCRIPTION_TOPIC = "/robot_description"
RUNSTOP_TOPIC = "/runstop_button"
DIAG_TOP_TOPIC = "/diagnostics_toplevel_state"
LIST_CONTROLLERS_SRV = "/controller_manager/list_controllers"

JOINT = "wrist_flex_joint"
HELD = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_roll_joint")
ARM_JOINTS = (JOINT,) + HELD
BASE_JOINTS = ("base_l_drive_wheel_joint", "base_r_drive_wheel_joint", "base_roll_joint")

# ---- hard caps (PLAN.md §SAFETY) ---------------------------------------------------------------
ENVELOPE = (-1.55, -0.50)
MAX_DELTA = 0.45
V_CAP = 0.6
V_CAP_PROBE = 1.2
RETURN_SPEED = 0.10
GOTO_SPEED = 0.15
MIN_GOTO_TIME = 5.0
START_TOL = 0.01
PRE_HOLD_S = 1.0
HOLD_S = 3.0
POST_RETURN_S = 1.0
T_RATE = 60.0
S_RATE = 30.0
WD_TRACK = 0.10
WD_TRACK_PER_V = 0.5   # s: allows a sim-like 0.45 s lag (lead v*tau) without a spurious abort
WD_OTHER = {"arm_lift_joint": 0.005, "arm_flex_joint": 0.03, "arm_roll_joint": 0.03, "wrist_roll_joint": 0.03}
WD_V_SLACK = 0.10
WD_V_SERVO = 1.0     # servo-configured arm_roll velocity limit (rad/s)
WD_V_FACTOR = 1.6    # amendment 3: reported velocity pulses up to 1.27x (calibration) / 1.52x (streamed) the reference slope
WD_CS_STALE = 0.25
LIMIT_MARGIN = 0.10
WD_STALE = 0.05
WD_ENVELOPE_SLACK = 0.02
PLAN_TOL = 0.002     # amendment 2: a measured start a few urad off q0 must not refuse an edge-reaching plan
REST_ROLL = -1.57   # end-of-session rest: wrist_flex at the vendor initial pose value, wrist-only move
MIN_JS_RATE = 90.0

# ---- arm_roll profiles (internal study 2026-11-11-arm-roll-response) --------------------------------
# A msgs builder returns messages relative to q0 for direction +1: [(t_pub, [(time_from_start, dq, v_or_None), ...])].

def _ramp_points(v, T, rate=60.0):
    n = int(round(T * rate))
    return [(k / rate, v * k / rate, None) for k in range(1, n + 1)]


def _stream(path, rate, tfs_steps):
    """Single-point messages at `rate`, each aimed `tfs_steps` samples ahead on path(t) (relative rad)."""
    n = int(round(path.T * rate))
    return [(k / rate, [(tfs_steps / rate, path(min((k + tfs_steps) / rate, path.T)), None)]) for k in range(n)]


class _Ramp:
    def __init__(self, v, T, cap=None):
        self.v, self.T, self.cap = v, T, cap

    def __call__(self, t):
        q = self.v * t
        return min(q, self.cap) if self.cap is not None else q


class _Schedule:
    """Piecewise-constant velocity schedule [(duration, velocity)] integrated to a position path."""

    def __init__(self, segs):
        self.segs = segs
        self.T = sum(d for d, _ in segs)

    def __call__(self, t):
        q, t0 = 0.0, 0.0
        for d, v in self.segs:
            if t <= t0 + d:
                return q + v * (t - t0)
            q += v * d
            t0 += d
        return q


# Reach-motivated: sustained motion at 0.20 rad/s (Physical-v1.1 lead v x 0.47 s ~ 0.094 rad, the size seen in the
# Reach floor-clearance episode), direction changes, a hold, small reversals.
REACH_LIKE = _Schedule([(0.8, 0.20), (0.3, -0.10), (0.5, 0.15), (0.5, 0.0), (0.8, -0.20)]
                       + [(0.1, 0.10 if i % 2 == 0 else -0.10) for i in range(6)] + [(0.6, 0.0)])

PROFILES = {
    # calibration (fit), posture A (q0 -1.1)
    "W1": {"kind": "ramp", "v": 0.10, "T": 3.0, "modes": "T", "set": "calibration"},
    "W2": {"kind": "ramp", "v": 0.30, "T": 1.0, "modes": "T", "set": "calibration"},
    "W4": {"kind": "reversal", "v": 0.25, "T": 0.6, "modes": "T", "set": "calibration"},
    "W6": {"kind": "msgs", "build": lambda: [(0.0, [(0.6, 0.06, None), (1.2, 0.24, None), (1.8, 0.33, None)])],
           "modes": "T", "set": "calibration"},
    "W10": {"kind": "ramp", "v": 0.15, "T": 1.0, "modes": "T", "set": "calibration", "hold": 8.0},
    # diagnostic
    "W0": {"kind": "msgs", "build": lambda: [(0.0, [(0.5, 0.0, None)])], "modes": "T", "set": "diagnostic", "hold": 6.0,
           "q0s": (-1.1, -0.75)},
    "W12": {"kind": "ramp", "v": 1.2, "T": 0.375, "modes": "T", "set": "diagnostic", "probe": True},
    # held-out, posture A
    "W2h": {"kind": "ramp", "v": 0.20, "T": 1.5, "modes": "T", "set": "heldout"},
    "W3": {"kind": "ramp", "v": 0.55, "T": 0.7, "modes": "T", "set": "heldout"},
    "W5a": {"kind": "msgs", "build": lambda: [(0.0, [(0.5, 0.30, None)])], "modes": "T", "set": "heldout"},
    "W5b": {"kind": "msgs", "build": lambda: [(0.0, [(1.4, 0.35, None)])], "modes": "T", "set": "heldout"},
    "W7": {"kind": "msgs", "build": lambda: [(0.0, [(0.5, 0.08, 0.30), (1.0, 0.25, 0.25), (1.4, 0.35, 0.0)])],
           "modes": "T", "set": "heldout"},
    "W8a": {"kind": "msgs", "build": lambda: _stream(_Ramp(0.25, 1.2), 30.0, 2), "modes": "S", "set": "heldout"},
    "W8b": {"kind": "msgs", "build": lambda: _stream(_Ramp(0.12, 2.5), 60.0, 1), "modes": "S", "set": "heldout"},
    "W9": {"kind": "msgs", "build": lambda: [(0.0, _ramp_points(0.30, 1.0)), (0.5, [(0.6, 0.0, None)])],
           "modes": "T", "set": "heldout"},
    "W11": {"kind": "msgs", "build": lambda: _stream(REACH_LIKE, 60.0, 1), "modes": "S", "set": "heldout"},
    # held-out, posture B (q0 -0.75: hand 0.75 rad from vertical, ~0.72 x posture A's gravity torque)
    "WB1": {"kind": "ramp", "v": 0.25, "T": 1.0, "modes": "T", "set": "heldout", "q0s": (-0.75,)},
    "WB2": {"kind": "msgs", "build": lambda: [(0.0, [(0.5, 0.20, None)])], "modes": "T", "set": "heldout", "q0s": (-0.75,)},
    # dedicated friction session (internal study 2026-11-16-hsrb-friction-session; WFLEX, rad/s):
    # constant-speed sweeps, 3.0 s ramps for >= 2 s measured plateaus; existing entries unchanged
    "FRIC040": {"kind": "ramp", "v": 0.04, "T": 3.0, "modes": "T", "set": "friction"},
    "FRIC080": {"kind": "ramp", "v": 0.08, "T": 3.0, "modes": "T", "set": "friction"},
    "FRIC120": {"kind": "ramp", "v": 0.12, "T": 3.0, "modes": "T", "set": "friction"},
}


def _jtc():
    """The shared JTC emulator: staged beside this script on the robot, else from the package."""
    try:
        import jtc as mod  # noqa: PLC0415
        return mod
    except ImportError:
        import importlib.util
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "source", "hsrlab", "hsrlab",
                            "calibration", "arm", "jtc.py")
        spec = importlib.util.spec_from_file_location("hsrlab_jtc", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


def _abs_messages(name, direction, q0):
    s = 1.0 if direction > 0 else -1.0
    return [(tp, [(tfs, q0 + s * dq, None if v is None else s * v) for (tfs, dq, v) in pts])
            for (tp, pts) in PROFILES[name]["build"]()]


TICK_PHASES = (0.0, 0.002, 0.004, 0.006, 0.008)   # cap check over the unknown tick phase


def emulated_knots(name, direction, q0, phase=0.0):
    """100 Hz JTC reference for a msgs profile (ticks at phase + k/100 s), as knots [(t, q)], until it stops changing."""
    J = _jtc()
    msgs = _abs_messages(name, direction, q0)
    t_end = max(tp + pts[-1][0] for tp, pts in msgs) + 0.05
    ticks = J.ideal_ticks(t_end, phase=phase)
    qs, _ = J.reference(msgs, q0, ticks)
    last = max(i for i in range(len(qs)) if i == 0 or abs(qs[i] - qs[i - 1]) > 1e-12)
    last = max(last, 1)            # a no-motion profile (R0) still yields a two-knot path
    return [(t, q) for t, q in zip(ticks[:last + 1], qs[:last + 1])]


class PlanError(ValueError):
    pass


# ================================================================================================
# Pure planning (no ROS): testable on the workstation.
# ================================================================================================

def profile_delta(name: str) -> float:
    p = PROFILES[name]
    if p["kind"] == "msgs":
        k = emulated_knots(name, 1, 0.0)
        return max(abs(q) for _, q in k)
    if p["kind"] == "step":
        return p["delta"]
    return p["v"] * p["T"]


def ideal_command(name: str, direction: int, q0: float):
    """Piecewise-linear ideal command q(t) as knots [(t, q)], t from the first publish. Excludes the return."""
    p = PROFILES[name]
    s = 1.0 if direction > 0 else -1.0
    if p["kind"] == "ramp":
        return [(0.0, q0), (p["T"], q0 + s * p["v"] * p["T"])]
    if p["kind"] == "reversal":
        d = p["v"] * p["T"]
        return [(0.0, q0), (p["T"], q0 + s * d), (2 * p["T"], q0)]
    if p["kind"] == "step":
        return [(0.0, q0), (p["T"], q0 + s * p["delta"])]
    if p["kind"] == "msgs":
        return emulated_knots(name, direction, q0)
    raise PlanError(name)


def interp_knots(knots, t: float) -> float:
    if t <= knots[0][0]:
        return knots[0][1]
    for (t0, q0), (t1, q1) in zip(knots, knots[1:]):
        if t <= t1:
            return q0 + (q1 - q0) * (t - t0) / (t1 - t0) if t1 > t0 else q1
    return knots[-1][1]


def build_messages(name: str, mode: str, direction: int, q0: float):
    """List of messages to publish: {"t_pub": s after start, "points": [(time_from_start, q, v_or_None)]}.

    Mode T/V: one message with a point every 1/T_RATE on the ideal command. Mode S: one single-point message every
    1/S_RATE, each aimed at the next sample. Step profile (L5): one single-point message.
    """
    p = PROFILES[name]
    if mode not in p["modes"]:
        raise PlanError(f"mode {mode} is not pre-registered for {name} (allowed: {p['modes']})")
    knots = ideal_command(name, direction, q0)
    t_end = knots[-1][0]
    if p["kind"] == "msgs":
        return [{"t_pub": tp, "points": pts} for tp, pts in _abs_messages(name, direction, q0)], knots
    if p["kind"] == "step":
        return [{"t_pub": 0.0, "points": [(p["T"], knots[-1][1], None)]}], knots
    if mode in "TV":
        n = int(round(t_end * T_RATE))
        pts = []
        for k in range(1, n + 1):
            t = k / T_RATE
            q = interp_knots(knots, t)
            v = None
            if mode == "V":
                # slope of the segment containing (t - dt/2); 0 on the last point
                tm = t - 0.5 / T_RATE
                v = (interp_knots(knots, tm + 1e-6) - interp_knots(knots, tm - 1e-6)) / 2e-6
                if k == n:
                    v = 0.0
            pts.append((t, q, v))
        return [{"t_pub": 0.0, "points": pts}], knots
    if mode == "S":
        n = int(round(t_end * S_RATE))
        msgs = []
        for k in range(n):
            t_next = (k + 1) / S_RATE
            msgs.append({"t_pub": k / S_RATE, "points": [(1.0 / S_RATE, interp_knots(knots, t_next), None)]})
        return msgs, knots
    raise PlanError(mode)


def validate_plan(name: str, mode: str, direction: int, q0: float, clamp_probe: bool, limits=None) -> dict:
    """Assert the hard caps on the whole plan. Raises PlanError; returns a summary dict."""
    if name not in PROFILES:
        raise PlanError(f"unknown profile {name}")
    p = PROFILES[name]
    if p.get("probe") and not clamp_probe:
        raise PlanError(f"{name} is the clamp probe and needs --clamp_probe")
    vcap = V_CAP_PROBE if (clamp_probe and p.get("probe")) else V_CAP
    msgs, knots = build_messages(name, mode, direction, q0)
    delta = profile_delta(name)
    if delta > MAX_DELTA + 1e-9:
        raise PlanError(f"|delta| {delta:.4f} > cap {MAX_DELTA}")
    lo, hi = ENVELOPE
    if limits is not None:
        lo, hi = max(lo, limits[0] + LIMIT_MARGIN), min(hi, limits[1] - LIMIT_MARGIN)
    # every commanded position, and the knot path, within the envelope
    qs = [q for m in msgs for (_, q, _) in m["points"]] + [k[1] for k in knots]
    if min(qs) < lo - PLAN_TOL or max(qs) > hi + PLAN_TOL:
        raise PlanError(f"plan leaves envelope [{lo:.3f}, {hi:.3f}]: [{min(qs):.4f}, {max(qs):.4f}]")
    # slope cap on the commanded path: the emulated JTC reference for msgs profiles (catches cubic overshoot),
    # else the points at their absolute times
    if p["kind"] == "msgs":
        seq = list(knots)
        for ph in TICK_PHASES[1:]:
            kp = emulated_knots(name, direction, q0, ph)
            vmax_ph = max(abs(b - a) / (tb - ta) for (ta, a), (tb, b) in zip(kp, kp[1:]))
            if vmax_ph > vcap + 1e-6:
                raise PlanError(f"emulated reference speed {vmax_ph:.4f} m/s > cap {vcap} at tick phase {ph}")
    else:
        seq = [(0.0, q0)]
        for m in msgs:
            for (tfs, q, _) in m["points"]:
                seq.append((m["t_pub"] + tfs, q))
        seq.sort()
    vmax = 0.0
    for (t0, a), (t1, b) in zip(seq, seq[1:]):
        if t1 - t0 > 1e-9:
            vmax = max(vmax, abs(b - a) / (t1 - t0))
    if vmax > vcap + 1e-6:
        raise PlanError(f"commanded slope {vmax:.4f} m/s > cap {vcap}")
    return {"n_messages": len(msgs), "n_points": sum(len(m["points"]) for m in msgs), "delta": delta,
            "v_max_commanded": vmax, "v_cap": vcap, "t_end": knots[-1][0], "final": knots[-1][1],
            "envelope": [lo, hi]}


def nominal_speed(name: str) -> float:
    p = PROFILES[name]
    if p["kind"] == "msgs":
        # worst case over the unknown tick phase (amendment 3): the reference bursts depend on it
        best = 0.0
        for ph in TICK_PHASES:
            k = emulated_knots(name, 1, -1.1, ph)
            best = max([best] + [abs(b - a) / (tb - ta) for (ta, a), (tb, b) in zip(k, k[1:])])
        return best
    return p["delta"] / p["T"] if p["kind"] == "step" else p["v"]


def parse_limits(urdf: str) -> dict:
    """Joint limits from the robot's OWN description (same parser as m9)."""
    out = {}
    for m in re.finditer(r'<joint[^>]*name="([^"]+)"[^>]*>(.*?)</joint>', urdf, re.S):
        name, body = m.group(1), m.group(2)
        lim = re.search(r'<limit[^>]*lower="([-0-9.eE]+)"[^>]*upper="([-0-9.eE]+)"', body)
        if lim:
            out[name] = (float(lim.group(1)), float(lim.group(2)))
            continue
        lim = re.search(r'<limit[^>]*upper="([-0-9.eE]+)"[^>]*lower="([-0-9.eE]+)"', body)
        if lim:
            out[name] = (float(lim.group(2)), float(lim.group(1)))
    return out


def trial_id(name: str, mode: str, direction: int, repeat: int, q0: float | None = None) -> str:
    tag = (f"-q{'m' if q0 < 0 else 'p'}{int(round(abs(q0) * 100)):02d}"
           if q0 is not None and len(PROFILES.get(name, {}).get("q0s", ())) > 1 else "")
    return f"{name}{tag}-{mode}-{'up' if direction > 0 else 'down'}-r{repeat}"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=sorted(PROFILES), required=False)
    p.add_argument("--mode", choices=("T", "V", "S"), default="T")
    p.add_argument("--direction", choices=("up", "down"), default="up")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--q0", type=float, default=-1.1)
    p.add_argument("--clamp_probe", action="store_true", help="permit L6 (0.18 m/s), approved 2026-11-10")
    p.add_argument("--goto_start", action="store_true",
                   help=f"if the lift is not at q0, first move ONLY the lift there at {GOTO_SPEED} m/s (>= "
                        f"{MIN_GOTO_TIME} s), other joints held, then stop (no trial)")
    p.add_argument("--preflight_only", action="store_true", help="run every pre-flight check, publish nothing")
    p.add_argument("--confirm", default="", help="must equal --profile: the operator's go for this profile")
    p.add_argument("--out", default="/tmp/hwout/m20_wrist_flex_response.json",
                   help="its directory receives <date>/<trial>.jsonl and <trial>.summary.json")
    p.add_argument("--dry-run", action="store_true")
    return p


# ================================================================================================
# ROS side
# ================================================================================================

def run(a) -> int:
    if not os.environ.get("CYCLONEDDS_URI", "").strip():
        sys.stderr.write(f"FATAL: CYCLONEDDS_URI is not set (export CYCLONEDDS_URI={CYCLONEDDS_URI_PATH})\n")
        return 2

    import rclpy
    from builtin_interfaces.msg import Duration
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import Bool, String
    from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

    direction = 1 if a.direction == "up" else -1
    goto_only = a.goto_start
    tid = trial_id(a.profile, a.mode, direction, a.repeat, a.q0) if a.profile else "goto_start"
    day = time.strftime("%Y-%m-%d")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(a.out)), day)
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%H%M%S")
    raw_path = os.path.join(out_dir, f"m20_{tid}_{stamp}.jsonl")
    summary_path = os.path.join(out_dir, f"m20_{tid}_{stamp}.summary.json")

    rec_js: list = []
    rec_cs: list = []
    rec_cmd: list = []
    events: list = []
    state = {"runstop": None, "diag_level": None, "urdf": None, "last_js_mono": None, "abort": None,
             "start": None, "plan_knots": None, "t0_mono": None, "phase": "preflight", "v_nom": GOTO_SPEED,
             "envelope": ENVELOPE, "base_vel": {}}

    def ev(kind, **kw):
        e = {"type": "event", "kind": kind, "t_mono": time.monotonic(), "t_wall": time.time()}
        e.update(kw)
        events.append(e)
        print(f"[{kind}] " + " ".join(f"{k}={v}" for k, v in kw.items()), flush=True)

    rclpy.init()
    node = rclpy.create_node("hsrlab_m20_wrist_flex_response")

    def stamp_of(h):
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def on_js(m):
        tm, tw = time.monotonic(), time.time()
        idx = {n: i for i, n in enumerate(m.name)}
        if JOINT not in idx:
            return
        row = {"type": "js", "t_mono": tm, "t_wall": tw, "t_hdr": stamp_of(m.header)}
        for j in ARM_JOINTS:
            i = idx.get(j)
            if i is None:
                continue
            row[j] = [float(m.position[i]) if i < len(m.position) else None,
                      float(m.velocity[i]) if i < len(m.velocity) else None,
                      float(m.effort[i]) if i < len(m.effort) else None]
        for j in BASE_JOINTS:
            i = idx.get(j)
            if i is not None and i < len(m.velocity):
                state["base_vel"][j] = float(m.velocity[i])
        rec_js.append(row)
        state["last_js_mono"] = tm
        watchdog(row, tm)

    def on_cs(m, topic):
        state["last_cs_mono"] = time.monotonic()
        row = {"type": "cs", "topic": topic, "t_mono": time.monotonic(), "t_wall": time.time(),
               "t_hdr": stamp_of(m.header), "joint_names": list(m.joint_names)}
        for f in ("reference", "feedback", "error", "output", "desired", "actual"):
            pt = getattr(m, f, None)
            if pt is None:
                continue
            row[f] = {"p": list(pt.positions), "v": list(pt.velocities), "a": list(pt.accelerations)}
        rec_cs.append(row)

    def on_runstop(m):
        prev = state["runstop"]
        state["runstop"] = bool(m.data)
        if prev is not None and prev != state["runstop"]:
            ev("runstop_change", value=state["runstop"])
        if state["runstop"] and state["phase"] in ("prehold", "move", "goto"):
            state["abort"] = state["abort"] or "runstop pressed"

    def on_diag(m):
        lvl = m.level
        state["diag_level"] = lvl[0] if isinstance(lvl, (bytes, bytearray)) else int(lvl)

    def watchdog(row, tm):
        if state["phase"] not in ("move", "goto") or state["start"] is None:
            return
        q, qd = row[JOINT][0], row[JOINT][1]
        vlim = (1.3 if state.get("probe") else WD_V_FACTOR) * state["v_nom"] + WD_V_SLACK
        if not state.get("probe"):
            vlim = min(vlim, WD_V_SERVO)   # amendment 3: never above the servo's configured 1.0 rad/s
        if qd is not None and abs(qd) > vlim:
            state["abort"] = state["abort"] or f"roll velocity {qd:+.4f} > {vlim:.3f}"
        lo, hi = state["envelope"]
        if q < lo - WD_ENVELOPE_SLACK or q > hi + WD_ENVELOPE_SLACK:
            state["abort"] = state["abort"] or f"lift {q:.4f} outside envelope [{lo:.3f},{hi:.3f}]"
        if state["plan_knots"] is not None and state["t0_mono"] is not None:
            qc = interp_knots(state["plan_knots"], tm - state["t0_mono"])
            lim = WD_TRACK + WD_TRACK_PER_V * state["v_nom"]
            if abs(qc - q) > lim:
                state["abort"] = state["abort"] or f"|cmd-meas| {abs(qc - q):.4f} > {lim:.3f}"
        for j in HELD:
            if j in row and abs(row[j][0] - state["start"][j]) > WD_OTHER[j]:
                state["abort"] = state["abort"] or f"{j} moved {row[j][0] - state['start'][j]:+.4f}"

    node.create_subscription(JointState, JOINT_STATES_TOPIC, on_js, 200)
    own_sigs: set = set()
    foreign: list = []

    def sig(points):
        return tuple(round(float(x), 6) for x in points)

    def on_cmd_topic(m):
        s_ = sig([len(m.points)] + ([m.points[0].positions[0], m.points[-1].positions[0]] if m.points else []))
        if s_ in own_sigs:
            return
        foreign.append({"type": "foreign_cmd", "t_mono": time.monotonic(), "t_wall": time.time(), "sig": list(s_)})
        if state["phase"] in ("prehold", "move", "goto"):
            state["abort"] = state["abort"] or "foreign command on the arm trajectory topic"

    node.create_subscription(JointTrajectory, TRAJ_TOPIC, on_cmd_topic, 50)
    node.create_subscription(Bool, RUNSTOP_TOPIC, on_runstop, 10)
    node.create_subscription(String, DESCRIPTION_TOPIC, lambda m: state.__setitem__("urdf", m.data),
                             QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                        reliability=ReliabilityPolicy.RELIABLE))
    try:
        from diagnostic_msgs.msg import DiagnosticStatus
        node.create_subscription(DiagnosticStatus, DIAG_TOP_TOPIC, on_diag, 10)
    except Exception:
        pass

    meta = {"type": "meta", "script": "scripts/hardware/m20_wrist_flex_response.py",
            "script_sha256": file_sha256(os.path.abspath(__file__)), "trial": tid,
            "profile": a.profile,
            "profile_params": ({k: v for k, v in PROFILES[a.profile].items() if k != "build"} if a.profile else None),
            "mode": a.mode,
            "direction": a.direction, "repeat": a.repeat, "q0": a.q0, "clamp_probe": a.clamp_probe,
            "goto_start": goto_only, "t_wall_start": time.time(), "t_mono_start": time.monotonic(),
            "clock": {"monotonic": "time.monotonic (CLOCK_MONOTONIC)", "wall": "time.time (CLOCK_REALTIME, chrony)",
                      "header": "joint_states header.stamp (controller_manager clock)"},
            "robot_expected": "HSR-B"}
    pub = None
    exit_code = 0

    def spin_for(sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.002)

    def make_msg(points, start):
        traj = JointTrajectory()
        traj.joint_names = list(ARM_JOINTS)
        for (tfs, q, v) in points:
            pt = JointTrajectoryPoint()
            pt.positions = [float(q)] + [float(start[j]) for j in HELD]
            if v is not None:
                pt.velocities = [float(v)] + [0.0] * len(HELD)
            ns = int(round(tfs * 1e9))
            pt.time_from_start = Duration(sec=ns // 1000000000, nanosec=ns % 1000000000)
            traj.points.append(pt)
        return traj

    def publish(points, start, label):
        msg = make_msg(points, start)
        own_sigs.add(sig([len(msg.points), msg.points[0].positions[0], msg.points[-1].positions[0]]))
        tm, tw = time.monotonic(), time.time()
        pub.publish(msg)
        rec_cmd.append({"type": "cmd", "label": label, "t_mono": tm, "t_wall": tw,
                        "points": [[tfs, q, v] for (tfs, q, v) in points]})

    def hold_here(reason):
        if pub is None or not rec_js:
            return
        cur = rec_js[-1]
        start = {j: cur[j][0] for j in HELD if j in cur}
        if len(start) == len(HELD):
            publish([(0.3, cur[JOINT][0], None)], start, f"abort_hold: {reason}")

    def on_sigint(signum, frame):
        state["abort"] = state["abort"] or "SIGINT"

    signal.signal(signal.SIGINT, on_sigint)

    try:
        # ---------------- pre-flight ----------------
        spin_for(2.0)
        t_end = time.monotonic() + 8.0
        while time.monotonic() < t_end and (not rec_js or state["urdf"] is None or state["runstop"] is None):
            spin_for(0.1)
        checks = {}
        checks["joint_states"] = bool(rec_js)
        checks["robot_description"] = state["urdf"] is not None
        checks["runstop_known"] = state["runstop"] is not None
        checks["runstop_released"] = state["runstop"] is False
        n0, t0 = len(rec_js), time.monotonic()
        spin_for(1.0)
        rate = (len(rec_js) - n0) / (time.monotonic() - t0)
        checks["js_rate_hz"] = round(rate, 1)
        checks["js_rate_ok"] = rate >= MIN_JS_RATE
        # controllers
        ctrl = {}
        try:
            from controller_manager_msgs.srv import ListControllers
            cli = node.create_client(ListControllers, LIST_CONTROLLERS_SRV)
            if cli.wait_for_service(timeout_sec=5.0):
                fut = cli.call_async(ListControllers.Request())
                rclpy.spin_until_future_complete(node, fut, timeout_sec=5.0)
                if fut.result() is not None:
                    for c in fut.result().controller:
                        ctrl[c.name] = {"state": c.state, "type": c.type,
                                        "claimed": list(getattr(c, "claimed_interfaces", []))}
        except Exception as exc:
            ctrl["_error"] = repr(exc)
        meta["controllers"] = ctrl
        checks["arm_controller_active"] = ctrl.get("arm_trajectory_controller", {}).get("state") == "active"
        # HSR-B vendor nodes (safe_pose_changer, pseudo_endeffector_controller, joystick teleop, hsrb_interface_py)
        # hold idle publishers on this topic, so a publisher count of 0 is impossible here. Required instead:
        # no message on the topic during a 3 s window, and any message this script did not send aborts the trial.
        checks["other_publishers_on_cmd_topic"] = node.count_publishers(TRAJ_TOPIC)
        n_f = len(foreign)
        spin_for(3.0)
        checks["foreign_msgs_3s"] = len(foreign) - n_f
        checks["no_other_publishers"] = checks["foreign_msgs_3s"] == 0
        topics = dict(node.get_topic_names_and_types())
        state_topic = next((t for t in STATE_TOPIC_CANDIDATES if t in topics), None)
        meta["controller_state_topic"] = state_topic
        meta["controller_state_type"] = topics.get(state_topic)
        if state_topic:
            try:
                from control_msgs.msg import JointTrajectoryControllerState
                node.create_subscription(JointTrajectoryControllerState, state_topic,
                                         lambda m: on_cs(m, state_topic), 100)
            except Exception as exc:
                meta["controller_state_error"] = repr(exc)
        limits = parse_limits(state["urdf"]) if state["urdf"] else {}
        meta["live_limits"] = {j: list(limits[j]) for j in ARM_JOINTS if j in limits}
        checks["live_limits"] = all(j in limits for j in ARM_JOINTS)
        if state["urdf"]:
            meta["robot_description_sha256"] = hashlib.sha256(state["urdf"].encode()).hexdigest()
            mm = re.search(r'<robot[^>]*name="([^"]+)"', state["urdf"])
            meta["robot_description_name"] = mm.group(1) if mm else None
        bv = state["base_vel"]
        checks["base_still"] = all(abs(v) < 0.01 for v in bv.values()) if bv else None
        cur = rec_js[-1] if rec_js else None
        start = {j: cur[j][0] for j in ARM_JOINTS if cur and j in cur}
        meta["start_measured"] = start
        checks["start_complete"] = len(start) == len(ARM_JOINTS)
        meta["diag_level_at_start"] = state["diag_level"]
        meta["preflight"] = checks
        print("PRE-FLIGHT " + json.dumps(checks), flush=True)
        print("CONTROLLERS " + json.dumps({k: v.get("state") if isinstance(v, dict) else v
                                           for k, v in ctrl.items()}), flush=True)
        print(f"START {json.dumps({k: round(v, 5) for k, v in start.items()})}", flush=True)
        required = ("joint_states", "robot_description", "runstop_released", "js_rate_ok",
                    "arm_controller_active", "no_other_publishers", "live_limits", "start_complete")
        failed = [k for k in required if not checks.get(k)]
        if checks.get("base_still") is False:
            failed.append("base_still")
        if failed:
            ev("refused", failed=failed)
            exit_code = 3
            return exit_code
        if a.preflight_only:
            ev("preflight_only_done")
            return 0

        # held joints: measured, clamped into live range (arm_flex sits exactly on its limit when stowed)
        held = {}
        for j in HELD:
            lo, hi = limits[j]
            held[j] = min(max(start[j], lo), hi)
        meta["held_commanded"] = held
        lift_lim = limits[JOINT]
        state["start"] = dict(start)

        pub = node.create_publisher(JointTrajectory, TRAJ_TOPIC, 10)
        spin_for(0.5)

        # ---------------- goto start (lift only) ----------------
        if goto_only:
            if a.confirm not in ("goto", "rest"):
                ev("refused", failed=["--confirm goto (or rest) required for --goto_start"])
                return 3
            if a.confirm == "rest" and abs(a.q0 - REST_ROLL) > 1e-9:
                ev("refused", failed=[f"rest is only wrist_flex {REST_ROLL} (vendor initial pose)"])
                return 3
            if a.confirm == "goto" and not (ENVELOPE[0] <= a.q0 <= ENVELOPE[1]):
                ev("refused", failed=[f"q0 {a.q0} outside envelope"])
                return 3
            d = a.q0 - start[JOINT]
            T = max(MIN_GOTO_TIME, abs(d) / GOTO_SPEED)
            state["v_nom"] = abs(d) / T
            state["envelope"] = (min(start[JOINT], a.q0), max(start[JOINT], a.q0))
            state["plan_knots"] = [(0.0, start[JOINT]), (T, a.q0)]
            state["phase"] = "goto"
            state["t0_mono"] = time.monotonic()
            publish([(T, a.q0, None)], held, "goto_start")
            ev("goto_start", frm=round(start[JOINT], 4), to=a.q0, T=round(T, 2))
            end = state["t0_mono"] + T + 2.0
            while time.monotonic() < end and not state["abort"]:
                rclpy.spin_once(node, timeout_sec=0.002)
                if state["last_js_mono"] and time.monotonic() - state["last_js_mono"] > WD_STALE:
                    state["abort"] = state["abort"] or "joint_states stale"
            if state["abort"]:
                raise RuntimeError(state["abort"])
            state["phase"] = "done"
            ev("goto_done", lift=round(rec_js[-1][JOINT][0], 5))
            return 0

        # ---------------- trial ----------------
        if a.confirm != a.profile:
            ev("refused", failed=[f"--confirm '{a.confirm}' != profile '{a.profile}'"])
            return 3
        if abs(start[JOINT] - a.q0) > START_TOL:
            ev("refused", failed=[f"lift {start[JOINT]:.4f} not within {START_TOL} of q0 {a.q0}; use --goto_start"])
            return 3
        q_start = start[JOINT]
        summary = validate_plan(a.profile, a.mode, direction, q_start, a.clamp_probe, lift_lim)
        msgs, knots = build_messages(a.profile, a.mode, direction, q_start)
        meta["plan"] = summary
        meta["ideal_knots"] = knots
        state["v_nom"] = max(nominal_speed(a.profile), RETURN_SPEED)
        state["probe"] = bool(PROFILES[a.profile].get("probe"))
        if PROFILES[a.profile]["kind"] == "step":
            state["v_nom"] = 0.25  # a single-point move: JTC interpolates linearly at Δ/T = 0.1 m/s; margin
        state["envelope"] = tuple(summary["envelope"])
        state["phase"] = "prehold"
        ev("prehold", s=PRE_HOLD_S)
        spin_for(PRE_HOLD_S)
        if state["abort"]:
            raise RuntimeError(state["abort"])

        t0 = time.monotonic()
        state["t0_mono"] = t0
        hold_s = PROFILES[a.profile].get("hold", HOLD_S)
        meta["hold_s"] = hold_s
        state["plan_knots"] = knots + [(knots[-1][0] + hold_s, knots[-1][1])]
        state["phase"] = "move"
        meta["t0_mono"] = t0
        meta["t0_wall"] = time.time()
        k = 0
        t_move_end = knots[-1][0] + hold_s
        while True:
            now = time.monotonic() - t0
            while k < len(msgs) and now >= msgs[k]["t_pub"]:
                publish(msgs[k]["points"], held, f"trial[{k}]")
                k += 1
            if state["abort"]:
                raise RuntimeError(state["abort"])
            if state["last_js_mono"] and time.monotonic() - state["last_js_mono"] > WD_STALE:
                state["abort"] = "joint_states stale"
                raise RuntimeError(state["abort"])
            if state.get("last_cs_mono") and time.monotonic() - state["last_cs_mono"] > WD_CS_STALE:
                state["abort"] = "controller state silent (controller deactivated?)"
                raise RuntimeError(state["abort"])
            if k >= len(msgs) and now >= t_move_end:
                break
            rclpy.spin_once(node, timeout_sec=0.001)

        # ---------------- slow return (not analysed) ----------------
        state["phase"] = "move"
        q_now = rec_js[-1][JOINT][0]
        T = max(2.0, abs(q_start - q_now) / RETURN_SPEED)
        tr = time.monotonic()
        state["plan_knots"] = [(tr - t0, knots[-1][1]), (tr - t0 + T, q_start)]
        state["v_nom"] = max(state["v_nom"], abs(q_start - q_now) / T)
        meta["return"] = {"t_rel": tr - t0, "T": T}
        publish([(T, q_start, None)], held, "return")
        end = tr + T + POST_RETURN_S
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.002)
            if state["abort"]:
                raise RuntimeError(state["abort"])
        state["phase"] = "done"
        ev("done", final_lift=round(rec_js[-1][JOINT][0], 5))
    except RuntimeError as exc:
        ev("abort", reason=str(exc))
        state["phase"] = "aborted"
        hold_here(str(exc))
        spin_for(0.5)
        exit_code = 4
    except Exception as exc:  # noqa: BLE001 - any failure must still hold the arm and save the log
        ev("error", reason=repr(exc))
        state["phase"] = "aborted"
        hold_here(repr(exc))
        spin_for(0.5)
        exit_code = 5
    finally:
        meta["t_wall_end"] = time.time()
        meta["n_js"], meta["n_cs"], meta["n_cmd"] = len(rec_js), len(rec_cs), len(rec_cmd)
        meta["exit_code"] = exit_code
        meta["outcome"] = state["phase"]
        with open(raw_path, "w") as fh:
            fh.write(json.dumps(meta) + "\n")
            for row in rec_cmd + events + foreign + rec_cs + rec_js:
                fh.write(json.dumps(row) + "\n")
        summ = {k: meta.get(k) for k in ("trial", "profile", "mode", "direction", "repeat", "q0", "outcome",
                                         "exit_code", "n_js", "n_cs", "n_cmd", "preflight", "plan",
                                         "controller_state_topic", "robot_description_name")}
        summ["raw_file"] = os.path.basename(raw_path)
        summ["raw_sha256"] = file_sha256(raw_path)
        with open(summary_path, "w") as fh:
            json.dump(summ, fh, indent=2)
        print(f"WROTE {raw_path} ({summ['raw_sha256'][:12]})", flush=True)
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
    return exit_code


def main(argv=None) -> int:
    a = build_arg_parser().parse_args(argv)
    if not a.goto_start and not a.profile and not a.preflight_only:
        print("need --profile, --goto_start or --preflight_only", file=sys.stderr)
        return 2
    if a.profile:
        direction = 1 if a.direction == "up" else -1
        q0s = PROFILES[a.profile].get("q0s", (-1.1,))
        if q0s is not None and not any(abs(a.q0 - x) < 1e-9 for x in q0s):
            print(f"PLAN REFUSED: q0 {a.q0} not pre-registered for {a.profile} {q0s}", file=sys.stderr)
            return 2
        try:
            s = validate_plan(a.profile, a.mode, direction, a.q0, a.clamp_probe)
        except PlanError as exc:
            print(f"PLAN REFUSED: {exc}", file=sys.stderr)
            return 2
        if a.dry_run:
            msgs, knots = build_messages(a.profile, a.mode, direction, a.q0)
            print(f"=== m17 --dry-run: {trial_id(a.profile, a.mode, direction, a.repeat)} ===")
            print(json.dumps(s, indent=1))
            print(f"ideal knots: {knots}")
            print(f"first message t_pub={msgs[0]['t_pub']} points[:3]={msgs[0]['points'][:3]}")
            print(f"last  message t_pub={msgs[-1]['t_pub']:.4f} points[-1]={msgs[-1]['points'][-1]}")
            print(f"then hold {HOLD_S} s, return at {RETURN_SPEED} m/s; publishes NOTHING in --dry-run")
            return 0
    elif a.dry_run:
        print("=== m17 --dry-run: goto_start / preflight only; publishes NOTHING ===")
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
