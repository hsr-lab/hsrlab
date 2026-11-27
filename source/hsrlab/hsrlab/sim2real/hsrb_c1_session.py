# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Commanded HSR-B scripted-Reach session core (design review, plan §8 P7). ARM ONLY.

**STATUS: offline-built and tested; never run against the robot.** A robot run needs:
- the robot owner's approval;
- the signed approval record (internal study hsrb-reach-commanded-p1);
- the maintainers' GO.

Pure Python; no ROS import. The same code runs in three places:
- live, in internal file hsrb_reach_execute.py (not released);
- in the offline goal screening (internal study 2026-11-16-hsrb-reach-commanded);
- in the tests.

**Layers, in the order they act on every message.** Nothing here replaces a lower layer:
1. :class:`hsrb_jtc.HsrbArmCommander`, unchanged:
   - runstop, bumper, foreign-command and stale-state blocking;
   - the 20 Hz rate limit at the HSR-B operational speeds;
   - the emulated-reference T1 guard;
   - the R9 clamp, LAST.

   Any blocking reason gives the commander's safe stop: a hold at the fresh measured q, or nothing sent.
2. :class:`TrialGuard`, the session's own envelope and abort rules (plan §3; session PLAN §5):
   - every request must lie inside the trial envelope before it reaches the commander;
   - the measured q must stay inside the envelope + slack;
   - |last sent target − measured| ≤ the tracking bound;
   - clamp hits and T1-scaled messages must not exceed the counts the offline prediction allows;
   - any commander result other than ``command`` ends the trial.

   Every abort ends in :meth:`TrialGuard.abort`. That is the commander's safe stop, so the outcome is the commander's
   documented one: a hold at the measured q, or nothing sent (the JTC then holds its last target, which was inside
   the envelope).
3. :class:`EnvelopePublisher`, wrapped around the real publish callable: a message with any position outside the
   envelope + slack is NOT published (raises). This is independent of layer 2's arithmetic.

**Base:** this module has no base path. Nothing here can create a ``cmd_vel`` publisher; ``hsrb_base`` is not
imported.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

try:
    from . import hsrb_jtc as JTC
    from . import safety
except ImportError:  # top-level import (robot without Isaac Lab; tests outside the package)
    import hsrb_jtc as JTC  # type: ignore[no-redef]
    import safety  # type: ignore[no-redef]

ARM = tuple(JTC.ARM_JOINTS)
assert ARM == tuple(safety.ARM_CHAIN_JOINTS)

# ---- session envelopes (session PLAN §3; the m17-m20 response-script envelopes; wrist_roll = m23's) ------------------
SESSION_ENVELOPE: dict[str, tuple[float, float]] = {
    "arm_lift_joint": (0.15, 0.50),     # m17 ENVELOPE
    "arm_flex_joint": (-1.35, -0.25),   # m19 ENVELOPE
    "arm_roll_joint": (-1.0, 1.0),      # m18 ENVELOPE
    "wrist_flex_joint": (-1.55, -0.50),  # m20 ENVELOPE
    "wrist_roll_joint": (-1.0, 1.0),    # m23 ENVELOPE (new; session PLAN §3)
}
ENVELOPE_SLACK: dict[str, float] = {"arm_lift_joint": 0.005, "arm_flex_joint": 0.02, "arm_roll_joint": 0.02,
                                    "wrist_flex_joint": 0.02, "wrist_roll_joint": 0.02}
"""The m17 (lift, 5 mm) and m18-m20 (0.02 rad) ``WD_ENVELOPE_SLACK``."""

WD_TRACK = {"arm_lift_joint": 0.05, "arm_flex_joint": 0.10, "arm_roll_joint": 0.10, "wrist_flex_joint": 0.10,
            "wrist_roll_joint": 0.10}
WD_TRACK_PER_V = 0.5
TRACK_BOUND = {j: WD_TRACK[j] + WD_TRACK_PER_V * safety.HSRB_OPERATIONAL_SPEEDS[j] for j in ARM}
"""|last sent target − measured| bound per joint: the m-scripts' ``WD_TRACK + WD_TRACK_PER_V · v``, at the HSR-B
operational speed (lift 0.125 m, rotary 0.60 rad)."""

PUBLISH_PHASE_S = 0.012
"""P1 (PROPOSAL_FIXED_PUBLISH_PHASE, approved 2026-11-16): every message is published at its control tick's scheduled
time + 12 ms (the mode-B stale bound), in mode A and mode B alike, so the send intervals are the control period
independent of the controller's round trip. The 2026-11-16 abort: intervals 47-53 ms (sent when the reply arrived)
consumed the T1 margin; at a fixed phase the offline T1 maximum is 0.900 with 0 scaled messages."""
PHASE_OVERRUN_S = 0.003
"""P3′ (approved 2026-11-16, R-P3): a send later than its scheduled time + PUBLISH_PHASE_S + 3 ms is LATE:
logged (``phase_late``) and counted. (Until design review one such send ended the trial.)"""
PHASE_HARD_S = 0.010
"""P3′ hard bound: a send later than scheduled + PUBLISH_PHASE_S + 10 ms (one controller tick) ends the trial at
once, with the guard's hold."""
PHASE_LATE_MIN_COUNT = 2
PHASE_LATE_FRACTION = 0.01
"""P3′ count rule: the trial ends with a hold when the number of late sends exceeds max(2, 1 % of the sends so far),
i.e. at the 3rd late send in a 240-message episode."""


def phase_late_limit(n_sends: int) -> float:
    """The P3′ count-rule limit after ``n_sends`` sends (the current one included)."""
    return max(PHASE_LATE_MIN_COUNT, PHASE_LATE_FRACTION * n_sends)

MIN_SEND_FRACTION = 0.5
"""Two sends closer than 0.5 / control_hz (25 ms at 20 Hz) end the trial: the commander's rate limit assumes one message
per control period. 0.5, not 0.9 (design review): the interval is measured at the ACTUAL send times, so a tick a
few ms late followed by an on-time one, or mode B round-trip jitter (≤ 12 ms), must not abort. A 3× cadence (16.7 ms)
still does."""

GOTO_SPEED: dict[str, float] = {"arm_lift_joint": 0.05, "arm_flex_joint": 0.15, "arm_roll_joint": 0.15,
                                "wrist_flex_joint": 0.15, "wrist_roll_joint": 0.15}
"""Speeds for posture moves (start / rest). Below the plan's 0.1 m/s / 0.3 rad/s ceiling; the m-scripts' GOTO_SPEED
for rotary joints."""
MIN_GOTO_S = 5.0


MEASURED_START_TOL: dict[str, float] = {"arm_lift_joint": 1e-4, "arm_flex_joint": 1e-3, "arm_roll_joint": 1e-3,
                                        "wrist_flex_joint": 1e-3, "wrist_roll_joint": 1e-3}
"""AMENDMENT A1 (design review): tolerance for the MEASURED start pose only (rad; arm_lift m).

1 mrad is the smallest motion the arm_roll / arm_flex / wrist_flex response studies count as movement (their
pre-registered onset threshold, max(3σ, 0.001 rad)); 0.1 mm is a third of the arm_lift study's 0.3 mm onset floor. The
2026-11-16 rest reading that refused, arm_flex +1.09e-6 rad above its limit 0.0, is ~900× smaller. A measured start
within this of a command limit or a trial-envelope edge is taken AS that edge (:func:`snap_measured`), so the first
target is the clamped value and nothing jumps. Commands get no tolerance: the R9 clamp, the envelopes, the
``EnvelopePublisher`` and every abort rule are unchanged."""


def snap_measured(q: Sequence[float], box: Mapping[str, tuple[float, float]],
                  tol: Mapping[str, float] = MEASURED_START_TOL) -> list[float]:
    """A MEASURED pose with each joint that lies within ``tol`` outside ``box`` moved onto the edge; anything further
    outside is returned unchanged, so the unchanged checks still refuse it."""
    out = []
    for j, x in zip(ARM, q):
        lo, hi = box[j]
        x = float(x)
        if lo - tol[j] <= x < lo:
            x = float(lo)
        elif hi < x <= hi + tol[j]:
            x = float(hi)
        out.append(x)
    return out


class SessionAbort(Exception):
    """A trial ended by a session or commander rule. ``reason`` is logged; the caller exits non-zero."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def outside(q: Sequence[float], envelope: Mapping[str, tuple[float, float]], slack: Mapping[str, float] | None = None,
            ) -> list[str]:
    """Joints of ``q`` (ARM order) outside ``envelope`` (+ ``slack``); empty if inside."""
    out = []
    for j, x in zip(ARM, q):
        lo, hi = envelope[j]
        s = (slack or {}).get(j, 0.0)
        if not math.isfinite(float(x)) or float(x) < lo - s or float(x) > hi + s:
            out.append(f"{j} {float(x):+.4f} outside [{lo - s:.3f}, {hi + s:.3f}]")
    return out


def check_envelope_config(envelope: Mapping[str, tuple[float, float]]) -> None:
    """A trial envelope must cover all five arm joints and lie inside ``HSRB_COMMAND_LIMITS`` (no widening)."""
    if set(envelope) != set(ARM):
        raise JTC.Refused(f"envelope must name exactly the arm joints {ARM}")
    for j in ARM:
        lo, hi = envelope[j]
        clo, chi = safety.HSRB_COMMAND_LIMITS[j]
        if not (clo <= lo < hi <= chi):
            raise JTC.Refused(f"envelope {j} [{lo}, {hi}] is not inside the command limits [{clo}, {chi}]")


class EnvelopePublisher:
    """Wraps the real publish callable; refuses (raises :class:`SessionAbort`, publishes nothing) any message with a
    position outside ``envelope + slack``. Holds included: a hold outside is not sent, so the JTC keeps its last
    target, which this wrapper already checked."""

    def __init__(self, publish: Callable[[dict], None], envelope: Mapping[str, tuple[float, float]],
                 slack: Mapping[str, float] = ENVELOPE_SLACK):
        self._publish, self.envelope, self.slack = publish, dict(envelope), dict(slack)
        self.sent = 0
        self.refused: list[str] = []

    def __call__(self, msg: dict) -> None:
        if list(msg.get("joint_names", ())) != list(ARM):
            raise SessionAbort(f"refused to publish: joint_names {msg.get('joint_names')} != {list(ARM)}")
        for p in msg["points"]:
            bad = outside(p["positions"], self.envelope, self.slack)
            if bad:
                self.refused.append("; ".join(bad))
                raise SessionAbort("refused to publish a target outside the trial envelope: " + "; ".join(bad))
        self._publish(msg)
        self.sent += 1


class TrialGuard:
    """Session rules around one :class:`hsrb_jtc.HsrbArmCommander` for one trial (episode or posture move)."""

    def __init__(self, cmd, envelope: Mapping[str, tuple[float, float]], *, allowed_clamp_messages: int = 0,
                 allowed_t1_messages: int = 0, track_bound: Mapping[str, float] | None = TRACK_BOUND,
                 slack: Mapping[str, float] = ENVELOPE_SLACK, log: Callable[[dict], None] | None = None):
        check_envelope_config(envelope)
        self.cmd, self.envelope, self.slack = cmd, dict(envelope), dict(slack)
        self.allowed_clamp, self.allowed_t1 = int(allowed_clamp_messages), int(allowed_t1_messages)
        self.track = dict(track_bound) if track_bound is not None else None
        self.clamp_messages = 0
        self.t1_messages = 0
        self.messages = 0
        self.rate_limited_messages = 0
        self.aborted: str | None = None
        self._log = log or (lambda rec: None)
        self.min_send_interval = MIN_SEND_FRACTION / float(cmd.rc.control_hz)
        self._last_send_t: float | None = None
        if not getattr(cmd, "_t1_tracked", False):
            track_t1(cmd)

    # -- start ----------------------------------------------------------------------------------------------------
    def preflight(self, environ: Mapping[str, str], urdf: str | None, window_start: float,
                  extra_refusals: Sequence[str] = ()) -> list[str]:
        """The commander's preflight plus: the measured start pose inside the trial envelope, and any caller checks
        (the runner passes the base-still and the no-base-publisher checks)."""
        q_raw = self.cmd.state.q
        if q_raw is not None:                # A1: a measured start within MEASURED_START_TOL of an edge IS the edge
            q_snap = snap_measured(snap_measured(q_raw, safety.HSRB_COMMAND_LIMITS), self.envelope)
            if q_snap != [float(x) for x in q_raw]:
                self.cmd.state.on_joint_states(list(ARM), q_snap, self.cmd.state.t)    # same stamp: no freshness gain
                self._log({"type": "start_snapped", "t": self.cmd.clock(), "raw": [float(x) for x in q_raw],
                           "snapped": q_snap, "tol": MEASURED_START_TOL})
        reasons = list(self.cmd.preflight(environ, urdf, window_start))
        q = self.cmd.state.q
        if q is not None:
            reasons += [f"start pose: {r}" for r in outside(q, self.envelope)]
        reasons += list(extra_refusals)
        if reasons:
            self.cmd.preflight_ok = False          # one gate: the commander refuses to step if the session refused
        self._log({"type": "session_preflight", "t": self.cmd.clock(), "pass": not reasons, "refusals": reasons})
        return reasons

    # -- per step ---------------------------------------------------------------------------------------------------
    def watch(self) -> None:
        """Measured-state rules; call on every 60 Hz step before computing the next request."""
        if self.aborted:
            raise SessionAbort(self.aborted)
        q = self.cmd.state.q
        if q is None:
            self.abort("no measured arm state")
        bad = outside(q, self.envelope, self.slack)
        if bad:
            self.abort("measured pose left the trial envelope: " + "; ".join(bad))
        if self.track is not None and self.cmd.target is not None:
            for j, tq, mq in zip(ARM, self.cmd.target, q):
                if abs(tq - mq) > self.track[j]:
                    self.abort(f"tracking: |target − measured| {j} {abs(tq - mq):.4f} > {self.track[j]:.3f}")

    def send(self, request: Sequence[float]):
        """Envelope-check the request, hand it to the commander, apply the result rules. Returns the StepResult."""
        if self.aborted:
            raise SessionAbort(self.aborted)
        req = [float(x) for x in request]
        now = self.cmd.clock()
        if self._last_send_t is not None and now - self._last_send_t < self.min_send_interval:
            self.abort(f"send interval {1e3 * (now - self._last_send_t):.1f} ms < {1e3 * self.min_send_interval:.1f} ms "
                       f"({MIN_SEND_FRACTION} / control_hz)")
        self._last_send_t = now
        bad = outside(req, self.envelope)
        if bad:
            self.abort("request outside the trial envelope: " + "; ".join(bad))
        self.cmd._last_extra = None
        try:
            res = self.cmd.step(req)
        except SessionAbort as exc:            # the EnvelopePublisher refused the commander's message
            self.abort(exc.reason)
        if res.kind != "command":
            self.aborted = f"commander {res.kind}: " + "; ".join(res.reasons)
            self._log({"type": "abort", "t": self.cmd.clock(), "reason": self.aborted, "by": "commander"})
            raise SessionAbort(self.aborted)
        self.messages += 1
        last = self._last_step_record()
        # P2: rate-limited = the commander's OWN rate-limit flag (cand != request). A T1-scaled or clamped message also
        # differs from its request, but is counted only as T1-scaled / clamped (2026-11-16: message 5 was counted twice)
        self.rate_limited_messages += bool(last is not None and last.get("rate_limited"))
        if res.clamp_hits:
            self.clamp_messages += 1
        if last is not None and last.get("t1_scale", 1.0) < 1.0:
            self.t1_messages += 1
        if self.clamp_messages > self.allowed_clamp:
            self.abort(f"clamp hit on {res.clamp_hits}: {self.clamp_messages} > the {self.allowed_clamp} predicted")
        if self.t1_messages > self.allowed_t1:
            self.abort(f"T1 guard scaled a message: {self.t1_messages} > the {self.allowed_t1} predicted")
        return res

    def _last_step_record(self):
        return getattr(self.cmd, "_last_extra", None)

    # -- abort --------------------------------------------------------------------------------------------------------
    def abort(self, reason: str):
        """The commander's own safe stop (hold the fresh measured q, else nothing sent), then raise.

        ``_safe_stop`` is the commander's private method: calling it keeps ``hsrb_jtc.py`` byte-unchanged (its sha256
        is pinned by the L3 study) while using exactly the hold the commander itself uses."""
        if self.aborted is None:
            self.aborted = reason
            res = None
            q = self.cmd.state.q
            if q is not None:            # P5: hold the measured q SNAPPED onto the command limits (within the A1 tol)
                q_s = snap_measured(q, safety.HSRB_COMMAND_LIMITS)
                if q_s != [float(x) for x in q]:
                    self.cmd.state.on_joint_states(list(ARM), q_s, self.cmd.state.t)   # same stamp: freshness kept
                    self._log({"type": "hold_snapped", "t": self.cmd.clock(), "raw": [float(x) for x in q],
                               "snapped": q_s})
            try:
                res = self.cmd._safe_stop(self.cmd.clock(), [f"session abort: {reason}"])
            except SessionAbort as exc:        # the hold itself was outside the envelope + slack: nothing sent
                self._log({"type": "abort_hold_refused", "t": self.cmd.clock(), "reason": exc.reason})
            self._log({"type": "abort", "t": self.cmd.clock(), "reason": reason, "by": "session",
                       "hold": None if res is None else res.kind})
        raise SessionAbort(self.aborted)


def install_ingestion_snap(cmd, log: Callable[[dict], None] | None = None,
                           tol: Mapping[str, float] = MEASURED_START_TOL) -> dict:
    """design review (reviewer note): snap every MEASURED arm position onto the command limits (within ``tol``)
    as it ENTERS the commander, so every use of the measured q sees it: the preflight, ``TrialGuard.abort``, AND the
    commander's own safe stop on runstop / foreign / bumper / stale. ``hsrb_jtc.py`` is unchanged: this wraps the
    commander's ``state.on_joint_states`` on the instance. Positions further than ``tol`` outside are passed through
    unchanged, so the unchanged checks still refuse them. Every snapped message is logged with its raw and
    snapped values (design review). Returns a counter dict."""
    orig = cmd.state.on_joint_states
    count = {"snapped_messages": 0}
    lim = safety.HSRB_COMMAND_LIMITS

    def on_joint_states(names, positions, t):
        pos = list(positions)
        changed = False
        for i, n in enumerate(names):
            if n in lim and i < len(pos):
                lo, hi = lim[n]
                x = float(pos[i])
                if lo - tol[n] <= x < lo:
                    pos[i], changed = float(lo), True
                elif hi < x <= hi + tol[n]:
                    pos[i], changed = float(hi), True
        if changed:
            count["snapped_messages"] += 1
            if log is not None:                # every snapped message, raw AND snapped (design review)
                log({"type": "ingestion_snap", "n": count["snapped_messages"], "t": t,
                     "names": list(names), "raw": [float(x) for x in positions], "snapped": pos})
        return orig(names, pos, t)

    cmd.state.on_joint_states = on_joint_states
    return count


# ---- the T1-scale bookkeeping -------------------------------------------------------------------------------------
def track_t1(cmd) -> None:
    """Make the commander's per-step ``t1_scale`` visible to :class:`TrialGuard` without editing ``hsrb_jtc.py``:
    wrap its log's ``write`` to remember the last step record's extra fields."""
    log = cmd.log
    orig = log.write

    def write(rec):
        if rec.get("type") == "step":
            cmd._last_extra = rec
        orig(rec)

    log.write = write
    cmd._last_extra = None
    cmd._t1_tracked = True


# ---- posture moves ------------------------------------------------------------------------------------------------
def goto_plan(q_from: Sequence[float], q_to: Sequence[float], speeds: Mapping[str, float] = GOTO_SPEED,
              min_s: float = MIN_GOTO_S) -> tuple[float, Callable[[float], list[float]]]:
    """Straight joint-space line from ``q_from`` to ``q_to`` at no joint faster than ``speeds``; (duration, q(t))."""
    d = [float(b) - float(a) for a, b in zip(q_from, q_to)]
    T = max([min_s] + [abs(x) / speeds[j] for j, x in zip(ARM, d)])

    def q(t: float) -> list[float]:
        s = min(max(t / T, 0.0), 1.0)
        return [float(a) + s * x for a, x in zip(q_from, d)]

    return T, q


def goto_envelope(q_from: Sequence[float], q_to: Sequence[float]) -> dict[str, tuple[float, float]]:
    """The box spanned by start and target, as the m-scripts' ``--goto_start`` (start may be the robot's power-on pose,
    outside the trial envelope). A degenerate axis gets ± 1e-3 so the box is non-empty."""
    env = {}
    for j, a, b in zip(ARM, q_from, q_to):
        lo, hi = min(a, b), max(a, b)
        if hi - lo < 2e-3:
            lo, hi = lo - 1e-3, hi + 1e-3
        clo, chi = safety.HSRB_COMMAND_LIMITS[j]
        env[j] = (max(lo, clo), min(hi, chi))
    return env


# ---- the episode --------------------------------------------------------------------------------------------------
class RecordedActions:
    """Action source replaying a recorded per-step action list (the dry-run runner's ``--actions``)."""

    def __init__(self, actions: Sequence[Sequence[float]]):
        self.actions, self.k = [list(map(float, a)) for a in actions], 0

    def step(self, q_meas):
        if self.k >= len(self.actions):
            return None
        a = self.actions[self.k]
        self.k += 1
        return a


def would_be_state(cmd) -> Callable[[], Sequence[float] | None]:
    """DRY-RUN only: the commander's last would-be target (initially the preflight measured q), as an ideal-tracking
    stand-in for the arm state. Never used with ``--execute``."""
    if cmd.execute:
        raise JTC.Refused("would_be_state is for dry-run only; with --execute the controller reads the measured q")
    return lambda: cmd.target


def local_compute(path, source) -> Callable[[Sequence[float]], dict | None]:
    """In-process controller (mode A): ``q → source.step(q) → path.step(a)``; None once the source is exhausted."""

    def compute(q_meas):
        a = source.step(q_meas)
        if a is None:
            return None
        return path.step(a)

    return compute


class Episode:
    """One scripted-Reach episode at 60 Hz, driven from the ROBOT side: measured q → ``compute`` (the controller:
    in-process, :func:`local_compute`, or the workstation client in mode B) → every 3rd step the guarded commander.
    ``guard=None`` only in the offline identity replay (no session rules; command limits only).

    ``controller_state`` is what the controller reads as the arm state. It defaults to the MEASURED q. A live DRY-RUN
    (step a) passes the commander's would-be target instead (:func:`would_be_state`): nothing is sent and the arm
    stays still, so a controller reading the measured q would integrate a growing error. The guard's measured-state
    rules always read the measured q."""

    def __init__(self, cmd, compute: Callable[[Sequence[float]], dict | None], steps: int, guard: TrialGuard | None,
                 controller_state: Callable[[], Sequence[float] | None] | None = None,
                 before_send: Callable[[], None] | None = None):
        self.cmd, self.compute, self.steps, self.guard = cmd, compute, int(steps), guard
        self.controller_state = controller_state or (lambda: cmd.state.q)
        self.before_send = before_send   # P1: the runner waits for the fixed publish phase here (and checks P3)
        self.k = 0
        self.q_cmd: list[list[float]] = []
        self.last_result = None          # the commander's StepResult of this step, if a message was due

    def step(self) -> dict | None:
        """One policy step. Returns the controller record, or None when the episode is over. Raises SessionAbort."""
        if self.k >= self.steps:
            return None
        self.k += 1
        self.last_result = None
        if self.guard is not None:
            self.guard.watch()
        r = self.compute(self.controller_state())
        if r is None:
            self.k = self.steps
            return None
        self.q_cmd.append([float(x) for x in r["q_cmd"]])
        if r["send"]:
            if self.before_send is not None:
                self.before_send()
            if self.guard is not None:
                self.last_result = self.guard.send(r["q_cmd"])
            else:
                self.last_result = self.cmd.step(r["q_cmd"])
        return r
