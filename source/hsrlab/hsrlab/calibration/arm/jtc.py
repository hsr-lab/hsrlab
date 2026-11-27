# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Single-joint emulator of ros2_controllers ``joint_trajectory_controller`` 2.52.1 (open loop, header stamp 0).

Reproduces what the HSR-B ``arm_trajectory_controller`` writes to the servo at each 100 Hz update
(``experiments/real_sim/2026-11-10-arm-lift-command-path/PLAN.md`` §CONTROLLER SEMANTICS; source
``joint_trajectory_controller.cpp::update`` and ``trajectory.cpp::sample`` / ``interpolate_between_points``):

* a message is taken at the first tick at or after its arrival; only the latest arrived message is used;
* at that tick the trajectory starts (start time = tick) from the last commanded reference (position, velocity);
* before point 0: interpolate that state → point 0; between points: segment interpolation; after the last point: hold
  it (velocity = its velocity, else 0);
* a segment is linear unless both ends carry velocity (cubic Hermite); the sample time is clamped into the segment
  and a clamped sample drops to linear, exactly as the source does.

Pure Python (no numpy) so the robot-side script can use the same code for its safety caps.
A message is ``(t_arrival, [(time_from_start, position, velocity_or_None), ...])``.
"""

from __future__ import annotations

UPDATE_RATE_HZ = 100.0


def interpolate(ta, qa, va, tb, qb, vb, t):
    """``Trajectory::interpolate_between_points`` for one joint. ``va``/``vb`` None = absent. Returns (q, v)."""
    T = tb - ta
    d = t - ta
    has_v = va is not None and vb is not None
    if d < 0.0:
        d, has_v = 0.0, False
    if d > T:
        d, has_v = T, False
    if not has_v:
        c1 = (qb - qa) / T if T != 0.0 else 0.0
        return qa + c1 * d, c1
    if T == 0.0:
        return qa, va
    c2 = (-3.0 * qa + 3.0 * qb - 2.0 * va * T - vb * T) / (T * T)
    c3 = (2.0 * qa - 2.0 * qb + va * T + vb * T) / (T * T * T)
    return qa + va * d + c2 * d * d + c3 * d ** 3, va + 2.0 * c2 * d + 3.0 * c3 * d * d


class JTCEmulator:
    """Feed ticks in increasing time; :meth:`tick` returns the commanded (position, velocity) at that update."""

    def __init__(self, q_init: float, v_init: float = 0.0):
        self.ref_q, self.ref_v = float(q_init), float(v_init)
        self.traj = None            # list of (tfs, q, v)
        self.start = None
        self.before = None          # (t, q, v)
        self.applied = -1           # index of the message in use

    def tick(self, t: float, messages, latency: float = 0.0):
        # newest message that has arrived by this tick (realtime buffer keeps only the latest)
        newest = self.applied
        for i in range(self.applied + 1, len(messages)):
            if messages[i][0] + latency <= t + 1e-12:
                newest = i
            else:
                break
        if newest != self.applied:
            self.applied = newest
            self.traj = list(messages[newest][1])
            self.start = t
            self.before = (t, self.ref_q, self.ref_v)
        if self.traj:
            self.ref_q, self.ref_v = self._sample(t)
        return self.ref_q, self.ref_v

    def _sample(self, t):
        pts = self.traj
        t0 = self.start + pts[0][0]
        if t < t0:
            bt, bq, bv = self.before
            return interpolate(bt, bq, bv, t0, pts[0][1], pts[0][2], t)
        for (ta_, qa, va), (tb_, qb, vb) in zip(pts, pts[1:]):
            ta, tb = self.start + ta_, self.start + tb_
            if ta <= t < tb:
                return interpolate(ta, qa, va, tb, qb, vb, t)
        last = pts[-1]
        return last[1], (last[2] if last[2] is not None else 0.0)


def reference(messages, q_init, ticks, latency: float = 0.0, v_init: float = 0.0):
    """Commanded positions and velocities at each tick time (lists)."""
    msgs = sorted(messages, key=lambda m: m[0])
    em = JTCEmulator(q_init, v_init)
    qs, vs = [], []
    for t in ticks:
        q, v = em.tick(t, msgs, latency)
        qs.append(q)
        vs.append(v)
    return qs, vs


def ideal_ticks(t_end: float, t_start: float = 0.0, rate: float = UPDATE_RATE_HZ, phase: float = 0.0):
    """Evenly spaced update times covering [t_start, t_end] (phase in [0, 1/rate))."""
    dt = 1.0 / rate
    n = int((t_end - t_start - phase) / dt) + 2
    return [t_start + phase + k * dt for k in range(n)]
