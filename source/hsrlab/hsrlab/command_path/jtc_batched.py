# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Batched emulator of ros2_controllers ``joint_trajectory_controller`` 2.52.1 (open loop, header stamp 0).

The rules are those of the single-joint reference emulator ``hsrlab.calibration.arm.jtc`` (which reproduces the HSR-B
``arm_trajectory_controller``'s own logged reference; ``experiments/real_sim/2026-11-10-arm-lift-command-path``),
applied to ``E`` envs x ``J`` joints at once:

* the controller updates at ``rate`` Hz (100 Hz on the HSR-B); ticks are ``k / rate + phase`` on one clock shared
  by every env;
* a message is taken at the first tick at or after its arrival; when several have arrived, only the newest is used
  (the realtime buffer keeps the latest) and the older ones are dropped;
* at that tick the trajectory starts (start time = tick) from the last commanded reference (position and velocity),
  NOT from the measured state;
* before point 0: interpolate that state to point 0 over ``[tick, tick + tfs_0]``; between points: segment
  interpolation; after the last point: hold it (velocity = its velocity if given, else 0);
* a segment is linear unless both ends carry a velocity (then cubic Hermite); the sample time is clamped into the
  segment and a clamped sample drops to linear, as the source does.

Every joint of an env shares the env's messages (a JointTrajectory carries all joints), so pickup and start times
are per env; positions and velocities are per joint. Times are float64.

``tests/test_command_path.py`` replays random message streams (single and multi-point, positions only and with
velocities, preemption, several arrivals between ticks) through this class and the reference emulator and requires
agreement to 1e-9.
"""

from __future__ import annotations

import torch

UPDATE_RATE_HZ = 100.0


def _interp(ta, qa, va, tb, qb, vb, t, has_v):
    """``Trajectory::interpolate_between_points``, elementwise. ``has_v``: both ends carry a velocity.

    ta, tb, t: (E, 1) broadcastable; qa, va, qb, vb: (E, J); has_v: (E, 1) bool. Returns (q, v)."""
    T = tb - ta
    d = t - ta
    has_v = has_v & (d >= 0.0) & (d <= T)
    d = torch.minimum(torch.clamp(d, min=0.0), T)
    T_safe = torch.where(T != 0.0, T, torch.ones_like(T))
    c1 = torch.where(T != 0.0, (qb - qa) / T_safe, torch.zeros_like(qb))
    q_lin, v_lin = qa + c1 * d, c1
    c2 = (-3.0 * qa + 3.0 * qb - 2.0 * va * T - vb * T) / (T_safe * T_safe)
    c3 = (2.0 * qa - 2.0 * qb + va * T + vb * T) / (T_safe * T_safe * T_safe)
    q_cub = qa + va * d + c2 * d * d + c3 * d ** 3
    v_cub = va + 2.0 * c2 * d + 3.0 * c3 * d * d
    q_cub = torch.where(T != 0.0, q_cub, qa)
    v_cub = torch.where(T != 0.0, v_cub, va)
    return torch.where(has_v, q_cub, q_lin), torch.where(has_v, v_cub, v_lin)


class BatchedJTC:
    """``E`` envs x ``J`` joints. Messages wait in a per-env queue of ``capacity`` slots until a tick picks them up.

    A message is ``(t_arrival, tfs (K,), pos (K, J), vel (K, J) or None)`` with ``K <= max_points``; all envs of one
    :meth:`submit` call get the same ``tfs`` and arrival time but their own positions (and velocities).
    """

    def __init__(self, num_envs: int, num_joints: int, device, max_points: int = 1, capacity: int = 4,
                 rate: float = UPDATE_RATE_HZ, phase: float = 0.0):
        f, E, J, K, M = torch.float64, num_envs, num_joints, max_points, capacity
        self.E, self.J, self.K, self.M, self.device = E, J, K, M, device
        self.rate, self.phase = float(rate), float(phase)
        self.ref_q = torch.zeros(E, J, dtype=f, device=device)
        self.ref_v = torch.zeros(E, J, dtype=f, device=device)
        # active trajectory
        self.active = torch.zeros(E, dtype=torch.bool, device=device)
        self.start = torch.zeros(E, 1, dtype=f, device=device)
        self.tfs = torch.zeros(E, K, dtype=f, device=device)
        self.npts = torch.zeros(E, dtype=torch.long, device=device)
        self.pos = torch.zeros(E, K, J, dtype=f, device=device)
        self.vel = torch.zeros(E, K, J, dtype=f, device=device)
        self.has_v = torch.zeros(E, K, dtype=torch.bool, device=device)
        self.before_q = torch.zeros(E, J, dtype=f, device=device)
        self.before_v = torch.zeros(E, J, dtype=f, device=device)
        # queue
        self.q_arr = torch.full((E, M), float("inf"), dtype=f, device=device)
        self.q_seq = torch.full((E, M), -1, dtype=torch.long, device=device)
        self.q_tfs = torch.zeros(E, M, K, dtype=f, device=device)
        self.q_npts = torch.zeros(E, M, dtype=torch.long, device=device)
        self.q_pos = torch.zeros(E, M, K, J, dtype=f, device=device)
        self.q_vel = torch.zeros(E, M, K, J, dtype=f, device=device)
        self.q_hasv = torch.zeros(E, M, K, dtype=torch.bool, device=device)
        self._seq = 0
        self.next_tick = 0                      # index of the next tick to run
        # counters (per env): pickups, pickups that preempted an unfinished trajectory, dropped (never picked up)
        self.pickups = torch.zeros(E, dtype=torch.long, device=device)
        self.preemptions = torch.zeros(E, dtype=torch.long, device=device)
        self.dropped = torch.zeros(E, dtype=torch.long, device=device)
        self.last_pickup_t = torch.full((E,), float("nan"), dtype=f, device=device)

    # ------------------------------------------------------------------ time
    def tick_time(self, k: int) -> float:
        return k / self.rate + self.phase

    # ------------------------------------------------------------------ state
    def reset(self, env_ids, q, v=None) -> None:
        """Controller restart for ``env_ids``: reference := q (velocity v or 0), no trajectory, empty queue."""
        if env_ids is None:
            env_ids = slice(None)
        q = q.to(torch.float64)
        self.ref_q[env_ids] = q
        self.ref_v[env_ids] = 0.0 if v is None else v.to(torch.float64)
        self.active[env_ids] = False
        self.npts[env_ids] = 0
        self.q_arr[env_ids] = float("inf")
        self.q_seq[env_ids] = -1

    def submit(self, env_ids, t_arrival: float, tfs, pos, vel=None) -> None:
        """Queue one message for each env in ``env_ids`` (None = all). ``tfs``: (K',) increasing, K' <= max_points;
        ``pos``: (n, K', J); ``vel``: (n, K', J) or None (positions only)."""
        if env_ids is None:
            env_ids = torch.arange(self.E, device=self.device)
        elif not torch.is_tensor(env_ids):
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return
        tfs = torch.as_tensor(tfs, dtype=torch.float64, device=self.device).reshape(-1)
        k = tfs.numel()
        if not 1 <= k <= self.K:
            raise ValueError(f"message has {k} points; this emulator holds 1..{self.K}")
        if k > 1 and not bool((tfs[1:] > tfs[:-1]).all()):
            raise ValueError("time_from_start must increase along the trajectory")
        free = torch.isinf(self.q_arr[env_ids])
        if not bool(free.any(dim=1).all()):
            raise RuntimeError("JTC message queue full: raise capacity (messages must be picked up by ticks)")
        slot = free.long().argmax(dim=1)
        self.q_arr[env_ids, slot] = float(t_arrival)
        self.q_seq[env_ids, slot] = self._seq
        self._seq += 1
        self.q_npts[env_ids, slot] = k
        self.q_tfs[env_ids, slot] = 0.0
        self.q_tfs[env_ids, slot, :k] = tfs
        self.q_pos[env_ids, slot] = 0.0
        self.q_pos[env_ids, slot, :k] = pos.to(torch.float64).reshape(len(env_ids), k, self.J)
        self.q_vel[env_ids, slot] = 0.0
        self.q_hasv[env_ids, slot] = False
        if vel is not None:
            self.q_vel[env_ids, slot, :k] = vel.to(torch.float64).reshape(len(env_ids), k, self.J)
            self.q_hasv[env_ids, slot, :k] = True

    # ------------------------------------------------------------------ update
    def tick(self, t: float) -> None:
        """One controller update at time ``t``: pickup, then sample."""
        arrived = self.q_arr <= t + 1e-12
        any_arr = arrived.any(dim=1)
        if bool(any_arr.any()):
            seq = torch.where(arrived, self.q_seq, torch.full_like(self.q_seq, -1))
            slot = seq.argmax(dim=1)
            e = any_arr.nonzero(as_tuple=True)[0]
            s = slot[e]
            # a pickup preempts when the running trajectory has not reached its last point yet
            last_t = self.start[e, 0] + self.tfs[e].gather(1, (self.npts[e] - 1).clamp(min=0)[:, None])[:, 0]
            self.preemptions[e] += (self.active[e] & (t < last_t)).long()
            self.dropped[e] += arrived[e].sum(dim=1) - 1
            self.pickups[e] += 1
            self.last_pickup_t[e] = t
            self.active[e] = True
            self.start[e, 0] = t
            self.tfs[e] = self.q_tfs[e, s]
            self.npts[e] = self.q_npts[e, s]
            self.pos[e] = self.q_pos[e, s]
            self.vel[e] = self.q_vel[e, s]
            self.has_v[e] = self.q_hasv[e, s]
            self.before_q[e] = self.ref_q[e]
            self.before_v[e] = self.ref_v[e]
            self.q_arr[e] = torch.where(arrived[e], torch.full_like(self.q_arr[e], float("inf")), self.q_arr[e])
            self.q_seq[e] = torch.where(arrived[e], torch.full_like(self.q_seq[e], -1), self.q_seq[e])
        if bool(self.active.any()):
            q, v = self._sample(t)
            a = self.active[:, None]
            self.ref_q = torch.where(a, q, self.ref_q)
            self.ref_v = torch.where(a, v, self.ref_v)

    def advance_to(self, t: float) -> int:
        """Run every tick at or before ``t`` not yet run; returns how many ran. The reference then holds (ZOH)."""
        n = 0
        while self.tick_time(self.next_tick) <= t + 1e-9:
            self.tick(self.tick_time(self.next_tick))
            self.next_tick += 1
            n += 1
        return n

    def _sample(self, t: float):
        E, J = self.E, self.J
        tt = torch.full((E, 1), t, dtype=torch.float64, device=self.device)
        start = self.start
        t0 = start + self.tfs[:, :1]
        # before point 0 (the reference state always carries a velocity; cubic iff point 0 has one)
        q, v = _interp(start, self.before_q, self.before_v, t0, self.pos[:, 0], self.vel[:, 0], tt,
                       self.has_v[:, :1])
        done = ~(tt < t0)
        # segments
        for s in range(self.K - 1):
            ta = start + self.tfs[:, s:s + 1]
            tb = start + self.tfs[:, s + 1:s + 2]
            valid = (self.npts > s + 1)[:, None]
            m = valid & done & (tt >= ta) & (tt < tb)
            qs, vs = _interp(ta, self.pos[:, s], self.vel[:, s], tb, self.pos[:, s + 1], self.vel[:, s + 1], tt,
                             self.has_v[:, s:s + 1] & self.has_v[:, s + 1:s + 2])
            q = torch.where(m, qs, q)
            v = torch.where(m, vs, v)
            done = done & ~m
        # after the last point: hold it
        li = (self.npts - 1).clamp(min=0)
        last_q = self.pos[torch.arange(E, device=self.device), li]
        last_has = self.has_v[torch.arange(E, device=self.device), li][:, None]
        last_v = torch.where(last_has, self.vel[torch.arange(E, device=self.device), li], torch.zeros(E, J,
                             dtype=torch.float64, device=self.device))
        q = torch.where(done, last_q, q)
        v = torch.where(done, last_v, v)
        return q, v
