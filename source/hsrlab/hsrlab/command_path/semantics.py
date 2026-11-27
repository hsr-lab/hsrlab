# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Deployment command semantics: how a 60 Hz policy command becomes JointTrajectory messages for the 100 Hz JTC.

EXPERIMENTAL. Pure Python (loads the reference emulator ``calibration/arm/jtc.py`` by path).

The question (design question, 2026-11-10): streaming each 60 Hz policy target as a one-point trajectory
with ``time_from_start`` 1/60 makes the controller reference move in bursts of up to ~2.9 x the command speed
(found during the HSR-B calibration; internal study 2026-11-10-arm-lift-command-path).

Why, from the controller rules (``jtc.py``): with header stamp 0 a message's trajectory starts AT its pickup tick
and is sampled there at d = 0, so the reference does not move on a pickup tick. If a message is picked up every
N ticks on average, only (N - 1)/N of the ticks move and, once the reference keeps pace with a sustained command,
they carry all of it: the reference speed then reaches about N/(N - 1) x the command speed (exactly so for
``time_from_start`` = one send period; a longer one adds lag and approaches the same ratio more slowly). At 60 Hz
into 100 Hz, N = 5/3 and three of every five ticks are pickups (2.5; with the uneven pickup spacing, 2.86 is
computed). The ratio falls as messages get rarer (N = 5 at 20 Hz: 1.25).

Candidate family (forms the held-out hardware set exercised: header stamp 0, positions only, one point, tfs > 0,
streamed and preempting -- H1/H2, H5, H6, H9): the sender sends the latest policy command every ``policy_hz /
send_rate_hz`` policy steps (send rates that divide 60 Hz, so the sender stays on the policy clock), with
``time_from_start`` = m / send_rate_hz, m in {1, 2, 3}.

Selection rule (fixed before any Reach simulation; internal study 2026-11-10-hsrb-calarm-binc):

1. worst-case command lead (|q_cmd - JTC reference| under a sustained full-speed command, every tick phase) must be
   <= v x 0.10 s (no more lag than the servo's own: tau = 0.09 s);
2. among those, minimise the worst-case reference / command speed ratio under a sustained full-speed command;
3. ties: the smaller worst-case lead, then the higher send rate.

:data:`DEPLOYMENT` is the result; :func:`select` recomputes it and the test suite checks they agree.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass

_JTC_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "calibration", "arm", "jtc.py")


def _jtc():
    name = "hsrlab_calibration_arm_jtc_ref"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, _JTC_PATH)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


POLICY_HZ = 60.0
CONTROLLER_HZ = 100.0
#: Message arrival after publish (``results/emulator_dev.json`` of the command-path study: 0.5 ms).
LATENCY_S = 0.0005
#: Rule 1 bound on the worst-case lead, as a time at full speed.
LEAD_BOUND_S = 0.10
#: Tick phases (s) the analysis covers: the robot's controller clock is not synchronised with the policy.
PHASES = (0.0, 0.001, 0.003, 0.005, 0.007, 0.009)


@dataclass(frozen=True)
class Semantics:
    name: str
    send_rate_hz: float
    time_from_start_s: float
    points: str = "single"           # one point: the latest policy command
    velocities: bool = False         # positions only (linear interpolation)
    header_stamp: str = "zero"       # trajectory starts at the pickup tick
    latency_s: float = LATENCY_S

    @property
    def send_every(self) -> int:
        n = POLICY_HZ / self.send_rate_hz
        if abs(n - round(n)) > 1e-9:
            raise ValueError(f"{self.name}: send rate must divide {POLICY_HZ} Hz")
        return int(round(n))


def _cand(rate, m):
    return Semantics(f"stream-{int(rate)}hz-tfs{m}of{int(rate)}", rate, m / rate)


CANDIDATES: tuple[Semantics, ...] = tuple(_cand(r, m) for r in (60.0, 30.0, 20.0, 10.0) for m in (1, 2, 3))


def reference_trace(s: Semantics, actions, v_command: float, phase: float = 0.0, q0: float = 0.3):
    """Policy command (60 Hz, q_cmd += clip(a) * v_command / 60) through ``s`` into the emulated JTC.

    Returns (tick times, reference positions, q_cmd per policy step)."""
    J = _jtc()
    d = v_command / POLICY_HZ
    q, qc, msgs = q0, [q0], []
    for k, a in enumerate(actions):
        q += max(-1.0, min(1.0, a)) * d
        qc.append(q)
        if k % s.send_every == 0:
            msgs.append((k / POLICY_HZ + phase, [(s.time_from_start_s, q, None)]))
    t_end = len(actions) / POLICY_HZ + 0.5
    ticks = [j / CONTROLLER_HZ for j in range(int(t_end * CONTROLLER_HZ) + 1)]
    rq, _ = J.reference(msgs, q0, ticks, latency=s.latency_s)
    return ticks, rq, qc


def analyse(s: Semantics, v_command: float, horizon_s: float = 2.0) -> dict:
    """Worst case over :data:`PHASES` under a sustained full-speed command (+1, then -1 from rest)."""
    n = int(horizon_s * POLICY_HZ)
    worst_ratio, worst_lead, disp_1s = 0.0, 0.0, float("inf")
    for sign in (1.0, -1.0):
        for ph in PHASES:
            ticks, rq, qc = reference_trace(s, [sign] * n, v_command, ph)
            fd = [abs(rq[i + 1] - rq[i]) * CONTROLLER_HZ for i in range(len(rq) - 1)]
            worst_ratio = max(worst_ratio, max(fd) / v_command)
            for t, r in zip(ticks, rq):
                k = 0 if t < ph + s.latency_s else min(int((t - ph - s.latency_s) * POLICY_HZ + 1e-9) + 1, len(qc) - 1)
                worst_lead = max(worst_lead, abs(qc[k] - r))
            disp_1s = min(disp_1s, abs(rq[int(CONTROLLER_HZ)] - rq[0]))
    return {"name": s.name, "send_rate_hz": s.send_rate_hz, "time_from_start_s": s.time_from_start_s,
            "worst_ratio": worst_ratio, "worst_lead": worst_lead, "worst_lead_s": worst_lead / v_command,
            "ref_displacement_1s_min": disp_1s}


def select(candidates=CANDIDATES, v_command: float = 0.15) -> dict:
    rows = [analyse(s, v_command) for s in candidates]
    ok = [r for r in rows if r["worst_lead_s"] <= LEAD_BOUND_S + 1e-9]
    if not ok:
        return {"rows": rows, "selected": None}
    ok.sort(key=lambda r: (round(r["worst_ratio"], 6), round(r["worst_lead"], 9), -r["send_rate_hz"]))
    return {"rows": rows, "selected": ok[0]["name"]}


def governed_command_speed(s: Semantics, v_operational: float) -> float:
    """Largest sustained command speed whose worst-case JTC reference speed stays <= ``v_operational``.

    The reference is linear in the command, so the ratio does not depend on the speed."""
    return v_operational / analyse(s, v_operational)["worst_ratio"]


#: Selected by the rule above (``select()``): 20 Hz send rate (every 3rd policy step), one point, tfs 1/20 s.
DEPLOYMENT = Semantics("stream-20hz-tfs1of20", 20.0, 1.0 / 20.0)
