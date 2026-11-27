# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""JTC 2.52.1 emulator (``hsrlab/calibration/arm/jtc.py``): the source semantics, one rule per test."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("hsrlab_jtc_t", ROOT / "source/hsrlab/hsrlab/calibration/arm/jtc.py")
J = importlib.util.module_from_spec(spec)
sys.modules["hsrlab_jtc_t"] = J
spec.loader.exec_module(J)
TICKS = [k / 100.0 for k in range(0, 200)]


def ref(msgs, q0=0.0, latency=0.0):
    return J.reference(msgs, q0, TICKS, latency)


def test_single_point_is_linear_from_pickup_tick():
    q, v = ref([(0.005, [(0.5, 0.05, None)])])
    # picked at tick 0.01; first tick outputs the old reference; linear to 0.05 at 0.51
    assert q[1] == 0.0
    assert q[26] == pytest.approx(0.05 * 0.25 / 0.5)
    assert q[51] == pytest.approx(0.05) and v[60] == 0.0


def test_hold_before_any_message_and_after_end():
    q, _ = ref([(0.30, [(0.1, 0.02, None)])], q0=0.1)
    assert q[29] == 0.1 and q[-1] == pytest.approx(0.02)


def test_cubic_only_when_both_ends_have_velocity():
    lin, _ = ref([(0.0, [(0.5, 0.05, None)])])
    cub, cv = ref([(0.0, [(0.5, 0.05, 0.0)])])         # before-state velocity 0 (present) + point velocity -> cubic
    assert lin[25] == pytest.approx(0.025) and cub[25] == pytest.approx(0.025)   # symmetric at mid-point
    assert cub[10] < lin[10]                            # smooth start
    assert cv[25] == pytest.approx(1.5 * 0.05 / 0.5)   # cubic peak velocity 1.5 x mean


def test_preemption_starts_from_last_reference_with_its_velocity():
    msgs = [(0.0, [(1.0, 0.10, None)]), (0.5, [(0.5, 0.0, 0.0)])]
    q, v = ref(msgs)
    # the pickup tick (0.50) outputs the last reference (0.049, moving at 0.1 m/s); the new cubic starts there
    assert q[50] == pytest.approx(q[49]) and q[49] == pytest.approx(0.049)
    assert q[51] > q[50]                                # carries the old velocity briefly
    assert q[100] == pytest.approx(0.0)


def test_only_latest_message_between_ticks_is_used():
    msgs = [(0.001, [(0.1, 0.05, None)]), (0.002, [(0.1, -0.05, None)])]
    q, _ = ref(msgs)
    assert q[11] == pytest.approx(-0.05)


def test_latency_shifts_pickup():
    q0, _ = ref([(0.0095, [(0.1, 0.05, None)])], latency=0.0)
    q1, _ = ref([(0.0095, [(0.1, 0.05, None)])], latency=0.001)
    assert q0[1] == 0.0 and q0[2] > 0          # arrives before tick 0.01 -> picked there, moves from 0.02
    assert q1[2] == 0.0 and q1[3] > 0          # +1 ms arrives after tick 0.01 -> picked at 0.02


def test_streaming_60hz_into_100hz_peaks_above_command_speed():
    v, rate = 0.04, 60.0
    msgs = [(k / rate, [(1.0 / rate, v * (k + 1) / rate, None)]) for k in range(90)]
    q, _ = ref(msgs)
    peak = max(abs(b - a) / 0.01 for a, b in zip(q, q[1:]))
    assert 2.0 * v < peak < 3.5 * v
