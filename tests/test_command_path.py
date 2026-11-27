# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Command-path model (hsrlab.command_path): batched JTC == reference emulator; semantics; validator; profile record.

No Isaac Lab. Loads the modules by path (the hsrlab package imports Isaac Lab on import).
"""

from __future__ import annotations

import importlib.util
import math
import os
import random
import sys
import unittest

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def _released(errs):
    """In the public release the study records (internal studies) are not distributed: drop only the evidence-path
    errors that their absence causes, keep every other validation error."""
    if os.path.isdir(os.path.join(ROOT, "experiments")):
        return errs
    return [e for e in errs if not ("'experiments/" in e and "does not exist" in e)]

SRC = os.path.join(ROOT, "source", "hsrlab", "hsrlab")


def _load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRC, rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


REF = _load("hsrlab_jtc_ref", "calibration/arm/jtc.py")
B = _load("hsrlab_jtc_batched", "command_path/jtc_batched.py")
SEM = _load("hsrlab_cp_semantics", "command_path/semantics.py")
VAL = _load("hsrlab_cp_validator", "command_path/validator.py")


def _random_stream(rng, n_msgs, kmax, with_v_prob, t_end):
    msgs, t = [], 0.0
    for _ in range(n_msgs):
        t += rng.choice([0.0004, 0.003, 0.0101, 0.0167, 0.02, 0.05, 0.3])
        k = rng.randint(1, kmax)
        tfs = sorted(rng.sample([0.005, 0.01, 0.0167, 0.03, 0.05, 0.1, 0.3, 0.6], k))
        wv = rng.random() < with_v_prob
        pts = [(tf, rng.uniform(0.0, 0.6), rng.uniform(-0.2, 0.2) if wv else None) for tf in tfs]
        msgs.append((t, pts))
        if t > t_end:
            break
    return msgs


class TestBatchedJTCMatchesReference(unittest.TestCase):
    def _compare(self, seed, kmax, with_v_prob, latency, phase, n_envs=6):
        rng = random.Random(seed)
        t_end = 1.5
        streams = [_random_stream(rng, 60, kmax, with_v_prob, t_end) for _ in range(n_envs)]
        q0 = [rng.uniform(0.1, 0.5) for _ in range(n_envs)]
        ticks = [k / 100.0 + phase for k in range(int(t_end * 100) + 30)]
        ref = [REF.reference(s, q, ticks, latency=latency) for s, q in zip(streams, q0)]
        jtc = B.BatchedJTC(n_envs, 1, "cpu", max_points=kmax, capacity=64, phase=phase)
        jtc.reset(None, torch.tensor(q0, dtype=torch.float64)[:, None])
        # submit each env's messages (one call per message; an env's messages keep their own arrival times)
        events = sorted((m[0], e, m[1]) for e, s in enumerate(streams) for m in s)
        out = []
        ei = 0
        for k, t in enumerate(ticks):
            while ei < len(events) and events[ei][0] + latency <= t + 1e-12:
                ta, e, pts = events[ei]
                tfs = [p[0] for p in pts]
                pos = torch.tensor([[[p[1]] for p in pts]], dtype=torch.float64)
                vel = None if pts[0][2] is None else torch.tensor([[[p[2]] for p in pts]], dtype=torch.float64)
                jtc.submit([e], ta + latency, tfs, pos, vel)
                ei += 1
            jtc.advance_to(t)
            out.append(jtc.ref_q[:, 0].clone())
        got = torch.stack(out)
        for e in range(n_envs):
            want = torch.tensor(ref[e][0], dtype=torch.float64)
            err = float((got[:, e] - want).abs().max())
            self.assertLess(err, 1e-9, f"seed {seed} env {e}: max |batched - reference| = {err}")

    def test_single_point_streams(self):
        for seed in range(5):
            self._compare(seed, kmax=1, with_v_prob=0.0, latency=0.0005, phase=0.0)

    def test_multi_point_positions_only(self):
        for seed in range(5, 10):
            self._compare(seed, kmax=4, with_v_prob=0.0, latency=0.0005, phase=0.003)

    def test_cubic_and_mixed(self):
        for seed in range(10, 16):
            self._compare(seed, kmax=4, with_v_prob=0.6, latency=0.0, phase=0.0)

    def test_counters(self):
        jtc = B.BatchedJTC(1, 1, "cpu", max_points=1, capacity=8)
        jtc.reset(None, torch.zeros(1, 1))
        jtc.submit(None, 0.0005, [0.05], torch.tensor([[[0.01]]], dtype=torch.float64))
        jtc.advance_to(0.0101)               # picked at 0.01
        jtc.submit(None, 0.0105, [0.05], torch.tensor([[[0.02]]], dtype=torch.float64))
        jtc.submit(None, 0.0150, [0.05], torch.tensor([[[0.03]]], dtype=torch.float64))
        jtc.advance_to(0.0201)               # both arrived: newest wins, one dropped, preempts the first
        self.assertEqual(int(jtc.pickups[0]), 2)
        self.assertEqual(int(jtc.dropped[0]), 1)
        self.assertEqual(int(jtc.preemptions[0]), 1)
        jtc.advance_to(1.0)
        self.assertAlmostEqual(float(jtc.ref_q[0, 0]), 0.03, places=12)


class TestSemantics(unittest.TestCase):
    def test_pickup_stall_bound(self):
        """Header-stamp-0 streaming, tfs = one send period: worst-case reference / command speed >= N/(N-1)."""
        for s in SEM.CANDIDATES:
            if abs(s.time_from_start_s * s.send_rate_hz - 1.0) > 1e-9:
                continue                  # the bound is exact for tfs = one send period
            r = SEM.analyse(s, v_command=0.15)
            n = 100.0 / s.send_rate_hz
            self.assertGreaterEqual(r["worst_ratio"] * (1 + 1e-4), n / (n - 1.0) if n > 1 else 1.0)

    def test_selected(self):
        self.assertEqual(SEM.DEPLOYMENT.name, SEM.select()["selected"])

    def test_governed_limit(self):
        g = SEM.governed_command_speed(SEM.DEPLOYMENT, 0.15)
        r = SEM.analyse(SEM.DEPLOYMENT, v_command=g)
        self.assertLessEqual(r["worst_ratio"] * g, 0.15 + 1e-9)


class TestValidator(unittest.TestCase):
    def test_flags_separate(self):
        tick_ref = torch.tensor([[0.0], [0.0025], [0.0050], [0.0080]], dtype=torch.float64)   # 0.30 m/s at the end
        joint_v = torch.tensor([[0.10], [0.12], [0.14]], dtype=torch.float64)
        rep = VAL.check(ref_q=tick_ref.numpy(), tick_dt=0.01, joint_vel=joint_v.numpy(), names=["arm_lift_joint"],
                        operational={"arm_lift_joint": 0.15}, vendor={"arm_lift_joint": 0.2})
        self.assertTrue(rep["flags"]["REF_OVER_OPERATIONAL"])
        self.assertFalse(rep["flags"]["JOINT_OVER_OPERATIONAL"])
        self.assertFalse(rep["flags"]["JOINT_OVER_VENDOR"])
        self.assertAlmostEqual(rep["per_joint"]["arm_lift_joint"]["ref_speed_max"], 0.30, places=9)


PROF = _load("hsrlab_cand_calarm", "profiles/candidates/hsrb_calibrated_arm_v0_dev.py")
CANDS = PROF._cands()
IDS = CANDS.I


class TestCalibratedArmCandidate(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(PROF.NAME, "hsrb-candidate-calibrated-arm-v0-dev")
        self.assertTrue(IDS.is_candidate(PROF.NAME))
        self.assertFalse(IDS.is_frozen(PROF.NAME))
        self.assertNotIn("physical-v1.2", PROF.NAME)
        self.assertEqual(PROF.BASE, "physical-v1.1")

    def test_record_valid(self):
        c = PROF.build()
        self.assertEqual(_released(CANDS.validate(c)), [])
        self.assertEqual(c.status, "heldout-validated")
        self.assertIsNone(c.promoted_to)
        keys = {ch.key for ch in c.changes}
        self.assertEqual(keys, {"arm.actuator.damping", "arm.operational_velocity_limit.arm_lift_joint.hsrb",
                                "control.arm_command_interpolation"})

    def test_registry_still_empty(self):
        self.assertEqual(CANDS.all_candidates(), ())

    def test_vendor_and_operational_separate(self):
        self.assertEqual(PROF.VENDOR_VELOCITY_LIMITS["arm_lift_joint"], 0.2)
        self.assertEqual(PROF.OPERATIONAL_VELOCITY_LIMITS_HSRB, {"arm_lift_joint": 0.15})
        self.assertEqual(PROF.EFFECTIVE_VELOCITY_LIMITS["arm_lift_joint"], 0.15)
        for j in PROF.ARM_JOINTS[1:]:
            self.assertEqual(PROF.EFFECTIVE_VELOCITY_LIMITS[j], PROF.VENDOR_VELOCITY_LIMITS[j])

    def test_only_arm_lift_drive_changes(self):
        self.assertEqual(set(PROF.DAMPING), {"arm_lift_joint"})
        self.assertEqual(PROF.DAMPING["arm_lift_joint"] / PROF.STIFFNESS["arm_lift_joint"], 0.09)

    def test_vendor_table_matches_physical_v1_provenance(self):
        import yaml
        with open(os.path.join(ROOT, "configs", "robot", "hsr_physical_v1_provenance.yaml")) as fh:
            prov = yaml.safe_load(fh)["parameters"]
        for j, v in PROF.VENDOR_VELOCITY_LIMITS.items():
            self.assertEqual(prov[f"arm.velocity_limit.{j}"]["value"], v)


if __name__ == "__main__":
    unittest.main()
