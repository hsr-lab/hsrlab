# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-RELACT mechanism metric M (the DEV02-RELACT comparison, v0.2-dev tooling) on synthetic traces. No Isaac."""

from __future__ import annotations

import importlib.util
import json
import os
import sys

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "dev", "compare_relact_mechanism.py")
if not os.path.isfile(_PATH):  # v0.2-dev tooling: export-ignore, not in the release package
    pytest.skip("needs the v0.2-dev analysis tooling, which the release package does not ship "
                "(development checkout only)", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("compare_relact_mechanism", _PATH)
C = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = C
_spec.loader.exec_module(C)

JOINTS = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]
SOFT_LO = np.array([0.0, -2.62, -2.09, -1.92, -1.92])
SOFT_HI = np.array([0.69, 0.0, 3.84, 1.22, 3.67])
M_ = 0.01 * (SOFT_HI - SOFT_LO)


def test_at_bound_tolerance_both_sides():
    q = np.array([[0.005, -2.615, 0.0, 1.215, 3.0], [0.02, -2.5, 0.0, 1.0, 3.665]])
    f = C.at_bound(q, SOFT_LO, SOFT_HI, 0.01)
    assert f[0].tolist() == [True, True, False, True, False]
    assert f[1].tolist() == [False, False, False, False, True]


def test_post_occupancy_excludes_tg_and_before():
    flags = np.zeros((11, 5), bool)
    flags[:6, 1] = True          # up to and including t_g = 5: not post-grasp
    flags[6:, 3] = True
    occ = C.post_occupancy(flags, 5)
    assert occ[1] == 0.0 and occ[3] == 1.0
    assert np.isnan(C.post_occupancy(flags, 10)).all()


@pytest.mark.parametrize("af,wf,want", [(0.5, 0.5, True), (0.49, 0.9, False), (0.9, 0.49, False), (1.0, 1.0, True)])
def test_M_needs_both_joints_at_half(af, wf, want):
    occ = [0.0, af, 0.0, wf, 0.0]
    assert C.trapped(occ, JOINTS) is want


def test_M_any_and_verdict():
    assert C.trapped_any([0.0, 0.0, 0.0, 0.0, 0.5]) and not C.trapped_any([0.49] * 5)
    assert C.trap_decreased(0.2, 0.475) and not C.trap_decreased(0.3, 0.475)


def _run(tmp, name, q_post, pos_bound=None):
    """One run of 2 episodes: ep 0 holds q_post after t_g; ep 1 never grasps."""
    d = tmp / name
    (d / "traces").mkdir(parents=True)
    T, tg = 40, 9
    rec = {"arm_joints": JOINTS, "soft_pos_limits": np.stack([SOFT_LO, SOFT_HI], 1).tolist(),
           "hard_pos_limits": np.stack([SOFT_LO, SOFT_HI], 1).tolist(), "sat_pos_margin": 0.01}
    if pos_bound is not None:
        rec["pos_bound"] = pos_bound
    meta = {"task": f"HSR-PickPlace-{name}", "source": "policy", "step_dt": 1 / 60, "recorder": rec,
            "summary": {"success_rate": 0.0}}
    eps = []
    for k, grasp in enumerate((True, False)):
        sg = np.zeros((T, 1), np.float32)
        if grasp:
            sg[tg:] = 1
        q = np.tile((SOFT_LO + SOFT_HI) / 2, (T, 1)).astype(np.float32)
        if grasp:
            q[tg + 1:] = q_post
        np.savez_compressed(d / "traces" / f"ep_{k:04d}.npz", secure_grasp=sg, q_arm=q,
                            dxy=np.linspace(0.3, 0.05, T, dtype=np.float32)[:, None],
                            obj_h=np.full((T, 1), 0.08, np.float32), sat_vel=np.zeros((T, 5), np.float32),
                            obj_in_palm=np.zeros((T, 3), np.float32), padmid_in_palm=np.zeros((T, 3), np.float32))
        eps.append({"episode": k, "success": 0, "trace": f"traces/ep_{k:04d}.npz"})
    (d / "meta.json").write_text(json.dumps(meta))
    (d / "episodes.json").write_text(json.dumps(eps))
    return str(d)


def test_commandable_bound_is_used_for_relative_runs(tmp_path):
    # Absolute: arm_flex on its soft lower limit, wrist_flex on its soft upper limit -> trapped.
    q_abs = (SOFT_LO + SOFT_HI) / 2
    q_abs[1], q_abs[3] = SOFT_LO[1], SOFT_HI[3]
    # Relative: the same joints on lo + m / hi - m (the commandable bound) -> also trapped; NOT on the soft limit.
    q_rel = (SOFT_LO + SOFT_HI) / 2
    q_rel[1], q_rel[3] = SOFT_LO[1] + M_[1], SOFT_HI[3] - M_[3]
    pb = {"type": "commandable", "lo": (SOFT_LO + M_).tolist(), "hi": (SOFT_HI - M_).tolist()}
    a = _run(tmp_path, "abs", q_abs)
    r = _run(tmp_path, "rel", q_rel, pb)
    res = C.compare(a, r, None, None, None, str(tmp_path / "out"), make_figure=False)
    ra, rr = res["runs"]["absolute"], res["runs"]["relative"]
    assert ra["n_secure_grasp"] == rr["n_secure_grasp"] == 1
    assert ra["M"] == 1.0 and rr["M"] == 1.0                      # trap does not vanish by construction
    assert rr["occ_hard_mean"][1] == 0.0 and ra["occ_hard_mean"][1] == 1.0
    assert res["verdict"]["trapping_substantially_decreases"] is False
    # Without pos_bound (old recorder) the relative posture is NOT at the soft limit (m > tolerance).
    r2 = _run(tmp_path, "rel_nobound", q_rel)
    res2 = C.compare(a, r2, None, None, None, str(tmp_path / "out2"), make_figure=False)
    assert res2["runs"]["relative"]["M"] == 0.0
