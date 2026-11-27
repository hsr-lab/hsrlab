# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-C (``hsrc1s``) configuration, and the HSR-B/HSR-C separation.

Two jobs. First, pin the HSR-C geometry constants against the expanded URDF the real robot
published, so they cannot drift from the hardware. Second, assert that adding HSR-C did not move
HSR-B -- the frozen results depend on HSR-B's asset path and constants staying exactly as they
were.

The URDF-parsing tests need no Isaac Lab, so they run under a plain interpreter and are not
skippable on a machine without it. That matters: they are the ones guarding against a geometry
constant quietly disagreeing with the robot.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HSRC_URDF = os.path.join(REPO, "third_party", "hsrc1s_robot_description.urdf")
HSRB_URDF = os.path.join(REPO, "third_party", "hsr_description", "robots", "hsrb4s.urdf")


def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def _joints(path):
    root = ET.parse(path).getroot()
    out = {}
    for j in root.findall("joint"):
        o = j.find("origin")
        xyz = np.array([float(v) for v in (o.get("xyz") or "0 0 0").split()]) if o is not None else np.zeros(3)
        rpy = np.array([float(v) for v in (o.get("rpy") or "0 0 0").split()]) if o is not None else np.zeros(3)
        out[j.get("name")] = (j.find("parent").get("link"), j.find("child").get("link"), xyz, rpy)
    return out


def _tf(J, frm, to):
    """Transform of ``to`` in ``frm``, walking child->parent at zero joint angle."""
    by_child = {v[1]: (k,) + v for k, v in J.items()}
    T = np.eye(4)
    cur = to
    while cur != frm:
        if cur not in by_child:
            return None
        _, parent, _, xyz, rpy = by_child[cur]
        A = np.eye(4)
        A[:3, :3] = _rpy_to_R(*rpy)
        A[:3, 3] = xyz
        T = A @ T
        cur = parent
    return T


def _needs_urdf(path):
    if not os.path.isfile(path):
        pytest.skip(f"{os.path.basename(path)} absent (third_party/ is gitignored)")


def test_the_fk_helper_reproduces_hsr_bs_committed_constants():
    """Validate the measuring instrument before trusting what it says about HSR-C.

    ``hsr.py``'s HSR-B constants were obtained independently (from the converted asset and the
    upstream URDF) and committed long before HSR-C existed. If the same forward kinematics used to
    derive HSR-C's constants reproduces them digit for digit, the method is sound. If this test
    ever fails, the HSR-C numbers in ``hsr_c.py`` are suspect too.
    """
    _needs_urdf(HSRB_URDF)
    J = _joints(HSRB_URDF)

    palm = _tf(J, "wrist_roll_link", "hand_palm_link")
    assert palm is not None
    assert np.allclose(palm[:3, 3], (0.012, 0.0, 0.1405), atol=1e-9)

    tip = _tf(J, "hand_l_distal_link", "hand_l_finger_tip_frame")
    assert np.allclose(tip[:3, 3], (0.01675, 0.0193, 0.0379), atol=1e-9)

    cam = _tf(J, "head_tilt_link", "head_rgbd_sensor_link")
    assert np.allclose(cam[:3, 3], (-0.079796, 0.022, 0.215172), atol=1e-9)


def test_hsr_c_geometry_constants_match_the_robots_own_urdf():
    """Every HSR-C constant traceable to the URDF the real robot published."""
    _needs_urdf(HSRC_URDF)
    J = _joints(HSRC_URDF)

    # The EE parent is wrist_ft_sensor_mount_link, not wrist_roll_link: fixed-joint merging
    # removes the latter on HSR-C. The two are coincident, which is why this offset needs no
    # rotation correction.
    palm = _tf(J, "wrist_ft_sensor_mount_link", "hand_palm_link")
    assert palm is not None, "wrist_ft_sensor_mount_link -> hand_palm_link chain is broken"
    assert np.allclose(palm[:3, 3], (0.0, 0.0, 0.155), atol=1e-9)

    for side, sign in (("l", +1.0), ("r", -1.0)):
        tip = _tf(J, f"hand_{side}_distal_link", f"hand_{side}_finger_tip_frame")
        assert np.allclose(tip[:3, 3], (0.0195, sign * 0.0226, 0.0409), atol=1e-9)

    cam = _tf(J, "head_tilt_link", "head_rgbd_sensor_link")
    assert np.allclose(cam[:3, 3], (-0.0786, 0.022, 0.248), atol=1e-9)


def test_the_two_robots_really_do_differ_where_claimed():
    """Guard against a 'fix' that quietly makes the two robots identical.

    Each row is a documented difference from the lab hardware record. If any becomes equal, either
    a URDF was replaced with the wrong robot's, or someone normalised away a real difference.
    """
    _needs_urdf(HSRB_URDF)
    _needs_urdf(HSRC_URDF)
    B, C = _joints(HSRB_URDF), _joints(HSRC_URDF)

    # arm_lift sits 10 mm higher; the whole vertical chain shifts with it.
    assert B["arm_lift_joint"][2][2] == pytest.approx(0.340)
    assert C["arm_lift_joint"][2][2] == pytest.approx(0.350)

    # The hand mounting plane moves 26.5 mm.
    assert B["wrist_ft_sensor_frame_joint"][2][2] == pytest.approx(0.0735)
    assert C["wrist_ft_sensor_frame_joint"][2][2] == pytest.approx(0.1000)

    # palm_to_proximal_x moves 14.2 mm.
    assert B["hand_l_proximal_joint"][2][0] == pytest.approx(-0.01675)
    assert C["hand_l_proximal_joint"][2][0] == pytest.approx(-0.031)

    # wrist_roll_link exists on both in the URDF; only merging removes it on HSR-C, so this is
    # about the chain, not the link set.
    assert _tf(B, "wrist_roll_link", "hand_palm_link") is not None
    assert "wrist_ft_sensor_mount_link" not in {v[1] for v in B.values()}
    assert "wrist_ft_sensor_mount_link" in {v[1] for v in C.values()}


def test_arm_roll_is_narrowed_symmetrically_about_an_unchanged_midpoint():
    """``arm_roll_joint`` is NARROWED, not rotated -- and HSR-C's travel is a subset of HSR-B's.

    This test corrects a claim this project repeated several times, including in
    `the lab hardware record` and the HSR-C plan: that the span is unchanged and the window
    merely shifts 9.74 deg. It is not. HSR-B spans 5.93 rad, HSR-C 5.59 rad; 0.17 rad is pulled in
    at **each** end about an **unchanged midpoint** of +0.875 rad.

    Two consequences, and they matter in opposite directions:

    - A **span** check does catch this. What slips through is a midpoint or symmetry check, which
      is the weaker guard, so the original "every limits assertion passes" was wrong too.
    - HSR-C's travel is a strict **subset** of HSR-B's on every arm joint (asserted below). So
      there is no 0.17 rad of HSR-C travel a policy fails to explore -- the earlier claim had that
      backwards. The HSR-B contract is wrong only in the unsafe direction: overshoot at both ends,
      which is what the hardware clamp exists to catch.
    """
    _needs_urdf(HSRB_URDF)
    _needs_urdf(HSRC_URDF)

    def limits(path, name):
        root = ET.parse(path).getroot()
        for j in root.findall("joint"):
            if j.get("name") == name:
                lim = j.find("limit")
                return float(lim.get("lower")), float(lim.get("upper"))
        raise AssertionError(f"{name} absent from {path}")

    b_lo, b_hi = limits(HSRB_URDF, "arm_roll_joint")
    c_lo, c_hi = limits(HSRC_URDF, "arm_roll_joint")
    assert (b_lo, b_hi) == pytest.approx((-2.09, 3.84))
    assert (c_lo, c_hi) == pytest.approx((-1.92, 3.67))
    # Narrowed by 0.34 rad total: 0.17 pulled in at each end.
    assert (b_hi - b_lo) == pytest.approx(5.93)
    assert (c_hi - c_lo) == pytest.approx(5.59)
    assert (c_lo - b_lo) == pytest.approx(+0.17, abs=1e-9)
    assert (c_hi - b_hi) == pytest.approx(-0.17, abs=1e-9)
    # ...about an unchanged midpoint, which is the part a symmetry check would miss.
    assert (b_lo + b_hi) / 2 == pytest.approx((c_lo + c_hi) / 2) == pytest.approx(0.875)

    w_b = limits(HSRB_URDF, "wrist_flex_joint")
    w_c = limits(HSRC_URDF, "wrist_flex_joint")
    assert w_b == pytest.approx((-1.92, 1.22))
    assert w_c == pytest.approx((-1.75, 1.22))  # lower end only; span 3.14 -> 2.97

    # The load-bearing property: HSR-C is a subset, so HSR-B limits only ever overshoot.
    for joint in ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint",
                  "wrist_flex_joint", "wrist_roll_joint", "hand_motor_joint"):
        blo, bhi = limits(HSRB_URDF, joint)
        clo, chi = limits(HSRC_URDF, joint)
        assert clo >= blo - 1e-12 and chi <= bhi + 1e-12, (
            f"{joint}: HSR-C must be a subset of HSR-B. If this fails, HSR-C has travel HSR-B "
            "lacks and a trained policy would under-explore it, which is a different problem "
            "from overshoot and needs a different fix."
        )


def test_hsr_c_module_does_not_disturb_hsr_b():
    """Adding HSR-C must not move HSR-B's asset path or constants. Needs Isaac Lab."""
    pytest.importorskip("isaaclab")
    from hsrlab.robots import hsr as B
    from hsrlab.robots import hsr_c as C

    assert C.ROBOT == "hsrc1s"
    assert "hsrc1s" in C.HSR_C_CFG.spawn.usd_path
    # The frozen V1 stem, unchanged.
    assert "hsrb4s_hsrlab_mipj" in B.HSR_CFG.spawn.usd_path
    assert "hsrc1s" not in B.HSR_CFG.spawn.usd_path

    # Geometry differs where documented...
    assert C.EE_PARENT_BODY != B.EE_PARENT_BODY
    assert C.EE_OFFSET_POS != B.EE_OFFSET_POS
    assert C.HEAD_CAMERA_OFFSET_POS != B.HEAD_CAMERA_OFFSET_POS
    # ...and the joint interface does not, which is why the policy's action and observation
    # layouts are unaffected by the robot swap.
    assert C.ARM_CHAIN_JOINTS == B.ARM_CHAIN_JOINTS
    assert C.BASE_JOINTS == B.BASE_JOINTS
    assert C.GRIPPER_DRIVEN_JOINTS == B.GRIPPER_DRIVEN_JOINTS

    # HSR-B's measured reachable envelope must NOT be re-exported: it does not transfer.
    assert not hasattr(C, "REACH_COMMAND_RANGES")
