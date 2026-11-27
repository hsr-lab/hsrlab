# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the HSR articulation itself.

These assert on the SPAWNED articulation, not on the config that produced it.
The distinction matters: the URDF and the articulation are different objects.
Fixed-joint merging removes bodies, the importer renames joints and normalises
axis conventions and units. Asserting against the config would only prove the
config is self-consistent.
"""

from __future__ import annotations

import pytest


@pytest.fixture(scope="module")
def robot(sim_app, hsr_usd_path):
    import isaaclab.sim as sim_utils
    from isaaclab.assets import Articulation
    from isaaclab.sim import SimulationCfg, SimulationContext

    from hsrlab.robots import hsr as H

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device="cuda:0"))
    g = sim_utils.GroundPlaneCfg(); g.func("/World/ground", g)
    art = Articulation(H.hsr_articulation_cfg(prim_path="/World/Robot"))
    sim.reset()
    yield sim, art, H


def test_expected_dof_count(robot):
    _, art, _ = robot
    # 3 planar base + 1 base_roll + 2 drive wheels + 6 caster + 1 torso
    # + 2 head + 5 arm/wrist + 9 gripper = 29
    assert len(art.data.joint_names) == 29


def test_all_joint_groups_present(robot):
    _, art, H = robot
    names = set(art.data.joint_names)
    for group in (H.BASE_JOINTS, H.TORSO_JOINTS, H.ARM_CHAIN_JOINTS,
                  H.HEAD_JOINTS, H.GRIPPER_JOINTS, H.PASSIVE_BASE_JOINTS):
        missing = [j for j in group if j not in names]
        assert missing == [], f"missing joints: {missing}"


def test_every_joint_has_an_actuator(robot):
    """An unconfigured joint is silently uncontrolled, and only warns."""
    _, art, _ = robot
    covered = set()
    for act in art.actuators.values():
        covered.update(act.joint_names)
    assert set(art.data.joint_names) - covered == set()


def test_joint_limits_are_in_radians_and_metres(robot):
    """The importer emits limits in degrees; Isaac Lab must present radians."""
    _, art, _ = robot
    idx = {n: i for i, n in enumerate(art.data.joint_names)}
    lim = art.data.joint_pos_limits.torch[0].cpu().numpy()
    expected = {
        "arm_lift_joint": (0.0, 0.69),
        "arm_flex_joint": (-2.62, 0.0),
        "arm_roll_joint": (-2.09, 3.84),
        "wrist_flex_joint": (-1.92, 1.22),
        "wrist_roll_joint": (-1.92, 3.67),
        "torso_lift_joint": (0.0, 0.345),
        "head_pan_joint": (-3.84, 1.75),
        "head_tilt_joint": (-1.57, 0.52),
        "hand_motor_joint": (-0.798, 1.24),
    }
    for joint, (lo, hi) in expected.items():
        assert lim[idx[joint]][0] == pytest.approx(lo, abs=1e-3), joint
        assert lim[idx[joint]][1] == pytest.approx(hi, abs=1e-3), joint


def test_base_link_uses_the_real_mass(robot):
    """Not the 50 kg Gazebo stability hack."""
    _, art, _ = robot
    masses = art.data.default_mass.torch[0].cpu().numpy()
    i = art.data.body_names.index("base_link")
    assert float(masses[i]) == pytest.approx(11.017971, abs=1e-3)


def test_hand_palm_merged_into_wrist(robot):
    """hand_palm_link is welded on, so it must NOT be a body -- and its mass
    must have landed in wrist_roll_link (0.761692 + 0.15)."""
    _, art, _ = robot
    assert "hand_palm_link" not in art.data.body_names
    masses = art.data.default_mass.torch[0].cpu().numpy()
    i = art.data.body_names.index("wrist_roll_link")
    assert float(masses[i]) == pytest.approx(0.761692 + 0.15, abs=1e-3)


def test_static_body_paths_match_stage_lookup(robot):
    """BODY_REL_PATHS is used at config time and cannot consult the stage, so
    it must agree with the authoritative stage-based resolver."""
    sim, art, H = robot
    for name, rel in H.BODY_REL_PATHS.items():
        if name not in art.data.body_names:
            continue
        resolved = H.resolve_body_prim_path(sim.stage, "/World/Robot", name)
        assert resolved == f"/World/Robot/{rel}", name


def test_gripper_targets_never_clamp(robot):
    """Open and closed commands must lie inside every driven joint's range, or
    the nine drives fight each other (measured: 0.64 rad of tracking error)."""
    _, art, H = robot
    idx = {n: i for i, n in enumerate(art.data.joint_names)}
    lim = art.data.joint_pos_limits.torch[0].cpu().numpy()
    for targets in (H.GRIPPER_OPEN_TARGETS, H.GRIPPER_CLOSED_TARGETS):
        for joint, value in targets.items():
            lo, hi = lim[idx[joint]]
            assert lo - 1e-6 <= value <= hi + 1e-6, f"{joint}={value} outside [{lo}, {hi}]"


def test_torso_mimic_ratio(robot):
    _, _, H = robot
    assert H.torso_target(0.69) == pytest.approx(0.345)
    assert H.torso_target(0.0) == pytest.approx(0.0)


def test_command_ranges_lie_inside_measured_workspace(robot):
    """A goal box outside the arm's reach makes the task unsolvable."""
    _, _, H = robot
    r = H.REACH_COMMAND_RANGES
    # Full measured envelope from scripts/measure_workspace.py.
    assert 0.012 <= r["pos_x"][0] and r["pos_x"][1] <= 0.627
    assert -0.063 <= r["pos_y"][0] and r["pos_y"][1] <= 0.219
    assert 0.043 <= r["pos_z"][0] and r["pos_z"][1] <= 1.418
