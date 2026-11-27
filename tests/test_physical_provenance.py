"""The physical-v1 provenance record: schema, symbol resolution, and agreement with the code.

EXPERIMENTAL / V0.2-DEV. ``configs/robot/hsr_physical_v1_provenance.yaml`` is only useful if (a) it
obeys its schema -- in particular no number without a source and no unknown dressed up as known -- and
(b) every value it says the simulation encodes is the value the code actually carries. (b) is checked
here against the Python constants, so the record cannot silently drift from the plant.
"""

from __future__ import annotations

import copy

import pytest

yaml = pytest.importorskip("yaml")

from hsrlab.profiles import provenance as P  # noqa: E402


def _raw():
    with open(P.DEFAULT_PATH, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def test_record_is_valid():
    assert P.validate(_raw()) == []
    assert len(P.load_provenance()) >= 60


def test_required_coverage():
    keys = set(P.load_provenance())
    for k in ["arm.velocity_limit.arm_lift_joint", "arm.velocity_limit.arm_flex_joint",
              "arm.velocity_limit.arm_roll_joint", "arm.velocity_limit.wrist_flex_joint",
              "arm.velocity_limit.wrist_roll_joint", "arm.joint_range.arm_roll_joint.hsrb4s",
              "arm.joint_range.arm_roll_joint.hsrc", "arm.joint_range.wrist_flex_joint.hsrc",
              "arm.actuator.effort_limit_sim", "arm.torso_mimic_ratio", "arm.torso_target_written_by_action_path",
              "control.policy_rate", "control.physics_dt", "hand.inertial.hsrc_v2.finger_links",
              "hand.inertial.hsrc_v1.placeholder", "hand.grip_force", "hand.motor_stall_torque",
              "base.virtual_planar_base", "base.first_order_lag_tau", "base.stopping_distance",
              "base.yaw_velocity_limit", "base.turntable_control_mode", "latency.base_joint_state_onset",
              "latency.base_gyro_onset", "latency.arm_command", "sensors.head_rgbd_camera_in_sim",
              "sensors.hand_camera_in_sim"]:
        assert k in keys, k


@pytest.mark.parametrize("mutate,needle", [
    (lambda e: e.update(encoded_by=None), "encoded_by is null"),
    (lambda e: e.update(source_type="MADE_UP"), "source_type"),
    (lambda e: e.update(value=None), "value null"),
    (lambda e: e.update(confidence="none"), "confidence none"),
    (lambda e: e.pop("notes"), "missing fields"),
    (lambda e: e.update(extra=1), "unknown fields"),
    (lambda e: e.update(applies_to="hsrc"), "applies_to hsrb4s|both"),
    (lambda e: e.update(encoded_by="hsrlab.robots.hsr.HSR_CFG"), "inside hsrlab.profiles.physical_v1"),
])
def test_schema_rejects(mutate, needle):
    raw = copy.deepcopy(_raw())
    mutate(raw["parameters"]["arm.velocity_limit.arm_lift_joint"])
    errs = P.validate(raw)
    assert any(needle in e for e in errs), errs


def test_unknowns_are_null_and_uncredited():
    for e in P.entries(source_type="UNKNOWN"):
        assert e.value is None and e.confidence == "none", e.key
    for k in ("hand.grip_force", "latency.arm_command"):
        e = P.get(k)
        assert e.value is None and e.source_type == "UNKNOWN" and not e.encoded_in_sim


def test_lab_measurements_are_not_encoded():
    # Physical-v1 encodes no hardware measurement this week (contract): they are reported only.
    assert all(not e.encoded_in_sim for e in P.entries(source_type="LAB_MEASUREMENT"))
    for k in ("base.first_order_lag_tau", "latency.base_joint_state_onset", "latency.base_gyro_onset",
              "hand.motor_stall_torque"):
        assert P.get(k).source_type == "LAB_MEASUREMENT"
    assert P.get("latency.base_joint_state_onset").value == [17.0, 37.0]
    assert P.get("latency.base_gyro_onset").value == [52.3, 53.7]


def test_base_is_abstracted():
    e = P.get("base.virtual_planar_base")
    assert e.source_type == "ABSTRACTED" and e.encoded_in_sim and e.in_physical_v1_tasks


def test_filters_and_counts():
    c = P.summary_counts()
    assert c["total"] == len(P.load_provenance())
    assert sum(c["by_source_type"].values()) == c["total"]
    assert c["encoded_in_sim"]["true"] + c["encoded_in_sim"]["false"] == c["total"]
    assert c["set_by_physical_v1"] == 7
    hsrb = P.entries(applies_to="hsrb4s")
    assert all(e.applies_to in ("hsrb4s", "both") for e in hsrb)
    assert all(e.group == "base" for e in P.entries(group="base"))


def test_every_encoded_by_resolves():
    pytest.importorskip("isaaclab")
    bad = []
    for e in P.entries(encoded_in_sim=True):
        try:
            P.resolve_symbol(e.encoded_by)
        except Exception as exc:  # noqa: BLE001
            bad.append(f"{e.key}: {e.encoded_by} ({exc})")
    assert not bad, bad


def test_encoded_values_match_code():
    pytest.importorskip("isaaclab")
    from hsrlab.assets import hsrc_v2, urdf_patch
    from hsrlab.robots import hsr, hsr_c
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

    v = lambda k: P.get(k).value  # noqa: E731
    assert v("arm.actuator.stiffness") == hsr._ARM_STIFFNESS
    assert v("arm.actuator.damping") == hsr._ARM_DAMPING
    assert v("arm.actuator.effort_limit_sim") == hsr._ARM_EFFORT
    assert v("arm.torso_mimic_ratio") == hsr.TORSO_LIFT_RATIO
    assert v("hand.joint_range.hand_motor_joint") == list(hsr._GRIPPER_LIMITS["hand_motor_joint"])
    assert v("hand.joint_range.spring_proximal") == list(hsr._GRIPPER_LIMITS["hand_l_spring_proximal_joint"])
    assert v("hand.joint_range.distal") == list(hsr._GRIPPER_LIMITS["hand_l_distal_joint"])
    assert (v("hand.mimic.distal")["multiplier"], v("hand.mimic.distal")["offset"]) == hsr._GRIPPER_MIMIC["hand_l_distal_joint"]
    assert v("hand.command.open_closed_motor") == {"open": hsr.GRIPPER_OPEN_MOTOR, "closed": hsr.GRIPPER_CLOSED_MOTOR}
    assert v("hand.fingertip_span") == {"open": hsr.GRIPPER_FINGERTIP_SPAN_OPEN, "closed": hsr.GRIPPER_FINGERTIP_SPAN_CLOSED}
    assert v("hand.geometry.fingertip_offset.hsrb4s") == list(hsr.LEFT_FINGER_TIP_OFFSET)
    assert v("hand.geometry.fingertip_offset.hsrc") == list(hsr_c.LEFT_FINGER_TIP_OFFSET)
    assert v("hand.geometry.finger_pad_centre.hsrb4s") == {"left": list(hsr.LEFT_FINGER_PAD_OFFSET),
                                                           "right": list(hsr.RIGHT_FINGER_PAD_OFFSET)}
    palm = urdf_patch._PLACEHOLDER_INERTIA_FIXES["hand_palm_link"]
    assert v("hand.inertial.hsrb4s.palm") == {"mass": palm.mass, "radius": palm.radius,
                                              "ixx_iyy_izz": pytest.approx(palm.inertia)}
    frame = urdf_patch._PLACEHOLDER_INERTIA_FIXES["hand_motor_dummy_link"]
    assert v("hand.inertial.hsrb4s.frame_links") == {"mass": frame.mass, "radius": frame.radius,
                                                     "ixx_iyy_izz": pytest.approx(frame.inertia)}
    assert v("hand.inertial.hsrc_v2.finger_links") == {
        k: hsrc_v2.N44_HAND_INERTIALS[k]["mass"] for k in v("hand.inertial.hsrc_v2.finger_links")}
    assert v("base.base_link_mass") == urdf_patch._BASE_LINK_REAL_MASS
    assert v("base.virtual_joint_velocity_caps") == {"linear": urdf_patch._PLANAR_LINEAR_VELOCITY,
                                                     "angular": urdf_patch._PLANAR_ANGULAR_VELOCITY}
    built = v("base.virtual_joint_velocity_built_v0")
    assert built["odom_x_joint"] == pytest.approx(urdf_patch._PLANAR_LINEAR_VELOCITY * 180 / 3.141592653589793, abs=1e-3)
    assert v("arm.velocity_limit.torso_lift_joint_benchmark_v0_asset") == pytest.approx(0.1 * 180 / 3.141592653589793, abs=1e-3)
    assert v("contact.bounce_threshold_velocity") == G._PHYSX_SETTINGS["bounce_threshold_velocity"]
    assert v("control.arm_action_ema_alpha") == G.ARM_ACTION_EMA_ALPHA
    cfg = G.HSRGraspEnvCfg()
    assert v("control.physics_dt") == pytest.approx(cfg.sim.dt)
    assert v("control.policy_rate") == pytest.approx(1.0 / (cfg.sim.dt * cfg.decimation))
    arm = hsr.HSR_CFG.actuators["gripper"]
    assert v("hand.actuator.gripper") == {"stiffness": arm.stiffness, "damping": arm.damping,
                                          "effort_limit_sim": arm.effort_limit_sim, "armature": arm.armature}
    f = hsr.URDF_SURFACE_FRICTION
    assert v("contact.surface_friction_urdf") == {"hand_links": f["hand_l_distal_link"],
                                                  "drive_wheels": f["base_l_drive_wheel_link"],
                                                  "shell": f["base_link"], "casters": f["base_l_passive_wheel_z_link"]}


def test_vendor_values_match_the_urdf():
    """VENDOR_SPEC arm limits are re-read from the local vendor URDF (skipped if the clone is absent)."""
    import os
    import xml.etree.ElementTree as ET

    path = os.path.join(os.path.dirname(P.DEFAULT_PATH), "..", "..", "third_party", "hsr_description", "robots",
                        "hsrb4s.urdf")
    if not os.path.isfile(path):
        pytest.skip("vendor URDF clone absent")
    lim = {j.get("name"): j.find("limit").attrib for j in ET.parse(path).getroot().findall("joint")
           if j.find("limit") is not None}
    for joint in ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"):
        assert P.get(f"arm.velocity_limit.{joint}").value == float(lim[joint]["velocity"]), joint
    for key, joint in (("arm.joint_range.arm_lift_joint", "arm_lift_joint"),
                       ("arm.joint_range.arm_flex_joint", "arm_flex_joint"),
                       ("arm.joint_range.arm_roll_joint.hsrb4s", "arm_roll_joint"),
                       ("arm.joint_range.wrist_flex_joint.hsrb4s", "wrist_flex_joint"),
                       ("arm.joint_range.wrist_roll_joint", "wrist_roll_joint"),
                       ("arm.joint_range.torso_lift_joint", "torso_lift_joint")):
        assert P.get(key).value == [float(lim[joint]["lower"]), float(lim[joint]["upper"])], key
    eff = P.get("arm.actuator.effort_vendor_declared.hsrb4s").value
    for joint, val in eff.items():
        assert val == float(lim[joint]["effort"]), joint


def test_docs_table_is_generated_from_the_record():
    import os

    doc = os.path.join(os.path.dirname(P.DEFAULT_PATH), "..", "..", "docs", "physical_profile.md")
    with open(doc, encoding="utf-8") as fh:
        text = fh.read()
    begin, end = "<!-- BEGIN GENERATED PROVENANCE -->\n", "<!-- END GENERATED PROVENANCE -->"
    block = text[text.index(begin) + len(begin): text.index(end)]
    assert block == P.render_markdown(), "docs/physical_profile.md is stale; regenerate the provenance block"
