# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Model-auditor rules on SYNTHETIC inputs: the N45 / N42 / N44 detectors, velocity-table coverage,
the level semantics and the report format. Pure python -- no simulator, no torch.

Each detector is proven both ways: it fires on the defect it exists for (with the measured numbers
of the original defect where there is one) and stays quiet on the corrected value.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import re
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(ROOT, "source", "hsrlab", "hsrlab", "audit")


def _load(name):
    """Import an audit module without importing ``hsrlab`` (whose __init__ registers Isaac tasks)."""
    if "_hsrlab_audit" not in sys.modules:
        pkg = types.ModuleType("_hsrlab_audit")
        pkg.__path__ = [AUDIT]
        sys.modules["_hsrlab_audit"] = pkg
    return importlib.import_module(f"_hsrlab_audit.{name}")


R = _load("rules")
REP = _load("report")


# ------------------------------------------------------------------------------------------ N45
@pytest.mark.parametrize("value,source", [(11.459156, 0.2), (11.459, 0.2), (5.729578, 0.1), (114.59156, 2.0)])
def test_deg_conversion_source_recovers_the_metres_per_second(value, source):
    assert R.deg_conversion_source(value) == source


@pytest.mark.parametrize("value", [0.2, 1.2, 3.0, 7.0, None, float("inf"), -1.0])
def test_deg_conversion_source_is_quiet_on_non_converted_values(value):
    assert R.deg_conversion_source(value) is None


def test_n45_detector_fails_the_v0_arm_lift_and_names_the_conversion():
    ok, why = R.prismatic_velocity_verdict("arm_lift_joint", 11.459156, source=0.2)
    assert not ok
    assert "180/pi" in why and "prismatic" in why
    ok, why = R.prismatic_velocity_verdict("arm_lift_joint", 11.459)  # no source known: still caught
    assert not ok and "0.2 x 180/pi" in why


def test_n45_detector_passes_the_physical_arm_lift():
    ok, why = R.prismatic_velocity_verdict("arm_lift_joint", 0.2, source=0.2)
    assert ok, why
    assert R.prismatic_velocity_verdict("arm_lift_joint", 0.2)[0]


@pytest.mark.parametrize("value", [2.5, 3.4e38, float("inf"), None])
def test_n45_detector_fails_implausible_or_unlimited_prismatic_speeds(value):
    assert not R.prismatic_velocity_verdict("arm_lift_joint", value)[0]


def test_n45_detector_fails_a_value_that_disagrees_with_its_source():
    ok, why = R.prismatic_velocity_verdict("arm_lift_joint", 0.5, source=0.2)
    assert not ok and "intended 0.2" in why


def test_torso_follows_arm_lift_through_the_mimic():
    assert R.effective_follower_bound(5.729578, 0.2, 0.5) == pytest.approx(0.1)
    assert R.effective_follower_bound(5.729578, 11.459156, 0.5) == pytest.approx(5.729578)


# ------------------------------------------------------------------------ velocity_limit_sim coverage
ARM = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint"]


def test_partial_velocity_table_is_detected():
    kind, unc, dead = R.velocity_table_coverage(ARM, {"arm_lift_joint": 0.2})
    assert kind == "partial"
    assert unc == ARM[1:]
    assert dead == []


def test_full_and_regex_tables_are_complete():
    assert R.velocity_table_coverage(ARM, dict(R.PHYSICAL_V1_ARM_TABLE))[0] == "complete"
    assert R.velocity_table_coverage(ARM, {"arm_lift_joint": 0.2, "(arm|wrist)_(flex|roll)_joint": 1.5})[0] == "complete"
    assert R.velocity_table_coverage(ARM, 1.0)[0] == "scalar"
    assert R.velocity_table_coverage(ARM, None)[0] == "absent"


def test_dead_keys_are_reported():
    kind, unc, dead = R.velocity_table_coverage(ARM, {**R.PHYSICAL_V1_ARM_TABLE, "arm_lift": 0.2})
    assert kind == "complete" and dead == ["arm_lift"]


def test_resolve_table_marks_uncovered_joints_none():
    vals = R.resolve_table(ARM, {"arm_lift_joint": 0.2})
    assert vals["arm_lift_joint"] == 0.2 and vals["wrist_roll_joint"] is None


# ------------------------------------------------------------------------------------------ N42
class _Act:
    def __init__(self, **kw):
        self.kw = kw

    def to_dict(self):
        return dict(self.kw)


def _scene(vl):
    return {"arm": _Act(stiffness=1e4, velocity_limit_sim=vl), "torso": _Act(stiffness=5e3, velocity_limit_sim=None)}


class HSRPickPlaceSynthEnvCfg:  # an HSR-B parent
    actuators = _scene(dict(R.BENCHMARK_V0_VELLIMIT_TABLE))


class HSRPickPlaceSynthHSRCEnvCfg(HSRPickPlaceSynthEnvCfg):  # the N42 defect: a rebuild dropped the table
    actuators = _scene(None)


class HSRPickPlaceSynthHSRC30HzEnvCfg(HSRPickPlaceSynthHSRCEnvCfg):  # chained HSR-C variant, fixed
    actuators = _scene(dict(R.BENCHMARK_V0_VELLIMIT_TABLE))


def _diffs(cls):
    parent = R.nearest_hsrb_parent(cls)
    return parent, R.actuator_diffs({g: a.to_dict() for g, a in cls.actuators.items()},
                                    {g: a.to_dict() for g, a in parent.actuators.items()})


def test_n42_detector_finds_the_dropped_velocity_table():
    parent, d = _diffs(HSRPickPlaceSynthHSRCEnvCfg)
    assert parent is HSRPickPlaceSynthEnvCfg
    assert len(d) == 1 and "`arm`.velocity_limit_sim" in d[0] and "-> variant None" in d[0]


def test_n42_detector_resolves_chained_variants_to_the_hsrb_root_and_passes_when_equal():
    parent, d = _diffs(HSRPickPlaceSynthHSRC30HzEnvCfg)
    assert parent is HSRPickPlaceSynthEnvCfg
    assert d == []


def test_n42_detector_reports_missing_groups():
    d = R.actuator_diffs({"arm": {"a": 1}}, {"arm": {"a": 1}, "torso": {"b": 2}})
    assert d == ["group `torso` only in parent"]


def test_is_hsrc_variant():
    assert R.is_hsrc_variant(HSRPickPlaceSynthHSRCEnvCfg) and not R.is_hsrc_variant(HSRPickPlaceSynthEnvCfg)


# ------------------------------------------------------------------------------------------ N44
def _probs(bodies, **kw):
    return {(p["body"], p["problem"]): p["cls"] for p in R.inertial_findings(bodies, **kw)}


HSRC_V1_HAND = [  # the vendor placeholder as built (probe 2026-10-31): 1 g, ixx=iyy=izz=1e-3
    {"name": n, "mass": 0.001, "inertia": [0.001, 0, 0, 0, 0.001, 0, 0, 0, 0.001], "extent": [0.04, 0.03, 0.11]}
    for n in ("hand_l_proximal_link", "hand_r_proximal_link", "hand_l_spring_proximal_link",
              "hand_r_spring_proximal_link", "hand_l_mimic_distal_link", "hand_r_mimic_distal_link")
]


def test_n44_detector_fires_on_hsrc_v1_placeholder_inertials():
    p = _probs(HSRC_V1_HAND)
    for b in HSRC_V1_HAND:
        n = b["name"]
        assert p[(n, "vendor_placeholder")] == "physical"
        assert p[(n, "near_zero_mass")] == "physical"
        assert p[(n, "rg_exceeds_body")] == "physical"   # 1 m radius of gyration on a 12 cm link
    shared = [k for k in p if k[1] == "shared_isotropic"]
    assert len(shared) == 1 and p[shared[0]] == "physical"


def test_n44_detector_fires_on_the_hsrb_0015_placeholder():
    p = _probs([{"name": "hand_palm_link", "mass": 0.15, "inertia": [0.015, 0.015, 0.015], "extent": [0.08, 0.08, 0.06]}])
    assert p[("hand_palm_link", "vendor_placeholder")] == "physical"
    assert p[("hand_palm_link", "rg_exceeds_body")] == "physical"


def test_n44_detector_without_extent_uses_an_absolute_bound():
    p = _probs([{"name": "hand_l_distal_link", "mass": 0.001, "inertia": [0.001, 0.001, 0.0015]}])
    assert p[("hand_l_distal_link", "rg_exceeds_body")] == "physical"


def test_n44_detector_is_quiet_on_real_hsrb_finger_links():
    real = [  # built HSR-B values (probe 2026-10-31)
        {"name": "hand_l_distal_link", "mass": 0.0477, "inertia": [5.5e-6, 1.08e-5, 1.43e-5], "extent": [0.039, 0.034, 0.043]},
        {"name": "hand_l_spring_proximal_link", "mass": 0.0436, "inertia": [4.9e-6, 2.62e-5, 2.89e-5],
         "extent": [0.042, 0.034, 0.118]},
        {"name": "arm_flex_link", "mass": 1.3393, "inertia": [0.0019051, 0.0082555, 0.0088905], "extent": [0.079, 0.116, 0.3]},
    ]
    assert R.inertial_findings(real) == []


def test_n44_documented_estimate_fill_is_a_gap_not_a_failure():
    fill = [{"name": n, "mass": 0.01, "inertia": [4e-7, 4e-7, 4e-7]} for n in ("a_frame", "b_frame", "c_frame")]
    p = _probs(fill, known_estimates={"a_frame", "b_frame", "c_frame"})
    assert p[("a_frame,b_frame,c_frame", "shared_isotropic")] == "gap"
    p = _probs(fill, known_estimates={"a_frame"})
    assert p[("a_frame,b_frame,c_frame", "shared_isotropic")] == "physical"


def test_structural_inertial_defects():
    p = _probs([{"name": "z", "mass": 0.0, "inertia": [1, 1, 1]},
                {"name": "n", "mass": 1.0, "inertia": [1e-3, 0.0, 1e-3]},
                {"name": "neg", "mass": 1.0, "inertia": [1e-3, 0, 0, 0, 1e-3, 0, 0, 0, -1e-3]}])
    assert p[("z", "zero_mass")] == "structural"
    assert p[("n", "non_pd_inertia")] == "structural"
    assert p[("neg", "non_pd_inertia")] == "structural"


def test_triangle_inequality_violation():
    p = _probs([{"name": "t", "mass": 1.0, "inertia": [0.001, 0.001, 0.003]}])
    assert p[("t", "triangle")] == "physical"


def test_virtual_bodies_are_abstractions():
    p = _probs([{"name": "odom_x_link", "mass": 5.0, "inertia": [0.05] * 3}], virtual={"odom_x_link"})
    assert p == {("odom_x_link", "virtual_body"): "gap"}


def test_eigvals_sym3_matches_known_values():
    ev = R.eigvals_sym3([2, 1, 0, 1, 2, 0, 0, 0, 3])
    assert ev == pytest.approx([1.0, 3.0, 3.0])
    assert R.eigvals_sym3([1, 2, 3]) == pytest.approx([1, 2, 3])


# ------------------------------------------------------------------------------------- N32, obs
def test_torso_writer_detection():
    assert R.writes_torso({"arm_action": {"class_type": "hsrlab.mdp.actions:TorsoCoupledEMAJointPositionToLimitsAction",
                                          "joint_names": ARM}}) == ["arm_action"]
    assert R.writes_torso({"t": {"class_type": "x:JointPositionAction", "joint_names": ["torso_lift_joint"]}}) == ["t"]
    assert R.writes_torso({"arm_action": {"class_type": "x:EMAJointPositionToLimitsAction", "joint_names": ARM}}) == []
    delayed = {"arm_action": {"class_type": "hsrlab.mdp.actions:DelayedAction", "joint_names": [],
                              "wrapped": {"class_type": "x:TorsoCoupledEMA", "joint_names": ARM}}}
    assert R.writes_torso(delayed) == ["arm_action"]


@pytest.mark.parametrize("fn,cls", [("finger_object_forces", "privileged"), ("pickplace_stage_flags", "privileged"),
                                    ("isaaclab.envs.mdp:root_lin_vel_w", "privileged"),
                                    ("object_position_b", "perception_standin"), ("joint_pos_rel", "proprioceptive"),
                                    ("last_action", "proprioceptive")])
def test_observation_term_classification(fn, cls):
    assert R.classify_obs_term(fn) == cls


# ------------------------------------------------------------------------------------- profiles
def test_arm_profile_detection():
    assert R.arm_profile(None, 11.459156) == "benchmark-v0"
    assert R.arm_profile(None, None) == "benchmark-v0"
    assert R.arm_profile(None, 0.2) == "custom"
    assert R.arm_profile(dict(R.PHYSICAL_V1_ARM_TABLE)) == "physical-v1"
    assert R.arm_profile(dict(R.BENCHMARK_V0_VELLIMIT_TABLE)) == "benchmark-v0"
    assert R.arm_profile({"arm_lift_joint": 0.2}) == "custom"


def test_describe_arm_table_says_effectively_unlimited_for_v0():
    s = R.describe_arm_table(dict(R.BENCHMARK_V0_VELLIMIT_TABLE))
    assert "effectively unlimited" in s and "N45" in s
    assert "effectively unlimited" not in R.describe_arm_table(dict(R.PHYSICAL_V1_ARM_TABLE))
    assert "zeroed: partial table" in R.describe_arm_table({"arm_lift_joint": 0.2})


# ------------------------------------------------------------------------------ level semantics
def test_level_table():
    s = REP.status_for
    assert [s("structural", lv) for lv in REP.LEVELS] == ["FAIL", "FAIL", "FAIL"]
    assert [s("physical", lv) for lv in REP.LEVELS] == ["WARN", "FAIL", "FAIL"]
    assert [s("gap", lv) for lv in REP.LEVELS] == ["INFO", "WARN", "FAIL"]
    assert [s("advisory", lv) for lv in REP.LEVELS] == ["INFO", "WARN", "WARN"]
    assert [s("pass", lv) for lv in REP.LEVELS] == ["PASS"] * 3
    assert [s("info", lv) for lv in REP.LEVELS] == ["INFO"] * 3
    with pytest.raises(ValueError):
        s("physical", "lenient")


def _report(*classes):
    rep = REP.Report(target="synthetic")
    for i, c in enumerate(classes):
        rep.add(REP.Finding("Arm", f"check{i}", "d", c))
    return rep


def test_exit_code_follows_the_level():
    n45 = _report("pass", "physical")          # an N45-class finding
    assert (n45.exit_code("basic"), n45.exit_code("physical"), n45.exit_code("strict")) == (0, 1, 1)
    gap = _report("pass", "gap", "advisory")   # abstract base / torso / grip force
    assert (gap.exit_code("basic"), gap.exit_code("physical"), gap.exit_code("strict")) == (0, 0, 1)
    broken = _report("structural")
    assert broken.exit_code("basic") == 1
    assert _report("pass", "info").exit_code("strict") == 0


def test_render_format():
    rep = _report("pass", "physical", "gap")
    rep.add(REP.Finding("Provenance", "provenance record", "absent", "info"))
    text = rep.render("physical")
    for sec in REP.SECTIONS:
        assert f"[{sec}]" in text
    assert re.search(r"^FAIL check1: d$", text, re.M)
    assert re.search(r"^WARN check2: d$", text, re.M)
    assert re.search(r"^Summary: PASS 1 WARN 1 FAIL 1\b", text, re.M)
    j = rep.to_json("physical")
    assert j["exit_code"] == 1 and j["summary"]["FAIL"] == 1


def test_unknown_section_or_class_is_rejected():
    with pytest.raises(ValueError):
        REP.Finding("Wheels", "x", "y", "pass")
    with pytest.raises(ValueError):
        REP.Finding("Arm", "x", "y", "fatal")


# ------------------------------------------------------------- the detectors on the real configs
def test_n42_detector_on_a_real_hsrc_config_mutated_to_drop_the_table():
    """Mutation test on the real cfg classes (needs isaaclab importable, not a simulator)."""
    pytest.importorskip("isaaclab")
    from hsrlab.audit.config_layer import check_config
    from hsrlab.tasks.manager_based.pickplace.hsrc_variants import HSRPickPlaceFullyDeployableHSRCEnvCfg_PLAY

    cfg = HSRPickPlaceFullyDeployableHSRCEnvCfg_PLAY()
    good = [f for f in check_config(cfg, "x") if f.defect == "N42"]
    assert [f.cls for f in good] == ["pass"]
    cfg.scene.robot.actuators["arm"].velocity_limit_sim = None   # what the N42 rebuild did
    bad = [f for f in check_config(cfg, "x") if f.defect == "N42"]
    assert [f.cls for f in bad] == ["structural"] and "velocity_limit_sim" in bad[0].detail


def test_config_layer_flags_n45_and_partial_tables_on_real_configs():
    pytest.importorskip("isaaclab")
    from hsrlab.audit.config_layer import check_config
    from hsrlab.tasks.manager_based.pickplace.physical_limits_v1 import HSRPickPlaceEMAVelLimitV1EnvCfg_PLAY
    from hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg import HSRPickPlaceEMAVelLimitEnvCfg_PLAY

    v0 = {f.check: f for f in check_config(HSRPickPlaceEMAVelLimitEnvCfg_PLAY(), "v0")}
    v1 = {f.check: f for f in check_config(HSRPickPlaceEMAVelLimitV1EnvCfg_PLAY(), "v1")}
    key = "prismatic velocity units (cfg) arm_lift_joint"
    assert v0[key].cls == "physical" and v0[key].defect == "N45" and v0[key].status("physical") == "FAIL"
    assert v1[key].cls == "pass" and "0.2" in v1[key].detail
    cfg = HSRPickPlaceEMAVelLimitV1EnvCfg_PLAY()
    cfg.scene.robot.actuators["arm"].velocity_limit_sim = {"arm_lift_joint": 0.2}
    part = [f for f in check_config(cfg, "p") if f.check == "velocity_limit_sim `arm` completeness"]
    assert part and part[0].cls == "structural"
