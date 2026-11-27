"""Pure-python tests for hsrlab.validation.task_checks (the judgement half of scripts/validate_task.py).

No Isaac Sim: the module is loaded straight from its file so importing ``hsrlab`` (which registers
every task and pulls in Isaac Lab) is never triggered. Every check is exercised on synthetic data
with a known right answer.
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import random
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "task_checks", ROOT / "source" / "hsrlab" / "hsrlab" / "validation" / "task_checks.py")
tc = importlib.util.module_from_spec(_spec)
sys.modules["task_checks"] = tc  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(tc)


# ------------------------------------------------------------------------------ observations
def T(name, func, **kw):
    return tc.ObsTermInfo(name=name, func=func, **kw)


@pytest.mark.parametrize("term, expected", [
    (T("joint_pos", "joint_pos_rel"), tc.DEPLOYABLE),
    (T("joint_vel", "joint_vel_rel"), tc.DEPLOYABLE),
    (T("actions", "last_action"), tc.DEPLOYABLE),
    (T("fingertip_span", "fingertip_span"), tc.DEPLOYABLE),
    (T("target_position", "target_position_b"), tc.DEPLOYABLE),
    (T("pose_command", "generated_commands"), tc.DEPLOYABLE),
    (T("object_position", "object_position_b", noise=0.005, corruption_enabled=True), tc.PERCEIVED),
    (T("object_position", "object_position_b"), tc.PRIVILEGED),  # ground truth, no noise model
    (T("object_lin_vel", "root_lin_vel_w", asset="object"), tc.PRIVILEGED),
    (T("object_orientation", "root_quat_w", asset="object"), tc.PRIVILEGED),
    (T("object_orientation", "root_quat_w", asset="object", noise=0.05), tc.PERCEIVED),
    (T("finger_forces", "finger_object_forces"), tc.PRIVILEGED),
    (T("stage_flags", "pickplace_stage_flags"), tc.PRIVILEGED),
    (T("target_position", "target_position_b_after_grasp"), tc.PRIVILEGED),  # gated on privileged latch
    (T("mystery", "some_new_function"), tc.UNKNOWN),
])
def test_classification(term, expected):
    cat, reason = tc.classify_obs_term(term)
    assert cat == expected, reason
    assert reason


def test_robot_root_velocity_is_not_object_velocity():
    # A velocity term on the robot itself is not flagged as the object-velocity leak.
    cat, _ = tc.classify_obs_term(T("v", "root_lin_vel_w", asset="robot"))
    assert cat != tc.PRIVILEGED


def test_noise_disabled_is_reported():
    _, reason = tc.classify_obs_term(T("o", "object_position_b", noise=0.005, corruption_enabled=False))
    assert "DISABLED" in reason


def test_actor_severity_depends_on_the_deployable_claim():
    assert tc.actor_term_status(tc.PRIVILEGED, claims_deployable=True) == tc.FAIL
    assert tc.actor_term_status(tc.PRIVILEGED, claims_deployable=False) == tc.WARN
    assert tc.actor_term_status(tc.UNKNOWN, claims_deployable=False) == tc.WARN
    assert tc.actor_term_status(tc.PERCEIVED, claims_deployable=True) == tc.PASS
    assert tc.actor_term_status(tc.DEPLOYABLE, claims_deployable=True) == tc.PASS


def test_deployable_claim():
    assert tc.claims_deployable_actor("HSR-PickPlace-Physical-Play-v1")
    assert not tc.claims_deployable_actor("HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0")
    assert tc.claims_deployable_actor("HSR-PickPlace-Play-v0", cfg_flag=True)
    assert not tc.claims_deployable_actor("HSR-PickPlace-Physical-Play-v1", cfg_flag=False)


# ------------------------------------------------------------------------------ reset ranges
def test_scaled_range_sorts_negative_defaults_and_clips():
    assert tc.scaled_range(-1.57, (0.9, 1.1)) == pytest.approx((-1.727, -1.413))
    assert tc.scaled_range(0.0, (0.9, 1.1)) == (0.0, 0.0)
    assert tc.scaled_range(1.0, (0.9, 1.1), hi=1.05) == pytest.approx((0.9, 1.05))


def test_range_inside_and_covering_passes():
    rng = random.Random(0)
    xs = [rng.uniform(0.45, 0.54) for _ in range(256)]
    st, _, _ = tc.check_range(xs, 0.45, 0.54)
    assert st == tc.PASS


def test_range_outside_fails():
    xs = [0.46, 0.50, 0.56]
    st, msg, _ = tc.check_range(xs, 0.45, 0.54)
    assert st == tc.FAIL and "OUTSIDE" in msg


def test_range_never_reaching_an_end_warns():
    rng = random.Random(1)
    xs = [rng.uniform(0.45, 0.50) for _ in range(256)]  # half the documented range
    st, msg, _ = tc.check_range(xs, 0.45, 0.54)
    assert st == tc.WARN and "high end" in msg


def test_range_coverage_not_judged_on_few_samples():
    st, _, _ = tc.check_range([0.47, 0.48], 0.45, 0.54)
    assert st == tc.PASS


def test_fixed_value_range():
    assert tc.check_range([0.0] * 50, 0.0, 0.0)[0] == tc.PASS
    assert tc.check_range([0.0] * 49 + [0.01], 0.0, 0.0)[0] == tc.FAIL


# ------------------------------------------------------------------------------ reset leakage
def test_ks_identical_and_disjoint():
    a = [i / 100 for i in range(100)]
    d, p = tc.ks_2samp(a, a)
    assert d == 0 and p == pytest.approx(1.0)
    d, p = tc.ks_2samp(a, [x + 10 for x in a])
    assert d == pytest.approx(1.0) and p < 1e-6


def test_deterministic_feature_leak_fails():
    fresh = [0.0] * 16  # e.g. joint velocity at step 0, or target minus position
    leaked = [0.0] * 12 + [0.3, -0.2, 0.0, 0.1]  # four envs carried the previous episode's command
    st, msg, info = tc.compare_reset_feature(fresh, leaked, tol=1e-3)
    assert st == tc.FAIL and info["max_dev"] == pytest.approx(0.3)


def test_deterministic_feature_clean_passes():
    st, _, _ = tc.compare_reset_feature([0.0] * 16, [1e-5] * 16, tol=1e-3)
    assert st == tc.PASS


def test_spread_feature_same_distribution_passes():
    rng = random.Random(2)
    fresh = [rng.uniform(0.45, 0.54) for _ in range(64)]
    after = [rng.uniform(0.45, 0.54) for _ in range(64)]
    assert tc.compare_reset_feature(fresh, after, tol=1e-3)[0] == tc.PASS


def test_spread_feature_shifted_distribution_fails():
    rng = random.Random(3)
    fresh = [rng.uniform(0.45, 0.54) for _ in range(64)]
    after = [rng.uniform(0.60, 0.70) for _ in range(64)]  # object left where the last episode put it
    assert tc.compare_reset_feature(fresh, after, tol=1e-3)[0] == tc.FAIL


# ---- one leakage judgement over many features: family-wise alpha (DEV02-RLEAK, Bonferroni)
def _tol_leak(feat):
    return 2e-3


def test_leak_family_alpha_is_bonferroni_over_ks_compared_features():
    rng = random.Random(11)
    fresh = {f"command/c{i}": [rng.uniform(0.01, 0.158) for _ in range(16)] for i in range(8)}
    after = {k: [rng.uniform(0.01, 0.158) for _ in range(32)] for k in fresh}
    fresh["qd/det"], after["qd/det"] = [0.0] * 16, [0.0] * 32  # deterministic: not KS-compared, not counted
    after["only_after"] = [1.0] * 32                            # not in fresh: not compared at all
    judged, alpha, n_ks = tc.compare_reset_features(fresh, after, _tol_leak, family_alpha=1e-3)
    assert n_ks == 8 and alpha == pytest.approx(1e-3 / 8)
    assert set(judged) == set(fresh)
    assert all(judged[k][2]["alpha"] == pytest.approx(1e-3 / 8) for k in judged if k.startswith("command/"))


def test_leak_sampling_noise_at_old_per_feature_level_no_longer_fails():
    # The DEV02-RLEAK case: a pure-RNG feature at the gate's KS D = 0.59 (p = 5.2e-4) among 8 KS-compared features.
    fresh_y = [0.01 + (i + 0.5) * 0.148 / 16 for i in range(16)]
    after_y = [0.01 + (i + 0.5) * 0.037 / 27 for i in range(27)] + [0.047 + (i + 0.5) * 0.111 / 5 for i in range(5)]
    d, p = tc.ks_2samp(fresh_y, after_y)
    assert d == pytest.approx(19 / 32) and 1e-3 / 8 < p < 1e-3, (d, p)  # rejected by the old per-feature rule ...
    assert tc.compare_reset_feature(fresh_y, after_y, tol=2e-3)[0] == tc.FAIL
    rng = random.Random(5)
    fresh = {"command/pos_y": fresh_y, **{f"command/c{i}": [rng.uniform(0, 1) for _ in range(16)] for i in range(7)}}
    after = {"command/pos_y": after_y, **{f"command/c{i}": [rng.uniform(0, 1) for _ in range(32)] for i in range(7)}}
    judged, alpha, n_ks = tc.compare_reset_features(fresh, after, _tol_leak)
    assert n_ks == 8 and judged["command/pos_y"][0] == tc.PASS  # ... and not by the family-wise one


def test_leak_pure_noise_many_features_rarely_fails():
    # i.i.d. draws, n_fresh 16 / n_after 32 as in validate_task, 8 spread features per judgement: the
    # family-wise FAIL rate must stay at the nominal 1e-3 order (0 expected in 300 judgements).
    rng = random.Random(2024)
    fails = 0
    for _ in range(300):
        fresh = {f"f{i}": [rng.uniform(0.01, 0.158) for _ in range(16)] for i in range(8)}
        after = {k: [rng.uniform(0.01, 0.158) for _ in range(32)] for k in fresh}
        judged, _, _ = tc.compare_reset_features(fresh, after, _tol_leak)
        fails += any(st == tc.FAIL for st, _, _ in judged.values())
    assert fails == 0


def test_leak_genuine_shift_still_fails_under_family_alpha():
    rng = random.Random(7)
    fresh = {f"command/c{i}": [rng.uniform(0.01, 0.158) for _ in range(16)] for i in range(8)}
    after = {k: [rng.uniform(0.01, 0.158) for _ in range(32)] for k in fresh}
    after["command/c3"] = [rng.uniform(0.13, 0.158) for _ in range(32)]  # target drawn from the top 19 % only
    judged, alpha, n_ks = tc.compare_reset_features(fresh, after, _tol_leak)
    assert judged["command/c3"][0] == tc.FAIL and judged["command/c3"][2]["p"] < alpha
    # deterministic leaks are untouched by the correction
    fresh["qd/x"], after["qd/x"] = [0.0] * 16, [0.0] * 30 + [0.3, 0.0]
    judged, _, _ = tc.compare_reset_features(fresh, after, _tol_leak)
    assert judged["qd/x"][0] == tc.FAIL


# ------------------------------------------------------------------------------ reward alignment
def test_alignment_separated():
    st, _, info = tc.reward_alignment([100, 90, 10, 5], [True, True, False, False])
    assert st == tc.PASS and info["overlap"] == 0


def test_alignment_inverted_warns():
    st, msg, _ = tc.reward_alignment([10, 12, 50, 60], [True, True, False, False])
    assert st == tc.WARN and "NOT separated" in msg


def test_alignment_untestable_without_both_outcomes():
    assert tc.reward_alignment([1, 2], [False, False])[0] == tc.INFO
    assert tc.reward_alignment([1, 2], [True, True])[0] == tc.INFO


def test_forbidden_state_paying_more_than_success_warns():
    sums = {
        "placed_released": {"placed": 80.0 * 30 / 60},
        "holding_at_target": {"placed": 0.0, "transport_fine": 10.0 * 60 / 60, "place_descend": 8.0 * 60 / 60},
        "pressed_below_rest": {},
    }
    steps = {"placed_released": 30, "holding_at_target": 60, "pressed_below_rest": 0}
    out = tc.forbidden_state_payment(sums, steps, "placed_released",
                                     ["holding_at_target", "pressed_below_rest"], dt=1 / 60)
    by = {o[1]: o for o in out}
    # 18/s while holding vs 80/s when placed: pays, but less than success -> INFO listing payers
    assert by["holding_at_target"][0] == tc.INFO and "transport_fine" in by["holding_at_target"][2]
    assert by["pressed_below_rest"][0] == tc.INFO and "never observed" in by["pressed_below_rest"][2]
    sums["holding_at_target"]["transport_fine"] = 200.0
    out = tc.forbidden_state_payment(sums, steps, "placed_released", ["holding_at_target"], dt=1 / 60)
    assert out[0][0] == tc.WARN


# ------------------------------------------------------------------------------ stages, physical
def test_stage_rates_and_first_failure():
    stages = ["reach", "grasp", "lift", "place"]
    rows = [
        dict(reach=1, grasp=1, lift=1, place=1),
        dict(reach=1, grasp=1, lift=0, place=0),
        dict(reach=1, grasp=0, lift=0, place=0),
        dict(reach=0, grasp=0, lift=0, place=0),
    ]
    r = {s: rate for s, _, _, rate in tc.stage_rates(rows, stages)}
    assert r == {"reach": 0.75, "grasp": 0.5, "lift": 0.25, "place": 0.25}
    assert tc.failure_breakdown(rows, stages) == {"lift": 1, "grasp": 1, "reach": 1}


def test_velocity_verdict_commanded_vs_achieved():
    v = tc.velocity_verdict
    assert v(0.205, 0.20, 0.2)[0] == tc.PASS                                   # both within 5 %
    st, msg, _ = v(0.15, 0.9, 0.2)                                              # commanded too fast
    assert st == tc.FAIL and "COMMANDED exceeds" in msg
    st, msg, _ = v(3.0, 1.4, 1.5, over_steps=100, over_steps_in_contact=99)    # chatter in contact
    assert st == tc.WARN and "contact-induced displacement overspeed, not commanded" in msg
    st, msg, _ = v(3.0, 1.4, 1.5, over_steps=100, over_steps_in_contact=50)    # free-space overspeed
    assert st == tc.FAIL and "not explained by contact" in msg
    assert v(3.0, None, 1.5, over_steps=5, profile_limit=False)[0] == tc.WARN  # USD limit only
    assert v(3.0, None, None)[0] == tc.INFO and v(3.0, None, math.inf)[0] == tc.INFO


def test_near_limit():
    assert tc.near_limit(0.0, 0.0, 1.0)
    assert tc.near_limit(0.985, 0.0, 1.0)
    assert not tc.near_limit(0.5, 0.0, 1.0)


# ------------------------------------------------------------------------------ report / verdict
def test_verdict_and_report():
    assert tc.overall_verdict(["PASS", "INFO"]) == "READY FOR DEVELOPMENT / NOT HARDWARE VALIDATED"
    assert tc.overall_verdict(["PASS", "WARN"]).startswith("READY FOR DEVELOPMENT (1 warning)")
    assert tc.overall_verdict(["PASS", "FAIL"], ["scripted success"]) == "NOT READY: scripted success"
    rep = tc.Report("HSR-X-v0", "structural")
    rep.add("STRUCTURAL", tc.PASS, "env loads")
    rep.add("STRUCTURAL", tc.FAIL, "reset leakage", "arm target")
    rep.block("STRUCTURAL", tc.format_table(["a", "b"], [["x", 1.0]]))
    text = rep.render()
    assert "FAIL  reset leakage: arm target" in text
    assert "OVERALL: NOT READY: reset leakage" in text
    assert rep.to_dict()["counts"]["FAIL"] == 1
    with pytest.raises(ValueError):
        rep.add("S", "OK", "bad status")


def test_spread_feature_tiny_shift_is_info_not_fail():
    rng = random.Random(4)
    fresh = [rng.uniform(-0.055, -0.045) for _ in range(128)]
    after = [x + 0.002 for x in fresh[:64]]  # detectable, physically trivial (< tol)
    st, _, _ = tc.compare_reset_feature(fresh, after, tol=0.01, alpha=0.5)
    assert st in (tc.INFO, tc.PASS)


def test_probe_envelope():
    fresh = [0.002, 0.003, 0.004]
    assert tc.compare_probe(fresh, [0.003, 0.012], tol=0.01)[0] == tc.PASS
    st, msg, info = tc.compare_probe(fresh, [0.003, 0.15], tol=0.01)  # arm drives back to a stale command
    assert st == tc.FAIL and info["excess"] == pytest.approx(0.146)


def test_grasp_driver_sets_every_attribute_pickplace_describe_reads():
    """validate_task.py starts Isaac at import, so this reads its source: GraspDriver subclasses PickPlaceDriver
    without calling its __init__, and PickPlaceDriver.describe() reads ``self.time_aware`` (AttributeError on
    every Grasp scripted/physical run before DEV02-V11)."""
    import ast
    import os

    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts", "validate_task.py")).read()
    classes = {n.name: n for n in ast.parse(src).body if isinstance(n, ast.ClassDef)}

    def method(cls, name):
        return next(f for f in classes[cls].body if isinstance(f, ast.FunctionDef) and f.name == name)

    def self_attrs(fn, ctx):
        return {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                and n.value.id == "self" and isinstance(n.ctx, ctx)}

    assert [b.id for b in classes["GraspDriver"].bases] == ["PickPlaceDriver"]
    read = self_attrs(method("PickPlaceDriver", "describe"), ast.Load)
    set_ = self_attrs(method("GraspDriver", "__init__"), ast.Store)
    body = classes["PickPlaceDriver"].body
    methods = {f.name for f in body if isinstance(f, ast.FunctionDef)}
    methods |= {t.id for a in body if isinstance(a, ast.Assign) for t in a.targets if isinstance(t, ast.Name)}
    missing = read - set_ - methods
    assert not missing, f"GraspDriver.__init__ leaves {sorted(missing)} unset"
