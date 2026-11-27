"""``hsrlab validate-result``: a fabricated good result passes; each failure mode is caught (pure Python)."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import subprocess
import sys

import pytest

_p = pathlib.Path(__file__).with_name("test_bench_fixtures.py")
_s = importlib.util.spec_from_file_location("test_bench_fixtures", _p)
F = importlib.util.module_from_spec(_s)
sys.modules.setdefault("test_bench_fixtures", F)
_s.loader.exec_module(F)
C, V = F.C, F.V


@pytest.fixture()
def env(tmp_path):
    root, m = F.make_root(tmp_path)
    return root, m, F.baseline(m), F.scripted(m)


def codes(result, root):
    errs, warns = V.validate(result, root=str(root))
    return {c for c, _ in errs}, {c for c, _ in warns}, errs


def test_good_baseline_and_scripted_are_valid(env):
    root, m, base, scr = env
    e, w, errs = codes(base, root)
    assert not e, errs
    assert {"W-THRESHOLDS", "W-PLATFORM", "W-SEEDS"} <= w
    e, w, errs = codes(scr, root)
    assert not e, errs
    assert base["classification"]["platform_status"] == "unverified-platform"


def _mut(result, fn):
    r = copy.deepcopy(result)
    fn(r)
    return r


CASES = [
    ("schema: result_class", lambda r: r["classification"].update(result_class="canonical"), "E-SCHEMA"),
    ("schema: missing field", lambda r: r.pop("across_seeds"), "E-SCHEMA"),
    ("protocol paper-v0.1", lambda r: r["key"].update(protocol="paper-v0.1"), "E-KEY"),
    ("perturbation on standard", lambda r: r["key"].update(perturbation={"dimension": "MASS", "level": "U(0.75,1.25)", "params": {}}), "E-KEY"),
    ("unknown benchmark version", lambda r: r["key"].update(benchmark_version="9.9.9"), "E-KEY"),
    ("noise kept without POSE-NOISE", lambda r: r["key"].update(observation_noise="kept"), "E-KEY"),
    ("wrong eval id", lambda r: r["key"].update(task_id="HSR-PickPlace-Play-v0"), "E-TASK"),
    ("v0 id on the physical track", lambda r: r["key"].update(track="physical"), "E-TASK"),
    ("profile mismatch", lambda r: r["derived"].update(robot_profile="physical-v1.1"), "E-TASK"),
    ("manifest sha", lambda r: r["key"]["scenario_manifest"].update(sha256="0" * 64), "E-MANIFEST"),
    ("manifest id unknown", lambda r: r["key"]["scenario_manifest"].update(id="nope_100"), "E-MANIFEST"),
    ("missing row", lambda r: r["seeds"][0]["episodes"].pop(), "E-COVERAGE"),
    ("duplicate row", lambda r: r["seeds"][0]["episodes"].append(copy.deepcopy(r["seeds"][0]["episodes"][0])), "E-COVERAGE"),
    ("readback", lambda r: r["seeds"][0]["validity"].update(readback_max_abs_err=1e-4), "E-RESET"),
    ("row readback", lambda r: r["seeds"][1]["episodes"][2].update(reset_readback_max_abs_err=1e-3), "E-RESET"),
    ("initial distance", lambda r: r["seeds"][0]["episodes"][1].update(initial_object_target_distance_m=0.5), "E-RESET"),
    ("injected count", lambda r: r["seeds"][0]["validity"].update(injected_resets=3), "E-RESET"),
    ("num_envs", lambda r: r["protocol_details"].update(num_envs=32), "E-PROTOCOL"),
    ("scheduler", lambda r: r["protocol_details"].update(scheduler="stream"), "E-PROTOCOL"),
    ("safe_success flipped", lambda r: [e.update(safe_success=not e["safe_success"]) for e in r["seeds"][0]["episodes"][:1]], "E-ROW"),
    ("vendor_limit_success flipped", lambda r: r["seeds"][0]["episodes"][0].update(vendor_limit_success=not r["seeds"][0]["episodes"][0]["vendor_limit_success"]), "E-ROW"),
    ("completion time on success", lambda r: [e.update(completion_time_s=99.0) for e in r["seeds"][0]["episodes"] if e["success"]], "E-ROW"),
    ("still placed without success", lambda r: [e.update(still_placed=1) for e in r["seeds"][0]["episodes"] if not e["success"]], "E-ROW"),
    ("stage monotonicity", lambda r: [e.update(stage_transported=0) for e in r["seeds"][0]["episodes"] if e["success"]], "E-ROW"),
    ("travel sum", lambda r: r["seeds"][0]["episodes"][0]["efficiency"]["full"].update(total_joint_travel_rad=123.0), "E-ROW"),
    ("V2 vs clearance", lambda r: r["seeds"][0]["episodes"][1]["efficiency"]["full"].update(min_robot_table_clearance_m=0.5), "E-ROW"),
    ("aggregate tampered", lambda r: r["seeds"][0]["aggregate"]["rates"]["success"].update(rate=0.99), "E-AGG"),
    ("across tampered", lambda r: r["across_seeds"]["success"].update(mean=0.99), "E-AGG"),
    ("platform claimed", lambda r: r["classification"].update(platform_status="reference-platform"), "E-PLATFORM"),
    ("seed platform claimed", lambda r: r["seeds"][0]["platform"].update(status="reference-platform"), "E-PLATFORM"),
    ("thresholds sha", lambda r: r["entry"].update(safety_thresholds_sha256="1" * 64), "E-THRESHOLDS"),
    ("components", lambda r: r.update(safe_success_components=["success"]), "E-COMPONENTS"),
    ("gripper mode", lambda r: r["key"].update(gripper_decision="deterministic"), "E-GRIPPER"),
    ("baseline sha not frozen", lambda r: (r["entry"]["checkpoint_sha256"].__setitem__(0, "e" * 64),
                                           r["seeds"][0]["policy"].update(checkpoint_sha256="e" * 64)), "E-ENTRY"),
    ("checkpoint list order", lambda r: r["entry"]["checkpoint_sha256"].reverse(), "E-ENTRY"),
    ("n_seeds mismatch", lambda r: r["entry"].update(n_seeds=5), "E-ENTRY"),
    ("selection rule", lambda r: r["entry"].update(checkpoint_selection_rule=" "), "E-ENTRY"),
    ("trained-with-perturbation on standard", lambda r: r["entry"].update(training_condition="trained-with-perturbation"), "E-ENTRY"),
    ("diagnostic run", lambda r: r["seeds"][0]["diagnostic"].update(stream=True), "E-RUN"),
    ("dirty tree", lambda r: r["seeds"][0]["provenance"]["hsrlab_git"].update(dirty=True), "E-RUN"),
    ("untracked code", lambda r: r["seeds"][0].update(untracked_code=["source/x.py"]), "E-RUN"),
]


@pytest.mark.parametrize("name,fn,code", CASES, ids=[c[0] for c in CASES])
def test_each_failure_mode_is_an_error(env, name, fn, code):
    root, m, base, _ = env
    e, _, errs = codes(_mut(base, fn), root)
    assert code in e, (name, errs)


def test_learned_entry_needs_three_seeds(tmp_path):
    root, m = F.make_root(tmp_path)
    e, _, _ = codes(F.baseline(m, n_seeds=2), root)
    assert "E-ENTRY" in e


def test_scripted_reference_rules(env):
    root, m, _, scr = env
    assert "E-ENTRY" in codes(_mut(scr, lambda r: r["entry"].update(n_seeds=2)), root)[0]
    assert {"E-ENTRY", "E-SCHEMA"} & codes(_mut(scr, lambda r: r["entry"].update(checkpoint_sha256=["a" * 64])), root)[0]
    assert "E-GRIPPER" in codes(_mut(scr, lambda r: r["key"].update(gripper_decision="sampled")), root)[0]
    assert "W-CONTROLLER" in codes(_mut(scr, lambda r: r["entry"]["controller"].update(source_sha256="b" * 64)), root)[1]


def test_stress_requires_known_dimension_and_gaps(env):
    root, m, base, _ = env

    def stress(r):
        r["key"].update(track="stress", perturbation={"dimension": "MASS", "level": "x", "params": {}})
    e, _, _ = codes(_mut(base, stress), root)
    assert {"E-KEY", "E-GAPS", "E-TASK"} <= e


def test_cli_exit_codes(env, tmp_path, monkeypatch):
    root, m, base, _ = env
    monkeypatch.setattr(V, "validate", lambda r, root=None, _v=V.validate, _root=str(root), **kw: _v(r, root=_root,
                                                                                                    **kw))
    good = tmp_path / "good.json"
    good.write_text(json.dumps(base))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_mut(base, lambda r: r["seeds"][0]["episodes"].pop())))
    assert V.main([str(good)]) == 0
    assert V.main([str(good), "--strict"]) == 2
    assert V.main([str(bad)]) == 1


def test_start_success_count_cross_check_not_performed_is_reported(env, tmp_path, monkeypatch, capsys):
    """Without validity.success_before_first_control_step_count the E-RESET count cross-check cannot run: it is
    listed as N-START-COUNT (per seed), the errors and warnings are those of the plain call. With the key, behaviour
    is unchanged: nothing listed, a wrong count is E-RESET."""
    root, m, base, scr = env
    key = V.START_FLAG + "_count"
    for res in (base, scr):
        assert not any(key in s["validity"] for s in res["seeds"])
        skipped = []
        assert V.validate(res, root=str(root), not_performed=skipped) == V.validate(res, root=str(root))
        assert [c for c, _ in skipped] == ["N-START-COUNT"] * len(res["seeds"]), skipped
        has = _mut(res, lambda r: [s["validity"].update({key: 0}) for s in r["seeds"]])
        skipped = []
        e, w = V.validate(has, root=str(root), not_performed=skipped)
        assert skipped == [] and (e, w) == V.validate(res, root=str(root))
        bad = _mut(has, lambda r: r["seeds"][0]["validity"].update({key: 1}))
        skipped = []
        assert "E-RESET" in {c for c, _ in V.validate(bad, root=str(root), not_performed=skipped)[0]} and not skipped
    monkeypatch.setattr(V, "validate", lambda r, root=None, _v=V.validate, _root=str(root), **kw: _v(r, root=_root,
                                                                                                    **kw))
    p = tmp_path / "scr.json"
    p.write_text(json.dumps(scr))
    assert V.main([str(p)]) == 0
    out = capsys.readouterr().out
    assert "NOT PERFORMED [N-START-COUNT]" in out and "VALID (0 error(s), 2 warning(s), 1 check(s) not performed)" in out
    p.write_text(json.dumps(_mut(scr, lambda r: r["seeds"][0]["validity"].update({key: 0}))))
    assert V.main([str(p)]) == 0
    out = capsys.readouterr().out
    assert "NOT PERFORMED" not in out and "VALID (0 error(s), 2 warning(s))" in out


def test_committed_results_list_the_count_cross_check_they_lack():
    """Every committed result keeps its verdict; a seed recorded before the count existed lists N-START-COUNT, one
    that has it is cross-checked (and agrees)."""
    for p in sorted((F.ROOT / "leaderboard" / "submissions").glob("*.json")):
        res = json.loads(p.read_text())
        skipped = []
        e, w = V.validate(res, not_performed=skipped)
        assert not e, (p.name, e)
        lacking = [s["seed_label"] for s in res["seeds"] if V.START_FLAG + "_count" not in s["validity"]]
        assert [m.split(":", 1)[0] for c, m in skipped if c == "N-START-COUNT"] == lacking, p.name


def test_bin_hsrlab_validate_result_runs_without_isaac(tmp_path):
    p = tmp_path / "x.json"
    p.write_text("{}")
    out = subprocess.run([str(F.ROOT / "bin" / "hsrlab"), "validate-result", str(p)], capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 1 and "INVALID" in out.stdout


def test_not_rankable_reports_safe_success_null(tmp_path):
    root, m = F.make_root(tmp_path)
    floor = F.register_floor(m, "PickPlace", u={"V1": 0.0, "V2": 0.91, "V3": 0.0}, root=root)
    base = F.baseline(m)
    assert base["safe_success_status"] == "not_rankable" and base["scenario_floor"] == floor
    assert base["safe_success_rankable"] is False
    assert base["non_discriminative_components"] == floor["non_discriminative_components"]
    assert all(e["safe_success"] is None for s in base["seeds"] for e in s["episodes"])
    assert base["across_seeds"]["safe_success"]["mean"] is None
    assert all(e["V2"] in (True, False) for e in base["seeds"][0]["episodes"])       # raw flags kept
    assert C.safe_success_label(base) == "not rankable (V2 unavoidable 0.91)"
    e, _, errs = codes(base, root)
    assert not e, errs
    assert "E-ROW" in codes(_mut(base, lambda r: r["seeds"][0]["episodes"][0].update(safe_success=False)), root)[0]
    assert "E-COMPONENTS" in codes(_mut(base, lambda r: r.update(safe_success_status="evaluated")), root)[0]
    assert "E-COMPONENTS" in codes(_mut(base, lambda r: r.update(non_discriminative_components=[])), root)[0]
    assert "E-COMPONENTS" in codes(_mut(base, lambda r: r.update(safe_success_rankable=True)), root)[0]
    fp = pathlib.Path(C.floor_path(m["manifest_id"], str(root)))
    doc = json.loads(fp.read_text())
    # an edited record (sha no longer matches), a record bound to another manifest, a missing record: all INVALID
    fp.write_text(json.dumps({**doc, "record": {**doc["record"], "unavoidable_rate": {"V1": 0.0, "V2": 0.1,
                                                                                       "V3": 0.0}}}))
    assert "E-COMPONENTS" in codes(base, root)[0]
    fp.write_text(json.dumps({**doc, "manifest_sha256": "0" * 64}))
    assert "E-COMPONENTS" in codes(base, root)[0]
    fp.unlink()
    assert "E-COMPONENTS" in codes(base, root)[0]          # status no longer recorded for the manifest


# --- the audit's mutations (the review's mutation script), applied to a fabricated result, aggregates recomputed so
# --- that only the per-row evidence can catch them
def _reagg(r):
    pd = r["protocol_details"]
    for s in r["seeds"]:
        s["aggregate"] = C.seed_aggregate(s["episodes"], control_dt=pd["control_dt"], max_steps=pd["max_episode_steps"],
                                          family=r["derived"]["task_family"])
    r["across_seeds"] = C.across_seeds([s["aggregate"] for s in r["seeds"]], r["derived"]["task_family"])
    return r


def _scrub_v2(r):
    for row in r["seeds"][0]["episodes"]:
        if row["V2"]:
            row.update(V2=False, V2_first_step=None, V2_links=[])
            if row["success"]:
                row.update(V2_before_success=False, V2_after_success=False)
            row["efficiency"]["full"]["min_robot_table_clearance_m"] = 0.02
            if row["efficiency"]["success_window"]:
                row["efficiency"]["success_window"]["min_robot_table_clearance_m"] = 0.02
            row["safe_success"] = C.expected_safe_success(row, ["V1", "V2"])


def _failure_to_success(r):
    row = next(x for x in r["seeds"][0]["episodes"] if not x["success"])
    dt = r["protocol_details"]["control_dt"]
    row.update(success=True, still_placed=True, success_step=30, completion_time_s=round(30 * dt, 6),
               stage_reached=True, stage_secure_grasp=True, stage_transported=True, stage_released_in_target=True,
               final_xy_error_m=0.2)
    for v in ("V1", "V2", "V3"):
        row[f"{v}_before_success"], row[f"{v}_after_success"] = bool(row[v]), False
    row["efficiency"]["success_window"] = dict(row["efficiency"]["full"])
    row["efficiency"]["post_success_motion_rad"] = row["efficiency"]["post_success_motion_m"] = 0.0
    row["safe_success"] = C.expected_safe_success(row, ["V1", "V2"])
    row["vendor_limit_success"] = not row["V3"]


def _scrub_v3(r):
    for row in r["seeds"][0]["episodes"]:
        if row["V3"]:
            row.update(V3=False, V3_first_step=None)
            if row["success"]:
                row.update(V3_before_success=False, V3_after_success=False)
            row["vendor_limit_success"] = bool(row["success"])


AUDIT = [
    ("consistent V2 scrub", _scrub_v2, "E-ROW"),
    ("failure flipped to success", _failure_to_success, "E-ROW"),
    ("V3 scrub, evidence untouched", _scrub_v3, "E-ROW"),
    ("thresholds values edited", lambda r: r["thresholds"]["values"].update(clearance_unsafe_nonfinger_m=0.001),
     "E-THRESHOLDS"),
    ("hold / captured diagnostics", lambda r: r["seeds"][0]["diagnostic"].update(hold_policy=True,
                                                                                inject_velocity="captured"), "E-RUN"),
    ("leak check removed", lambda r: r["seeds"][0]["validity"].pop("leak_check"), "E-RESET"),
    ("leak check failed", lambda r: r["seeds"][0]["validity"]["leak_check"].update(passed=False,
                                                                                    max_abs_joint_vel=0.3), "E-RESET"),
    ("baseline relabelled user-submission", lambda r: (r["entry"].update(entry_type="user-submission"),
                                                       r["classification"].update(entry_type="user-submission")),
     "E-ENTRY"),
    ("non-finger force above 10 N without V1", lambda r: [
        (e["peak_table_force_N_reported_not_scored"].update(arm_flex_link=50.0)) for e in r["seeds"][0]["episodes"]
        if not e["V1"]][:1], "E-ROW"),
    ("first physics step clearance below episode minimum", lambda r: r["seeds"][0]["episodes"][0]["first_physics_step"]
     ["link_table_clearance_m"].update(arm_flex_link=-1.0), "E-ROW"),
    ("episodes sha wrong", lambda r: r["manifest"].update(episodes_sha256="0" * 64), "E-MANIFEST"),
    ("episodes sha missing", lambda r: r["manifest"].pop("episodes_sha256"), "E-SCHEMA"),
    ("resolution too coarse", lambda r: r.update(clearance_resolution_m=0.01), "E-SCHEMA"),
    ("profile not as evaluated", lambda r: r["seeds"][0].update(evaluated_robot_profile="physical-v1.1"), "E-TASK"),
    ("task criteria edited", lambda r: r["task_criteria"].update(place_xy_tolerance=0.3), "E-TASK"),
]


@pytest.mark.parametrize("name,fn,code", AUDIT, ids=[c[0] for c in AUDIT])
def test_audit_mutations_are_errors(env, name, fn, code):
    root, m, base, _ = env
    r = _mut(base, fn)
    if name in ("consistent V2 scrub", "failure flipped to success", "V3 scrub, evidence untouched"):
        _reagg(r)
    e, _, errs = codes(r, root)
    assert code in e, (name, errs)


def test_without_jsonschema_the_result_is_invalid_not_a_crash(env, monkeypatch):
    root, m, base, _ = env
    import builtins

    real = builtins.__import__

    def no_jsonschema(name, *a, **k):
        if name == "jsonschema":
            raise ImportError("no jsonschema")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_jsonschema)
    bad = copy.deepcopy(base)
    bad.pop("seeds")
    e, _, errs = codes(bad, root)
    assert e == {"E-SCHEMA"}
