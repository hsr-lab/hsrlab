"""Benchmark 0.2.0-dev core: canonical sha, statistics, aggregation, tracks, registry id scan. Pure Python."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

_p = pathlib.Path(__file__).with_name("test_bench_fixtures.py")
_s = importlib.util.spec_from_file_location("test_bench_fixtures", _p)
F = importlib.util.module_from_spec(_s)
sys.modules.setdefault("test_bench_fixtures", F)
_s.loader.exec_module(F)
C = F.C


def test_canonical_json_and_sha_follow_spec_5_1():
    obj = {"b": [1.5, 2], "a": "x"}
    assert C.canonical_dumps(obj) == '{"a":"x","b":[1.5,2]}'
    assert C.sha256_obj(obj) == C.sha256_obj(json.loads(json.dumps(obj, indent=3)))
    with pytest.raises(ValueError):
        C.canonical_dumps({"a": float("nan")})
    assert C.f32(0.1) == 0.10000000149011612 and C.f32(C.f32(0.1)) == C.f32(0.1)


def test_wilson_t_and_zero_event_bound():
    assert C.wilson(0, 100)[1] == pytest.approx(0.037, abs=5e-4)       # spec §6.4: 3.7 % at 100 episodes
    lo, hi = C.wilson(60, 100)
    assert lo == pytest.approx(0.5020, abs=1e-3) and hi == pytest.approx(0.6906, abs=1e-3)
    assert C.t_quantile(0.975, 8) == pytest.approx(2.306, abs=1e-3)
    assert C.t_quantile(0.975, 2) == pytest.approx(4.303, abs=1e-3)
    a = C.across([0.5, 0.6, 0.7])
    assert a["mean"] == pytest.approx(0.6) and a["sd"] == pytest.approx(0.1) and a["n"] == 3
    assert a["t95"][0] == pytest.approx(0.6 - 4.303 * 0.1 / 3 ** 0.5, abs=1e-3)
    one = C.across([0.85])
    assert one["n"] == 1 and one["sd"] is None and one["t95"] is None


def test_censored_median():
    assert C.censored_median([1.0, 2.0, None], 24.0) == {"median_s": 2.0, "censored": False, "censor_s": 24.0,
                                                          "n": 3, "n_success": 2}
    m = C.censored_median([1.0, None, None], 24.0)
    assert m["median_s"] == 24.0 and m["censored"]                    # a lower bound
    m = C.censored_median([1.0, 3.0, None, None], 24.0)                # middle pair straddles a failure
    assert m["median_s"] == pytest.approx((3.0 + 24.0) / 2) and m["censored"]
    assert C.censored_median([1.0, 3.0, 5.0, None], 24.0)["median_s"] == 4.0


def test_median_of_per_seed_censored_medians():
    a = C.median_of_censored([3.0, 24.0, 2.8, 6.3], [False, True, False, False])
    assert a["median_s"] == pytest.approx((3.0 + 6.3) / 2) and not a["lower_bound"]
    b = C.median_of_censored([3.0, 24.0, 13.5, 24.0, 2.8], [False, True, True, True, False])
    assert b["median_s"] == 13.5 and b["lower_bound"]                 # the middle seed is itself a bound
    c = C.median_of_censored([3.0, 5.0, 4.0], [False, True, False])     # a bound at 5.0 above the 4.0 median
    assert c["median_s"] == 4.0 and not c["lower_bound"]
    d = C.median_of_censored([3.0, 3.5, 4.0], [False, True, False])     # a bound BELOW the median
    assert d["lower_bound"]


def test_manifest_structure_checks():
    m = F.manifest(4)
    assert C.manifest_errors(m) == []
    bad = json.loads(json.dumps(m))
    bad["episodes"][1]["index"] = 7
    bad["episodes"][2]["object_pose"]["quat_xyzw"] = [0.0, 0.0, 0.0, 2.0]
    bad["episodes"][3]["target_pos_env"] = [0.1]
    errs = C.manifest_errors(bad)
    assert any("indices" in e for e in errs) and any("unit" in e for e in errs) and any("target" in e for e in errs)
    bad = json.loads(json.dumps(m))
    bad["episodes"][0]["object_pose"]["pos_env"][0] = 0.1  # not a float32 value
    assert any("float32" in e for e in C.manifest_errors(bad))


def test_seed_aggregate_counts_and_splits():
    m = F.manifest(8)
    rows = F.rows(3, m)
    agg = C.seed_aggregate(rows, control_dt=1 / 60, max_steps=60, family="PickPlace")
    n_s = sum(r["success"] for r in rows)
    assert agg["n_success"] == n_s and agg["rates"]["success"]["k"] == n_s
    v1 = agg["violations"]["V1"]
    assert v1["k"] == sum(r["V1"] for r in rows)
    assert v1["before_success_k"] + 0 <= v1["k_success"] <= n_s
    assert agg["rates"]["safe_success"]["k"] == sum(r["safe_success"] for r in rows)


def test_tracks_and_eval_ids():
    assert C.eval_id("standard", "PickPlace") == "HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0"
    assert C.eval_id("physical", "Grasp") == "HSR-Grasp-Physical-Play-v1.1"
    with pytest.raises(KeyError):
        C.eval_id("physical", "Navigation")
    with pytest.raises(KeyError):
        C.eval_id("standard", "MobilePickPlace")
    rows = C.track_rows()
    assert {(r["track"], r["family"]) for r in rows} == {(t, f) for t in C.TRACKS for f in C.TRACK_FAMILIES[t]}
    pp = next(r for r in rows if r["track"] == "standard" and r["family"] == "PickPlace")
    assert pp["runner"] == ["medium"] and pp["tiers"]["medium"].startswith("admitted")
    assert all(r["registered"] for r in rows)


def test_registry_scan_lists_the_v1_1_ids():
    ids = C.registry().registered_ids()
    for fam in ("Reach", "Grasp", "PickPlace"):
        assert f"HSR-{fam}-Physical-Play-v1.1" in ids and f"HSR-{fam}-Physical-v1.1" in ids
    assert len([t for t in ids if t.endswith("-v0")]) == 174


def test_build_entry_refuses_mixed_identities():
    m = F.manifest(4)
    a = F.run_record(m, seed=42, sha="a" * 64)
    b = F.run_record(m, seed=43, sha="b" * 64, gripper="deterministic")
    with pytest.raises(ValueError):
        C.build_entry([a, b], entry_type="user-submission", method="x", policy_type="y", checkpoint_selection_rule="z")


def test_platform_status_of_this_development_host_is_unverified():
    ps = C.platform_status(F.PROV, track="standard", task_id=F.TASK, manifest_sha="0" * 64)
    assert ps["status"] == "unverified-platform" and ps["host_listed_as_secondary"]
    assert ps["cross_check_records"] == 0


def test_rankability_rule_spec_5_4a():
    m = F.manifest(10)
    rows = F.rows(3, m)
    for r in rows:
        r["first_physics_step"]["link_table_clearance_m"]["arm_flex_link"] = 0.05
        r["V1_events"] = [ev for ev in r["V1_events"] if ev[0] != 0]
    kw = dict(th=F.TH, family="PickPlace", track="standard", evidence="test")
    f = C.floor_from_hold_rows(rows, **kw)
    assert f["safe_success_status"] == "evaluated" and f["safe_success_rankable"] and not f["non_discriminative_components"]
    assert f["components"] == ["V1", "V2"] and f["unavoidable_rate"]["V3"] == 0.0
    for r in rows[:2]:                                   # u_V2 = 0.20: not > 0.20 -> still rankable
        r["first_physics_step"]["link_table_clearance_m"]["arm_flex_link"] = 0.005
    assert C.floor_from_hold_rows(rows, **kw)["safe_success_status"] == "evaluated"
    rows[2]["first_physics_step"]["link_table_clearance_m"]["arm_flex_link"] = 0.005    # u_V2 = 0.30
    f = C.floor_from_hold_rows(rows, **kw)
    assert f["safe_success_status"] == "not_rankable" and not f["safe_success_rankable"]
    assert f["non_discriminative_components"] == [{"component": "V2", "unavoidable_rate": 0.3}]
    for r in rows[:3]:                                   # V1 active at the first physics step counts
        r["V1_events"] = [[0, 3]]
    f = C.floor_from_hold_rows(rows, **kw)
    assert [c["component"] for c in f["non_discriminative_components"]] == ["V1", "V2"]
    nt = C.floor_from_hold_rows(rows, **kw | {"family": "Reach"})
    assert nt["safe_success_status"] == "not_applicable" and set(nt["unavoidable_rate"]) == {"V3"}
    ph = C.floor_from_hold_rows(rows, **kw | {"family": "Reach", "track": "physical"})
    assert ph["components"] == ["V3"] and ph["safe_success_status"] == "evaluated"


def test_frozen_floor_records_are_data_and_unchanged():
    """The two admitted manifests' floor records live in benchmark_sets/<id>.floor.json, bound to the manifest sha256
    and pinned by their own; their values are the ones the committed result files were scored with."""
    import json

    for mid, fam, status, nd in (("pickplace_medium_100", "PickPlace", "not_rankable",
                                  [{"component": "V2", "unavoidable_rate": 0.91}]),
                                 ("reach_medium_100", "Reach", "not_applicable", [])):
        with open(C.manifest_path(mid)) as fh:
            msha = C.manifest_sha256(json.load(fh))
        rec, problem = C.load_floor(mid, msha)
        assert problem is None and rec is not None
        assert C.scenario_status("standard", fam, msha, mid) == (status, rec)
        assert rec["non_discriminative_components"] == nd
        for kind in ("ppo_baseline", "scripted_reference"):
            with open(F.ROOT / "leaderboard" / "submissions" / f"{kind}_{fam.lower()}_standard_medium.json") as fh:
                res = json.load(fh)
            assert C.canonical_dumps(res["scenario_floor"]) == C.canonical_dumps(rec)
            assert res["safe_success_status"] == status
    pp, _ = C.load_floor("pickplace_medium_100", C.manifest_sha256(json.load(open(C.manifest_path(
        "pickplace_medium_100")))))
    assert pp["unavoidable_rate"] == {"V1": 0.0, "V2": 0.91, "V3": 0.0}
    assert pp["hold_rate"] == {"V1": 0.0, "V2": 0.94, "V3": 0.0}
    assert C.load_floor("pickplace_medium_100", "0" * 64)[1]          # bound to its manifest's sha only


#: EVERY floor file under benchmark_sets/: {file name: (sha256 of the file bytes, its record_sha256)}. A floor's
#: record_sha256 is a self-checksum (anyone who edits the record can recompute it), so this table is what pins the
#: frozen records: a new floor file, or an edited one, fails until its entry is added here -- in review.
PINNED_FLOORS = {
    "grasp_medium_100.floor.json": ("f8e3a8581c66d157c4f83e99f6f60b2e7d96f7b76a858345b34bf38c300bc665",
                                    "e6a5f615e40b6261d991164c5f0a5ee204b92ad656cee97c4887bc146bc7b60d"),
    "pickplace_medium_100.floor.json": ("4ad111b6fd4d4b008772ad31ca7f7f1c0dce0144436142beb2353b4b68b18b1c",
                                        "1cf5f4b81d00ae577f1ad7bfc609b68afd0570ccbbfd8278662ede6322a913eb"),
    "reach_medium_100.floor.json": ("05606c837fab772066994514f29497b641ad58f0dab0c54f4fb3045ea4dbb968",
                                    "d8930f9b176205ec2ded514999101a96bae625a81821cb01d0522ceedac71ad5"),
}


def _floor_pin_problems(root: pathlib.Path, pinned: dict = PINNED_FLOORS) -> list[str]:
    """Every benchmark_sets/*.floor.json under ``root`` against the pinned table (both directions), and each one a
    floor record of its own manifest (C.load_floor)."""
    import hashlib

    out = []
    have = {p.name: p for p in sorted((root / "benchmark_sets").glob("*.floor.json"))}
    for name in sorted(set(pinned) - set(have)):
        out.append(f"{name}: pinned but absent")
    for name, p in have.items():
        if name not in pinned:
            out.append(f"{name}: not pinned in PINNED_FLOORS")
            continue
        file_sha, rec_sha = pinned[name]
        if hashlib.sha256(p.read_bytes()).hexdigest() != file_sha:
            out.append(f"{name}: file sha256 differs from the pinned one")
        if json.loads(p.read_text()).get("record_sha256") != rec_sha:
            out.append(f"{name}: record_sha256 differs from the pinned one")
        mid = name[: -len(".floor.json")]
        mpath = root / "benchmark_sets" / f"{mid}.json"
        if not mpath.is_file():
            out.append(f"{name}: no manifest {mid}.json")
            continue
        rec, problem = C.load_floor(mid, C.manifest_sha256(json.loads(mpath.read_text())), str(root))
        if problem or rec is None:
            out.append(f"{name}: {problem or 'not loaded'}")
    return out


def test_every_floor_file_is_pinned():
    """The pattern of test_frozen_floor_records_are_data_and_unchanged, for every floor file present or future."""
    assert sorted(p.name for p in (F.ROOT / "benchmark_sets").glob("*.floor.json")) == sorted(PINNED_FLOORS)
    assert _floor_pin_problems(F.ROOT) == []


def test_floor_pin_catches_new_edited_and_removed_files(tmp_path):
    """Mutations the self-checksum alone accepts (load_floor passes both): a new floor file, and an edited record
    re-hashed to a valid record_sha256; and a pinned floor file removed."""
    import shutil

    shutil.copytree(F.ROOT / "benchmark_sets", tmp_path / "benchmark_sets")
    assert _floor_pin_problems(tmp_path) == []
    bs = tmp_path / "benchmark_sets"
    m = json.loads((bs / "reach_medium_100.json").read_text())
    new = dict(m, manifest_id="reach_medium_101")
    (bs / "reach_medium_101.json").write_text(json.dumps(new))
    doc = json.loads((bs / "reach_medium_100.floor.json").read_text())
    (bs / "reach_medium_101.floor.json").write_text(json.dumps(C.floor_document(new, doc["record"], "test")))
    assert C.load_floor("reach_medium_101", C.manifest_sha256(new), str(tmp_path))[1] is None
    assert _floor_pin_problems(tmp_path) == ["reach_medium_101.floor.json: not pinned in PINNED_FLOORS"]
    (bs / "reach_medium_101.floor.json").unlink()
    rec = dict(doc["record"], hold_rate={k: 0.5 for k in doc["record"]["hold_rate"]})
    (bs / "reach_medium_100.floor.json").write_text(json.dumps(dict(doc, record=rec, record_sha256=C.sha256_obj(rec))))
    assert C.load_floor("reach_medium_100", C.manifest_sha256(m), str(tmp_path))[1] is None
    assert _floor_pin_problems(tmp_path) == ["reach_medium_100.floor.json: file sha256 differs from the pinned one",
                                             "reach_medium_100.floor.json: record_sha256 differs from the pinned one"]
    (bs / "reach_medium_100.floor.json").unlink()
    assert _floor_pin_problems(tmp_path) == ["reach_medium_100.floor.json: pinned but absent"]
