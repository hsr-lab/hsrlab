"""Acceptance test of the family plug-in contract: a NEW family = one FamilyPlugin subclass + registration.

Two fake families are registered here, at run time, and taken through the builder, the validator, the leaderboard
and the summary table on fabricated rows, without editing any shared module:
* ``FakeLift``: a table family with an object and NO place target, its own success metric (lift height) and its
  own finger excuse zone (object only);
* ``FakeArm``: a family without a table on the PHYSICAL track, where safe_success = success ∧ ¬V3.
A second test proves the shared modules carry no family name or family branch.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import pathlib
import sys

import numpy as np
import pytest

_p = pathlib.Path(__file__).with_name("test_bench_fixtures.py")
_s = importlib.util.spec_from_file_location("test_bench_fixtures", _p)
F = importlib.util.module_from_spec(_s)
sys.modules.setdefault("test_bench_fixtures", F)
_s.loader.exec_module(F)
C, V, EM = F.C, F.V, F.EM
LB = F.load("leaderboard")
FAM = C.families()


class FakeLiftPlugin(FAM.FamilyPlugin):
    family = "FakeLift"
    has_table = True
    has_object = True
    contact_filter_prim = "Object"
    implemented = {("standard", "medium")}
    eval_ids = {"standard": "HSR-FakeLift-Play-v0"}
    task_criteria_expected = {"lift_height_m": 0.68}
    row_fields = ("lift_height_m", "held_at_end", "time_to_success_s")
    rate_fields = ("held_at_end",)
    family_metrics = ("lift_height_m",)
    across_fields = {"held_at_end": ("rates", "held_at_end", "rate"),
                     "lift_height_m_mean": ("family_metrics", "lift_height_m", "mean")}
    extra_columns = (("held_at_end", "held_at_end", 3), ("lift_height_m", "lift_height_m_mean", 3))
    leaderboard_notes = ("FakeLift note: success = the object lifted above 0.68 m.",)

    @classmethod
    def manifest_episode_errors(cls, ep):
        return [] if isinstance(ep.get("object_pos_env"), list) else [f"episode {ep.get('index')}: no object_pos_env"]

    @classmethod
    def row_checks(cls, r, crit, dt, add):
        if bool(r["success"]) != (r["lift_height_m"] >= crit["lift_height_m"]):
            add("E-ROW", "success inconsistent with lift_height_m")
        if r["held_at_end"] and not r["success"]:
            add("E-ROW", "held_at_end without success")

    def finger_excuse(self, th, mid):
        """Its own zone: the pad midpoint within 0.02 m of the object in XY. There is no place target."""
        import torch

        objp = self.u.scene[self.object_entity].data.root_pos_w.float()
        return torch.norm((mid - objp)[:, :2], dim=1) < 0.02


class FakeArmPlugin(FAM.FamilyPlugin):
    family = "FakeArm"
    has_table = False
    implemented = {("physical", "medium")}
    eval_ids = {"physical": "HSR-FakeArm-Physical-Play-v1.1"}
    task_criteria_expected = {"success_threshold_m": 0.05}
    row_fields = ("final_position_error_m", "time_to_success_s")
    family_metrics = ("final_position_error_m",)
    across_fields = {"final_position_error_m_mean": ("family_metrics", "final_position_error_m", "mean")}
    extra_columns = (("final_position_error_m", "final_position_error_m_mean", 4),)


@pytest.fixture(autouse=True)
def fakes():
    FAM.register(FakeLiftPlugin)
    FAM.register(FakeArmPlugin)
    yield
    FAM.REGISTRY.pop("FakeLift", None)
    FAM.REGISTRY.pop("FakeArm", None)


def _manifest(fam, tid, track):
    eps = [{"index": k, "joint_pos": {"arm_lift_joint": 0.0}, "object_pos_env": [0.5, 0.125, 0.625]}
           for k in range(F.N_EP)]
    m = {"manifest_id": f"{fam.lower()}_medium_test", "family": fam, "tier": "medium", "set": "public",
         "track": track, "generator": {"script": "tests", "commit": "0" * 40, "eval_id": tid},
         "definition": "fabricated", "episodes": eps}
    return m


def _rows(m, *, table, seed, violations):
    rng = np.random.default_rng(seed)
    out = []
    for e in m["episodes"]:
        k = e["index"]
        tr = F.trace(rng, F.MAX_STEPS, contact=bool(k % 3 == 0), low_clear=False, fast=bool(k % 2 == 0))
        cfg = F.CFG if table else F.REACH_CFG
        if not table:
            for key in ("tf", "excuse", "clear"):
                tr.pop(key)
        success = bool(rng.random() < 0.6)
        ss = int(rng.integers(5, 50)) if success else None
        met = EM.episode_metrics(tr, cfg, ss)
        r = {"manifest_index": k, "env": k % 16, "reset_call": 0, "steps": F.MAX_STEPS, "terminated_by": "time_out",
             "duration_s": round(F.MAX_STEPS / 60, 6), "mean_sq_action": 0.5, "success_step": ss,
             "completion_time_s": round(ss / 60, 6) if success else None, "reset_readback_max_abs_err": 0.0,
             "success": int(success), "time_to_success_s": round(ss / 60, 4) if success else "", **met}
        if table:
            r.update(lift_height_m=0.7 if success else 0.62, held_at_end=int(success and k % 2 == 0))
        else:
            r.update(final_position_error_m=0.01 if success else 0.2)
        r["safe_success"] = C.expected_safe_success(r, violations)
        r["vendor_limit_success"] = bool(success and not met["V3"])
        out.append(r)
    return out


def _entry(fam, track, tid, root, table):
    m = _manifest(fam, tid, track)
    (root / "benchmark_sets" / f"{m['manifest_id']}.json").write_text(json.dumps(m))
    F.register_floor(m, fam, track, root=root)
    P = C.plugin(fam)
    runs = []
    for i in range(3):
        rec = F.run_record(m, seed=42 + i, sha=f"{i:064x}", gripper="deterministic",
                           episodes=_rows(m, table=table, seed=i, violations=P.safe_success_violations(track)))
        rec["key"].update(task_id=tid, track=track)
        rec["derived"].update(task_family=fam, robot_profile=C.TRACK_PROFILE[track])
        rec["evaluated_robot_profile"] = C.TRACK_PROFILE[track]
        rec["task_criteria"] = dict(P.task_criteria_expected)
        rec["safe_success_components"] = P.safe_success_components(track)
        rec["validity"]["reset_attestations"] = {}
        if not table:
            rec["clearance_sampling"] = rec["contact_sampling"] = "not_applicable"
            rec["clearance_resolution_m"] = None
        if not P.has_object:
            rec["validity"]["leak_check"].pop("max_abs_object_vel")
        runs.append(rec)
    return C.build_entry(runs, entry_type="user-submission", method=f"{fam} method", policy_type="test",
                         checkpoint_selection_rule="final", root=str(root))


def _codes(r, root):
    e, w = V.validate(r, root=str(root))
    return {c for c, _ in e}, e


def test_fake_table_family_without_place_target(tmp_path):
    root, _ = F.make_root(tmp_path)
    res = _entry("FakeLift", "standard", "HSR-FakeLift-Play-v0", root, table=True)
    e, errs = _codes(res, root)
    assert not e, errs
    assert res["safe_success_components"] == ["success", "not V1 undesired_table_contact", "not V2 unsafe_clearance"]
    assert res["safe_success_status"] == "evaluated" and "held_at_end" in res["across_seeds"]
    assert "still_placed" not in res["across_seeds"] and "lift_height_m_mean" in res["across_seeds"]
    table = C.standard_table(res, [], [])
    assert "held_at_end" in table and "lift_height_m" in table and "V1" in table
    bad = copy.deepcopy(res)
    bad["seeds"][0]["episodes"][0]["lift_height_m"] = 0.1 if bad["seeds"][0]["episodes"][0]["success"] else 0.9
    assert "E-ROW" in _codes(bad, root)[0]
    p = tmp_path / "fl.json"
    p.write_text(json.dumps(res))
    md, rep = LB.build([str(p)], root=str(root))
    assert rep["accepted"] == [str(p)], rep
    assert "## FakeLift — standard track — medium" in md and "FakeLift note" in md
    assert "| " + " | ".join(LB.columns("FakeLift")) + " |" in md
    assert "held_at_end" in LB.columns("FakeLift") and "V1_rate" in LB.columns("FakeLift")


def test_fake_no_table_family_on_the_physical_track(tmp_path):
    root, _ = F.make_root(tmp_path)
    res = _entry("FakeArm", "physical", "HSR-FakeArm-Physical-Play-v1.1", root, table=False)
    e, errs = _codes(res, root)
    assert not e, errs
    assert res["safe_success_components"] == ["success", "not V3 vendor_speed_limit"]
    assert res["safe_success_status"] == "evaluated"
    rows = res["seeds"][0]["episodes"]
    assert all(r["safe_success"] == (bool(r["success"]) and not r["V3"]) for r in rows)
    assert all(r["V1"] is None and r["V2"] is None for r in rows)
    assert res["classification"]["known_gaps"]                       # physical lists the known gaps
    bad = copy.deepcopy(res)
    r0 = next(r for r in bad["seeds"][0]["episodes"] if r["success"] and r["V3"]) if any(
        r["success"] and r["V3"] for r in rows) else bad["seeds"][0]["episodes"][0]
    r0["safe_success"] = not r0["safe_success"]
    assert "E-ROW" in _codes(bad, root)[0]
    assert "V1_rate" not in LB.columns("FakeArm", "physical")


def test_fake_family_excuse_zone_is_its_own():
    """The recorder asks the plug-in for its excuse zones; FakeLift's needs no command term named place_target."""
    torch = pytest.importorskip("torch")

    class _Obj:
        data = type("D", (), {"root_pos_w": torch.tensor([[0.5, 0.1, 0.7], [0.5, 0.1, 0.7]])})()

    class _U:
        scene = {"object": _Obj()}
        command_manager = None                         # any access to a command term would fail

    P = FakeLiftPlugin(type("B", (), {"u": _U()})())
    mid = torch.tensor([[0.51, 0.1, 0.65], [0.6, 0.1, 0.65]])
    assert P.finger_excuse(F.TH, mid).tolist() == [True, False]


def test_missing_floor_for_a_scored_manifest_is_invalid(tmp_path):
    root, _ = F.make_root(tmp_path)
    res = _entry("FakeLift", "standard", "HSR-FakeLift-Play-v0", root, table=True)
    pathlib.Path(C.floor_path(res["key"]["scenario_manifest"]["id"], str(root))).unlink()
    assert "E-COMPONENTS" in _codes(res, root)[0]


def test_unknown_family_is_a_clear_error():
    with pytest.raises(FAM.FamilyNotImplemented, match="no benchmark plug-in"):
        C.plugin("Navigation")


SHARED = ["core.py", "validate.py", "leaderboard.py", "cli_bench.py", "sim.py", "episode_metrics.py", "geometry.py",
          "validity.py"]
SCRIPTS = ["scripts/bench/run_benchmark.py", "scripts/bench/capture_manifest.py", "scripts/build_leaderboard.py"]


def _family_specific_names() -> dict[str, str]:
    """Every name a registered plug-in owns: its family name, row / rate / metric / across-seed fields, column labels,
    attestations, readback components, command terms, sensors and prims, plus every command term, scene entity
    and manager term families.py itself reads by literal name. {name: owner}."""
    own: dict[str, str] = {}
    for fam, P in FAM.REGISTRY.items():
        names = {fam, *P.row_fields, *P.rate_fields, *P.family_metrics, *P.across_fields, *P.reset_attestations,
                 *P.readback_components, *P.command_terms, *P.crosscheck_sensors, *P.metric_notes,
                 *P.test_perturbations,
                 *(x for col in P.extra_columns for x in col[:2]), *P.task_criteria_expected}
        if P.contact_filter_prim:
            names.add(P.contact_filter_prim)
        for n in names:
            own.setdefault(n, fam)
    calls = ("get_term", "get_command")
    tree = ast.parse((F.PKG / "families.py").read_text())
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) in calls and n.args \
                and isinstance(n.args[0], ast.Constant):
            own.setdefault(n.args[0].value, "families.py command term")
    for n in {"Grasp", "Navigation", "MobilePickPlace"}:
        own.setdefault(n, "public family")
    return own


def _literals(path: pathlib.Path, names: dict[str, str]) -> list[str]:
    """String literals of a shared module equal to, or (outside docstrings) containing as a word, an owned name.
    The one structural exception: the spec §1 public families x tracks table (core.TRACK_FAMILIES), whose family
    NAMES are data; nothing else is exempt."""
    import re

    tree = ast.parse(path.read_text())
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "TRACK_FAMILIES" for t in node.targets):
            skip |= {id(n) for n in ast.walk(node.value)}
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and node.body \
                and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            skip.add(id(node.body[0].value))                       # docstrings are prose, checked by review
    # identifier-like names (snake_case fields, terms; CamelCase families) are searched as words inside every
    # string literal (f-string parts included); plain words (e.g. a readback component "target", "goal") must not
    # BE a literal
    wordy = {n for n in names if "_" in n or n[:1].isupper()}
    pats = {n: re.compile(rf"(?<![A-Za-z0-9_]){re.escape(n)}(?![A-Za-z0-9_])") for n in wordy}
    hits = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip:
            hits += [f"{nm} ({names[nm]})" for nm, p in pats.items() if p.search(n.value)]
            if n.value in names and n.value not in wordy:
                hits.append(f"{n.value} ({names[n.value]})")
    return hits


def _identifiers(path: pathlib.Path, names: dict[str, str]) -> list[str]:
    """Identifiers of a shared module equal to an owned name: attribute access (``x.still_placed``), names (loads and
    stores), keyword and parameter names, def / class names and import aliases -- the code paths ``_literals`` cannot
    see. Plain words ("target", "goal") are generic Python identifiers (``Thread(target=...)``) and are checked as
    attributes only; identifier-like names everywhere."""
    wordy = {n for n in names if "_" in n or n[:1].isupper()}
    hits = []
    for n in ast.walk(ast.parse(path.read_text())):
        if isinstance(n, ast.Attribute):
            ids, pool = [n.attr], names
        elif isinstance(n, ast.Name):
            ids, pool = [n.id], wordy
        elif isinstance(n, (ast.keyword, ast.arg)):
            ids, pool = [n.arg], wordy
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            ids, pool = [n.name], wordy
        elif isinstance(n, ast.alias):
            ids, pool = [n.asname or n.name.rsplit(".", 1)[-1]], wordy
        else:
            continue
        hits += [f"{i} ({names[i]}, {type(n).__name__} l.{getattr(n, 'lineno', '?')})" for i in ids if i in pool]
    return hits


def _family_names_in(path: pathlib.Path, names: dict[str, str]) -> list[str]:
    return _literals(path, names) + _identifiers(path, names)


def test_shared_modules_carry_no_family_specific_name():
    """No family name, family field, column label, attestation, command term or sensor -- of ANY registered plug-in,
    the two fake ones included -- appears as a literal or an identifier (attribute, name, argument) in a shared
    module."""
    names = _family_specific_names()
    assert {"still_placed", "place_target", "ee_pose", "held_at_end", "lift_height_m", "final_position_error_m",
            "need_init", "PickPlace", "Reach"} <= set(names)
    found = {f: _family_names_in(F.PKG / f, names) for f in SHARED}
    found.update({s: _family_names_in(F.ROOT / s, names) for s in SCRIPTS})
    assert not any(found.values()), {k: v for k, v in found.items() if v}


def test_name_guard_catches_identifiers_the_literal_scan_misses(tmp_path):
    """Mutation test of the guard: family names reached through attribute access and identifiers, with no string
    literal anywhere, pass the literal scan alone and fail the full guard -- in a synthetic snippet and in a real
    shared module with one such line appended."""
    names = _family_specific_names()
    snip = tmp_path / "snippet.py"
    snip.write_text("from x import PickPlace\n"
                    "def f(env, row, held_at_end=0):\n"
                    "    t = env.command_manager.place_target\n"
                    "    still_placed = row.held_at_end\n"
                    "    env.goal = Reach(lift_height_m=t)\n"
                    "    return still_placed\n")
    assert _literals(snip, names) == []                       # the literal-only guard misses all of it
    hit = {h.split(" ", 1)[0] for h in _family_names_in(snip, names)}
    assert hit == {"PickPlace", "held_at_end", "place_target", "still_placed", "goal", "Reach", "lift_height_m"}, hit
    clean = tmp_path / "clean.py"
    clean.write_text("import threading\nthreading.Thread(target=print, args=())\ngoal = target = 1\n")
    assert _family_names_in(clean, names) == []                # plain words as names / keywords are not flagged
    for f, line in (("core.py", "_ = plugin.still_placed"), ("sim.py", "def f(need_init):\n    return need_init")):
        mut = tmp_path / f
        mut.write_text((F.PKG / f).read_text() + "\n\n" + line + "\n")
        assert _literals(mut, names) == [] and _family_names_in(mut, names), f


def test_recorder_invariance_compares_the_family_outcome_flags(tmp_path):
    VY = F.load("validity")
    root, _ = F.make_root(tmp_path)
    res = _entry("FakeLift", "standard", "HSR-FakeLift-Play-v0", root, table=True)
    rec = {"derived": res["derived"], "episodes": res["seeds"][0]["episodes"]}
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(rec))
    b.write_text(json.dumps(rec))
    out = VY.compare_recorder(str(a), str(b))
    assert out["verdict"] == "PASS" and out["outcome_fields"] == ["success", "held_at_end"]
    bad = copy.deepcopy(rec)
    bad["episodes"][3]["held_at_end"] = 1 - bad["episodes"][3]["held_at_end"]
    b.write_text(json.dumps(bad))
    out = VY.compare_recorder(str(a), str(b))
    assert out["verdict"] == "FAIL" and out["outcome_differ"] == {3: {"held_at_end": [
        rec["episodes"][3]["held_at_end"], bad["episodes"][3]["held_at_end"]]}}
