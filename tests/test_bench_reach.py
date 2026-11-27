"""The Reach slice through the family plug-in points (no table: V1/V2 null, safe_success not applicable)."""

from __future__ import annotations

import copy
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
C, V = F.C, F.V
LB = F.load("leaderboard")


@pytest.fixture()
def env(tmp_path):
    m = F.reach_manifest()
    root, _ = F.make_root(tmp_path, m)
    return root, m, F.reach_baseline(m)


def codes(r, root):
    e, w = V.validate(r, root=str(root))
    return {c for c, _ in e}, {c for c, _ in w}, e


def test_reach_result_is_valid_and_not_applicable(env):
    root, m, base = env
    e, w, errs = codes(base, root)
    assert not e, errs
    assert base["safe_success_status"] == "not_applicable" and base["safe_success_rankable"] is False
    assert base["safe_success_components"] == []
    agg = base["seeds"][0]["aggregate"]
    assert "still_placed" not in agg["rates"] and agg["violations"]["V1"]["applicable"] is False
    assert agg["violations"]["V3"]["rate_all"] is not None
    assert "final_position_error_m_mean" in base["across_seeds"]
    assert not set(C.TABLE_ACROSS_FIELDS) & set(base["across_seeds"])
    assert C.safe_success_label(base) == "not applicable"


def _mut(r, fn):
    r = copy.deepcopy(r)
    fn(r)
    return r


@pytest.mark.parametrize("name,fn,code", [
    ("V1 evaluated without a table", lambda r: r["seeds"][0]["episodes"][0].update(V1=False), "E-ROW"),
    ("success against min error", lambda r: r["seeds"][0]["episodes"][0].update(
        min_position_error_m=0.2 if r["seeds"][0]["episodes"][0]["success"] else 0.01), "E-ROW"),
    ("threshold edited", lambda r: r["task_criteria"].update(success_threshold_m=0.1), "E-TASK"),
    ("components claimed", lambda r: r.update(safe_success_components=["success"]), "E-COMPONENTS"),
    ("clearance claimed", lambda r: r.update(clearance_sampling="physics_step"), "E-COMPONENTS"),
    ("missing family field", lambda r: r["seeds"][0]["episodes"][0].pop("final_position_error_m"), "E-ROW"),
    ("status claimed evaluated", lambda r: r.update(safe_success_status="evaluated"), "E-COMPONENTS"),
    ("table-only across-seed field", lambda r: r["across_seeds"].update(
        V1_rate={"mean": None, "sd": None, "n": 0, "per_seed": []}), "E-AGG"),
    # S5: the attestations and leak fields are the plug-in's (Reach: no need_init / release start, no object)
    ("PickPlace attestations claimed on Reach", lambda r: r["seeds"][0]["validity"].update(
        reset_attestations={"need_init": True, "release_start_absent": True}), "E-RESET"),
    ("object velocity leak field without an object", lambda r: r["seeds"][0]["validity"]["leak_check"].update(
        max_abs_object_vel=0.0), "E-RESET"),
    # S4: success_step is 1-based
    ("success step 0", lambda r: next(x for x in r["seeds"][0]["episodes"] if x["success"]).update(
        success_step=0, completion_time_s=0.0), "E-ROW"),
])
def test_reach_failure_modes(env, name, fn, code):
    root, m, base = env
    assert code in codes(_mut(base, fn), root)[0], name


def test_reach_manifest_structure():
    m = F.reach_manifest(3)
    assert C.manifest_errors(m) == []
    m["episodes"][1]["goal_quat_base"] = [0.0, 0.0, 0.0, 2.0]
    assert any("goal quaternion" in e for e in C.manifest_errors(m))


def test_leaderboard_has_per_family_sections_and_reach_columns(tmp_path):
    mr = F.reach_manifest()
    mp = F.manifest()
    root, _ = F.make_root(tmp_path, mr)
    (root / "benchmark_sets" / f"{mp['manifest_id']}.json").write_text(json.dumps(mp))
    F.register_floor(mp, "PickPlace", root=root)
    files = []
    for name, res in (("reach", F.reach_baseline(mr)), ("pp", F.baseline(mp))):
        p = tmp_path / f"{name}.json"
        p.write_text(json.dumps(res))
        files.append(str(p))
    md, rep = LB.build(files, root=str(root))
    assert len(rep["accepted"]) == 2, rep
    assert "## Reach — standard track — medium" in md and "## PickPlace — standard track — medium" in md
    reach = md.split("## Reach")[1]
    cols = LB.columns("Reach")
    assert "| " + " | ".join(cols) + " |" in reach and "not applicable" in reach
    assert "final_position_error_m" in cols and "V1_rate" not in cols and "still_placed" not in cols


# ---------------------------------------------------------------- S3: the scripted Reach mirror stays the original
def _norm_body(path, cls, meth):
    import ast

    tree = ast.parse(pathlib.Path(path).read_text())
    fn = next(f for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
              for f in c.body if isinstance(f, ast.FunctionDef) and f.name == meth)

    class _N(ast.NodeTransformer):
        def visit_Attribute(self, node):           # self.sc.robot -> self.r ; self.sc.dev -> self.dev
            self.generic_visit(node)
            v = node.value
            if isinstance(v, ast.Attribute) and isinstance(v.value, ast.Name) and v.value.id == "self" \
                    and v.attr == "sc":
                return ast.Attribute(value=v.value, attr={"robot": "r"}.get(node.attr, node.attr), ctx=node.ctx)
            return node

    body = [s for s in fn.body if not isinstance(s, (ast.Import, ast.ImportFrom))
            and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    return [ast.dump(_N().visit(s)) for s in body]


def test_scripted_reach_mirror_matches_validate_task_reachdriver():
    """The code that runs (families.ReachScriptedPolicy.__call__) is the original (validate_task.ReachDriver.act)
    statement for statement, after dropping imports and renaming self.sc.robot/self.sc.dev to self.r/self.dev."""
    orig = _norm_body(F.ROOT / "scripts" / "validate_task.py", "ReachDriver", "act")
    mine = _norm_body(F.PKG / "families.py", "ReachScriptedPolicy", "__call__")
    assert orig == mine


def test_w_controller_fires_on_a_mirror_or_original_mismatch(tmp_path):
    m = F.reach_manifest()
    root, _ = F.make_root(tmp_path, m)
    P = C.plugin("Reach")
    here = P.scripted_sources(str(root))
    assert here == P.scripted_sources(str(F.ROOT)) and here["source_sha256"] != here["original_source_sha256"]
    rec = F.reach_run_record(m, seed=None, sha=None, scripted=True)
    rec["policy"]["controller"] = {"name": "ReachDriver", **here}
    res = C.build_entry([rec], entry_type="scripted-reference", method="scripted", policy_type="scripted",
                        checkpoint_selection_rule="n/a", root=str(root))
    e, w = V.validate(res, root=str(root))
    assert not e and not [x for x in w if x[0] == "W-CONTROLLER"], (e, w)
    for key in ("source_sha256", "original_source_sha256"):
        bad = copy.deepcopy(res)
        bad["entry"]["controller"][key] = "0" * 64
        _, w = V.validate(bad, root=str(root))
        assert any(c == "W-CONTROLLER" and key in msg for c, msg in w), w
    # an edited original (the mirror unchanged) also fires: the checkout's ReachDriver no longer hashes the same
    vt = root / "scripts" / "validate_task.py"
    vt.write_text(vt.read_text().replace("(0.03 ** 2)", "(0.04 ** 2)"))
    _, w = V.validate(res, root=str(root))
    assert any(c == "W-CONTROLLER" and "original_source_sha256" in msg for c, msg in w), w


def test_pickplace_attestations_are_required(tmp_path):
    root, mp = F.make_root(tmp_path)
    base = F.baseline(mp)
    assert not codes(base, root)[0]
    for att in ({}, {"need_init": True}, {"need_init": True, "release_start_absent": False}):
        bad = _mut(base, lambda r: r["seeds"][1]["validity"].update(reset_attestations=att))
        assert "E-RESET" in codes(bad, root)[0], att
    # the legacy per-attestation keys: refused on any new record; read only for the allow-listed committed records
    legacy = _mut(base, lambda r: [s.update(validity={**{k: v for k, v in s["validity"].items()
                                                           if k != "reset_attestations"},
                                                        "need_init_asserted_every_reset": True,
                                                        "release_start_absent_every_reset": True})
                                   for s in r["seeds"]])
    assert "E-RESET" in codes(legacy, root)[0]
    P = C.plugin("PickPlace")
    commit = legacy["seeds"][0]["provenance"]["hsrlab_git"]["commit"]
    allow = {(legacy["key"]["scenario_manifest"]["sha256"], commit)}
    old = P.LEGACY_ATTESTATION_RECORDS
    try:
        P.LEGACY_ATTESTATION_RECORDS = allow
        assert not codes(legacy, root)[0]
        legacy["seeds"][0]["validity"]["release_start_absent_every_reset"] = False
        assert "E-RESET" in codes(legacy, root)[0]
    finally:
        P.LEGACY_ATTESTATION_RECORDS = old
    assert ("de911ade102d9834586f4a97711d4ee169af5644c7136fa9ced0aa958d34b47e",
            "29503a93b2a66c3239b1ee0ec7a7aaae691e9c00") in P.LEGACY_ATTESTATION_RECORDS and len(old) == 1


# ---------------------------------------------------------------- round 2 should-fixes
def _later_success(r):
    return next(x for x in r["seeds"][0]["episodes"] if x["success"] and x["reset_call"] > 0)


def test_time_to_success_shift_only_on_the_construction_reset(env):
    root, m, base = env
    dt = base["protocol_details"]["control_dt"]
    # the reviewer's mutation: a later episode's completion one control step after the collector's own time
    bad = _mut(base, lambda r: _later_success(r).update(success_step=_later_success(r)["success_step"] + 1,
                                                       completion_time_s=round((_later_success(r)["success_step"]
                                                                                + 1) * dt, 6)))
    errs = codes(bad, root)[2]
    assert any(c == "E-ROW" and "time-to-success" in msg for c, msg in errs), errs


def test_success_step_beyond_the_episode_is_an_error(env):
    root, m, base = env
    dt = base["protocol_details"]["control_dt"]

    def f(r):
        x = _later_success(r)
        x.update(success_step=x["steps"] + 1, completion_time_s=round((x["steps"] + 1) * dt, 6),
                 time_to_success_s=round((x["steps"] + 1) * dt, 4))
    errs = codes(_mut(base, f), root)[2]
    assert any(c == "E-ROW" and "control steps" in msg for c, msg in errs), errs


def test_success_at_the_reset_measurement_is_kept_flagged_and_warned(tmp_path):
    m = F.reach_manifest()
    root, _ = F.make_root(tmp_path, m)
    res = F.reach_baseline(m, zero_ss=(5,))
    row = next(x for x in res["seeds"][0]["episodes"] if x["manifest_index"] == 5)
    assert row["success_step"] == 0 and row["completion_time_s"] == 0.0 and row["success_before_first_control_step"]
    e, w, errs = codes(res, root)
    assert not e, errs
    assert "W-START-SUCCESS" in w
    assert "E-ROW" in codes(_mut(res, lambda r: r["seeds"][0]["episodes"][5].pop(
        "success_before_first_control_step")), root)[0]
    assert "E-RESET" in codes(_mut(res, lambda r: r["seeds"][0]["validity"].update(
        success_before_first_control_step_count=0)), root)[0]
    assert not codes(F.reach_baseline(m), root)[1] & {"W-START-SUCCESS"}


def test_attestations_start_from_the_first_reset():
    assert C.merge_attestations(None, {"need_init": True}, ("need_init", "release_start_absent")) == \
        {"need_init": True, "release_start_absent": False}
    a = C.merge_attestations(None, {"need_init": True, "release_start_absent": True}, ("need_init",
                                                                                         "release_start_absent"))
    a = C.merge_attestations(a, {"need_init": True}, ())
    assert a == {"need_init": True, "release_start_absent": False}
    assert C.merge_attestations(None, {}, ()) == {}


def test_scripted_reach_mirror_constructor_state_matches_reachdriver(monkeypatch):
    """__init__ drift: run validate_task.Scene + ReachDriver.__init__ (extracted from the file, which cannot be
    imported) and families.ReachScriptedPolicy.__init__ on the same stub articulation; every piece of
    constructor-derived state the control law reads (joint ids, limits, body / Jacobian indices, columns, device)
    must be equal, for a fixed and a floating base."""
    import ast
    import types

    torch = pytest.importorskip("torch")
    src = (F.ROOT / "scripts" / "validate_task.py").read_text()
    tree = ast.parse(src)
    seg = {n.name: ast.get_source_segment(src, n) for n in tree.body
           if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in ("Scene", "ReachDriver", "_has")}
    arm = list(F.EM.ARM_JOINTS)
    H = types.SimpleNamespace(ARM_CHAIN_JOINTS=arm, GRIPPER_DRIVEN_JOINTS=["hand_motor_joint"])
    ee_body = "wrist_roll_link"
    sp = types.ModuleType("hsrlab.validation.scripted_pickplace")
    sp._ee_parent_body_from_scene = lambda env: ee_body
    robots = types.ModuleType("hsrlab.robots")
    robots.hsr = H
    for name, mod in (("hsrlab", types.ModuleType("hsrlab")), ("hsrlab.validation", types.ModuleType("v")),
                      ("hsrlab.validation.scripted_pickplace", sp), ("hsrlab.robots", robots),
                      ("hsrlab.robots.hsr", H)):
        monkeypatch.setitem(sys.modules, name, mod)

    def stub(fixed):
        names = ["head_pan_joint", "arm_flex_joint", "hand_motor_joint", "arm_lift_joint", "wrist_roll_joint",
                 "arm_roll_joint", "wrist_flex_joint", "head_tilt_joint"]
        bodies = ["base_link", "arm_lift_link", "wrist_flex_link", "wrist_roll_link", "hand_palm_link"]
        lim = torch.stack([torch.linspace(-2.0, -0.5, len(names)), torch.linspace(0.5, 2.5, len(names))], -1)[None]
        r = types.SimpleNamespace(
            joint_names=names, is_fixed_base=fixed,
            find_joints=lambda ns, preserve_order=True: ([names.index(n) for n in ns], list(ns)),
            find_bodies=lambda b: ([bodies.index(b)], [b]),
            data=types.SimpleNamespace(soft_joint_pos_limits=types.SimpleNamespace(torch=lim)))
        scene = {"robot": r}
        base = types.SimpleNamespace(num_envs=2, device="cpu", step_dt=1 / 60, scene=scene,
                                     action_manager=types.SimpleNamespace(active_terms=["arm_action"]))
        return base

    ns = {"torch": torch, "H": H}
    exec(compile("from __future__ import annotations\n" + "\n\n".join(seg[k] for k in ("_has", "Scene",
                                                                                     "ReachDriver")),
                 "validate_task_extract", "exec"), ns)
    FAM = C.families()
    for fixed in (True, False):
        base = stub(fixed)
        drv = ns["ReachDriver"](base, ns["Scene"](base))
        mir = FAM.ReachScriptedPolicy(types.SimpleNamespace(u=base))
        orig = {"r": drv.sc.robot, "dev": drv.sc.dev, "base": drv.base, "ids": list(drv.ids),
                "body_idx": drv.body_idx, "jac_idx": drv.jac_idx, "cols": list(drv.cols), "lo": drv.lo, "hi": drv.hi}
        mine = {"r": mir.r, "dev": mir.dev, "base": mir.base, "ids": list(mir.ids), "body_idx": mir.body_idx,
                "jac_idx": mir.jac_idx, "cols": list(mir.cols), "lo": mir.lo, "hi": mir.hi}
        for k in orig:
            a, b = orig[k], mine[k]
            assert (torch.equal(a, b) if isinstance(a, torch.Tensor) else a is b or a == b), (fixed, k, a, b)
    # every self.<attr> the control law reads is constructor state compared above
    read = {n.attr for n in ast.walk(ast.parse((F.PKG / "families.py").read_text()))
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "self"
            and isinstance(n.ctx, ast.Load)} & set(_attrs_read_by_call())
    assert read <= set(orig), read - set(orig)


def _attrs_read_by_call():
    import ast

    tree = ast.parse((F.PKG / "families.py").read_text())
    fn = next(f for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "ReachScriptedPolicy"
              for f in c.body if isinstance(f, ast.FunctionDef) and f.name == "__call__")
    return {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "self"}


def test_leaderboard_per_seed_times_keep_the_cell_precision():
    t = {"median_s": 0.5, "lower_bound": False, "n": 3, "per_seed": [0.5, 0.55, 0.5],
         "per_seed_censored": [False, False, False]}
    assert LB._time(t) == "0.50 (per seed: 0.50, 0.55, 0.50)"
