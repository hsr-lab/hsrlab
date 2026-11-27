"""The Grasp benchmark plug-in (Grasp / standard / medium slice, the internal DEV02-BENCH-GRASP plan).

Pure Python: the plug-in's declarations and row semantics through the shared builder, validator, leaderboard and
summary table on fabricated rows; the scripted mirror of ``validate_task.GraspDriver`` (bodies and constructed
state); the object-only excuse zone. Nothing here edits or monkeypatches a shared module.
"""

from __future__ import annotations

import ast
import copy
import importlib.util
import json
import math
import pathlib
import sys
import types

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
P = C.plugin("Grasp")
TID = "HSR-Grasp-G5-Play-v0"
DT = 1 / 60


def manifest(n: int = F.N_EP) -> dict:
    rng = np.random.default_rng(3)
    eps = []
    for k in range(n):
        yaw = rng.uniform(-3.14, 3.14)
        eps.append({"index": k, "joint_pos": {"arm_lift_joint": 0.0, "arm_flex_joint": F.f32(-0.05)},
                    "object_pose": {"pos_env": [F.f32(0.35 + 0.2 * rng.random()), F.f32(-0.04 + 0.24 * rng.random()),
                                                F.f32(0.625)],
                                    "quat_xyzw": [0.0, 0.0, F.f32(math.sin(yaw / 2)), F.f32(math.cos(yaw / 2))]},
                    "object_params": {"size": [F.f32(0.05)] * 3, "mass": F.f32(0.1), "static_friction": F.f32(1.2),
                                      "dynamic_friction": F.f32(1.0)}})
    return {"manifest_id": "grasp_medium_test", "family": "Grasp", "tier": "medium", "set": "public",
            "track": "standard", "generator": {"script": "tests", "commit": "0" * 40, "eval_id": TID},
            "definition": "fabricated for tests", "episodes": eps}


def rows(seed: int, m: dict, rate: float = 0.6) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for e in m["episodes"]:
        k = e["index"]
        tr = F.trace(rng, F.MAX_STEPS, contact=bool(k % 3 == 0), low_clear=False, fast=bool(k % 2 == 0))
        success = bool(rng.random() < rate)
        ss = int(rng.integers(10, 50)) if success else None
        met = EM.episode_metrics(tr, F.CFG, ss)
        rc = k // 4
        grasped = success or bool(k % 4 == 1)
        tg = (ss - 5 - (rc == 0)) if success else (12 if grasped else None)
        r = {"manifest_index": k, "env": k % 4, "reset_call": rc, "steps": F.MAX_STEPS, "terminated_by": "time_out",
             "duration_s": round(F.MAX_STEPS / 60, 6), "mean_sq_action": 0.5, "success_step": ss,
             "completion_time_s": round(ss / 60, 6) if success else None, "reset_readback_max_abs_err": 0.0,
             "success": int(success), "stage_reached": int(grasped or k % 2 == 0), "stage_grasped": int(grasped),
             "stage_lifted": int(success), "held_at_end": int(success and k % 2 == 0),
             "min_fingertip_object_distance_m": 0.03 if grasped or k % 2 == 0 else 0.2,
             "max_object_height_m": 0.75 if success else 0.626,
             "time_to_grasp_s": round(tg / 60, 4) if tg else "",
             "arm_lift_max_target_m": 0.69 if not success else 0.4, "arm_lift_max_m": 0.6,
             "arm_lift_upper_limit_m": 0.69, **met}
        r["safe_success"] = C.expected_safe_success(r, ["V1", "V2"])
        r["vendor_limit_success"] = bool(success and not met["V3"])
        out.append(r)
    return out


def run(m, seed, sha, scripted=False):
    rec = F.run_record(m, seed=seed, sha=sha, scripted=scripted, gripper="deterministic",
                       episodes=rows(seed or 9, m, 0.9 if scripted else 0.6))
    rec["key"]["task_id"] = TID
    rec["derived"]["task_family"] = "Grasp"
    rec["task_criteria"] = dict(P.task_criteria_expected)
    rec["safe_success_components"] = P.safe_success_components("standard")
    rec["validity"]["reset_attestations"] = {}
    if scripted:
        rec["policy"]["controller"] = {"name": FAM.GraspScriptedPolicy.NAME, **P.scripted_sources(str(F.ROOT))}
    return rec


@pytest.fixture()
def env(tmp_path):
    m = manifest()
    root, _ = F.make_root(tmp_path, m)
    shas = sorted(C.frozen_checkpoint_shas("Grasp"))
    base = C.build_entry([run(m, 42 + i, s) for i, s in enumerate(shas)], entry_type="baseline",
                         method="PPO (rsl_rl), Grasp headline", policy_type="ppo-rsl_rl",
                         checkpoint_selection_rule=P.baseline_selection_rule, root=str(root))
    return root, m, base


def codes(r, root):
    e, w = V.validate(r, root=str(root))
    return {c for c, _ in e}, {c for c, _ in w}, e


def test_grasp_declarations():
    assert P.eval_id("standard") == TID and ("standard", "Grasp", "medium") in C.implemented()
    assert P.has_table and P.has_object and P.command_terms == () and P.contact_filter_prim == "Object"
    assert P.safe_success_violations("standard") == ["V1", "V2"]
    assert P.safe_success_violations("physical") == ["V1", "V2", "V3"]
    assert P.outcome_fields() == ("success", "held_at_end")
    assert len(C.frozen_checkpoint_shas("Grasp")) == 3
    cols = LB.columns("Grasp")
    assert "held_at_end" in cols and "V1_rate" in cols and "min_robot_table_clearance_m" in cols
    assert "still_placed" not in cols


def test_grasp_result_builds_and_validates(env):
    root, m, base = env
    e, w, errs = codes(base, root)
    assert not e, errs
    assert base["safe_success_status"] == "evaluated" and "held_at_end" in base["across_seeds"]
    assert "still_placed" not in base["across_seeds"] and "V1_rate" in base["across_seeds"]
    table = C.standard_table(base, [], [])
    assert "held_at_end" in table and "V1" in table
    p = root / "g.json"
    p.write_text(json.dumps(base))
    md, rep = LB.build([str(p)], root=str(root))
    assert rep["accepted"] == [str(p)], rep
    assert "## Grasp — standard track — medium" in md and "`held_at_end`" in md


def _mut(r, fn):
    r = copy.deepcopy(r)
    fn(r)
    return r


def _first(r, pred):
    return next(x for x in r["seeds"][0]["episodes"] if pred(x))


@pytest.mark.parametrize("name,fn", [
    ("success without the lift", lambda r: _first(r, lambda x: x["success"]).update(stage_lifted=0)),
    ("held at end without success", lambda r: _first(r, lambda x: not x["success"]).update(held_at_end=1)),
    ("lifted below the lift height", lambda r: _first(r, lambda x: x["stage_lifted"]).update(
        max_object_height_m=0.65)),
    ("grasp after the success", lambda r: _first(r, lambda x: x["success"] and x["reset_call"] > 0).update(
        time_to_grasp_s=round(_first(r, lambda x: x["success"] and x["reset_call"] > 0)["completion_time_s"]
                              + 2 * DT, 4))),
    ("missing family field", lambda r: r["seeds"][0]["episodes"][0].pop("held_at_end")),
    ("arm_lift target above its limit", lambda r: r["seeds"][0]["episodes"][0].update(arm_lift_max_target_m=0.8)),
])
def test_grasp_row_failure_modes(env, name, fn):
    root, m, base = env
    assert "E-ROW" in codes(_mut(base, fn), root)[0], name


def test_grasp_time_shift_only_on_the_construction_reset(env):
    root, m, base = env
    # a construction-reset success whose grasp count is one step behind is fine; on a later episode it is not
    ok = _first(base, lambda x: x["success"] and x["reset_call"] == 0)
    assert P.time_to_success_ok(ok, DT)
    later = dict(_first(base, lambda x: x["success"] and x["reset_call"] > 0))
    later["time_to_grasp_s"] = round(later["completion_time_s"] + DT / 2, 4)
    assert not P.time_to_success_ok(later, DT)


# ---------------------------------------------------------------- the scripted mirror of validate_task.GraspDriver
def _body(path, cls, meth):
    tree = ast.parse(pathlib.Path(path).read_text())
    fn = next(f for c in tree.body if isinstance(c, ast.ClassDef) and c.name == cls
              for f in c.body if isinstance(f, ast.FunctionDef) and f.name == meth)
    return [ast.dump(s) for s in fn.body if not isinstance(s, (ast.Import, ast.ImportFrom))
            and not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]


def test_scripted_grasp_mirror_act_matches_graspdriver():
    assert _body(F.ROOT / "scripts" / "validate_task.py", "GraspDriver", "act") == \
        _body(F.PKG / "families.py", "GraspScriptedPolicy", "act")


def test_scripted_grasp_mirror_constructor_state_matches_graspdriver(monkeypatch):
    """Run validate_task.GraspDriver.__init__ (extracted; the file parses its own arguments on import) and
    GraspScriptedPolicy.__init__ on one stub env: the controller is built with the same arguments, the goal is the
    same tensor value, the phase names are the same."""
    torch = pytest.importorskip("torch")
    src = (F.ROOT / "scripts" / "validate_task.py").read_text()
    tree = ast.parse(src)
    seg = next(ast.get_source_segment(src, n) for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "GraspDriver")
    gsrc = (F.ROOT / "source/hsrlab/hsrlab/tasks/manager_based/grasp/grasp_env_cfg.py").read_text()
    consts = {}
    for n in ast.parse(gsrc).body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("TABLE_HEIGHT", "OBJECT_SIZE"):
            consts[n.targets[0].id] = ast.literal_eval(n.value)
    G = types.ModuleType("hsrlab.tasks.manager_based.grasp.grasp_env_cfg")
    G.__dict__.update(consts)
    calls = []

    class SPP:
        def __init__(self, env, rest_z, variant="nominal", **kw):
            calls.append((env, rest_z, variant, kw))

    sp = types.ModuleType("hsrlab.validation.scripted_pickplace")
    sp.PHASE_NAMES, sp.ScriptedPickPlace = ("ready", "approach"), SPP
    grasp_pkg = types.ModuleType("hsrlab.tasks.manager_based.grasp")
    grasp_pkg.grasp_env_cfg = G
    for name, mod in (("hsrlab", types.ModuleType("hsrlab")), ("hsrlab.validation", types.ModuleType("v")),
                      ("hsrlab.validation.scripted_pickplace", sp), ("hsrlab.tasks", types.ModuleType("t")),
                      ("hsrlab.tasks.manager_based", types.ModuleType("mb")),
                      ("hsrlab.tasks.manager_based.grasp", grasp_pkg),
                      ("hsrlab.tasks.manager_based.grasp.grasp_env_cfg", G)):
        monkeypatch.setitem(sys.modules, name, mod)
    pos = torch.tensor([[0.45, 0.08, 0.625], [0.5, 0.0, 0.625]])
    obj = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=types.SimpleNamespace(torch=pos)))
    base = types.SimpleNamespace(scene={"object": obj}, num_envs=2, device="cpu")
    ns = {"torch": torch, "PickPlaceDriver": object}
    exec(compile("from __future__ import annotations\n" + seg, "validate_task_extract", "exec"), ns)
    drv = ns["GraspDriver"](base, types.SimpleNamespace(obj=obj))
    hooks = []
    mir = FAM.GraspScriptedPolicy(types.SimpleNamespace(u=base, on_reset_callbacks=hooks))
    assert len(calls) == 2 and calls[0][1:] == calls[1][1:] and calls[0][0] is calls[1][0] is base
    assert calls[0][1] == consts["TABLE_HEIGHT"] + consts["OBJECT_SIZE"] / 2 and calls[0][2] == "lift_high"
    assert torch.equal(drv.goal, mir.goal) and drv.goal is not pos and mir.goal is not pos
    assert drv.names == mir.names and drv.base is mir.base
    assert hooks == [mir.on_reset]
    # every self.<attr> act() reads is constructor state compared above
    read = {n.attr for f in ast.walk(ast.parse((F.PKG / "families.py").read_text())) if isinstance(f, ast.ClassDef)
            and f.name == "GraspScriptedPolicy" for m in f.body if isinstance(m, ast.FunctionDef) and m.name == "act"
            for n in ast.walk(m) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
            and n.value.id == "self"}
    assert read == {"ctrl", "goal"}


def test_w_controller_covers_mirror_original_and_controller_module(tmp_path):
    m = manifest()
    root, _ = F.make_root(tmp_path, m)
    here = P.scripted_sources(str(root))
    assert here == P.scripted_sources(str(F.ROOT))
    assert {k for k in here if k.endswith("sha256")} == {"source_sha256", "original_source_sha256",
                                                          "controller_module_sha256"}
    res = C.build_entry([run(m, None, None, scripted=True)], entry_type="scripted-reference", method="GraspDriver",
                        policy_type="scripted", checkpoint_selection_rule="n/a", root=str(root))
    e, w, errs = codes(res, root)
    assert not e and "W-CONTROLLER" not in w, errs
    for key in ("source_sha256", "original_source_sha256", "controller_module_sha256"):
        bad = _mut(res, lambda r: r["entry"]["controller"].update({key: "0" * 64}))
        _, w2 = V.validate(bad, root=str(root))
        assert any(c == "W-CONTROLLER" and key in msg for c, msg in w2), w2


def test_grasp_excuse_zone_is_the_object_only():
    torch = pytest.importorskip("torch")
    obj = types.SimpleNamespace(data=types.SimpleNamespace(root_pos_w=torch.tensor([[0.5, 0.1, 0.625]] * 3)))
    u = types.SimpleNamespace(scene={"object": obj}, command_manager=None)
    plug = P.__new__(P)
    plug.u, plug.obj = u, obj
    mid = torch.tensor([[0.52, 0.1, 0.62], [0.5, 0.2, 0.62], [0.5, 0.13, 0.62]])
    assert plug.finger_excuse(F.TH, mid).tolist() == [True, False, True]


def test_grasp_crosscheck_sensors_are_pickplaces_declared_ones():
    """The Grasp scene declares no finger-contact sensors; the benchmark adds them (GraspPlugin.add_crosscheck_sensors,
    called by sim.make_env_cfg with the safety recorder only) exactly as PickPlace's env cfg declares its own, and
    never overwrites a scene's sensor. PickPlace and Reach add nothing."""
    pytest.importorskip("torch")
    try:
        from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as PPC
    except ImportError as e:                          # needs Isaac Lab's python modules (not the simulator)
        pytest.skip(f"the PickPlace env cfg is not importable: {e}")
    P = C.plugin("Grasp")
    assert P.crosscheck_sensors == C.plugin("PickPlace").crosscheck_sensors
    pp = PPC.HSRPickPlaceEnvCfg()
    cfg = types.SimpleNamespace(scene=types.SimpleNamespace())
    assert P.add_crosscheck_sensors(cfg) == list(P.crosscheck_sensors)
    for nm in P.crosscheck_sensors:
        assert getattr(cfg.scene, nm).to_dict() == getattr(pp.scene, nm).to_dict(), nm
    assert P.add_crosscheck_sensors(cfg) == []                     # present: left alone
    assert C.plugin("PickPlace").add_crosscheck_sensors(pp) == [] and C.plugin("Reach").add_crosscheck_sensors(pp) == []


def test_scripted_grasp_on_reset_gives_the_reset_envs_a_fresh_driver_state():
    """on_reset (the mirror's one benchmark adaptation) against its reference, validate_task's fresh GraspDriver after
    env.reset(): the reset envs get the real ScriptedPickPlace.reset_all state and goal = the object's pose as the
    engine holds it; every other env keeps its state and goal bitwise, and constructor state (q_ready, an expanded
    (n, 5) tensor; the limits; gp_palm) is unchanged. No Isaac: the controller is built around a stub robot."""
    torch = pytest.importorskip("torch")
    try:
        from hsrlab.validation import scripted_pickplace as SP
    except ImportError as e:                          # needs Isaac Lab's python modules (not the simulator)
        pytest.skip(f"hsrlab.validation.scripted_pickplace not importable: {e}")
    import warnings

    n, dev = 4, "cpu"
    g = torch.Generator().manual_seed(0)
    jp = torch.rand(n, 12, generator=g)
    robot = types.SimpleNamespace(data=types.SimpleNamespace(joint_pos=types.SimpleNamespace(torch=jp)))
    c = object.__new__(SP.ScriptedPickPlace)
    c.n, c.dev, c.robot, c.joint_ids, c.use_gates = n, dev, robot, [2, 4, 5, 7, 8], False
    lim = torch.stack([-torch.ones(n, 5), torch.ones(n, 5)], -1)
    c.lo, c.hi = lim[..., 0], lim[..., 1]
    c.q_ready = torch.tensor(SP.Q_READY, device=dev).expand(n, 5)       # as ScriptedPickPlace.__init__ builds it
    c.gp_palm = torch.tensor(SP.GRASP_POINT_PALM, device=dev)[:, None]
    c.reset_all()
    for k, v in vars(c).items():                       # mid-episode: every per-env tensor away from its reset value
        if isinstance(v, torch.Tensor) and v.shape[:1] == (n,) and k not in ("q_ready", "lo", "hi"):
            setattr(c, k, (v + torch.randint(1, 5, v.shape, generator=g).to(v.dtype)) if v.dtype != torch.bool
                    else ~v)
    jp += 0.5                                           # the reset state the controller re-reads
    tr = torch.rand(n, 7, generator=g)
    view = types.SimpleNamespace(get_transforms=lambda: tr)
    pol = object.__new__(FAM.GraspScriptedPolicy)
    pol.base = types.SimpleNamespace(num_envs=n, device=dev)
    pol.obj, pol.ctrl = types.SimpleNamespace(root_physx_view=view), c
    pol.goal = torch.rand(n, 3, generator=g)
    before, goal0 = copy.deepcopy(vars(c)), pol.goal.clone()
    fresh = copy.deepcopy(c)
    fresh.reset_all()                                   # the reference: a fresh driver's controller state
    ids = [1, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)    # the known index_put_-on-expanded-tensor deprecation (q_ready)
        pol.on_reset(ids)
    keep = [i for i in range(n) if i not in ids]
    for k, v0 in before.items():
        if not isinstance(v0, torch.Tensor):
            continue
        v = getattr(c, k)
        if v0.shape[:1] == (n,) and k in vars(fresh) and not torch.equal(getattr(fresh, k), v0):
            assert torch.equal(v[ids], getattr(fresh, k)[ids]), k            # reset envs: fresh state
            assert torch.equal(v[keep], v0[keep]), k                         # other envs: untouched
        else:
            assert torch.equal(v, v0), k                                     # constructor state: unchanged
    assert {k for k, v in before.items() if isinstance(v, torch.Tensor) and not torch.equal(getattr(c, k), v)} == \
        {"q_cmd", "phase", "t_phase", "anchor", "grip_offset", "phase_reached", "e_yaw_prev", "yaw_ref", "pos_err"}
    assert torch.equal(pol.goal[ids], tr[ids, :3]) and torch.equal(pol.goal[keep], goal0[keep])
