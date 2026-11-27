# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Engineering checks of the Isaac-free MuJoCo HSR-B arm model. Not a result.

- the package imports no Isaac / omni / pxr, and nothing in ``source/hsrlab`` imports it;
- the MJCF rebuilds to the committed sha256 record; its DOFs, joint limits and masses match the URDF;
- the reference parameter sets equal the released card (``configs/robot/hsrb_calibrated_arm_v1.yaml``);
- the command path is the HSRLab source itself (byte-identical to git HEAD, never copied);
- the replay follows the Isaac replay's reference rule and output grid, is deterministic, enforces the velocity
  ceiling, and its output scores identically through the release test's own scorer.

Needs ``mujoco`` (3.8.0, in the Isaac env) and the local generated URDF; otherwise skipped.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = ROOT / "source" / "hsrlab_mujoco" / "hsrlab_mujoco"
sys.path.insert(0, str(PKG.parent))

mujoco = pytest.importorskip("mujoco")
if not hasattr(mujoco, "MjModel"):          # no real MuJoCo: "mujoco" resolved to this tests/mujoco/ directory
    pytest.skip("MuJoCo is not installed in this interpreter (use the Isaac env python)", allow_module_level=True)

from hsrlab_mujoco import ARM_JOINTS, TORSO_JOINT  # noqa: E402
from hsrlab_mujoco import build_model as B  # noqa: E402
from hsrlab_mujoco import cases as C  # noqa: E402
from hsrlab_mujoco import command_path as CP  # noqa: E402
from hsrlab_mujoco import plant as P  # noqa: E402
from hsrlab_mujoco import replay as RP  # noqa: E402

URDF = pathlib.Path(B.URDF_DEFAULT)
needs_urdf = pytest.mark.skipif(not URDF.is_file(), reason="no local generated HSR-B URDF")
FORBIDDEN = ("isaaclab", "isaacsim", "omni", "pxr", "isaaclab_tasks", "isaaclab_physx")
HELD = {"arm_lift_joint": 0.30, "arm_flex_joint": 0.0, "arm_roll_joint": 0.0, "wrist_flex_joint": -1.57,
        "wrist_roll_joint": 0.0}


def _ramp_case(joint, q0, v, T, tid="SYN-T-up-r1"):
    rt = np.arange(-1.0, T + 3.0, 0.01)
    rq = q0 + np.clip(rt, 0, T) * v
    held = dict(HELD)
    held.pop(joint)
    return {"id": tid, "q_start": q0, "held": held, "t_end": T + 3.0, "ref_t": rt.tolist(), "ref_q": rq.tolist()}


# --- isolation ---------------------------------------------------------------------------------------------

def test_package_imports_no_isaac():
    for f in PKG.rglob("*.py"):
        tree = ast.parse(f.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                assert n.split(".")[0] not in FORBIDDEN, (f, n)


def test_import_in_fresh_process_loads_no_isaac():
    code = ("import sys; sys.path.insert(0, %r); import hsrlab_mujoco.replay, hsrlab_mujoco.cases, "
            "hsrlab_mujoco.command_path as cp; cp.jtc(); cp.semantics(); "
            "bad=[m for m in sys.modules if m.split('.')[0] in %r]; print(bad); assert not bad" % (str(PKG.parent),
                                                                                                FORBIDDEN))
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=ROOT)


def test_nothing_in_hsrlab_imports_this_package():
    for f in (ROOT / "source" / "hsrlab").rglob("*.py"):
        assert "hsrlab_mujoco" not in f.read_text(errors="ignore"), f


def test_no_toyota_derived_file_is_tracked():
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files", "source/hsrlab_mujoco", "experiments/real_sim"],
                             check=True, capture_output=True, text=True).stdout.split()
    bad = [t for t in tracked if "mujoco" in t and ("/generated/" in t or t.endswith((".xml", ".stl", ".dae", ".obj",
                                                                                       ".msh", ".urdf")))]
    assert not bad, bad


# --- model ---------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mjcf():
    if not URDF.is_file():
        pytest.skip("no local generated HSR-B URDF")
    return B.ensure_built()


@needs_urdf
def test_build_reproduces_the_committed_record(tmp_path):
    rec = B.load_record()
    got = B.build(str(URDF), out_dir=str(tmp_path))
    for k in ("urdf_sha256", "mjcf_sha256", "mujoco_version", "nq", "nu"):
        assert got[k] == rec[k], k
    assert mujoco.__version__ == "3.8.0"


@needs_urdf
def test_dofs_and_limits_match_the_urdf(mjcf):
    m = mujoco.MjModel.from_xml_path(mjcf)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    assert tuple(names) == B.DOF_JOINTS
    urdf = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
    for i, n in enumerate(names):
        lim = urdf[n].find("limit")
        assert m.jnt_limited[i]
        assert np.allclose(m.jnt_range[i], [float(lim.get("lower")), float(lim.get("upper"))], atol=1e-9), n
        ax = np.array([float(v) for v in urdf[n].find("axis").get("xyz").split()])
        assert abs(abs(float(np.dot(m.jnt_axis[i], ax))) - 1.0) < 1e-9, n
        assert m.dof_damping[m.jnt_dofadr[i]] == 0 and m.dof_frictionloss[m.jnt_dofadr[i]] == 0
        assert m.dof_armature[m.jnt_dofadr[i]] == 0


@needs_urdf
def test_mass_matches_the_urdf(mjcf):
    m = mujoco.MjModel.from_xml_path(mjcf)
    links = ET.parse(URDF).getroot().findall("link")
    total = sum(float(l.find("inertial/mass").get("value")) for l in links if l.find("inertial") is not None)
    assert abs(float(sum(m.body_mass)) - total) < 1e-4
    for l in links:
        if l.find("inertial") is None:
            continue
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, l.get("name"))
        assert b >= 0, l.get("name")
        assert abs(m.body_mass[b] - float(l.find("inertial/mass").get("value"))) < 1e-5, l.get("name")


def test_welded_home_is_the_isaac_home():
    text = (ROOT / "source" / "hsrlab" / "hsrlab" / "robots" / "hsr.py").read_text()
    assert float(re.search(r"^GRIPPER_OPEN_MOTOR = ([-0-9.e]+)", text, re.M).group(1)) == B.GRIPPER_MOTOR_HOME
    rec = B.load_record()["welded"]
    assert rec["hand_motor_joint"]["home"] == pytest.approx(1.10)
    assert rec["hand_l_distal_joint"]["home"] == pytest.approx(-1.187)
    for n, v in rec.items():
        if not n.startswith("hand_"):
            assert v["home"] == 0.0, n
    for n in ("hand_l_spring_proximal_joint", "hand_r_spring_proximal_joint"):
        assert rec[n]["home"] == 0.0
    eff = re.search(r"_ARM_EFFORT = \{(.*?)\}", text, re.S).group(1)
    for j in ARM_JOINTS:
        assert float(re.search(rf'"{j}": ([0-9.e]+)', eff).group(1)) == B.EFFORT_LIMIT[j]


# --- parameters vs the released card --------------------------------------------------------------------------

def test_isaac_copy_equals_the_released_card():
    yaml = pytest.importorskip("yaml")
    card = yaml.safe_load((ROOT / "configs" / "robot" / "hsrb_calibrated_arm_v1.yaml").read_text())["joints"]
    pl = P.isaac_copy()
    phys = P.physical_v1_1()
    for j in ARM_JOINTS:
        d = pl.drives[j]
        assert (d.kp, d.kv, d.vmax, d.delay) == (card[j]["stiffness"], card[j]["damping"],
                                                 card[j]["velocity_limit_sim"], card[j]["servo_delay_s"]), j
        assert d.armature == 0 and d.frictionloss == 0
        assert phys.drives[j].vmax == card[j]["vendor_velocity_limit"]
        assert phys.drives[j].kp == card[j]["stiffness"] and phys.drives[j].delay == 0.0
    assert pl.drives[TORSO_JOINT] == P.TORSO_DRIVE


@needs_urdf
def test_card_vendor_limits_equal_the_urdf():
    yaml = pytest.importorskip("yaml")
    card = yaml.safe_load((ROOT / "configs" / "robot" / "hsrb_calibrated_arm_v1.yaml").read_text())["joints"]
    urdf = {j.get("name"): j for j in ET.parse(URDF).getroot().findall("joint")}
    for j in ARM_JOINTS:
        assert float(urdf[j].find("limit").get("velocity")) == card[j]["vendor_velocity_limit"], j


def test_load_model_writes_the_plant(mjcf):
    pl = P.isaac_copy()
    m, idx = P.load_model(pl, mjcf)
    for j, jd in pl.drives.items():
        a = idx[j]["aid"]
        assert m.actuator_gainprm[a, 0] == jd.kp
        assert tuple(m.actuator_biasprm[a, :3]) == (0.0, -jd.kp, -jd.kv)
    assert m.opt.timestep == P.TIMESTEP == 1.0 / 4800.0
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST


# --- command path ---------------------------------------------------------------------------------------------

def test_command_path_is_the_hsrlab_source_byte_identical():
    for key, rel in CP.SOURCES.items():
        assert rel.startswith(os.path.join("source", "hsrlab", "hsrlab")), rel
        head = subprocess.run(["git", "-C", str(ROOT), "show", f"HEAD:{rel}"], check=True, capture_output=True).stdout
        assert (ROOT / rel).read_bytes() == head, rel
        mod = getattr(CP, key)() if key != "jtc_batched" or importlib.util.find_spec("torch") else None
        if mod is not None:
            assert pathlib.Path(mod.__file__).resolve() == (ROOT / rel).resolve()
    for f in PKG.rglob("*.py"):
        assert "def _interp(" not in f.read_text() and "class BatchedJTC" not in f.read_text(), f


# --- replay -----------------------------------------------------------------------------------------------------

def test_reference_rule_and_grid_match_the_isaac_replay():
    c = _ramp_case("arm_roll_joint", 0.0, 0.4, 1.0)
    dt, prehold = 1.0 / 120.0, 1.0
    for delay in (0.0, 1 / 120, 0.0137):
        n_run = int(round((prehold + c["t_end"]) / dt)) + 1
        tapply = np.arange(n_run) * dt - prehold
        rt, rq = np.array(c["ref_t"]), np.array(c["ref_q"])
        idx = np.searchsorted(rt, tapply - delay + 1e-9, side="right") - 1
        isaac = np.where(idx >= 0, rq[np.clip(idx, 0, None)], c["q_start"])
        assert np.array_equal(RP.reference_on_grid(c, tapply, delay), isaac)
    tgrid, n = RP.output_grid(c["t_end"])
    assert n == int(round((1.0 + c["t_end"]) / dt)) + 1
    assert np.allclose(tgrid, (np.arange(n) + 1) * dt - 1.0)


@needs_urdf
@pytest.mark.parametrize("joint,q0,v", [("arm_lift_joint", 0.30, 0.10), ("arm_roll_joint", 0.0, 0.40),
                                        ("arm_flex_joint", -0.60, 0.30), ("wrist_flex_joint", -1.10, 0.30)])
def test_smoke_replay_tracks_and_is_deterministic(mjcf, joint, q0, v):
    held = dict(HELD)
    if joint == "arm_flex_joint":
        held.update(arm_lift_joint=0.45, arm_roll_joint=-1.57)
    c = _ramp_case(joint, q0, v, 1.0)
    c["held"].update({k: held[k] for k in c["held"]})
    a = RP.replay([c], joint, P.isaac_copy(), mjcf)
    b = RP.replay([c], joint, P.isaac_copy(), mjcf)
    assert RP.result_sha256(a) == RP.result_sha256(b)
    q = a["Q"][:, 0]
    assert np.all(np.isfinite(q)) and np.all(np.isfinite(a["V"]))
    rel = q - q[np.searchsorted(a["t"], 0.0)]
    assert abs(rel[-1] - v * 1.0) < 0.02 * abs(v)                       # reaches the ramp end (relative to t = 0)
    assert np.max(np.abs(a["V"][:, 0])) <= P.isaac_copy().drives[joint].vmax + 1e-9


@needs_urdf
def test_velocity_ceiling_is_enforced(mjcf):
    c = _ramp_case("arm_roll_joint", 0.0, 3.0, 0.3)                        # 3 rad/s reference, ceiling 1.0
    r = RP.replay([c], "arm_roll_joint", P.isaac_copy(), mjcf)
    vmax = P.isaac_copy().drives["arm_roll_joint"].vmax
    assert np.max(np.abs(r["V"])) <= vmax + 1e-9
    assert np.max(np.abs(r["V"])) > 0.99 * vmax


_DEV_ONLY = pytest.mark.skipif(not (ROOT / "scripts" / "release" / "build_trace_bundle.py").exists(),
                               reason="needs the trace-bundle tooling of the development repository (not released)")


@needs_urdf
@_DEV_ONLY
def test_output_scores_identically_through_the_release_scorer(mjcf, tmp_path):
    spec = importlib.util.spec_from_file_location("trc_for_mujoco", ROOT / "tests" / "calibration" /
                                                  "test_release_calarm.py")
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    c = _ramp_case("arm_roll_joint", 0.0, 0.25, 1.4, tid="R2-T-up-r1")
    t = np.arange(-1.0, c["t_end"], 0.01)
    q = np.interp(t, np.array(c["ref_t"]) + 0.02, c["ref_q"])
    c["real"] = {"id": "R2-T-up-r1", "profile": "R2", "mode": "T", "direction": "up", "kind": "ramp", "v": 0.25,
                 "T_ramp": 1.4, "knots": [[0, 0.0], [1.4, 0.35]], "hold": 3.0, "t": t.tolist(), "t_hdr": t.tolist(),
                 "q": q.tolist(), "qd": np.gradient(q, t).tolist(), "t_return": None, "outcome": "done"}
    doc = {"joint": "arm_roll_joint", "metric_kw": {"settle_band": 0.005, "onset_min": 0.001}, "cases": [c]}
    r = RP.replay([c], "arm_roll_joint", P.isaac_copy(), mjcf)
    p = RP.save_npz(r, str(tmp_path / "x.npz"))
    (a,) = T.score(p, doc)
    (b,) = C.score(r, doc)
    assert a["traj_rmse"] == b["traj_rmse"] and np.isfinite(a["traj_rmse"])


@_DEV_ONLY
def test_published_values_and_split_sizes_are_the_studies():
    assert C.published_heldout("arm_lift_joint") == 0.051455e-3
    assert C.published_heldout("arm_roll_joint") == 0.000354
    assert C.published_heldout("arm_flex_joint") == 0.000552
    assert C.published_heldout("wrist_flex_joint") == 0.000357
    assert C.HELDOUT_N == {"arm_lift_joint": 62, "arm_roll_joint": 62, "arm_flex_joint": 66, "wrist_flex_joint": 66}
    golden = json.loads((ROOT / "tests" / "calibration" / "release_calarm_golden.json").read_text())
    assert set(C.recorded_bundle_sha256()) == set(golden["_recorded"]["bundle_replay_sha256"])


@needs_urdf
def test_mjcf_equals_mujocos_own_urdf_import(mjcf):
    """The hand-written full-precision MJCF = MuJoCo's own in-memory import of the same preprocessed URDF: body
    positions, joint-space mass matrix and gravity torques at random configurations (machine precision)."""
    pre, _ = B.preprocess_urdf(URDF.read_text())
    ref = mujoco.MjModel.from_xml_string(pre)
    mine = mujoco.MjModel.from_xml_path(mjcf)
    rng = np.random.default_rng(0)

    def state(m, q):
        d = mujoco.MjData(m)
        for n, v in q.items():
            d.qpos[m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)]] = v
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, M, d.qM)
        o = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in B.DOF_JOINTS]
        xp = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): d.xpos[b].copy() for b in range(1, m.nbody)}
        return M[np.ix_(o, o)], d.qfrc_bias[o].copy(), xp

    for _ in range(5):
        q = {n: rng.uniform(*mine.jnt_range[mujoco.mj_name2id(mine, mujoco.mjtObj.mjOBJ_JOINT, n)])
             for n in B.DOF_JOINTS}
        M1, g1, x1 = state(ref, q)
        M2, g2, x2 = state(mine, q)
        assert set(x1) == set(x2)
        assert max(np.max(np.abs(x1[k] - x2[k])) for k in x1) < 1e-12
        assert np.max(np.abs(M1 - M2)) <= 1e-12 * np.max(np.abs(M1))
        assert np.max(np.abs(g1 - g2)) <= 1e-12 * np.max(np.abs(g1))
