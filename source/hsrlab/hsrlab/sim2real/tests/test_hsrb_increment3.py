# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for deployment increment 3 (design review): the G8 C1 scripted reference outside Isaac
(:mod:`hsrb_scripted_reach`), the Navigation base path (:mod:`hsrb_base`) and the PickPlace fixed-pose object source
(:mod:`hsrb_scene`). No ROS, no robot, no simulator; everything runs from a plain checkout.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")

_SIM2REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO = os.path.abspath(os.path.join(_SIM2REAL, "..", "..", "..", ".."))
if _SIM2REAL not in sys.path:
    sys.path.insert(0, _SIM2REAL)

import hsrb_base as B  # noqa: E402
import hsrb_jtc as JTC  # noqa: E402
import hsrb_reach as R  # noqa: E402
import hsrb_scene as SC  # noqa: E402
import safety  # noqa: E402

@pytest.fixture(autouse=True, scope="module")
def isolate_sys_modules():
    """The Isaac-free imports install a synthetic ``hsrlab`` package entry (and, for C1, ``isaaclab`` stand-ins) in
    ``sys.modules``. Restore every ``hsrlab*`` / ``isaaclab*`` entry after this module so no other test sees them."""
    keys = lambda: {k for k in sys.modules if k.split(".")[0] in ("hsrlab", "isaaclab")}  # noqa: E731
    before = {k: sys.modules[k] for k in keys()}
    yield
    for k in keys() - set(before):
        del sys.modules[k]
    sys.modules.update(before)


FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "g8_c1_ep11_head.json")
FAR = lambda q: torch.full((q.shape[0],), 10.0, dtype=q.dtype)  # noqa: E731
GOOD_ENV = {"ROS_DOMAIN_ID": "01", "CYCLONEDDS_URI": "x", "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}

import functools  # noqa: E402
import importlib.util  # noqa: E402
import subprocess  # noqa: E402

ISAAC_PRESENT = ("isaaclab" in sys.modules and not getattr(sys.modules["isaaclab"], "_hsrlab_shim", False)) or \
    ("isaaclab" not in sys.modules and importlib.util.find_spec("isaaclab") is not None)
"""The shim-based C1 port refuses alongside a real Isaac Lab (by design). Its tests then run in an Isaac-free child
interpreter instead (:func:`isaac_free`); every other test in this module runs in-process either way."""

ISAAC_FREE_PYTHON = os.environ.get("HSRLAB_ISAAC_FREE_PYTHON", "/usr/bin/python3")

if not ISAAC_PRESENT:
    import hsrb_scripted_reach as SR  # noqa: E402
else:
    SR = None


def isaac_free(fn):
    """Run the test in-process on an Isaac-free interpreter; with Isaac Lab present, run THE SAME test in an
    Isaac-free child (clean environment, no PYTHONPATH) and fail unless it ran and passed there."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if not ISAAC_PRESENT:
            return fn(*args, **kwargs)
        # through the collector in tests/: collecting the in-package file would import the Isaac-bound hsrlab package
        node = os.path.join(_REPO, "tests", "test_sim2real_hsrb_increment3.py") + f"::{fn.__name__}"
        env = {"PATH": "/usr/bin:/bin", "HOME": os.environ.get("HOME", "/tmp"), "PYTHONDONTWRITEBYTECODE": "1",
               "LANG": "C.UTF-8"}
        r = subprocess.run([ISAAC_FREE_PYTHON, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rA", node],
                           cwd=_REPO, env=env, capture_output=True, text=True, timeout=600)
        out = r.stdout + r.stderr
        assert r.returncode == 0 and "1 passed" in out and "skipped" not in out, \
            f"Isaac-free child run of {fn.__name__} did not pass (rc {r.returncode}):\n{out[-3000:]}"

    return wrapper


# ---------------------------------------------------------------------------------------------------------------
# R12: C1 outside Isaac
# ---------------------------------------------------------------------------------------------------------------

C1_TOL_ACTION = 1e-3    # normalized action units (observed 5.9e-4: CPU vs the sim's GPU float32)
C1_TOL_QCMD = 5e-4      # rad / m (observed 1.9e-4)


@isaac_free
def test_c1_port_reproduces_the_recorded_slice():
    fx = json.load(open(FIX))
    path = R.BIncFSTActionPath(fx["cmd0"], None, squash=False, clearance=FAR)
    c1 = SR.ScriptedReachC1(path, fx["q0"], fx["goal"])
    ea = eq = 0.0
    for t in range(len(fx["a"])):
        a = c1.step(fx["q0"] if t == 0 else fx["q"][t - 1])
        r = path.step(a)
        ea = max(ea, max(abs(x - y) for x, y in zip(a, fx["a"][t])))
        eq = max(eq, max(abs(x - y) for x, y in zip(r["q_cmd"], fx["q_cmd"][t])))
    assert ea <= C1_TOL_ACTION and eq <= C1_TOL_QCMD, (ea, eq)
    d = c1.describe()
    assert d["phases_reached"] == ["move", "correct", "hold"] and d["clearance_violations"] == 0


@isaac_free
def test_c1_plant_model_is_the_committed_v3_dev_model():
    P = SR.plant_model()
    # The expected name comes from its owner, the candidate lineage record (only profiles/ may spell it).
    lineage = R._load_by_path("hsrlab_cand_lineage_t3", "source/hsrlab/hsrlab/profiles/candidates/lineage.py")
    assert P["profile"] == lineage.V3
    assert P["damping"] == {"arm_lift_joint": 900.0, "arm_flex_joint": 640.0, "arm_roll_joint": 30.0,
                            "wrist_flex_joint": 18.75, "wrist_roll_joint": 700.0}
    assert P["velocity_limit"]["wrist_roll_joint"] == 1.5 and P["velocity_limit"]["arm_lift_joint"] == 0.15
    torso = next(n for n in ast.walk(R._tree("source/hsrlab/hsrlab/robots/hsr.py"))
                 if isinstance(n, ast.keyword) and n.arg == "stiffness" and isinstance(n.value, ast.Constant)
                 and n.value.value == SR.TORSO_GAINS["stiffness"])
    assert torso is not None


@isaac_free
def test_shims_refuse_alongside_real_isaaclab(monkeypatch):
    real = types.ModuleType("isaaclab")
    monkeypatch.setitem(sys.modules, "isaaclab", real)
    with pytest.raises(JTC.Refused, match="real Isaac Lab"):
        SR.install_shims()


@isaac_free
def test_math_shim_refuses_non_identity_quaternions():
    SR.install_shims()
    m = sys.modules["isaaclab.utils.math"]
    assert torch.equal(m.quat_apply(torch.tensor([[0.0, 0.0, 0.0, 1.0]]), torch.tensor([[1.0, 2.0, 3.0]])),
                       torch.tensor([[1.0, 2.0, 3.0]]))
    with pytest.raises(JTC.Refused):
        m.matrix_from_quat(torch.tensor([[0.0, 0.0, 0.7071, 0.7071]]))


# ---------------------------------------------------------------------------------------------------------------
# Navigation: observation adapters == the frozen definitions
# ---------------------------------------------------------------------------------------------------------------


def _frozen_nav():
    rel = "source/hsrlab/hsrlab/mdp/navigation.py"
    t = R._tree(rel)
    nodes = [R._find(t.body, ast.FunctionDef, n) for n in ("_wrap", "_base_frame", "goal_in_base_frame",
                                                           "obstacles_in_base_frame")]
    return R._exec_defs(rel, nodes, {"torch": torch, "ManagerBasedRLEnv": object, "math": math})


def _fake_nav_env(pose, goal, obstacles):
    class Term:
        goal_e = torch.tensor([goal], dtype=torch.float64)

        def base_pose_e(self):
            return torch.tensor([pose], dtype=torch.float64)

    env = types.SimpleNamespace(command_manager=types.SimpleNamespace(get_term=lambda n: Term()))
    return env, torch.tensor([obstacles], dtype=torch.float64)


@pytest.mark.parametrize("pose,goal", [((0.0, 0.0, 0.0), (2.0, 1.0, 0.5)), ((1.0, -0.5, 2.9), (-1.0, 2.0, -3.0)),
                                       ((0.3, 0.2, -1.2), (0.3, 0.2, 1.9))])
def test_goal_in_base_frame_equals_the_frozen_term(pose, goal):
    F = _frozen_nav()
    env, _ = _fake_nav_env(pose, goal, [[0, 0]] * 3)
    want = F["goal_in_base_frame"](env)[0].tolist()
    assert B.goal_in_base_frame(pose, goal) == pytest.approx(want, abs=1e-12)


def test_obstacles_in_base_frame_equals_the_frozen_term(monkeypatch):
    F = _frozen_nav()
    pose, obs_e = (0.4, -0.2, 0.7), [[2.0, 1.0], [0.9, -0.4], [-1.5, 0.5]]
    env, obs = _fake_nav_env(pose, (0, 0, 0), obs_e)
    F["obstacle_positions_e"] = lambda env_: obs
    F["obstacles_in_base_frame"].__globals__["obstacle_positions_e"] = lambda env_: obs
    want = F["obstacles_in_base_frame"](env)[0].tolist()
    c, s = math.cos(pose[2]), math.sin(pose[2])
    centres_b = [(c * (x - pose[0]) + s * (y - pose[1]), -s * (x - pose[0]) + c * (y - pose[1])) for x, y in obs_e]
    assert B.obstacles_in_base_frame(centres_b) == pytest.approx(want, abs=1e-12)


def _raycast(centres, n=721, a0=-2.1, a1=2.1, half=B.OBSTACLE_HALF_SIZE, rmax=60.0):
    lx, ly = B.LASER_XY_IN_BASE
    inc = (a1 - a0) / (n - 1)
    out = []
    for i in range(n):
        a = a0 + i * inc
        dx, dy = math.cos(a), math.sin(a)
        best = float("inf")
        for cx, cy in centres:
            t0, t1 = -float("inf"), float("inf")
            ok = True
            for o, d, lo, hi in ((lx, dx, cx - half, cx + half), (ly, dy, cy - half, cy + half)):
                if abs(d) < 1e-12:
                    if not (lo <= o <= hi):
                        ok = False
                    continue
                ta, tb = sorted(((lo - o) / d, (hi - o) / d))
                t0, t1 = max(t0, ta), min(t1, tb)
            if ok and t0 <= t1 and t0 > 0:
                best = min(best, t0)
        out.append(best if best < rmax else float("inf"))
    return out, a0, inc


def test_scan_obstacle_estimate_recovers_cuboid_centres():
    truth = [(1.6, 0.9), (2.2, -1.2), (1.2, 0.0)]          # mutually visible from the laser
    ranges, a0, inc = _raycast(truth)
    pts = B.scan_points_base(ranges, a0, inc, 0.05, 60.0)
    est = B.estimate_obstacle_centres(pts)
    assert len(est) == 3
    for t in truth:
        assert min(math.hypot(t[0] - e[0], t[1] - e[1]) for e in est) <= 0.08
    flat = B.obstacles_in_base_frame(est)
    norms = [math.hypot(flat[2 * i], flat[2 * i + 1]) for i in range(3)]
    assert norms == sorted(norms)


def test_occluded_obstacle_is_not_invented():
    """(2.4, -0.9) lies behind (1.0, -0.2) from the laser: it returns nothing, so the observation refuses."""
    ranges, a0, inc = _raycast([(1.6, 0.4), (2.4, -0.9), (1.0, -0.2)])
    est = B.estimate_obstacle_centres(B.scan_points_base(ranges, a0, inc, 0.05, 60.0))
    assert len(est) == 2
    with pytest.raises(JTC.Refused, match="not padding"):
        B.obstacles_in_base_frame(est)


def test_scan_with_too_few_obstacles_refuses():
    ranges, a0, inc = _raycast([(1.5, 0.0)])
    est = B.estimate_obstacle_centres(B.scan_points_base(ranges, a0, inc, 0.05, 60.0))
    with pytest.raises(JTC.Refused, match="not padding"):
        B.obstacles_in_base_frame(est)


# ---------------------------------------------------------------------------------------------------------------
# Navigation: base commander
# ---------------------------------------------------------------------------------------------------------------


class Clock:
    def __init__(self, t=10.0):
        self.t = t

    def __call__(self):
        return self.t


def _base(tmp_path, clock=None, **kw):
    rc = B.BaseRunConfig.from_dict({"task_id": "HSR-Navigation-Test", "robot": "hsrb", "control_hz": 20.0,
                                    "ros_domain_id": 1, "rmw_implementation": "rmw_cyclonedds_cpp",
                                    "policy_sha256": "a" * 64, **kw.pop("cfg", {})})
    return B.HsrbBaseCommander(rc, JTC.CommandLog(str(tmp_path / "base.jsonl")), clock=clock or Clock(), **kw)


def _urdf(limits):
    joints = "".join(f'<joint name="{j}" type="revolute"><limit lower="{lo}" upper="{hi}" velocity="1"/></joint>'
                     for j, (lo, hi) in limits.items())
    return f'<robot name="hsrb">{joints}</robot>'


HSRB_URDF = _urdf(safety.HSRB_JOINT_LIMITS)
HSRC_URDF = _urdf({j: safety.HSR_C_JOINT_LIMITS[j] for j in safety.HSRB_JOINT_LIMITS})


def _ready(cmd, c, urdf=HSRB_URDF):
    """Preflight after a full foreign-command listening window, as the arm path requires."""
    cmd.runstop.on_runstop(False)
    cmd.on_state(c.t)
    return cmd.preflight(GOOD_ENV, urdf, c.t - JTC.FOREIGN_WINDOW_S)


def test_base_scaling_trial_clamp_and_logged_hits(tmp_path):
    c = Clock()
    cmd = _base(tmp_path, c)
    assert _ready(cmd, c) == []
    r = cmd.step([0.5, -0.5, 0.25])                       # 0.15, -0.15, 0.15: inside the trial envelope
    assert r["twist"] == pytest.approx([0.15, -0.15, 0.15]) and r["clamp_hits"] == []
    r = cmd.step([1.0, 1.0, -1.0])                        # 0.3, 0.3, -0.6 -> 0.2, 0.2, -0.3
    assert r["twist"] == pytest.approx(list(safety.clamp_base_velocity(0.3, 0.3, -0.6)))
    assert r["clamp_hits"] == ["vx", "vy", "wz"] and not r["published"]


@pytest.mark.parametrize("event,expect", [("runstop", "runstop"), ("bumper", "bumper"), ("stale", "stale"),
                                          ("nan", "non-finite")])
def test_base_blocking_gives_the_zero_twist(tmp_path, event, expect):
    c = Clock()
    cmd = _base(tmp_path, c)
    _ready(cmd, c)
    a = [0.5, 0.0, 0.0]
    if event == "runstop":
        cmd.runstop.on_runstop(True)
    elif event == "bumper":
        cmd.bumper.on_bumper("/base_f_bumper_sensor", True)
    elif event == "stale":
        c.t += 1.0
    else:
        a = [math.nan, 0, 0]
    r = cmd.step(a)
    assert r["kind"] == "safe_stop" and r["twist"] == list(safety.SAFE_STOP_BASE_VELOCITY)
    assert any(expect in x for x in r["reasons"])


def test_base_execute_refused_and_dry_run_creates_no_publisher(tmp_path):
    with pytest.raises(JTC.Refused, match="approval record"):
        _base(tmp_path, execute=True)
    cmd = _base(tmp_path)
    node = types.SimpleNamespace(subs=[], pubs=[])
    node.create_subscription = lambda typ, topic, cb, d: node.subs.append(topic)
    node.create_publisher = lambda typ, topic, d: node.pubs.append(topic)
    msgs = types.SimpleNamespace(Bool=object, Odometry=object, Twist=object, String=object)
    _, pub, _ = B.wire_ros(cmd, types.SimpleNamespace(create_node=lambda n: node), msgs)
    assert pub is None and node.pubs == []
    assert set(node.subs) == {JTC.RUNSTOP_TOPIC, *JTC.BUMPER_TOPICS, B.ODOM_TOPIC, B.CMD_VEL_TOPIC,
                              JTC.DESCRIPTION_TOPIC}
    with pytest.raises(JTC.Refused):
        cmd.attach_publisher(lambda tw: None)


def test_base_run_config_refusals():
    base = {"task_id": "t", "robot": "hsrb", "control_hz": 20.0, "ros_domain_id": 1,
            "rmw_implementation": "rmw_cyclonedds_cpp", "policy_sha256": "a" * 64}
    for bad, m in (({"robot": "hsrc"}, "robot"), ({"control_hz": 200.0}, "control_hz")):
        with pytest.raises(JTC.Refused, match=m):
            B.BaseRunConfig.from_dict(dict(base, **bad))
    with pytest.raises(JTC.Refused, match="missing"):
        B.BaseRunConfig.from_dict({k: v for k, v in base.items() if k != "ros_domain_id"})


# ---- design review: foreign-command monitor and robot identity on the base path (mirrors the arm) ---------
def test_base_identity_mismatch_refuses(tmp_path):
    c = Clock()
    assert _ready(_base(tmp_path, c), c) == []
    reasons = _ready(_base(tmp_path, c), c, urdf=HSRC_URDF)
    assert any("robot identity" in r and "HSR-C" in r for r in reasons)
    assert any("no /robot_description" in r for r in _ready(_base(tmp_path, c), c, urdf=None))
    cmd = _base(tmp_path, c)
    _ready(cmd, c, urdf=HSRC_URDF)
    r = cmd.step([0.5, 0.0, 0.0])
    assert r["kind"] == "safe_stop" and "preflight not passed" in r["reasons"]


def test_base_foreign_window_and_foreign_in_window_refuse(tmp_path):
    c = Clock()
    cmd = _base(tmp_path, c)
    cmd.runstop.on_runstop(False)
    cmd.on_state(c.t)
    assert any("foreign-command window" in r for r in cmd.preflight(GOOD_ENV, HSRB_URDF, c.t - 1.0))
    cmd.foreign.on_message((0.1, 0.0, 0.0), c.t - 1.0)
    reasons = cmd.preflight(GOOD_ENV, HSRB_URDF, c.t - JTC.FOREIGN_WINDOW_S)
    assert any(f"1 foreign message(s) on {B.CMD_VEL_TOPIC}" in r for r in reasons)


def test_base_foreign_message_during_run_blocks_with_zero_twist_and_is_logged(tmp_path):
    c = Clock()
    cmd = _base(tmp_path, c)
    assert _ready(cmd, c) == []
    assert cmd.step([0.5, 0.0, 0.0])["kind"] == "command"
    c.t += 0.05
    cmd.on_state(c.t)
    cmd.foreign.on_message((0.3, 0.0, 0.0), c.t)                       # someone else on cmd_vel
    for _ in range(3):                                                 # latched: every later step stops
        c.t += 0.05
        cmd.on_state(c.t)
        r = cmd.step([0.5, 0.0, 0.0])
        assert r["kind"] == "safe_stop" and r["twist"] == list(safety.SAFE_STOP_BASE_VELOCITY)
        assert "foreign command on the base topic during the run" in r["reasons"]
    logged = [json.loads(x) for x in open(tmp_path / "base.jsonl")]
    assert any(e.get("type") == "step" and "foreign command on the base topic during the run" in e["reasons"]
               for e in logged)


def test_base_own_published_twists_are_not_foreign(tmp_path):
    """Execute path with a fake publisher (approval record pinned): what the commander publishes and then receives
    back on its own cmd_vel subscription does not block; anything else does."""
    rec = tmp_path / "approval.md"
    rec.write_text("approved: HSR-Navigation-Test policy " + "a" * 64)
    sha = hashlib.sha256(rec.read_bytes()).hexdigest()
    c = Clock()
    sent = []
    cmd = _base(tmp_path, c, cfg={"approval_record_sha256": sha}, execute=True, approval_record_path=str(rec))
    cmd.attach_publisher(lambda tw: (sent.append(tw), cmd.foreign.on_message(tw, c.t)))   # loopback, as DDS would
    assert _ready(cmd, c) == []
    for a in ([0.5, 0.0, 0.0], [1.0, -1.0, 0.5], [0.0, 0.0, 0.0]):
        c.t += 0.05
        cmd.on_state(c.t)
        r = cmd.step(a)
        assert r["kind"] == "command" and r["published"], r
    assert len(sent) == 3 and cmd.foreign.count_since(cmd.preflight_t) == 0
    cmd.foreign.on_message((0.123, 0.0, 0.0), c.t)
    c.t += 0.05
    cmd.on_state(c.t)
    assert cmd.step([0.5, 0.0, 0.0])["kind"] == "safe_stop"


def test_base_wire_ros_feeds_cmd_vel_and_robot_description_into_the_monitors(tmp_path):
    c = Clock()
    cmd = _base(tmp_path, c)
    node = types.SimpleNamespace(cbs={}, pubs=[])
    node.create_subscription = lambda typ, topic, cb, d: node.cbs.__setitem__(topic, cb)
    node.create_publisher = lambda typ, topic, d: node.pubs.append(topic)
    msgs = types.SimpleNamespace(Bool=object, Odometry=object, Twist=object, String=object)
    _, pub, box = B.wire_ros(cmd, types.SimpleNamespace(create_node=lambda n: node), msgs)
    assert pub is None and node.pubs == []                             # dry-run: still no publisher
    tw = types.SimpleNamespace(linear=types.SimpleNamespace(x=0.2, y=0.0, z=0.0),
                               angular=types.SimpleNamespace(x=0.0, y=0.0, z=0.1))
    node.cbs[B.CMD_VEL_TOPIC](tw)
    assert cmd.foreign.count_since(0.0) == 1
    node.cbs[JTC.DESCRIPTION_TOPIC](types.SimpleNamespace(data=HSRB_URDF))
    assert box["urdf"] == HSRB_URDF


def test_base_foreign_signature_refuses_wrong_width():
    with pytest.raises(JTC.Refused):
        B.BaseForeignCommandMonitor.signature((0.1, 0.2))


# ---------------------------------------------------------------------------------------------------------------
# PickPlace: fixed-pose object source
# ---------------------------------------------------------------------------------------------------------------


def _record(tmp_path, **over):
    rec = {"trial": "G5-01", "measurement_method": "tape measure from the base front, two readers",
           "object_position_base": [0.55, 0.05, 0.725], "target_position_base": [0.50, -0.20, 0.725],
           "base_pose_at_measurement": [0.0, 0.0, 0.0]}
    rec.update(over)
    p = tmp_path / "placement.json"
    p.write_text(json.dumps(rec))
    return str(p), hashlib.sha256(p.read_bytes()).hexdigest()


def test_fixed_pose_estimator_returns_the_measured_pose(tmp_path):
    p, h = _record(tmp_path)
    est = SC.FixedPoseSceneEstimator(p, h, palm_fk=SC.hsrb_palm_fk())
    assert est.object_position_base() == (0.55, 0.05, 0.725)
    assert est.target_position_base() == (0.50, -0.20, 0.725)
    est.on_arm_state([0.30, 0.0, -1.57, -1.57, 0.0])
    palm = est.palm_position_base()
    assert len(palm) == 3 and all(math.isfinite(x) for x in palm) and palm[2] > 0.3


def test_fixed_pose_estimator_refusals(tmp_path):
    p, h = _record(tmp_path)
    with pytest.raises(JTC.Refused, match="sha256"):
        SC.FixedPoseSceneEstimator(p, "0" * 64)
    for over, m in (({"measurement_method": ""}, "measurement_method"), ({"object_position_base": [0.5, 0.0]}, "3 finite"),
                    ({"object_position_base": [0.5, 0.0, -0.1]}, "plausible"), ({"object_position_base": [5.0, 0.0, 0.7]}, "plausible")):
        p2, h2 = _record(tmp_path, **over)
        with pytest.raises(JTC.Refused, match=m):
            SC.FixedPoseSceneEstimator(p2, h2)


def test_fixed_pose_estimator_invalidates_after_grasp_or_base_motion(tmp_path):
    p, h = _record(tmp_path)
    est = SC.FixedPoseSceneEstimator(p, h)
    est.on_base_pose([0.005, 0.0, 0.0])                   # within tolerance
    assert est.object_position_base()
    est.on_base_pose([0.05, 0.0, 0.0])
    with pytest.raises(JTC.Refused, match="base moved"):
        est.object_position_base()
    est2 = SC.FixedPoseSceneEstimator(p, h)
    est2.on_gripper_close_command()
    with pytest.raises(JTC.Refused, match="gripper"):
        est2.object_position_base()
    with pytest.raises(JTC.Refused, match="no arm state"):
        est2.palm_position_base()


# ---- design review: values observed on the unit in the read-only session ---------------------------------
def test_observed_scan_layout_is_consistent_and_estimator_works_on_it():
    """963 beams over ±2.0988 rad at 0.25° (observed), not the 721 of the manual summary. The adapter takes the layout
    from each message, so the estimator must work unchanged on the observed one."""
    o = B.OBSERVED_SCAN
    assert o["n_ranges"] == 963
    assert o["angle_min"] + (o["n_ranges"] - 1) * o["angle_increment"] == pytest.approx(o["angle_max"], abs=1e-5)
    truth = [(1.6, 0.9), (2.2, -1.2), (1.2, 0.0)]
    ranges, a0, inc = _raycast(truth, n=o["n_ranges"], a0=o["angle_min"], a1=o["angle_max"], rmax=o["range_max"])
    assert inc == pytest.approx(o["angle_increment"], rel=1e-6)
    est = B.estimate_obstacle_centres(B.scan_points_base(ranges, a0, inc, 0.05, o["range_max"]))
    assert len(est) == 3
    for t in truth:
        assert min(math.hypot(t[0] - e[0], t[1] - e[1]) for e in est) <= 0.08


def test_observed_topics_and_localization_pose():
    assert (B.CMD_VEL_TOPIC, B.SCAN_TOPIC, B.ODOM_TOPIC) == (
        "/omni_base_controller/cmd_vel", "/scan", "/omni_base_controller/wheel_odom")
    assert (B.LOCALIZATION_POSE_TOPIC, B.LOCALIZATION_POSE_TYPE, B.LOCALIZATION_POSE_FRAME) == (
        "/global_pose", "geometry_msgs/msg/PoseStamped", "map")
    assert B.LASER_XY_IN_BASE == (0.1675, 0.0)
    assert B.VENDOR_CMD_VEL_TIMEOUT_S == 0.5


def test_hsrb_base_ceiling_is_separate_from_hsrc_and_above_the_trial_clamp():
    assert safety.BASE_VELOCITY_LIMIT_HARDWARE == (0.9256, 0.9256, 1.8)          # HSR-C value unchanged
    assert safety.BASE_VELOCITY_LIMIT_HARDWARE_HSRB == pytest.approx((20.8 * 0.04,) * 2)
    assert all(t < h for t, h in zip(safety.BASE_VELOCITY_LIMIT_TRIAL, safety.BASE_VELOCITY_LIMIT_HARDWARE_HSRB))
