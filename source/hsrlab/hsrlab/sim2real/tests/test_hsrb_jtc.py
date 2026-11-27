# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`hsrlab.sim2real.hsrb_jtc` (HSR-B deployment increment 1).

Fake topics, a fake clock and a fake ``rclpy`` only: no ROS, no network, no robot, no simulator. Covered:
HSR-B limits and identity, clamp-last, rate limit, the emulated-reference (T1) guard, non-finite refusal, runstop
blocking and latching, stale-state stop, foreign-publisher refusal, checkpoint / report sha256 refusal, the
environment guard, dry-run publishing nothing (no publisher is even created), and execute refused without a valid
pinned approval record. ``execute=True`` is never run to the point of publishing.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import types

import pytest

_SIM2REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SIM2REAL not in sys.path:
    sys.path.insert(0, _SIM2REAL)

import hsrb_jtc as H  # noqa: E402
import safety  # noqa: E402

GOOD_ENV = {"ROS_DOMAIN_ID": "01", "CYCLONEDDS_URI": "/etc/opt/tmc/robot/cyclonedds_profile.xml",
            "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}
REST = (0.30, 0.0, -1.57, -1.57, 0.0)   # the approved HSR-B rest pose


def urdf(limits):
    joints = "".join(f'<joint name="{j}" type="revolute"><limit lower="{lo}" upper="{hi}" velocity="1"/></joint>'
                     for j, (lo, hi) in limits.items())
    return f'<robot name="hsrb">{joints}</robot>'


HSRB_URDF = urdf(safety.HSRB_JOINT_LIMITS)
HSRC_URDF = urdf({j: safety.HSR_C_JOINT_LIMITS[j] for j in H.ARM_JOINTS})


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.fixture
def run(tmp_path):
    pol = tmp_path / "policy.pt"
    pol.write_bytes(b"fake torchscript")
    rep = tmp_path / "compat.txt"
    rep.write_text("STRUCTURAL COMPATIBILITY PASS\nRESULT CLASS: same-profile evaluation\ntask HSR-Reach-Test-v0\n")
    cfg = {"task_id": "HSR-Reach-Test-v0", "robot": "hsrb", "policy_path": "policy.pt", "policy_sha256": sha(pol),
           "compatibility_report_path": "compat.txt", "compatibility_report_sha256": sha(rep),
           "joint_order": list(H.ARM_JOINTS), "action_dim": 5, "control_hz": 20.0, "ros_domain_id": 1,
           "rmw_implementation": "rmw_cyclonedds_cpp"}
    p = tmp_path / "run.json"
    p.write_text(json.dumps(cfg))
    return tmp_path, p, cfg


def commander(run, clock=None, **kw):
    tmp, p, _ = run
    rc = H.RunConfig.load(str(p))
    log = H.CommandLog(str(tmp / "log.jsonl"))
    return H.HsrbArmCommander(rc, log, clock=clock or Clock(), **kw)


def ready(cmd, clock, q=REST):
    """Feed fresh state, released runstop, a silent 3 s window, then preflight."""
    cmd.runstop.on_runstop(False)
    t0 = clock.t
    clock.t += H.FOREIGN_WINDOW_S
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(q), clock.t)
    return cmd.preflight(GOOD_ENV, HSRB_URDF, t0)


# ---------------------------------------------------------------------------------------------------------------
# limits, identity, environment
# ---------------------------------------------------------------------------------------------------------------


def test_hsrb_table_is_additive_and_differs_from_hsrc_where_the_robots_differ():
    assert safety.HSRB_JOINT_LIMITS["arm_roll_joint"] == (-2.09, 3.84)
    assert safety.HSRB_JOINT_LIMITS["wrist_flex_joint"] == (-1.92, 1.22)
    assert safety.HSR_C_JOINT_LIMITS["arm_roll_joint"] == (-1.92, 3.67)        # HSR-C table unchanged
    assert safety.HSR_C_JOINT_LIMITS["wrist_flex_joint"] == (-1.75, 1.22)
    assert set(safety.HSRB_JOINT_LIMITS) == set(H.ARM_JOINTS) == set(safety.HSRB_OPERATIONAL_SPEEDS)
    assert safety.HSRB_OPERATIONAL_SPEEDS["arm_lift_joint"] == 0.15
    # HSR-C's default clamp is unchanged
    assert safety.clamp_joint("arm_roll_joint", -2.0) == -1.92


def test_identity_accepts_hsrb_and_refuses_hsrc_and_missing():
    assert H.check_robot_identity(HSRB_URDF) == []
    bad = H.check_robot_identity(HSRC_URDF)
    assert bad and any("HSR-C" in r for r in bad)
    assert H.check_robot_identity(None)


@pytest.mark.parametrize("env,key", [({**GOOD_ENV, "ROS_DOMAIN_ID": "0"}, "ROS_DOMAIN_ID"),
                                     ({k: v for k, v in GOOD_ENV.items() if k != "ROS_DOMAIN_ID"}, "ROS_DOMAIN_ID"),
                                     ({**GOOD_ENV, "CYCLONEDDS_URI": ""}, "CYCLONEDDS_URI"),
                                     ({**GOOD_ENV, "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp"}, "RMW_IMPLEMENTATION")])
def test_environment_guard_refuses(env, key):
    refuse, _ = H.check_environment(env)
    assert any(key in r for r in refuse)


def test_environment_guard_refuses_unset_rmw_and_domain_mismatch_from_run_config():
    """R8: domain and RMW come from the run config; an unset RMW now refuses (the vendor setup sets it explicitly)."""
    env = {k: v for k, v in GOOD_ENV.items() if k != "RMW_IMPLEMENTATION"}
    assert any("RMW_IMPLEMENTATION" in r for r in H.check_environment(env)[0])
    assert H.check_environment(GOOD_ENV, ros_domain_id=1)[0] == []
    assert any("expects 7" in r for r in H.check_environment(GOOD_ENV, ros_domain_id=7)[0])
    assert any("run config rmw" in r for r in H.check_environment(GOOD_ENV, rmw_implementation="rmw_fastrtps_cpp")[0])


def test_run_config_requires_domain_and_rmw(run):
    tmp, p, cfg = run
    for k in ("ros_domain_id", "rmw_implementation"):
        p.write_text(json.dumps({kk: v for kk, v in cfg.items() if kk != k}))
        with pytest.raises(H.Refused, match=k):
            H.RunConfig.load(str(p))
    p.write_text(json.dumps(dict(cfg, ros_domain_id=3)))
    c = Clock()
    cmd = commander(run, c)
    assert any("expects 3" in r for r in ready(cmd, c))         # GOOD_ENV says 01


def test_r9_arm_roll_clamped_to_the_intersection_and_logged(run):
    assert safety.HSRB_COMMAND_LIMITS["arm_roll_joint"] == (-1.919, 3.665)
    assert safety.HSRB_JOINT_LIMITS["arm_roll_joint"] == (-2.09, 3.84)            # identity table unchanged
    assert all(safety.HSRB_COMMAND_LIMITS[j] == safety.HSRB_JOINT_LIMITS[j] for j in H.ARM_JOINTS if j != "arm_roll_joint")
    c = Clock()
    cmd = commander(run, c)
    start = (0.30, 0.0, -1.85, -1.57, 0.0)
    assert ready(cmd, c, q=start) == []
    hits = []
    for _ in range(40):
        c.t += cmd.dt
        cmd.state.on_joint_states(list(H.ARM_JOINTS), list(start), c.t)
        r = cmd.step((0.30, 0.0, -2.5, -1.57, 0.0))
        hits.append(r.clamp_hits)
        assert r.message["points"][0]["positions"][2] >= -1.919 - 1e-12
    assert ["arm_roll_joint"] in hits
    logged = [json.loads(x) for x in open(cmd.log.path) if '"step"' in x]
    assert any(x["clamp_hits"] == ["arm_roll_joint"] for x in logged)


def test_r9_start_pose_outside_command_limits_refuses(run):
    c = Clock()
    cmd = commander(run, c)
    assert any("outside the command limits" in r for r in ready(cmd, c, q=(0.30, 0.0, -2.0, -1.57, 0.0)))


def test_preflight_refuses_on_hsrc_identity(run):
    c = Clock()
    cmd = commander(run, c)
    cmd.runstop.on_runstop(False)
    t0 = c.t
    c.t += 3.0
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert any("HSR-C" in r for r in cmd.preflight(GOOD_ENV, HSRC_URDF, t0))
    assert cmd.step(REST).kind == "safe_stop"     # never a command without a passed preflight


# ---------------------------------------------------------------------------------------------------------------
# checkpoint identity and execute gate
# ---------------------------------------------------------------------------------------------------------------


def test_policy_sha256_mismatch_refuses_before_loading(run):
    tmp, p, cfg = run
    (tmp / "policy.pt").write_bytes(b"different weights")
    loaded = []
    with pytest.raises(H.Refused, match="policy: sha256"):
        H.load_policy_verified(H.RunConfig.load(str(p)), loader=loaded.append)
    assert loaded == []


@pytest.mark.parametrize("text,match", [("RESULT CLASS: INCOMPATIBLE\nHSR-Reach-Test-v0\n", "INCOMPATIBLE"),
                                        ("no verdict here HSR-Reach-Test-v0\n", "RESULT CLASS"),
                                        ("RESULT CLASS: same-profile evaluation\nother task\n", "does not name")])
def test_compatibility_report_refusals(run, text, match):
    tmp, p, cfg = run
    (tmp / "compat.txt").write_text(text)
    cfg["compatibility_report_sha256"] = sha(tmp / "compat.txt")
    p.write_text(json.dumps(cfg))
    with pytest.raises(H.Refused, match=match):
        H.verify_run_config(H.RunConfig.load(str(p)))


def test_report_sha_mismatch_and_config_mismatches_refuse(run):
    tmp, p, cfg = run
    for k, v, m in (("compatibility_report_sha256", "0" * 64, "compatibility report: sha256"),
                    ("robot", "hsrc", "robot"), ("action_dim", 6, "action_dim"), ("control_hz", 60.0, "control_hz"),
                    ("joint_order", list(reversed(H.ARM_JOINTS)), "joint_order")):
        bad = dict(cfg, **{k: v})
        p.write_text(json.dumps(bad))
        with pytest.raises(H.Refused, match=m):
            H.verify_run_config(H.RunConfig.load(str(p)))


def test_policy_loads_only_after_verification(run):
    tmp, p, _ = run
    got = H.load_policy_verified(H.RunConfig.load(str(p)), loader=lambda path: ("loaded", path))
    assert got == ("loaded", str(tmp / "policy.pt"))


def test_execute_refused_without_or_with_a_bad_approval_record(run):
    tmp, p, cfg = run
    with pytest.raises(H.Refused, match="without an approval record"):
        commander(run, execute=True)
    rec = tmp / "approval.md"
    rec.write_text(f"approved {cfg['task_id']} {cfg['policy_sha256']}")
    with pytest.raises(H.Refused, match="pins no approval_record_sha256"):
        commander(run, execute=True, approval_record_path=str(rec))
    p.write_text(json.dumps(dict(cfg, approval_record_sha256="1" * 64)))
    with pytest.raises(H.Refused, match="approval record sha256"):
        commander(run, execute=True, approval_record_path=str(rec))
    rec2 = tmp / "approval2.md"
    rec2.write_text("approved, but naming neither the task nor the policy")
    p.write_text(json.dumps(dict(cfg, approval_record_sha256=sha(rec2))))
    with pytest.raises(H.Refused, match="does not name"):
        commander(run, execute=True, approval_record_path=str(rec2))


def test_dry_run_refuses_a_publisher(run):
    with pytest.raises(H.Refused, match="dry-run"):
        commander(run, publish=lambda m: None)
    cmd = commander(run)
    with pytest.raises(H.Refused):
        cmd.attach_publisher(lambda m: None)


# ---------------------------------------------------------------------------------------------------------------
# command path
# ---------------------------------------------------------------------------------------------------------------


def test_rate_limit_and_clamp_last(run):
    c = Clock()
    cmd = commander(run, c)
    assert ready(cmd, c) == []
    lim = [cmd.step_fraction * safety.HSRB_OPERATIONAL_SPEEDS[j] * cmd.dt for j in H.ARM_JOINTS]
    L = safety.HSRB_COMMAND_LIMITS
    assert cmd.step_fraction == pytest.approx(0.8)          # 20 Hz: N = 5, f = 4/5
    far = (0.69 + 1.0, -3.0, 5.0, 2.0, -3.0)                 # far outside the limits on every joint
    prev = REST
    for _ in range(400):
        c.t += cmd.dt
        cmd.state.on_joint_states(list(H.ARM_JOINTS), list(prev), c.t)
        r = cmd.step(far)
        assert r.kind == "command" and not r.published
        q = r.message["points"][0]["positions"]
        for i, j in enumerate(H.ARM_JOINTS):
            lo, hi = L[j]
            assert lo <= q[i] <= hi
            assert abs(q[i] - prev[i]) <= lim[i] + 1e-12
        assert r.message["points"][0]["time_from_start"] == pytest.approx(cmd.dt)
        prev = tuple(q)
    assert prev == tuple(L[j][1 if f > 0 else 0] for j, f in zip(H.ARM_JOINTS, (1, -1, 1, 1, -1)))


@pytest.mark.parametrize("hz", [20.0, 30.0, 50.0])
def test_emulated_reference_stays_within_t1_for_the_streamed_sequence(run, hz):
    """Max-speed streaming: re-emulate every produced message at 10 phases; per-tick |v| <= 1.001 v_op.

    At 20 / 50 Hz (N = 100 / hz an integer) the static (N-1)/N bound alone gives exactly 1.000; at 30 Hz it does not,
    and the emulated guard must scale steps down (asserted)."""
    tmp, p, cfg = run
    p.write_text(json.dumps(dict(cfg, control_hz=hz)))
    c = Clock()
    cmd = commander(run, c)
    ready(cmd, c)
    sent = []
    t0 = c.t
    req = (0.45, -0.5, -1.0, -1.2, 0.5)
    for k in range(60):
        c.t += cmd.dt
        cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
        r = cmd.step(req if k < 30 else REST)                # out and back: includes a reversal
        sent.append((c.t - t0, r.message["points"][0]["positions"]))
    J = H._jtc()
    for i, j in enumerate(H.ARM_JOINTS):
        msgs = [(t, [(cmd.dt, q[i], None)]) for t, q in sent]
        for ph in H.T1_PHASES_S:
            ticks = J.ideal_ticks(sent[-1][0] + 0.2, phase=ph)
            _, vs = J.reference(msgs, REST[i], ticks)
            assert max(abs(v) for v in vs) / safety.HSRB_OPERATIONAL_SPEEDS[j] <= H.T1_RATIO + 1e-9, (j, ph)
    scaled = [json.loads(x).get("t1_scale", 1.0) < 1.0 for x in open(cmd.log.path) if '"step"' in x]
    assert any(scaled) == (hz == 30.0)


def test_non_finite_request_is_a_safe_stop(run):
    c = Clock()
    cmd = commander(run, c)
    ready(cmd, c)
    for bad in ((math.nan, 0, 0, 0, 0), (0, math.inf, 0, 0, 0), (0, 0, 0, 0)):
        c.t += cmd.dt
        cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
        r = cmd.step(bad)
        assert r.kind == "safe_stop" and r.message["points"][0]["positions"] == list(REST)
        assert r.message["points"][0]["time_from_start"] == H.SAFE_STOP_TFS_S


def test_runstop_blocks_and_latches(run):
    c = Clock()
    cmd = commander(run, c)
    ready(cmd, c)
    c.t += cmd.dt
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert cmd.step(REST).kind == "command"
    cmd.runstop.on_runstop(True)
    c.t += cmd.dt
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    r = cmd.step((0.31,) + REST[1:])
    assert r.kind == "safe_stop" and "runstop pressed" in r.reasons
    cmd.runstop.on_runstop(False)                                   # released again: still latched
    c.t += cmd.dt
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert any("latched" in x for x in cmd.step(REST).reasons)


def test_unknown_runstop_refuses_preflight(run):
    c = Clock()
    cmd = commander(run, c)
    t0 = c.t
    c.t += 3.0
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert any("runstop state unknown" in r for r in cmd.preflight(GOOD_ENV, HSRB_URDF, t0))


def test_stale_state_stops_and_sends_nothing(run):
    c = Clock()
    cmd = commander(run, c)
    ready(cmd, c)
    c.t += safety.JOINT_STATES_STALE_S + 0.05                        # no joint_states since
    r = cmd.step(REST)
    assert r.kind == "none" and r.message is None
    assert any("stale" in x for x in r.reasons)


def test_foreign_publisher_refuses_preflight_and_stops_the_run(run):
    c = Clock()
    cmd = commander(run, c)
    cmd.runstop.on_runstop(False)
    t0 = c.t
    cmd.foreign.on_message(H.make_message((0.4,) + REST[1:], 1.0), c.t + 1.0)    # e.g. a vendor node
    c.t += 3.0
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert any("foreign" in r for r in cmd.preflight(GOOD_ENV, HSRB_URDF, t0))
    cmd2 = commander(run, c)
    ready(cmd2, c)
    c.t += cmd2.dt
    cmd2.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    own = cmd2.step(REST)
    cmd2.foreign.on_message(own.message, c.t)                          # our own echo is not foreign
    c.t += cmd2.dt
    cmd2.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert cmd2.step(REST).kind == "command"
    cmd2.foreign.on_message(H.make_message((0.5,) + REST[1:], 2.0), c.t)
    c.t += cmd2.dt
    cmd2.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    r = cmd2.step(REST)
    assert r.kind == "safe_stop" and any("foreign" in x for x in r.reasons)


def test_command_log_has_sha256_sidecar(run):
    tmp, _, _ = run
    c = Clock()
    cmd = commander(run, c)
    ready(cmd, c)
    c.t += cmd.dt
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    cmd.step(REST)
    digest = cmd.log.close()
    assert (tmp / "log.jsonl.sha256").read_text().split()[0] == digest == sha(tmp / "log.jsonl")
    kinds = [json.loads(x)["type"] for x in (tmp / "log.jsonl").read_text().splitlines()]
    assert kinds == ["meta", "preflight", "step"]


# ---------------------------------------------------------------------------------------------------------------
# ROS glue with a FAKE rclpy: dry-run creates no publisher at all
# ---------------------------------------------------------------------------------------------------------------


class FakeNode:
    def __init__(self):
        self.subs, self.pubs = [], []

    def create_subscription(self, typ, topic, cb, depth):
        self.subs.append((topic, cb))

    def create_publisher(self, typ, topic, depth):
        self.pubs.append(topic)
        return types.SimpleNamespace(publish=lambda m: None)


def fake_msgs():
    ns = types.SimpleNamespace()
    for name in ("JointState", "Bool", "String", "JointTrajectory", "JointTrajectoryPoint", "Duration"):
        setattr(ns, name, type(name, (), {}))
    return ns


def test_dry_run_ros_wiring_subscribes_and_never_publishes(run):
    c = Clock()
    cmd = commander(run, c)
    node = FakeNode()
    rclpy = types.SimpleNamespace(create_node=lambda name: node)
    _, pub, st = H.wire_ros(cmd, rclpy, fake_msgs())
    assert pub is None and node.pubs == []
    topics = {t for t, _ in node.subs}
    assert topics == {H.STATE_TOPIC, H.RUNSTOP_TOPIC, H.DESCRIPTION_TOPIC, H.TRAJ_TOPIC, *H.BUMPER_TOPICS}
    cb = dict(node.subs)
    cb[H.RUNSTOP_TOPIC](types.SimpleNamespace(data=False))
    cb[H.DESCRIPTION_TOPIC](types.SimpleNamespace(data=HSRB_URDF))
    t0 = c.t
    c.t += 3.0
    cb[H.STATE_TOPIC](types.SimpleNamespace(name=list(H.ARM_JOINTS), position=list(REST)))
    assert cmd.preflight(GOOD_ENV, st["urdf"], t0) == []
    for _ in range(5):
        c.t += cmd.dt
        cb[H.STATE_TOPIC](types.SimpleNamespace(name=list(H.ARM_JOINTS), position=list(REST)))
        assert not cmd.step((0.35,) + REST[1:]).published
    assert node.pubs == []


def test_bumper_contact_blocks_and_latches(run):
    c = Clock()
    cmd = commander(run, c)
    ready(cmd, c)
    c.t += cmd.dt
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert cmd.step(REST).kind == "command"
    cmd.bumper.on_bumper("/base_f_bumper_sensor", False)        # no contact: nothing happens
    c.t += cmd.dt
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    assert cmd.step(REST).kind == "command"
    cmd.bumper.on_bumper("/base_b_bumper_sensor", True)
    cmd.bumper.on_bumper("/base_b_bumper_sensor", False)        # released: still latched
    c.t += cmd.dt
    cmd.state.on_joint_states(list(H.ARM_JOINTS), list(REST), c.t)
    r = cmd.step(REST)
    assert r.kind == "safe_stop" and any("bumper" in x for x in r.reasons)
