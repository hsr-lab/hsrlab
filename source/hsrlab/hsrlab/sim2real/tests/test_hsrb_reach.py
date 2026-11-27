# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`hsrlab.sim2real.hsrb_reach` and internal file hsrb_reach_dryrun.py (not released) (deployment increment 2).

No ROS, no robot, no simulator.

* **Layout:** the observation layout is checked against the committed cfg source (AST), and the defining sources
  against their pinned sha256. A change to any of them fails here.
* **Action path:** it executes the frozen source text. Against a committed slice of the G8 C1 trace it reproduces the
  sim term's q_cmd (with geometry v2 when the uncommitted npz is present; the episode slice never projects, so a
  synthetic constraint also drives the frozen projection method).
* **Runner:** a fake policy and a file stream; dry-run publishes nothing, and the CLI has no ``--execute``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import pytest

torch = pytest.importorskip("torch")

_SIM2REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO = os.path.abspath(os.path.join(_SIM2REAL, "..", "..", "..", ".."))
for p in (_SIM2REAL, os.path.join(_REPO, "scripts", "hardware")):
    if p not in sys.path:
        sys.path.insert(0, p)

import hsrb_jtc as JTC  # noqa: E402
import hsrb_reach as R  # noqa: E402
import hsrb_reach_dryrun as D  # noqa: E402
import safety  # noqa: E402

_needs_studies = pytest.mark.skipif(
    not os.path.isdir(os.path.join(_REPO, "experiments", "reach")),
    reason="needs the internal Reach study modules that hsrb_reach pins (not in the public release)")
pytestmark = _needs_studies  # hsrb_reach builds its action path from those modules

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
GEOMETRY = os.environ.get("HSRLAB_FST_GEOMETRY", os.path.join(os.path.expanduser("~"), "Projects", "HSRLab", "outputs",
                                                               "fst", "geometry_env.npz"))
HAVE_GEOMETRY = os.path.isfile(GEOMETRY) and JTC.file_sha256(GEOMETRY) == R.GEOMETRY_V2_SHA256
REST = [0.30, 0.0, -1.57, -1.57, 0.0]
FAR = lambda q: torch.full((q.shape[0],), 10.0, dtype=q.dtype)  # noqa: E731 - no floor constraint


# ---------------------------------------------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------------------------------------------


def test_defining_sources_match_their_pinned_sha256():
    R.verify_sources()
    assert all(len(v) == 64 for v in R.SOURCE_SHA256.values())


def test_layout_matches_the_policy_cfg_term_order_and_defaults():
    terms = [(t["name"], t["func"]) for t in R.REACH_POLICY_LAYOUT["terms"]]
    assert terms == R.policy_tree_terms()
    assert R.home_arm_joint_pos() == R.REACH_POLICY_LAYOUT["default_joint_pos"]
    assert sum(t["dim"] for t in R.REACH_POLICY_LAYOUT["terms"]) == R.REACH_POLICY_LAYOUT["dim"] == 22
    assert [t["joints"] for t in R.REACH_POLICY_LAYOUT["terms"][:2]] == [list(safety.ARM_CHAIN_JOINTS)] * 2
    assert R.LAYOUT_SHA256 == R.layout_sha256() == "b7ecb5b68c42ab49b73d5e5de1a87cdf08a6ae61da414267729b93e96f3aea2c"


def test_auxiliary_action_terms_have_zero_action_dim():
    """last_action is the 5-D arm action only if every other action term returns action_dim 0."""
    import ast

    for rel in ("source/hsrlab/hsrlab/command_path/action.py", "source/hsrlab/hsrlab/command_path/delay.py",
                "source/hsrlab/hsrlab/tasks/manager_based/physical/torso_coupling.py"):
        src = open(os.path.join(_REPO, rel)).read()
        fns = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == "action_dim"]
        assert fns and all(isinstance(f.body[-1], ast.Return) and getattr(f.body[-1].value, "value", None) == 0 for f in fns), rel


def test_source_drift_refuses(monkeypatch):
    monkeypatch.setitem(R.SOURCE_SHA256, "source/hsrlab/hsrlab/robots/hsr.py", "0" * 64)
    with pytest.raises(JTC.Refused, match="sources changed"):
        R.verify_sources()


def test_assemble_obs_values_and_refusals():
    obs = R.assemble_obs(REST, [0.1] * 5, [0.4, 0.1, 0.6], [0.2] * 5, 0.01)
    assert len(obs) == 22
    assert obs[:5] == pytest.approx([0.30, 0.05, -1.57, -1.57, 0.0])          # relative to HOME (flex -0.05)
    assert obs[10:17] == pytest.approx([0.4, 0.1, 0.6, 0.0, 0.0, 0.0, 1.0])   # xyz + identity quat (xyzw)
    with pytest.raises(JTC.Refused, match="age"):
        R.assemble_obs(REST, [0] * 5, [0, 0, 0], [0] * 5, safety.JOINT_STATES_STALE_S + 0.01)
    with pytest.raises(JTC.Refused, match="non-finite"):
        R.assemble_obs(REST, [math.nan] + [0] * 4, [0, 0, 0], [0] * 5, 0.0)
    with pytest.raises(JTC.Refused, match="width"):
        R.assemble_obs(REST[:4], [0] * 5, [0, 0, 0], [0] * 5, 0.0)


# ---------------------------------------------------------------------------------------------------------------
# action path (frozen source text, executed read-only)
# ---------------------------------------------------------------------------------------------------------------


def test_bounded_relative_step_squash_and_bounds():
    inner = [0.30, -0.5, 0.0, -0.5, 0.0]                      # every joint strictly inside its limits
    p = R.BIncFSTActionPath(inner, None, squash=True, clearance=FAR)
    dq = R.frozen_constants()["EXPECTED_DQ_MAX"]
    r = p.step([10.0] * 5)                                    # squashed to 0.8 (A3), then x dq_max
    assert r["action"] == pytest.approx([0.8] * 5, abs=1e-6)
    for i, j in enumerate(safety.ARM_CHAIN_JOINTS):
        assert r["q_cmd"][i] - inner[i] == pytest.approx(0.8 * dq[j], abs=1e-6)
    p2 = R.BIncFSTActionPath(REST, None, squash=True, clearance=FAR)
    assert p2.step([1.0] * 5)["q_cmd"][1] == pytest.approx(0.0, abs=1e-7)   # arm_flex at its upper limit 0: held
    for _ in range(4000):                                     # drive into every upper bound
        r = p.step([1.0] * 5)
    for i, j in enumerate(safety.ARM_CHAIN_JOINTS):
        assert r["q_cmd"][i] <= safety.HSRB_JOINT_LIMITS[j][1] + 1e-6
    assert [p.step([0.0] * 5)["send"] for _ in range(3)].count(True) == 1     # one message per 3 policy steps
    with pytest.raises(JTC.Refused):
        p.step([math.inf, 0, 0, 0, 0])


def test_frozen_projection_engages_and_never_lengthens():
    """A synthetic floor (lift >= 0.25) drives fs_tasks' projection: shortened, never below the floor once safe."""
    floor = lambda q: q[:, 0] - 0.25  # noqa: E731
    p = R.BIncFSTActionPath(REST, None, squash=False, clearance=floor)
    scales, lifts = [], []
    for _ in range(80):
        r = p.step([-1.0, 0, 0, 0, 0])
        scales.append(r["scale"])
        lifts.append(r["q_cmd"][0])
    assert min(scales) < 1.0 and scales[0] == 1.0
    assert min(lifts) >= 0.25 - 1e-3                           # bisection resolution, 10 halvings of dq_max
    assert all(b <= a + 1e-9 for a, b in zip(lifts, lifts[1:]))  # it only shortens the requested motion


def _fixture():
    return json.load(open(FIX))


def test_fixture_provenance():
    fx = _fixture()
    assert fx["provenance"]["episode"] == 11 and len(fx["a"]) == len(fx["q_cmd"]) == fx["provenance"]["steps"]


def test_c1_slice_reproduced_without_projection_constraint():
    """The slice never projects (recorded scale = 1); the frozen bounded-relative update alone must reproduce it."""
    fx = _fixture()
    p = R.BIncFSTActionPath(fx["cmd0"], None, squash=False, clearance=FAR)
    err = max(max(abs(a - b) for a, b in zip(p.step(act)["q_cmd"], qc)) for act, qc in zip(fx["a"], fx["q_cmd"]))
    assert err < 1e-6


@pytest.mark.skipif(not HAVE_GEOMETRY, reason="geometry v2 npz (outputs/fst, not committed) not on this machine")
def test_c1_slice_reproduced_with_geometry_v2():
    fx = _fixture()
    p = R.BIncFSTActionPath(fx["cmd0"], GEOMETRY, squash=False)
    err = 0.0
    for act, qc in zip(fx["a"], fx["q_cmd"]):
        r = p.step(act)
        assert r["scale"] == 1.0
        err = max(err, max(abs(a - b) for a, b in zip(r["q_cmd"], qc)))
    assert err < 1e-6


# ---------------------------------------------------------------------------------------------------------------
# runner
# ---------------------------------------------------------------------------------------------------------------


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _setup(tmp_path, *, geometry=True, stream_hold_s=3.0, js_every=0.01, n_after=2.0, **over):
    pol = tmp_path / "policy.pt"
    pol.write_bytes(b"fake")
    rep = tmp_path / "compat.txt"
    rep.write_text("RESULT CLASS: same-profile evaluation\nHSRX-Reach-HSRB-CalArm-v3-BIncFST-Play-v0-dev\n")
    geo = GEOMETRY if (geometry and HAVE_GEOMETRY) else str(tmp_path / "missing.npz")
    cfg = {"task_id": "HSRX-Reach-HSRB-CalArm-v3-BIncFST-Play-v0-dev", "robot": "hsrb", "policy_path": "policy.pt",
           "policy_sha256": _sha(pol), "compatibility_report_path": "compat.txt", "compatibility_report_sha256": _sha(rep),
           "joint_order": list(safety.ARM_CHAIN_JOINTS), "action_dim": 5, "control_hz": 20.0,
           "ros_domain_id": 1, "rmw_implementation": "rmw_cyclonedds_cpp",
           "layout_sha256": R.LAYOUT_SHA256, "geometry_npz": geo, "geometry_sha256": R.GEOMETRY_V2_SHA256,
           "a3_squash": True}
    cfg.update(over)
    (tmp_path / "run.json").write_text(json.dumps(cfg))
    urdf = "<robot name=\"hsrb\">" + "".join(f'<joint name="{j}"><limit lower="{lo}" upper="{hi}"/></joint>'
                                            for j, (lo, hi) in safety.HSRB_JOINT_LIMITS.items()) + "</robot>"
    rows = [{"type": "environment", "env": {"ROS_DOMAIN_ID": "01", "CYCLONEDDS_URI": "x", "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp"}},
            {"type": "robot_description", "urdf": urdf}, {"type": "runstop", "t": 0.0, "pressed": False}]
    t, end = 0.0, stream_hold_s + n_after
    while t <= end + 1e-9:
        if t <= stream_hold_s or js_every:
            rows.append({"type": "joint_states", "t": round(t, 6), "name": list(safety.ARM_CHAIN_JOINTS),
                         "position": REST, "velocity": [0.0] * 5})
        t += js_every or 0.01
        if not js_every and t > stream_hold_s:
            break
    (tmp_path / "stream.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "goals.json").write_text(json.dumps([{"goal_b": [0.45, 0.1, 0.7], "steps": 90}]))
    return tmp_path


class FakePolicy:
    def __init__(self):
        self.calls = []

    def __call__(self, obs):
        self.calls.append(obs.shape)
        return torch.full((1, 5), 0.5)


@pytest.mark.skipif(not HAVE_GEOMETRY, reason="geometry v2 npz (outputs/fst, not committed) not on this machine")
def test_runner_policy_dry_run_end_to_end(tmp_path):
    d = _setup(tmp_path)
    fake = FakePolicy()
    s = D.run(str(d / "run.json"), str(d / "stream.jsonl"), str(d / "goals.json"), str(d / "out"), policy_loader=lambda p: fake)
    assert s["preflight_refusals"] == [] and s["execute"] is False and s["obs_refusals"] == 0
    assert s["policy_steps"] == 90 and s["messages"] == 30 and fake.calls[0] == (1, 22)
    assert (d / "out" / "commands.jsonl.sha256").read_text().split()[0] == s["commands_sha256"]
    steps = [json.loads(x) for x in (d / "out" / "commands.jsonl").read_text().splitlines() if '"type": "step"' in x]
    assert steps and not any(x["published"] for x in steps)
    assert s["t1_ratio_pred_max"] <= JTC.T1_RATIO + 1e-9


@pytest.mark.skipif(not HAVE_GEOMETRY, reason="geometry v2 npz (outputs/fst, not committed) not on this machine")
def test_runner_stale_stream_refuses_observations(tmp_path):
    d = _setup(tmp_path, js_every=0.0)            # joint states stop at the start of the episode
    s = D.run(str(d / "run.json"), str(d / "stream.jsonl"), str(d / "goals.json"), str(d / "out"), policy_loader=lambda p: FakePolicy())
    assert s["obs_refusals"] > 0 and s["messages"] < 30
    assert any("age" in k for k in s["step_reasons"])


@pytest.mark.parametrize("over,match", [({"layout_sha256": "0" * 64}, "layout_sha256"),
                                        ({"geometry_sha256": "1" * 64}, "geometry_sha256"),
                                        ({"control_hz": 30.0}, "control_hz")])
def test_runner_refusals(tmp_path, over, match):
    d = _setup(tmp_path, **over)
    with pytest.raises(JTC.Refused, match=match):
        D.run(str(d / "run.json"), str(d / "stream.jsonl"), str(d / "goals.json"), str(d / "out"), policy_loader=lambda p: FakePolicy())


def test_runner_refuses_a_policy_whose_sha256_is_not_pinned(tmp_path):
    d = _setup(tmp_path)
    (d / "policy.pt").write_bytes(b"other weights")
    with pytest.raises(JTC.Refused, match="policy: sha256"):
        D.run(str(d / "run.json"), str(d / "stream.jsonl"), str(d / "goals.json"), str(d / "out"), policy_loader=lambda p: FakePolicy())


def test_cli_has_no_execute_option(capsys):
    with pytest.raises(SystemExit):
        D.main(["--run_config", "x", "--stream", "y", "--goals", "z", "--out", "o", "--execute"])
    assert "unrecognized arguments: --execute" in capsys.readouterr().err
