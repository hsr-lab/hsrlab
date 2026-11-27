"""The v0.1 protocol is a set of refusals; each one must fire, and a conforming run must pass.

Written 2026-10-31 with ``hsrlab.evaluation.paper_protocol``. B4 found that the evaluator enforced
only a clean tree while the plan said it refused off-protocol runs; these tests are what make the
claim true for ``--protocol paper-v0.1``.
"""

from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "paper_protocol", ROOT / "source/hsrlab/hsrlab/evaluation/paper_protocol.py")
pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pp)

OK = dict(task="HSR-Reach-Play-v0", episodes=100, num_envs=16, seed=1000, success_threshold=0.05,
          stochastic_gripper=False, allow_dirty=False, git={"dirty": False, "commit": "abc"},
          untracked=[], hostname="reference-node", reference="reference-node")


def test_a_conforming_run_passes():
    assert pp.violations(**OK) == []
    assert pp.violations(**{**OK, "task": "HSR-PickPlace-FullyDeployable-Play-v1",
                            "stochastic_gripper": True}) == []


@pytest.mark.parametrize("change,needle", [
    ({"episodes": 32}, "100/16/1000"),
    ({"num_envs": 32}, "100/16/1000"),
    ({"seed": 1}, "100/16/1000"),
    ({"success_threshold": 0.06}, "success_threshold"),
    ({"task": "HSR-Reach-v0"}, "not an eval id"),
    ({"task": "HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0"}, "required"),
    ({"stochastic_gripper": True}, "not allowed"),
    ({"allow_dirty": True}, "allow_dirty"),
    ({"git": {"dirty": True, "commit": "abc"}}, "dirty"),
    ({"git": {"dirty": None, "commit": None}}, "dirty or unknown"),
    ({"untracked": ["source/x.py"]}, "untracked"),
    ({"untracked": None}, "could not check"),
    ({"hostname": "lab-node-2"}, "reference machine"),
])
def test_each_departure_is_refused(change, needle):
    bad = pp.violations(**{**OK, **change})
    assert bad and any(needle in b for b in bad), bad


def test_mobile_pickplace_is_sampled_family():
    assert pp.needs_sampled_gripper("HSR-MobilePickPlace-EvalPlay-v0")
    assert not pp.needs_sampled_gripper("HSR-Grasp-G5-Play-v0")


def test_reference_hostname_comes_from_the_platform_file():
    pytest.importorskip("yaml")
    assert pp.reference_hostname(str(ROOT)) == "reference-node"
