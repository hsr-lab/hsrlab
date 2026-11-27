# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-V11: Physical-v1.1 = Physical-v1 + the torso-coupling control-path fix (the internal DEV02-V11 plan).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Config-level tests (Isaac Lab importable, no app) plus pure
tests of the coupling term (fake articulation), the controller's lift_servo_model and the validator's
torso-coupling check:

* every Physical-v1 (and relative) env cfg still has the fingerprint recorded BEFORE the change
  (the internal Physical-v1 cfg fingerprint record, the method of the v0.1 task-cfg fingerprint tool, v0.2-dev tooling);
* each v1.1 cfg is its v1 cfg plus the coupling term (and the profile label), nothing else;
* the six ids are registered with the parent agents; the action dimension is unchanged (the term is 0-dim);
* the scripted time-aware controller's lift gain: Physical-v1 0.888889 (bit-for-bit), Physical-v1.1 1.0;
* the validator's torso-coupling check (settled steps, PASS / WARN / INFO).
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re

import pytest
import torch

pytest.importorskip("isaaclab")
gym = pytest.importorskip("gymnasium")

import hsrlab.tasks  # noqa: E402,F401
from hsrlab.controllers import time_aware_pickplace as TA  # noqa: E402
from hsrlab.robots import hsr as H  # noqa: E402
from hsrlab.tasks.manager_based.physical import (  # noqa: E402
    PHYSICAL_V1_1_TASKS,
    PHYSICAL_V1_RELATIVE_TASKS,
    PHYSICAL_V1_TASKS,
)
from hsrlab.tasks.manager_based.physical import torso_coupling as TC  # noqa: E402
from hsrlab.validation import task_checks as tc  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RECORD = os.path.join(ROOT, "docs", "dev", "evidence", "physical_v1_cfg_fingerprints.json")
V11_IDS = ["HSR-Reach-Physical-v1.1", "HSR-Reach-Physical-Play-v1.1", "HSR-Grasp-Physical-v1.1",
           "HSR-Grasp-Physical-Play-v1.1", "HSR-PickPlace-Physical-v1.1", "HSR-PickPlace-Physical-Play-v1.1"]


def _cfg(task_id):
    mod, cls = gym.registry[task_id].kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


# ================================================================================ Physical-v1 preserved
_ADDR = re.compile(r" at 0x[0-9a-f]+")


def _norm(o):  # the v0.1 task-cfg fingerprint tool (v0.2-dev tooling), verbatim
    if isinstance(o, dict):
        return {str(k): _norm(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_norm(v) for v in o]
    if isinstance(o, float):
        return repr(o)
    if isinstance(o, (str, int, bool)) or o is None:
        return _ADDR.sub("", o) if isinstance(o, str) else o
    return _ADDR.sub("", repr(o))


def _fingerprint(task_id: str) -> str:
    blob = json.dumps(_norm(_cfg(task_id).to_dict()), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


#: the record is an internal development record (export-ignore): these two tests run only in a development checkout
needs_record = pytest.mark.skipif(not os.path.isfile(RECORD), reason="the Physical-v1 cfg fingerprint record is an "
                                  "internal development record, not in the release package")


@needs_record
def test_physical_v1_record_covers_every_v1_cfg():
    rec = json.load(open(RECORD))["fingerprints"]
    ids = sorted(t for t in gym.registry if t.startswith("HSR-") and "-Physical" in t and t.endswith("-v1"))
    assert sorted(rec) == ids == sorted(list(PHYSICAL_V1_TASKS) + list(PHYSICAL_V1_RELATIVE_TASKS))
    assert len(ids) == 8


@needs_record
@pytest.mark.parametrize("task_id", sorted(list(PHYSICAL_V1_TASKS) + list(PHYSICAL_V1_RELATIVE_TASKS)))
def test_physical_v1_cfg_fingerprint_unchanged(task_id):
    assert _fingerprint(task_id) == json.load(open(RECORD))["fingerprints"][task_id], \
        f"{task_id}: a Physical-v1 cfg changed (DEV02-V11 must leave Physical-v1 untouched)"


# ================================================================================ v1.1 ids and cfgs
def test_six_v11_ids_registered_with_parent_agents():
    assert sorted(PHYSICAL_V1_1_TASKS) == sorted(V11_IDS)
    # DEV02-LSC adds one dev-only training id on top of the six profile ids (the internal DEV02-LSC plan).
    from hsrlab.tasks.manager_based.physical import PHYSICAL_V1_1_LINK_COST_TASKS
    assert sorted(i for i in gym.registry if i.endswith("-v1.1") and i not in PHYSICAL_V1_1_LINK_COST_TASKS) \
        == sorted(V11_IDS)
    for tid, (parent, _) in PHYSICAL_V1_1_TASKS.items():
        assert parent in PHYSICAL_V1_TASKS and tid == parent + ".1"
        kw, pk = gym.registry[tid].kwargs, gym.registry[parent].kwargs
        assert kw["env_cfg_entry_point"].endswith(":" + PHYSICAL_V1_1_TASKS[tid][1])
        assert {k: v for k, v in kw.items() if k != "env_cfg_entry_point"} == \
               {k: v for k, v in pk.items() if k != "env_cfg_entry_point"}, tid
        # unversioned for gymnasium: no collision with the HSR-*-Physical v1 family
        ns, name, version = gym.envs.registration.parse_env_id(tid)
        assert name == tid and version is None


def test_v11_ids_are_not_physical_v1_profile_ids():
    assert not set(PHYSICAL_V1_1_TASKS) & set(PHYSICAL_V1_TASKS)
    assert not set(PHYSICAL_V1_1_TASKS) & set(PHYSICAL_V1_RELATIVE_TASKS)


@pytest.mark.parametrize("task_id", V11_IDS)
def test_v11_is_v1_plus_the_coupling_term_only(task_id):
    a, b = _cfg(task_id), _cfg(PHYSICAL_V1_1_TASKS[task_id][0])
    assert b.robot_profile == "physical-v1" and a.robot_profile == "physical-v1.1"
    da, db = a.to_dict(), b.to_dict()
    # actions: exactly one extra term, the coupling, appended LAST; every other term identical, same order
    assert list(da["actions"]) == list(db["actions"]) + [TC.COUPLING_TERM]
    assert "arm_action" in db["actions"]
    term = da["actions"].pop(TC.COUPLING_TERM)
    assert term["asset_name"] == "robot" and term["class_type"].endswith("torso_coupling:TorsoLiftCouplingAction")
    assert isinstance(getattr(a.actions, TC.COUPLING_TERM), TC.TorsoLiftCouplingActionCfg)
    assert getattr(b.actions, TC.COUPLING_TERM, None) is None
    for k in ("actions", "observations", "rewards", "terminations", "events", "commands", "scene", "sim",
              "episode_length_s", "decimation", "curriculum"):
        assert da.get(k) == db.get(k), k
    da.pop("robot_profile")
    db.pop("robot_profile")
    assert da == db, f"{task_id} differs from its Physical-v1 cfg beyond the coupling term"
    assert a.sim.dt == b.sim.dt and a.decimation == b.decimation and a.episode_length_s == b.episode_length_s


@pytest.mark.parametrize("task_id", V11_IDS)
def test_v11_profile_values_unchanged(task_id):
    from hsrlab.profiles import physical_v1 as PV

    a = _cfg(task_id)
    assert a.scene.robot.actuators["arm"].velocity_limit_sim == PV.ARM_VELOCITY_LIMITS
    assert a.scene.robot.actuators["torso"].velocity_limit_sim == PV.TORSO_VELOCITY_LIMITS
    assert PV.provenance_mismatches() == []


def test_coupling_constants_match_the_robot():
    assert TC.TORSO_LIFT_RATIO == H.TORSO_LIFT_RATIO == tc.TORSO_COUPLING_RATIO == 0.5
    assert TC.TORSO_JOINT == H.TORSO_LIFT_JOINT
    assert set(TC.TorsoLiftCouplingActionCfg().to_dict()) - {"class_type", "asset_name", "debug_vis",
                                                              "clip"} == set(), "the term must have no parameter"


# ================================================================================ the term (fake articulation)
class _Data:
    def __init__(self, tgt):
        self.joint_pos_target = tgt


class _Asset:
    joint_names = ["odom_x_joint", "arm_lift_joint", "arm_flex_joint", "torso_lift_joint", "head_pan_joint"]

    def __init__(self, n):
        self.data = _Data(torch.zeros(n, len(self.joint_names)))
        self.writes = 0

    def set_joint_position_target_index(self, target, joint_ids):
        self.data.joint_pos_target[:, joint_ids] = target
        self.writes += 1


def _term(n=3):
    cls = TC.TorsoLiftCouplingAction
    t = object.__new__(cls)  # no env: the state its __init__ would build
    t._asset = _Asset(n)
    t.lift_id, t.torso_id = 1, 3
    t._joint_ids = [3]
    t._raw = torch.zeros(n, 0)
    t.apply_calls = 0
    return t


def test_term_is_zero_dim_and_writes_half_the_lift_target():
    t = _term()
    assert t.action_dim == 0 and t.raw_actions.shape == (3, 0) and t.is_torso_lift_coupling
    a = torch.rand(3, 6)
    t.process_actions(a[:, 6:6])  # ActionManager.process_action's slice for a 0-dim term after dims 5 + 1
    with pytest.raises(ValueError):
        t.process_actions(a[:, :1])
    tgt = t._asset.data.joint_pos_target
    tgt[:, 1] = torch.tensor([0.0, 0.3, 0.65])
    tgt[:, 2] = -1.0
    before = tgt.clone()
    t.apply_actions()
    assert torch.equal(tgt[:, 3], 0.5 * tgt[:, 1])
    keep = [0, 1, 2, 4]
    assert torch.equal(tgt[:, keep], before[:, keep]), "only the torso target is written"
    tgt[:, 1] = 0.1
    t.apply_actions()
    assert torch.equal(tgt[:, 3], torch.full((3,), 0.05)) and t.apply_calls == 2


class _AM:
    def __init__(self, terms):
        self._t = terms
        self.active_terms = list(terms)

    def get_term(self, n):
        return self._t[n]


def test_has_torso_coupling():
    t = _term()
    assert TC.has_torso_coupling(_AM({"arm_action": object(), "gripper_action": object(), TC.COUPLING_TERM: t}))
    assert not TC.has_torso_coupling(_AM({"arm_action": object(), "gripper_action": object()}))
    assert not TC.has_torso_coupling(_AM({"arm_action": object(), TC.COUPLING_TERM: object()}))


# ================================================================================ controller gain
K_LIFT, D_LIFT = H._ARM_STIFFNESS["arm_lift_joint"], H._ARM_DAMPING["arm_lift_joint"]
K_TORSO, D_TORSO = 5.0e3, 1.0e3   # hsr.py "torso" actuator


def test_torso_actuator_gains_are_the_ones_used_here():
    act = H.HSR_CFG.actuators["torso"] if hasattr(H, "HSR_CFG") else None
    if act is None:
        pytest.skip("no HSR_CFG export")
    assert act.stiffness == K_TORSO and act.damping == D_TORSO


def test_lift_servo_gain_v1_bit_for_bit_and_v11_unity():
    args = (torch.tensor(K_LIFT), torch.tensor(D_LIFT), torch.tensor(K_TORSO), torch.tensor(D_TORSO), H.TORSO_LIFT_RATIO)
    g1, t1 = TA.lift_servo_model(*args)
    k_eff = args[0] + 0.25 * args[2]
    assert torch.equal(g1, args[0] / k_eff)                 # the pre-v1.1 expression, bit-for-bit
    assert round(g1.item(), 6) == 0.888889
    g11, t11 = TA.lift_servo_model(*args, torso_target_coupled=True)
    assert g11.item() == 1.0 and torch.equal(t11, t1)     # same tau formula
    assert t1.item() == pytest.approx((D_LIFT + 0.25 * D_TORSO) / (K_LIFT + 0.25 * K_TORSO))
    gf, tf = TA.lift_servo_model(K_LIFT, D_LIFT, K_TORSO, D_TORSO, 0.5, torso_target_coupled=True)
    assert gf == 1.0 and tf == pytest.approx(4750 / 11250)


# ================================================================================ validator: torso coupling
DT = 1.0 / 60.0


def test_accumulator_needs_one_second_of_constant_target():
    acc = tc.TorsoCouplingAccumulator(1, DT)
    assert acc.K == 60
    out = [acc.update([0.4], [0.2 + 0.01], [True])[0] for _ in range(61)]
    assert all(e is None for e in out[:60]) and out[60] == pytest.approx(0.01)
    assert acc.samples[0] == [pytest.approx(0.01)]


def test_accumulator_moving_target_and_reset_clear_the_window():
    acc = tc.TorsoCouplingAccumulator(2, DT)
    for k in range(120):
        acc.update([0.3 + 1e-4 * k, 0.3], [0.15, 0.15], [True, True])
    assert acc.samples[0] == [] and len(acc.samples[1]) == 120 - 60
    acc.update([0.3, 0.3], [0.15, 0.15], [True, True], reset=[False, True])
    n1 = len(acc.samples[1])
    for _ in range(60):
        acc.update([0.3, 0.3], [0.15, 0.15], [True, True])
    assert len(acc.samples[1]) == n1        # 60 steps after a reset: window not yet full
    acc.update([0.3, 0.3], [0.15, 0.15], [True, False])
    assert acc.win[1] == []


def test_accumulator_tolerates_target_jitter_below_1e5():
    acc = tc.TorsoCouplingAccumulator(1, DT)
    for k in range(70):
        acc.update([0.5 + (5e-6 if k % 2 else 0.0)], [0.25], [True])
    assert len(acc.samples[0]) == 70 - 60


def test_verdict_pass_warn_info():
    st, msg, info = tc.torso_coupling_verdict([0.0034] * 10)
    assert st == tc.PASS and info["median_m"] == pytest.approx(0.0034)
    st, msg, info = tc.torso_coupling_verdict([0.0201] * 10 + [0.001])
    assert st == tc.WARN and "N32" in msg
    st, _, _ = tc.torso_coupling_verdict([0.005, 0.005, 0.0051])
    assert st == tc.PASS                    # <= threshold
    st, _, info = tc.torso_coupling_verdict([])
    assert st == tc.INFO and info["n_settled"] == 0


# ================================================================================ CLI allowlist
def test_cli_accepts_v11_ids_under_physical():
    from hsrlab import cli

    ids = cli._physical_variant_ids()
    assert set(V11_IDS) <= set(ids) and set(PHYSICAL_V1_RELATIVE_TASKS) <= set(ids)
