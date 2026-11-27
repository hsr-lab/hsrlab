# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-LSC: link-specific safety cost on Physical-v1.1 Grasp (the internal DEV02-LSC plan).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Config-level tests (Isaac Lab importable, no app) and pure
tests of the term on synthetic force histories:

* cfg B = HSRGraspPhysicalV1_1EnvCfg + safe_motion.add_diagnostic_sensors + ONE reward term, nothing else;
* parity of the term's per-step indicator with the safe_motion U3 detector (summarise_episode) on synthetic
  per-substep histories: 1-substep spike, 2-substep run, runs across a step boundary, several links, finger force
  ignored, exactly-at-threshold, random histories; the reset-step exemption; the history ordering and residual;
* the registration (train id only) with the HSR-Grasp-Physical-v1.1 agent kwargs, and the CLI allowlist.
"""

from __future__ import annotations

import importlib
import itertools
import os

import numpy as np
import pytest
import torch

pytest.importorskip("isaaclab")
gym = pytest.importorskip("gymnasium")

import hsrlab.tasks  # noqa: E402,F401
from hsrlab.tasks.manager_based.physical import (  # noqa: E402
    PHYSICAL_V1_1_LINK_COST_TASKS,
    PHYSICAL_V1_1_TASKS,
    PHYSICAL_V1_RELATIVE_TASKS,
    PHYSICAL_V1_TASKS,
)
from hsrlab.tasks.manager_based.physical import link_cost as LC  # noqa: E402
from hsrlab.validation import safe_motion as sm  # noqa: E402

TID = "HSR-Grasp-Physical-LinkCost-v1.1"
PARENT = "HSR-Grasp-Physical-v1.1"


def _cfg(task_id):
    mod, cls = gym.registry[task_id].kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


# ================================================================================ constants
def test_links_bodies_and_thresholds():
    assert LC.NONFINGER_LINKS == ("palm", "wrist_roll", "wrist_flex", "arm_roll", "arm_flex")
    assert LC.NONFINGER_BODIES == ("wrist_roll_link", "wrist_flex_link", "arm_roll_link", "arm_flex_link")
    assert set(LC.NONFINGER_BODIES) <= set(sm.CONTACT_BODIES)
    assert not set(LC.NONFINGER_BODIES) & {sm.LINK_BODY[k] for k in sm.FINGER_LINKS}
    assert LC.REPORTING_LINK == {"wrist_roll_link": "palm", "wrist_flex_link": "wrist_flex",
                                 "arm_roll_link": "arm_roll", "arm_flex_link": "arm_flex"}
    # the stage-2 values (configs/safety/thresholds_stage2.yaml, the public copy of the DEV02-SAFE stage-2
    # thresholds), read by the safe_motion loader
    assert LC.stage2_contact_params() == {"contact_force": 0.5, "min_physics_steps": 2}
    th = sm.load_thresholds(LC.THRESHOLDS_FILE)
    assert th["contact_force"] == 0.5 and th["contact_min_physics_steps"] == 2


def test_public_thresholds_equal_the_dev_record():
    """configs/safety/thresholds_stage2.yaml is a byte-identical copy of the DEV02-SAFE stage-2 evidence file."""
    assert os.path.relpath(LC.THRESHOLDS_FILE, LC._ROOT) == os.path.join("configs", "safety", "thresholds_stage2.yaml")
    dev = os.path.join(LC._ROOT, "docs", "dev", "evidence", "safe", "thresholds_stage2.yaml")
    if not os.path.isfile(dev):
        pytest.skip("the DEV02-SAFE evidence file is an internal record, not in the release package")
    with open(dev, "rb") as a, open(LC.THRESHOLDS_FILE, "rb") as b:
        assert a.read() == b.read()


# ================================================================================ cfg B = parent + 2 additions
def test_cfg_b_is_parent_plus_sensors_plus_one_term():
    b = _cfg(TID)
    a = _cfg(PARENT)
    a_sensors = _cfg(PARENT)
    sm.add_diagnostic_sensors(a_sensors, "grasp")
    db, da, das = b.to_dict(), a.to_dict(), a_sensors.to_dict()
    # exactly one extra reward term, appended LAST; the parent's terms identical and in order
    assert list(db["rewards"]) == list(da["rewards"]) + [LC.TERM_NAME]
    term = db["rewards"].pop(LC.TERM_NAME)
    assert term["weight"] == -10.0 == LC.WEIGHT
    assert term["params"] == {"contact_force": 0.5, "min_physics_steps": 2}
    assert term["func"].endswith("link_cost:nonfinger_table_contact")
    assert getattr(a.rewards, LC.TERM_NAME, None) is None
    # everything else == parent + add_diagnostic_sensors, exactly
    assert db == das, "cfg B differs from Physical-v1.1 Grasp + add_diagnostic_sensors beyond the reward term"
    # and add_diagnostic_sensors touched the scene only (robot contact reporting, sm_* sensors, object reporting)
    for k in da:
        if k != "scene":
            assert das[k] == da[k], k
    extra = sorted(set(das["scene"]) - set(da["scene"]))
    assert extra == sorted([f"sm_link_{x}" for x in sm.CONTACT_BODIES] + ["sm_obj"])
    changed = sorted(k for k in da["scene"] if das["scene"][k] != da["scene"][k])
    assert changed == ["object", "robot"], changed
    assert b.scene.robot.spawn.contact_report_bodies[-len(sm.CONTACT_BODIES):] == list(sm.CONTACT_BODIES)
    for x in LC.NONFINGER_BODIES:
        s = getattr(b.scene, f"sm_link_{x}")
        assert s.history_length == b.decimation == 2 and s.update_period == 0.0
        assert s.filter_prim_paths_expr == [sm.OBJECT_FILTER]
    assert b.robot_profile == "physical-v1.1"
    assert b.sim.dt == a.sim.dt and b.decimation == a.decimation and b.episode_length_s == a.episode_length_s


# ================================================================================ registration / CLI
def test_registered_train_id_only_with_parent_agent():
    assert PHYSICAL_V1_1_LINK_COST_TASKS == {TID: (PARENT, "HSRGraspPhysicalLinkCostV1_1EnvCfg")}
    assert TID in gym.registry
    kw, pk = gym.registry[TID].kwargs, gym.registry[PARENT].kwargs
    assert kw["env_cfg_entry_point"].endswith("physical.physical_env_cfg:HSRGraspPhysicalLinkCostV1_1EnvCfg")
    assert {k: v for k, v in kw.items() if k != "env_cfg_entry_point"} == \
           {k: v for k, v in pk.items() if k != "env_cfg_entry_point"}
    assert not [t for t in gym.registry if "LinkCost" in t and t != TID], "no Play id is registered"
    for d in (PHYSICAL_V1_TASKS, PHYSICAL_V1_RELATIVE_TASKS, PHYSICAL_V1_1_TASKS):
        assert TID not in d
    ns, name, version = gym.envs.registration.parse_env_id(TID)
    assert name == TID and version is None


def test_cli_accepts_and_labels_the_id_physical_v1_1():
    from hsrlab import cli

    assert TID in cli._physical_variant_ids()
    assert cli._variant_profile(TID, "physical") == "physical-v1.1"
    assert cli._variant_profile("HSR-Grasp-Physical-v1", "physical") == "physical-v1"


# ================================================================================ synthetic U3 reference
CF, NMIN, H = 0.5, 2, 2
NB = len(sm.CONTACT_BODIES)
NF_IDX = [sm.CONTACT_BODIES.index(b) for b in LC.NONFINGER_BODIES]
TH = sm.load_thresholds(LC.THRESHOLDS_FILE)
TH0 = {**TH, "contact_merge_gap_control_steps": 0}   # no merging: the reward never merges events


def _trace(sub):
    """Minimal Grasp trace (PRE-APPROACH throughout, everything clear) carrying the per-substep table force
    ``sub`` (T, NB, H) in safe_motion's layout (oldest first)."""
    T = sub.shape[0]
    L = len(sm.LINKS)
    obj = np.tile([0.5, 0.0, 0.625], (T, 1))
    pad = np.tile([0.5, 0.4, 0.9], (T, 1))
    return {
        "ep_step": np.arange(1, T + 1, dtype=float), "obj_pos": obj, "obj_quat": np.tile([0, 0, 0, 1.0], (T, 1)),
        "obj_vel": np.zeros((T, 3)), "obj_bottom": obj[:, 2] - 0.025, "obj_top": obj[:, 2] + 0.025,
        "target": np.full((T, 3), np.nan), "pad_mid": pad, "span": np.full(T, 0.17),
        "pad_obj_dist": np.linalg.norm(obj - pad, axis=1), "pad_obj_dxy": np.linalg.norm((obj - pad)[:, :2], axis=1),
        "q": np.zeros((T, 5)), "action": np.zeros((T, 6)), "grip_cmd": np.ones(T),
        "link_minz": np.full((T, L), 0.9), "link_clear": np.full((T, L), 0.3), "link_under": np.zeros((T, L)),
        "table_f": sub.max(axis=2), "table_f_sub": sub.reshape(T, -1), "net_f": sub.max(axis=2),
        "link_obj_f": np.zeros((T, NB)), "fobj_l": np.zeros(T), "fobj_r": np.zeros(T),
        "obj_table_f": np.full(T, 0.98), "secure": np.zeros(T), "success": np.zeros(T),
    }


def u3_mask(sub, th=TH0):
    """safe_motion's U3 per-step, per-link contact mask (unmerged), from its own summarise_episode."""
    T = sub.shape[0]
    s = sm.summarise_episode(_trace(sub), family="grasp", dt=1.0, th=th, joint_limits=[[-10.0, 10.0]] * 5)
    m = np.zeros((T, len(sm.LINKS)), dtype=bool)
    for e in s["contact_events"] + s["expected_finger_contact_events"]:
        a = int(e["start_step"])
        m[a:a + int(round(e["span_s"])), sm.LINKS.index(e["link"])] = True
    return m


def u3_nonfinger(sub):
    """U3 mask on the non-finger bodies, in NONFINGER_BODIES order (each body under its reporting link)."""
    m = u3_mask(sub)
    return m[:, [sm.LINKS.index(LC.REPORTING_LINK[b]) for b in LC.NONFINGER_BODIES]]


def term_steps(sub):
    """The term's per-step indicator on the non-finger bodies (T, 4): step_contact on each step's window."""
    r = torch.as_tensor(sub[:, NF_IDX, :], dtype=torch.float32)
    return LC.step_contact(r, CF, NMIN).numpy()


def u3_isolated(sub):
    """U3 applied to each control step's window ALONE (a T=1 episode per step)."""
    return np.concatenate([u3_nonfinger(sub[t:t + 1]) for t in range(sub.shape[0])], axis=0)


def _sub(T, spec):
    """spec: {(body, step, substep): force}."""
    s = np.zeros((T, NB, H))
    for (b, t, h), f in spec.items():
        s[t, sm.CONTACT_BODIES.index(b), h] = f
    return s


AF = "arm_flex_link"


def test_wrist_roll_body_is_reported_under_palm_by_u3_too():
    s = _sub(3, {("wrist_roll_link", 1, 0): 2.0, ("wrist_roll_link", 1, 1): 2.0})
    m = u3_mask(s)
    assert m[1, sm.LINKS.index("palm")] and not m[:, sm.LINKS.index("wrist_roll")].any()
    assert term_steps(s)[:, 0].tolist() == [False, True, False]


@pytest.mark.parametrize("case, spec, term_want, u3_want", [
    ("1-substep spike", {(AF, 1, 0): 50.0}, [0, 0, 0, 0], [0, 0, 0, 0]),
    ("1-substep spike, last substep", {(AF, 1, 1): 50.0}, [0, 0, 0, 0], [0, 0, 0, 0]),
    ("2-substep run inside a step", {(AF, 1, 0): 1.0, (AF, 1, 1): 1.0}, [0, 1, 0, 0], [0, 1, 0, 0]),
    ("exactly at the threshold", {(AF, 1, 0): 0.5, (AF, 1, 1): 0.5}, [0, 0, 0, 0], [0, 0, 0, 0]),
    ("just above", {(AF, 1, 0): 0.5001, (AF, 1, 1): 0.5001}, [0, 1, 0, 0], [0, 1, 0, 0]),
    # a 2-substep run across the boundary: 1 substep in each step -> the reward marks neither, U3 marks both
    ("2-run across boundary", {(AF, 1, 1): 1.0, (AF, 2, 0): 1.0}, [0, 0, 0, 0], [0, 1, 1, 0]),
    # 3-substep run: 2 in step 1, 1 in step 2 -> reward marks step 1 only, U3 both
    ("3-run across boundary", {(AF, 1, 0): 1.0, (AF, 1, 1): 1.0, (AF, 2, 0): 1.0}, [0, 1, 0, 0], [0, 1, 1, 0]),
    ("4-run over two full steps", {(AF, 1, 0): 1, (AF, 1, 1): 1, (AF, 2, 0): 1, (AF, 2, 1): 1}, [0, 1, 1, 0],
     [0, 1, 1, 0]),
    ("alternating spikes", {(AF, 0, 1): 9, (AF, 1, 1): 9, (AF, 2, 1): 9, (AF, 3, 1): 9}, [0, 0, 0, 0], [0, 0, 0, 0]),
])
def test_parity_cases(case, spec, term_want, u3_want):
    s = _sub(4, spec)
    j = LC.NONFINGER_BODIES.index(AF)
    assert term_steps(s)[:, j].astype(int).tolist() == term_want, case
    assert u3_nonfinger(s)[:, j].astype(int).tolist() == u3_want, case
    assert (term_steps(s) == u3_isolated(s)).all(), case
    assert not (term_steps(s) & ~u3_nonfinger(s)).any(), case


def test_several_links_and_fingers_ignored():
    spec = {("wrist_roll_link", 0, 0): 3, ("wrist_roll_link", 0, 1): 3,
            ("wrist_flex_link", 0, 0): 3, ("wrist_flex_link", 0, 1): 3,
            ("arm_roll_link", 1, 0): 3, ("arm_roll_link", 1, 1): 3,
            (AF, 0, 0): 3, (AF, 0, 1): 3, (AF, 1, 0): 3, (AF, 1, 1): 3}
    for b in (sm.LINK_BODY[k] for k in sm.FINGER_LINKS):      # large finger<->table forces, every substep
        for t, h in itertools.product(range(3), range(H)):
            spec[(b, t, h)] = 100.0
    s = _sub(3, spec)
    c = term_steps(s)
    assert c.sum(axis=1).tolist() == [3, 2, 0]                # the reward value per step (before the exemption)
    assert (c == u3_nonfinger(s)).all()
    assert u3_mask(s)[:, [sm.LINKS.index(k) for k in sm.FINGER_LINKS if k.endswith("distal")]].any()  # U3 sees them
    s_nofinger = s.copy()
    s_nofinger[:, [sm.CONTACT_BODIES.index(sm.LINK_BODY[k]) for k in sm.FINGER_LINKS]] = 0.0
    assert (term_steps(s_nofinger) == c).all()


def test_random_histories_parity():
    rng = np.random.default_rng(0)
    n_diff = 0
    for _ in range(40):
        T = int(rng.integers(1, 30))
        s = np.where(rng.random((T, NB, H)) < 0.45, rng.uniform(0.0, 3.0, (T, NB, H)), 0.0)
        c, full = term_steps(s), u3_nonfinger(s)
        assert (c == u3_isolated(s)).all()                    # == U3 on each step's window in isolation
        assert not (c & ~full).any()                          # never marks a step U3 does not mark
        # every step U3 marks and the term does not touches a qualifying run with < NMIN substeps inside the step
        sub = s[:, NF_IDX, :]
        for t, j in zip(*np.nonzero(full & ~c)):
            inside = sub[t, j] > CF
            assert inside.any() and not (inside.all())
            n_diff += 1
    assert n_diff > 0  # the boundary difference does occur in random histories (and only there)


def test_general_window_rule():
    """step_contact for other H / nmin (the rule, not just the Grasp plant's H = 2)."""
    f = torch.tensor([[0, 1, 1, 0, 1], [1, 0, 1, 0, 1], [1, 1, 1, 0, 0], [0.5, 0.6, 0.6, 0.6, 0.0]])
    assert LC.step_contact(f, 0.5, 2).tolist() == [True, False, True, True]
    assert LC.step_contact(f, 0.5, 3).tolist() == [False, False, True, True]
    assert LC.step_contact(f, 0.5, 1).tolist() == [True, True, True, True]


# ================================================================================ the term (fake sensors)
class _Data:
    def __init__(self, net, fm):
        self.net_forces_w_history = net
        self.force_matrix_w_history = fm


class _Sensor:
    def __init__(self, net, fm):
        self._d = _Data(net, fm)
        self.reads = 0

    @property
    def data(self):
        self.reads += 1
        return self._d


def _term(n, newest_first_resid):
    """A term on fake sensors: ``newest_first_resid`` (n, B, H) is the table share (z), the object share is a
    constant x-vector, so |net - object| == the table share."""
    t = object.__new__(LC.nonfinger_table_contact)
    sens = []
    for j in range(len(LC.NONFINGER_BODIES)):
        tab = torch.zeros(n, H, 1, 3)
        tab[..., 0, 2] = newest_first_resid[:, j, :]
        obj = torch.zeros(n, H, 1, 1, 3)
        obj[..., 0] = 7.0
        sens.append(_Sensor(tab + obj[:, :, :, 0, :], obj))
    t._sensors = sens
    t._first = torch.ones(n, dtype=torch.bool)
    return t


def test_residual_history_flips_to_oldest_first_and_removes_object_share():
    newest_first = torch.zeros(1, 4, H)
    newest_first[0, 3] = torch.tensor([0.0, 2.0])   # arm_flex: OLDER substep 2 N, newest 0 N
    t = _term(1, newest_first)
    r = LC.residual_history(t._sensors[3])
    assert torch.allclose(r, torch.tensor([[2.0, 0.0]]))


def test_term_value_and_reset_exemption():
    n = 3
    resid = torch.zeros(n, 4, H)
    resid[:, 3] = 2.0                         # arm_flex in contact on both substeps, every env
    resid[1, 0] = 2.0                         # env 1: wrist_roll_link too
    t = _term(n, resid.flip(-1))
    env = object()
    # first control step after creation / reset: exempt
    assert t(env, 0.5, 2).tolist() == [0.0, 0.0, 0.0]
    assert t(env, 0.5, 2).tolist() == [1.0, 2.0, 1.0]
    t.reset(torch.tensor([2]))                # env 2 reset at the end of this step
    assert t(env, 0.5, 2).tolist() == [1.0, 2.0, 0.0]
    assert t(env, 0.5, 2).tolist() == [1.0, 2.0, 1.0]
    assert t.last_contact.shape == (n, 4)
    t.reset(None)
    assert t(env, 0.5, 2).tolist() == [0.0, 0.0, 0.0]


def test_substep_refresh_reads_every_sensor_once_per_scene_update():
    t = _term(1, torch.zeros(1, 4, H))

    class _Scene:
        def __init__(self):
            self.calls = []

        def update(self, dt):
            self.calls.append(dt)
            return "ok"

    sc = _Scene()
    t._install_substep_refresh(sc)
    for _ in range(4):
        assert sc.update(1 / 120) == "ok"
    assert sc.calls == [1 / 120] * 4
    assert [s.reads for s in t._sensors] == [4] * 4
