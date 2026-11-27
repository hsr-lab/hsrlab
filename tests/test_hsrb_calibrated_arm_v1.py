# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""The released robot profile ``hsrb-calibrated-arm-v1`` (HSRLab v0.2.0) is a pinned, supported artefact.

Pure Python, no Isaac. These are the release tests T1 (pinned parameters), T6 (registry / CLI) and T7 (licence) of
`an internal record`. The GPU tests are separate:
T2 / T3 / T5 in internal file calarm_isaac_checks.py (not released), and T4 in internal file test_release_calarm.py (not released).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import pathlib
import subprocess
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]

def _released(errs):
    """In the public release the study records (internal studies) are not distributed: drop only the evidence-path
    errors that their absence causes, keep every other validation error."""
    if (ROOT / "experiments").is_dir():
        return errs
    return [e for e in errs if not ("'experiments/" in e and "does not exist" in e)]

PKG = ROOT / "source/hsrlab/hsrlab"


def _load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


I = _load("hsrlab_profile_identities", "source/hsrlab/hsrlab/profiles/identities.py")
V1 = _load("hsrlab_profile_calarm_v1", "source/hsrlab/hsrlab/profiles/hsrb_calibrated_arm_v1.py")
P3 = V1._candidate()
C = _load("hsrlab_profile_candidates", "source/hsrlab/hsrlab/profiles/candidates/__init__.py")
R = _load("hsrlab_public_registry", "source/hsrlab/hsrlab/profiles/registry.py")
CARD = yaml.safe_load((ROOT / V1.CARD).read_text())

#: sha256 of the source text the released identity applies. A change here is a NEW profile version, not an edit.
PINNED_SOURCES = {
    "profiles/candidates/hsrb_calibrated_arm_v0_dev.py": "ab43940d9eb9fc964167ef763b534db9380e4b96812eb06e8f895730e57034f0",
    "profiles/candidates/hsrb_calibrated_arm_v1_dev.py": "4002fd5f774d06ff8ea4e8e365bcb6067b109bd9e097a81a00cba5661d4decfd",
    "profiles/candidates/hsrb_calibrated_arm_v2_dev.py": "bbed2507ed45dd4a2c90e22974c6e73aed9e30e187a4559ba29b369c35fd25b1",
    "profiles/candidates/hsrb_calibrated_arm_v3_dev.py": "a7903cd05dbb751db4ced66360158767d86a7d23a4bc557ef458437a564fcfb4",
    "command_path/action.py": "449330592ab9d9bbabbfbc48302ccaa88cec961029811b0e26c7954fbe8325ad",
    "command_path/delay.py": "614d426d3048117c885c3846ccff69f7e5e7c59e03b92dc4698e2287c72ed9e7",
    "command_path/jtc_batched.py": "48f9ba06ca234c06a4d12b6d008fb699f7252e3f6f09cabacf7a33c8f4995eb6",
    "command_path/semantics.py": "4a3bc7a259b37b82a3660444ae3edd80c869070bb822a85a1a9dc656454a7e66",
}
CALARM_IDS = {f"HSR-{f}-CalArm{p}-v1" for f in ("Reach", "Grasp", "PickPlace") for p in ("", "-Play")}


# --- T1: identity and pinned parameters --------------------------------------------------------

def test_identity_is_frozen_and_based_on_physical_v1_1():
    assert I.is_frozen(V1.NAME) and V1.NAME == "hsrb-calibrated-arm-v1"
    assert V1.BASE == "physical-v1.1" and I.is_frozen(V1.BASE)
    assert CARD["profile"] == V1.NAME and CARD["base_profile"] == V1.BASE
    assert not V1.NAME.startswith(I.CANDIDATE_PREFIX)


@pytest.mark.parametrize("rel, sha", sorted(PINNED_SOURCES.items()))
def test_applied_source_text_is_pinned(rel, sha):
    assert hashlib.sha256((PKG / rel).read_bytes()).hexdigest() == sha, f"{rel} changed: that is a new profile version"


def test_module_source_hashes_match_the_pins():
    got = V1.source_sha256()
    assert got == {k.split("/")[-1]: v for k, v in PINNED_SOURCES.items() if "candidates/" in k}


def test_card_equals_module_constants():
    j = CARD["joints"]
    assert set(j) == set(V1.ARM_JOINTS)
    for jn in V1.ARM_JOINTS:
        assert j[jn]["stiffness"] == V1.STIFFNESS[jn], jn
        assert j[jn]["damping"] == V1.DAMPING[jn], jn
        assert j[jn]["velocity_limit_sim"] == V1.VELOCITY_LIMIT_SIM[jn], jn
        assert j[jn]["vendor_velocity_limit"] == V1.VENDOR_VELOCITY_LIMITS[jn], jn
        assert j[jn]["servo_delay_s"] == V1.SERVO_DELAY_S.get(jn, 0.0), jn
        assert j[jn]["ceiling_measured"] is V1.CEILING_MEASURED[jn], jn
        assert (j[jn]["status"] == "calibrated") == (jn in V1.CALIBRATED_JOINTS), jn
    assert tuple(sorted(V1.UNCALIBRATED_JOINTS)) == tuple(sorted(set(V1.ARM_JOINTS) - set(V1.CALIBRATED_JOINTS)))
    assert CARD["command_path"]["action_term"] == V1.COMMAND_PATH_TERM
    assert CARD["promoted_from_module"] == V1.PROMOTED_MODULE.replace("\\", "/")
    assert set(CARD["not_calibrated"]) == set(V1.NOT_CALIBRATED)
    assert {t for ids in CARD["public_ids"].values() for t in ids} == CALARM_IDS


def test_module_constants_equal_the_promoted_candidate():
    """No numeric change from the held-out-validated candidate: the release is the candidate, re-labelled."""
    assert V1.ARM_JOINTS == P3.ARM_JOINTS
    assert V1.CALIBRATED_JOINTS == P3.CALIBRATED_JOINTS and V1.UNCALIBRATED_JOINTS == P3.UNCALIBRATED_JOINTS
    for jn in P3.CALIBRATED_JOINTS:
        assert V1.STIFFNESS[jn] == P3.STIFFNESS[jn] and V1.DAMPING[jn] == P3.DAMPING[jn], jn
    assert V1.VELOCITY_LIMIT_SIM == P3.EFFECTIVE_VELOCITY_LIMITS
    assert V1.VENDOR_VELOCITY_LIMITS == P3.VENDOR_VELOCITY_LIMITS
    assert V1.SERVO_DELAY_S == P3.SERVO_DELAY_S
    assert {j: v["hardware_saturation_confirmed"] for j, v in P3.OPERATIONAL_LIMIT_PROVENANCE.items()} == \
        {j: V1.CEILING_MEASURED[j] for j in P3.CALIBRATED_JOINTS}
    # the joints the candidate does not change keep their Physical-v1.1 values (asserted by the candidates' apply)
    assert V1.DAMPING["wrist_roll_joint"] == P3.PARENT_WRIST_FLEX["damping"] == V1.PHYSICAL_V1_1_DAMPING["wrist_roll_joint"]
    assert V1.PHYSICAL_V1_1_DAMPING["arm_lift_joint"] == P3.FROZEN_DAMPING["arm_lift_joint"]


def test_promotion_record_names_the_new_identity():
    """The promotion is recorded on the identity (``promoted_from``) and by ``promotion_record()``.

    ``candidates.validate`` predates promoting INTO an identity that is already declared, so it reports exactly one
    error for the promoted record. ``candidates/__init__.py`` is pinned by the open HSR-B robot session's
    controller manifest, so it is NOT edited here. Follow-up for the maintainers: accept
    ``I.get(target).promoted_from == candidate.name`` once that session has closed."""
    rec = V1.promotion_record()
    assert rec.status == "promoted" and rec.promoted_to == V1.NAME and rec.name == P3.NAME
    assert I.get(V1.NAME).promoted_from == P3.NAME
    CV = P3.P0._cands()     # the candidates module the chain itself uses (package or by-path, as P3 was loaded)
    assert _released(CV.validate(P3.build())) == []                      # the evidence chain itself is valid
    errs = _released(CV.validate(rec))
    assert errs == [f"promoted_to {V1.NAME!r} is an existing frozen identity; promotion creates a new one"], errs
    assert P3.build().status == "heldout-validated"          # the candidate module itself is not edited


def test_card_numbers_appear_in_the_docs_page():
    doc = (ROOT / "docs/robot/calibrated_hsrb.md").read_text()
    for s in ("hsrb-calibrated-arm-v1", "**900**", "**30**", "**640**", "**18.75**", "**0.15 m/s**", "1/120 s",
              "0.051 mm", "0.354 mrad", "0.552 mrad", "0.36 mrad", "a calibrated arm, not a calibrated robot"):
        assert s in doc, s
    for t in CALARM_IDS:
        assert t in doc, t


# --- T6: registry and CLI ------------------------------------------------------------------------

def _calarm_pkg_tasks():
    tree = ast.parse((PKG / "tasks/manager_based/calibrated/__init__.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "CALARM_V1_TASKS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError("no CALARM_V1_TASKS")


def test_exactly_six_calarm_ids_registered_on_the_v1_1_parents():
    reg = set(R.registered_ids())
    assert {t for t in reg if "-CalArm" in t} == CALARM_IDS
    tasks = _calarm_pkg_tasks()
    assert set(tasks) == CALARM_IDS
    phys = ast.parse((PKG / "tasks/manager_based/physical/__init__.py").read_text())
    v11 = next(ast.literal_eval(n.value) for n in phys.body if isinstance(n, ast.Assign)
               and any(getattr(t, "id", None) == "PHYSICAL_V1_1_TASKS" for t in n.targets))
    for tid, (parent, cls) in tasks.items():
        assert parent in v11, tid
        assert parent.replace("-Physical", "-CalArm").replace("-v1.1", "-v1") == tid
        assert cls.startswith("HSR") and "CalArmV1EnvCfg" in cls


def test_calibrated_fidelity_in_the_registry():
    assert R.FIDELITIES[-1] == "calibrated" and R.ROBOT_PROFILE["calibrated"] == V1.NAME
    for fam in ("Reach", "Grasp", "PickPlace"):
        assert R.calibrated_ids(fam) == (f"HSR-{fam}-CalArm-v1", f"HSR-{fam}-CalArm-Play-v1")
    for fam in ("Navigation", "MobilePickPlace"):
        assert R.calibrated_ids(fam) is None
    rows = [r for r in R.public_table() if r["fidelity"] == "calibrated"]
    assert len(rows) == 5
    assert all(r["registered"] and r["status"] == "released-v0.2.0" for r in rows if r["train_id"])
    assert R.label("calibrated") == R.CALIBRATED_LABEL and "uncalibrated" in R.CALIBRATED_LABEL
    assert R.label("physical") == R.EXPERIMENTAL_LABEL


def test_cli_maps_calibrated_to_the_calarm_ids():
    CLI = _load("hsrlab_cli_for_calarm", "source/hsrlab/hsrlab/cli.py")
    p = CLI.make_plan(["train", "--task", "grasp", "--fidelity", "calibrated", "--dry-run"])
    (cmd,) = p["commands"]
    assert "HSR-Grasp-CalArm-v1" in cmd and cmd[cmd.index("--fidelity") + 1] == "calibrated"
    assert p["label"] == R.CALIBRATED_LABEL
    p = CLI.make_plan(["evaluate", "--task", "reach", "--fidelity", "calibrated", "--checkpoint", "x.pt", "--dry-run"])
    assert "HSR-Reach-CalArm-Play-v1" in p["commands"][0]
    assert p["record"]["data"]["robot_profile"] == V1.NAME and p["record"]["data"]["label"] == R.CALIBRATED_LABEL
    with pytest.raises(SystemExit) as e:
        CLI.make_plan(["train", "--task", "navigation", "--fidelity", "calibrated", "--dry-run"])
    assert e.value.code == CLI.EXIT_NOT_AVAILABLE
    with pytest.raises(SystemExit):
        CLI.make_plan(["train", "--task", "grasp", "--fidelity", "calibrated", "--mass-rand", "0.8,1.2", "--dry-run"])


def test_make_hook_labels_calarm_ids_and_refuses_physical_ids_under_calibrated(monkeypatch, tmp_path):
    import types

    CLI = _load("hsrlab_cli_for_calarm", "source/hsrlab/hsrlab/cli.py")
    fake = types.ModuleType("gymnasium")
    fake.make = lambda env_id, *a, **k: "env"
    monkeypatch.setitem(sys.modules, "gymnasium", fake)
    CLI._install_make_hook("calibrated", {}, "train")
    cfg = types.SimpleNamespace(log_dir=str(tmp_path / "run"))
    assert fake.make("HSR-Grasp-CalArm-v1", cfg=cfg) == "env"
    assert cfg.hsrlab_robot_profile == V1.NAME and cfg.hsrlab_label == R.CALIBRATED_LABEL
    with pytest.raises(RuntimeError, match="CalArm"):
        fake.make("HSR-Grasp-Physical-v1.1", cfg=types.SimpleNamespace())
    CLI._install_make_hook("physical", {}, "train")
    with pytest.raises(RuntimeError, match="Physical-v1"):
        fake.make("HSR-Grasp-CalArm-v1", cfg=types.SimpleNamespace())


# --- T7: licence: parameters and code only ---------------------------------------------------------

def test_no_toyota_asset_is_tracked():
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    bad = [f for f in files if f.lower().endswith((".usd", ".usda", ".usdc", ".stl", ".dae", ".obj"))
           or f.startswith(("third_party/", "source/hsrlab/hsrlab/assets/hsr/"))]
    assert not bad, bad[:10]


def test_docs_state_the_licences():
    doc = (ROOT / "docs/robot/calibrated_hsrb.md").read_text()
    assert "CC BY-NC-ND 4.0" in doc and "CC BY 4.0" in doc and "NOT shipped" in doc
    assert "scripts/setup_hsr_assets.py" in doc
    assert "CC BY-NC-ND" in CARD["licence"]["meshes"] and "CC BY 4.0" in CARD["licence"]["hardware_traces"]
