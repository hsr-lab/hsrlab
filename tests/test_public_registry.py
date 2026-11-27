"""The public registry (``hsrlab.profiles.registry``) and the checkpoint metadata built from it.

Pure Python: runs under plain ``python3 -m pytest`` and under ``./hsrlab.sh -p -m pytest``. Every
expected value is read from the source registries (frozen_baselines.yaml,
v01_task_fingerprints.json), never typed in -- the point is that the public face cannot drift from them.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import statistics
import sys

import pytest
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("hsrlab_public_registry", "source/hsrlab/hsrlab/profiles/registry.py")
FB = yaml.safe_load((ROOT / "configs/frozen_baselines.yaml").read_text())


# --- registry -------------------------------------------------------------------------------

def test_registry_imports_nothing_from_the_hsrlab_package():
    """Loaded by path under plain python3; an `import hsrlab...` would register every task (Isaac Lab)."""
    tree = ast.parse((ROOT / "source/hsrlab/hsrlab/profiles/registry.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and not (node.module or "").startswith("hsrlab"), ast.unparse(node)
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith(("hsrlab", "isaaclab", "omni", "torch")) for a in node.names)


def test_static_id_scan_finds_exactly_the_fingerprinted_v0_ids():
    recorded = set(json.loads((ROOT / "configs/v01_task_fingerprints.json").read_text()))
    found = {t for t in R.registered_ids() if t.endswith("-v0")}
    assert found == recorded


def test_five_public_families_four_fidelities():
    """HSRLab v0.2.0 adds the ``calibrated`` level (hsrb-calibrated-arm-v1); the other three are unchanged."""
    assert R.FAMILIES == ("Reach", "Grasp", "PickPlace", "Navigation", "MobilePickPlace")
    assert R.FIDELITIES == ("benchmark", "physical", "stress", "calibrated")
    rows = R.public_table()
    assert len(rows) == 20
    assert {(r["family"], r["fidelity"]) for r in rows} == {(f, x) for f in R.FAMILIES for x in R.FIDELITIES}


@pytest.mark.parametrize("family", ["Reach", "Grasp", "PickPlace", "Navigation", "MobilePickPlace"])
def test_benchmark_ids_and_status_come_from_frozen_baselines(family):
    spec = R.FAMILY_SPECS[family]
    entry = FB[spec.baseline_key]
    train, play = R.benchmark_ids(family)
    assert train == entry[spec.train_field] and play == entry[spec.eval_field]
    reg = set(R.registered_ids())
    assert train in reg and play in reg
    row = next(r for r in R.public_table() if r["family"] == family and r["fidelity"] == "benchmark")
    assert row["status"] == entry["classification"]
    assert row["robot_profile"] == "benchmark-v0"


def test_benchmark_status_is_canonical_except_mobile_pickplace():
    status = {r["family"]: r["status"] for r in R.public_table() if r["fidelity"] == "benchmark"}
    assert status == {"Reach": "canonical", "Grasp": "canonical", "PickPlace": "canonical",
                      "Navigation": "canonical", "MobilePickPlace": "abstract-only"}


@pytest.mark.parametrize("family", ["Reach", "Grasp", "PickPlace", "Navigation"])
def test_reference_success_is_the_recorded_pair(family):
    ev = FB[R.FAMILY_SPECS[family].baseline_key]["evaluation"]
    ref = R.reference_success(family)
    assert [ref["mean"], ref["sd"]] == [float(x) for x in ev["success_mean_sd"]]
    assert ref["per_seed"] == {int(k): float(v) for k, v in ev["success_per_seed"].items()}


def test_mobile_pickplace_reference_is_computed_from_its_recorded_seeds():
    per = FB["mobile_pickplace_v1"]["evaluation_provenance"]["success_per_seed"]
    ref = R.reference_success("MobilePickPlace")
    assert ref["mean"] == pytest.approx(statistics.mean(per.values()))
    assert ref["sd"] == pytest.approx(statistics.stdev(per.values()))
    assert "computed" in ref["source"] and ref["classification"] == "abstract-only"


def test_physical_ids_follow_the_contract_and_skip_the_abstract_base_families():
    for fam in ("Reach", "Grasp", "PickPlace"):
        assert R.physical_ids(fam) == (f"HSR-{fam}-Physical-v1", f"HSR-{fam}-Physical-Play-v1")
    for fam in ("Navigation", "MobilePickPlace"):
        assert R.physical_ids(fam) is None
        for r in R.public_table():
            if r["family"] == fam and r["fidelity"] != "benchmark":
                assert r["train_id"] is None and "abstract planar base" in r["status"]


def test_physical_rows_are_experimental_and_carry_no_reference():
    for r in R.public_table():
        if r["fidelity"] in ("physical", "stress") and r["train_id"]:
            assert r["status"].startswith("experimental-v0.2-dev")
            assert r["reference"] is None and r["robot_profile"] == "physical-v1"


def test_all_lists_every_registered_id_once():
    groups = R.all_ids_by_family()
    listed = [t for rows in groups.values() for t, _ in rows]
    assert sorted(listed) == R.registered_ids()
    for fam, rows in groups.items():
        if fam in R.FAMILIES:
            assert all(R.family_of(t) == fam for t, _ in rows)


def test_classes_of_ids_follow_the_registry():
    c = R.known_classes()
    assert c["HSR-Reach-Play-v0"] == {"canonical"}               # not the n45 pair's class
    assert "physical-fidelity-only" in c["HSR-Reach-Play-v1"]
    assert c["HSR-MobilePickPlace-ArmFirstEMA-EvalPlay-v0"] == {"abstract-only"}
    assert "HSR-Grasp-v0" not in c                                # named only under `supersedes:`


def test_family_resolution():
    assert R.resolve_family("pickplace") == "PickPlace"
    assert R.resolve_family("mobile_pickplace") == "MobilePickPlace"
    assert R.family_of("HSR-MobilePickPlace-ArmFirstEMA-EvalPlay-v0") == "MobilePickPlace"
    with pytest.raises(KeyError):
        R.resolve_family("Drawer")


