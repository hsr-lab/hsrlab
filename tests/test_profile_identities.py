# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Every restatement of a frozen robot-profile identity spells it as ``hsrlab.profiles.identities`` does.

Pure Python, no Isaac: the restating modules are parsed (AST), never imported. A silent rename of a
frozen identity, or a candidate name leaking into a public track, fidelity or result table, fails here.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib
import re
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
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

#: A string shaped like a profile identity (what a rename would still look like).
_PROFILE_SHAPED = re.compile(r"^(benchmark|physical)-v\d+(\.\d+)*$")


def _tree(rel):
    return ast.parse((PKG / rel).read_text())


def _top_assign(rel, name):
    """Literal value of the module-level ``name = <literal>`` (or annotated) in ``rel``."""
    for node in _tree(rel).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(isinstance(t, ast.Name) and t.id == name for t in targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{rel}: no module-level {name} =")


def _function(rel, name):
    for node in ast.walk(_tree(rel)):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{rel}: no function {name}")


def _strings(node):
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def _profile_literals(node):
    return {s for s in _strings(node) if _PROFILE_SHAPED.match(s)}


def _attr_writes(node):
    """Attribute names assigned (``x.attr = ...`` and ``setattr(x, "attr", ...)``) inside ``node``."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Assign):
            out |= {t.attr for t in n.targets if isinstance(t, ast.Attribute)}
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "setattr" and len(n.args) >= 2 \
                and isinstance(n.args[1], ast.Constant):
            out.add(n.args[1].value)
    return out


def _getattr_reads(node):
    return {n.args[1].value for n in ast.walk(node)
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "getattr" and len(n.args) >= 2
            and isinstance(n.args[1], ast.Constant)}


# --- the declaration itself -------------------------------------------------------------------

def test_identities_is_pure():
    tree = ast.parse((PKG / "profiles/identities.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and not (node.module or "").startswith(("hsrlab", "isaaclab", "omni", "torch"))
        if isinstance(node, ast.Import):
            assert not any(a.name.startswith(("hsrlab", "isaaclab", "omni", "torch")) for a in node.names)


def test_exactly_the_frozen_identities():
    """The three v0.2-dev identities, plus hsrb-calibrated-arm-v1 (HSRLab v0.2.0, R-RELEASE-DECISIONS)."""
    assert [i.name for i in I.FROZEN] == ["benchmark-v0", "physical-v1", "physical-v1.1", "hsrb-calibrated-arm-v1"]
    assert all(i.status == "frozen" and i.meaning.strip() for i in I.FROZEN)
    assert I.DEFAULT_PROFILE == "benchmark-v0" and I.is_frozen(I.DEFAULT_PROFILE)


@pytest.mark.parametrize("ident", [i.name for i in I.FROZEN])
def test_each_identity_is_spelled_where_it_is_defined(ident):
    entry = I.get(ident)
    for rel in entry.defined_in:
        path = ROOT / rel
        assert path.is_file(), rel
        assert f'"{ident}"' in path.read_text() or f"profile: {ident}" in path.read_text(), (ident, rel)


def test_stress_is_derived_not_a_profile():
    (stress,) = I.DERIVED
    assert stress.name == "stress" and not I.is_frozen("stress")
    assert stress.bases and all(I.is_frozen(b) for b in stress.bases)
    assert stress.modules_from == "hsrlab.profiles.perturbations.MODULES"
    modules = _top_assign("profiles/perturbations.py", "MODULES")
    assert isinstance(modules, tuple) and modules
    assert "stress" in _top_assign("profiles/registry.py", "FIDELITIES")
    assert "stress" in _top_assign("benchmark/core.py", "TRACKS")
    for rel in stress.defined_in:
        assert (ROOT / rel).is_file(), rel


def test_stress_bases_are_the_profiles_the_tables_put_under_stress():
    bases = {_top_assign("profiles/registry.py", "ROBOT_PROFILE")["stress"],
             _top_assign("benchmark/core.py", "TRACK_PROFILE")["stress"]}
    assert bases == set(I.DERIVED[0].bases)


@pytest.mark.parametrize("name, ok", [
    ("hsrb-candidate-arm-gains", True), ("hsrb-candidate-v1.2-a", True), ("hsrb-candidate-0", True),
    ("hsrb-candidate-", False), ("HSRB-candidate-x", False), ("hsrb-candidate-Arm", False),
    ("hsrb-candidate-a_b", False), ("hsrb-candidate-a b", False), ("hsrc-candidate-x", False),
    ("physical-v1.2", False), ("physical-v1", False), ("benchmark-v0", False), ("", False),
])
def test_candidate_naming_rule(name, ok):
    assert I.is_candidate(name) is ok
    assert (I.check_candidate_name(name) == []) is ok


def test_naming_helpers():
    assert I.is_frozen("physical-v1.1") and not I.is_frozen("physical-v1.2") and not I.is_frozen("stress")
    assert I.check_candidate_name(None) and I.check_candidate_name(3)
    with pytest.raises(KeyError):
        I.get("physical-v2")


# --- every restatement ------------------------------------------------------------------------

def _restatements() -> dict[str, set[str]]:
    """where -> profile names it restates."""
    out = {
        "profiles/physical_v1.py PROFILE_NAME": {_top_assign("profiles/physical_v1.py", "PROFILE_NAME")},
        "profiles/physical_v1.py BENCHMARK_PROFILE_NAME": {_top_assign("profiles/physical_v1.py", "BENCHMARK_PROFILE_NAME")},
        "physical_env_cfg.py PROFILE_V1_1": {_top_assign("tasks/manager_based/physical/physical_env_cfg.py", "PROFILE_V1_1")},
        "physical_env_cfg.py _couple_torso": _profile_literals(_function("tasks/manager_based/physical/physical_env_cfg.py", "_couple_torso")),
        "cli.py PROFILE_V1_1": {_top_assign("cli.py", "PROFILE_V1_1")},
        "benchmark/core.py TRACK_PROFILE": set(_top_assign("benchmark/core.py", "TRACK_PROFILE").values()),
        "profiles/registry.py ROBOT_PROFILE": set(_top_assign("profiles/registry.py", "ROBOT_PROFILE").values()),
        "benchmark/sim.py robot_profile_of": _profile_literals(_function("benchmark/sim.py", "robot_profile_of")),
        "audit/rules.py arm_profile": _profile_literals(_function("audit/rules.py", "arm_profile")),
        "profiles/provenance.py validate": _profile_literals(_function("profiles/provenance.py", "validate")),
    }
    schema = json.loads((ROOT / "schemas/hsrlab_result.schema.json").read_text())
    out["schemas/hsrlab_result.schema.json derived.robot_profile"] = set(
        schema["properties"]["derived"]["properties"]["robot_profile"]["enum"])
    return out


@pytest.mark.parametrize("where", sorted(_restatements()))
def test_every_restatement_is_a_frozen_identity(where):
    names = _restatements()[where]
    assert names, f"{where}: found no profile literal (the site moved; update this test, not the identity)"
    assert names <= I.FROZEN_NAMES, f"{where}: {sorted(names - I.FROZEN_NAMES)} not frozen identities"


def test_every_frozen_identity_is_restated_somewhere():
    assert set().union(*_restatements().values()) == I.FROZEN_NAMES


def test_families_eval_id_targets_the_v1_1_ids():
    """``benchmark/families.py`` names the physical tracks' ids by suffix, not by profile: ``-v1.1``."""
    lits = [s for s in _strings(_function("benchmark/families.py", "eval_id")) if s.startswith("-")]
    assert lits == ["-Physical-Play-v1.1"]
    assert _top_assign("benchmark/core.py", "TRACK_PROFILE")["physical"] == "physical-v1.1"


def test_audit_profile_tasks_keys_are_fidelities_not_identities():
    keys = set(_top_assign("audit/auditor.py", "PROFILE_TASKS"))
    assert keys <= set(_top_assign("profiles/registry.py", "FIDELITIES"))
    assert not any(k.startswith(I.CANDIDATE_PREFIX) for k in keys)


# --- how a cfg carries its profile --------------------------------------------------------------

def test_construction_tag_attribute():
    assert I.PROFILE_ATTR in _attr_writes(_function("profiles/physical_v1.py", "apply_physical_v1"))
    assert I.PROFILE_ATTR in _attr_writes(_function("tasks/manager_based/physical/physical_env_cfg.py", "_couple_torso"))
    assert I.PROFILE_ATTR in _getattr_reads(_function("profiles/physical_v1.py", "profile_of"))
    assert I.PROFILE_ATTR in _getattr_reads(_function("audit/auditor.py", "profile_tag"))


def test_run_label_attribute():
    assert I.RUN_LABEL_ATTR in _attr_writes(_function("cli.py", "_install_make_hook"))
    assert I.RUN_LABEL_ATTR in _getattr_reads(_function("benchmark/sim.py", "robot_profile_of"))


# --- no candidate in a public table -------------------------------------------------------------

_OWN = ("profiles/identities.py", "profiles/candidates/", "calibration/")


def test_no_candidate_name_in_public_tables():
    for where, names in _restatements().items():
        assert not any(n.startswith(I.CANDIDATE_PREFIX) for n in names), where
    for rel, var in (("benchmark/core.py", "TRACKS"), ("profiles/registry.py", "FIDELITIES")):
        assert not any(str(x).startswith(I.CANDIDATE_PREFIX) for x in _top_assign(rel, var)), (rel, var)


def test_no_candidate_name_anywhere_outside_the_extension_point():
    """Only the extension point itself may spell the prefix; tracks, ids, configs and schemas may not."""
    hits = []
    for path in PKG.rglob("*.py"):
        rel = path.relative_to(PKG).as_posix()
        if rel.startswith(_OWN) or "__pycache__" in path.parts:
            continue
        try:
            tree = ast.parse(path.read_text())
        except SyntaxError:
            continue
        hits += [f"{rel}: {s!r}" for s in _strings(tree) if I.CANDIDATE_PREFIX in s]
    for sub in ("configs", "schemas", "benchmark_sets"):
        base = ROOT / sub
        for path in (base.rglob("*") if base.is_dir() else ()):
            if path.is_file() and path.suffix in (".yaml", ".yml", ".json") and I.CANDIDATE_PREFIX in path.read_text(errors="ignore"):
                hits.append(str(path.relative_to(ROOT)))
    assert not hits, hits
