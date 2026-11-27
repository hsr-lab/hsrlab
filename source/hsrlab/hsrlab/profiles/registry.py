# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The public face of HSRLab: five task families x three fidelity levels.

HSRLab registers ~190 Gym ids; almost all of them are ablations, diagnostics or historical arms that a
user should never have to know about. This module maps the five public families onto the ids that
matter, per fidelity level (the internal v0.2-dev contract; ``calibrated`` added in HSRLab v0.2.0):

=========  ===================  ===============================================================
fidelity   robot profile        what it is
=========  ===================  ===============================================================
benchmark  ``benchmark-v0``     v0.1 original benchmark dynamics; the canonical baselines
physical   ``physical-v1``      evidence-backed corrections (EXPERIMENTAL / V0.2-DEV)
stress     ``physical-v1`` +    physical-v1 with perturbation modules applied at env-cfg
           perturbations        construction (``hsrlab.profiles.perturbations``)
calibrated ``hsrb-calibrated-   Physical-v1.1 + the calibrated HSR-B arm (4/5 arm joints; wrist_roll,
           arm-v1``             gripper, base uncalibrated); Reach / Grasp / PickPlace only
=========  ===================  ===============================================================

Pure Python on purpose (stdlib + PyYAML): ``bin/hsrlab list`` must answer without starting Isaac
Sim, and this file is loaded BY PATH so it never triggers ``hsrlab/__init__.py`` (which registers
every task and so imports Isaac Lab). Nothing here imports from the ``hsrlab`` package.

Numbers are never typed in here. Reference success values are read from
``configs/frozen_baselines.yaml`` at call time; registered ids are read from the task packages'
``gym.register`` calls by static analysis (the same set the change-control fingerprint walks).
"""

from __future__ import annotations

import ast
import glob
import os
import re
import statistics
from dataclasses import dataclass, field

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
FROZEN_BASELINES = os.path.join(ROOT, "configs", "frozen_baselines.yaml")
PRETRAINED_CHECKPOINTS = os.path.join(ROOT, "configs", "pretrained_checkpoints.yaml")
TASKS_DIR = os.path.join(ROOT, "source", "hsrlab", "hsrlab", "tasks")

EXPERIMENTAL_LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"

FIDELITIES = ("benchmark", "physical", "stress", "calibrated")
ROBOT_PROFILE = {"benchmark": "benchmark-v0", "physical": "physical-v1", "stress": "physical-v1",
                 "calibrated": "hsrb-calibrated-arm-v1"}
#: Run label of ``calibrated`` runs (``physical`` / ``stress`` carry :data:`EXPERIMENTAL_LABEL`).
CALIBRATED_LABEL = "CALIBRATED ARM v1 (hsrb-calibrated-arm-v1: 4/5 arm joints; wrist_roll, gripper, base uncalibrated)"
#: Families with CalArm ids (the base is not calibrated: no Navigation / MobilePickPlace).
CALIBRATED_FAMILIES = ("Reach", "Grasp", "PickPlace")

#: Families whose policies decide the gripper by a Bernoulli and are scored with it SAMPLED
#: (``hsrlab.evaluation.paper_protocol.SAMPLED_GRIPPER_PREFIXES``; registry sec. 2.1 item 3).
SAMPLED_GRIPPER_FAMILIES = ("PickPlace", "MobilePickPlace")

#: Standard evaluation protocol (``configs/reference_platform.yaml`` ``evaluation_protocol``).
STANDARD_PROTOCOL = {"episodes": 100, "num_envs": 16, "seed": 1000}


@dataclass(frozen=True)
class _FamilySpec:
    name: str
    baseline_key: str        # top-level key in frozen_baselines.yaml holding the benchmark figure
    train_field: str
    eval_field: str
    experiment: str          # rsl_rl experiment dir under logs/rsl_rl/
    physical: bool           # Physical-v1 ids provided this week
    physical_note: str = ""
    known_caveats: tuple[str, ...] = field(default_factory=tuple)


#: Caveats are short tags; the text lives in CAVEATS so every consumer prints the same words.
CAVEATS = {
    "arm_lift_limit_unenforced_N45": (
        "benchmark-v0 does not hold arm_lift to the vendor's 0.2 m/s (asset maxJointVelocity 11.459); "
        "v0.1 PickPlace success depends on vertical arm motion the real robot cannot make "
        "(an internal record sec. 4.1; frozen_baselines.yaml pickplace_n45_physical_limits)"),
    "arm_lift_exposure_negligible_n3_N45": (
        "arm_lift speed ceiling unenforced in benchmark-v0; measured exposure negligible at n = 3 "
        "(frozen_baselines.yaml n45_reach_grasp_exposure; wide CIs)"),
    "abstract_planar_base": (
        "the base is three virtual planar joints (ABSTRACTED); no physical claim may rest on it and "
        "no physical-v1 variant is provided"),
    "torso_not_driven_N32": "torso_lift is not driven by the task action path (N32)",
    "grip_force_unmodelled": "grip force is not modelled (UNKNOWN, encoded_in_sim: false)",
    "early_checkpoint_of_decaying_curve": (
        "Reach's canonical checkpoint is iteration 150, the peak of a decaying curve; quote with "
        "frozen_baselines.yaml reach.also_measured"),
    "not_sim_to_real_validated": "NOT sim-to-real validated",
}

FAMILY_SPECS: dict[str, _FamilySpec] = {
    s.name: s for s in (
        _FamilySpec("Reach", "reach", "task", "play_task", "hsr_reach", True,
                    known_caveats=("arm_lift_exposure_negligible_n3_N45", "torso_not_driven_N32",
                                   "early_checkpoint_of_decaying_curve")),
        _FamilySpec("Grasp", "grasp_dr", "task", "eval_task", "hsr_grasp", True,
                    known_caveats=("arm_lift_exposure_negligible_n3_N45", "torso_not_driven_N32",
                                   "grip_force_unmodelled")),
        _FamilySpec("PickPlace", "pickplace_ema", "task", "eval_task", "hsr_pickplace", True,
                    known_caveats=("arm_lift_limit_unenforced_N45", "torso_not_driven_N32",
                                   "grip_force_unmodelled")),
        _FamilySpec("Navigation", "navigation", "task", "play_task", "hsr_navigation", False,
                    physical_note="not provided -- abstract planar base",
                    known_caveats=("abstract_planar_base",)),
        _FamilySpec("MobilePickPlace", "mobile_pickplace_v1", "task_train", "task_eval",
                    "hsr_mobile_pickplace", False,
                    physical_note="not provided -- abstract planar base",
                    known_caveats=("abstract_planar_base", "not_sim_to_real_validated",
                                   "grip_force_unmodelled")),
    )
}
FAMILIES = tuple(FAMILY_SPECS)


def _yaml(path: str):
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)


def frozen_baselines() -> dict:
    return _yaml(FROZEN_BASELINES)


def resolve_family(name: str) -> str:
    """Case-insensitive family lookup; also accepts ``mobile_pickplace`` / ``mobile-pickplace``."""
    key = re.sub(r"[^a-z]", "", name.lower())
    for fam in FAMILIES:
        if fam.lower() == key:
            return fam
    raise KeyError(f"unknown task family {name!r}; choose one of {', '.join(FAMILIES)}")


def physical_ids(family: str) -> tuple[str, str] | None:
    """(train id, play id) of the Physical-v1 task, or None where none is provided."""
    if not FAMILY_SPECS[family].physical:
        return None
    return f"HSR-{family}-Physical-v1", f"HSR-{family}-Physical-Play-v1"


def calibrated_ids(family: str) -> tuple[str, str] | None:
    """(train id, play id) of the CalArm task (``hsrb-calibrated-arm-v1``), or None where none is provided."""
    if family not in CALIBRATED_FAMILIES:
        return None
    return f"HSR-{family}-CalArm-v1", f"HSR-{family}-CalArm-Play-v1"


def label(fidelity: str) -> str:
    """The run label a non-benchmark fidelity prints and records."""
    return CALIBRATED_LABEL if fidelity == "calibrated" else EXPERIMENTAL_LABEL


# --------------------------------------------------------------------------------------------
# Registered ids, without Isaac
# --------------------------------------------------------------------------------------------

#: ``-v<N>`` and the dotted ``-v<N>.<M>`` ids (physical-v1.1: ``HSR-<Family>-Physical[-Play]-v1.1``).
_ID = re.compile(r"^HSR-[A-Za-z0-9-]+-v\d+(?:\.\d+)?$")


def registered_ids(tasks_dir: str = TASKS_DIR) -> list[str]:
    """Every ``HSR-*`` id the task packages register, by static analysis of their ``__init__.py``.

    Each id appears as a string literal in a ``gym.register(id=...)`` call or in the tuple a
    registration loop iterates; nothing else in those files is an id-shaped string. Verified equal
    to the 174 ``-v0`` ids of ``configs/v01_task_fingerprints.json`` (``tests/test_public_registry.py``).
    """
    ids: set[str] = set()
    for path in glob.glob(os.path.join(tasks_dir, "**", "__init__.py"), recursive=True):
        with open(path) as fh:
            try:
                tree = ast.parse(fh.read())
            except SyntaxError:  # a package mid-edit by another agent must not break `list`
                continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and _ID.match(node.value):
                ids.add(node.value)
    return sorted(ids)


def family_of(task_id: str) -> str | None:
    # MobilePickPlace before PickPlace: "HSR-MobilePickPlace-" does not start with "HSR-PickPlace-",
    # but be explicit anyway.
    for fam in sorted(FAMILIES, key=len, reverse=True):
        if task_id.startswith(f"HSR-{fam}-"):
            return fam
    return None


# --------------------------------------------------------------------------------------------
# Reference figures (loaded, never retyped)
# --------------------------------------------------------------------------------------------

def _mean_sd(values: list[float]) -> tuple[float, float]:
    return statistics.mean(values), (statistics.stdev(values) if len(values) > 1 else 0.0)


def reference_success(family: str, fb: dict | None = None) -> dict:
    """The family's benchmark figure as recorded in frozen_baselines.yaml.

    Returns ``{per_seed, mean, sd, classification, source}``. ``mean_sd`` is the recorded pair where
    the entry records one; MobilePickPlace V1 records only per-seed values, so its pair is computed
    from them (sample SD), and ``source`` says so.
    """
    fb = fb if fb is not None else frozen_baselines()
    spec = FAMILY_SPECS[family]
    entry = fb[spec.baseline_key]
    ev = entry.get("evaluation") or {}
    if "success_per_seed" in ev:
        per_seed = {int(k): float(v) for k, v in ev["success_per_seed"].items()}
        source = f"frozen_baselines.yaml {spec.baseline_key}.evaluation"
    else:
        per_seed = {int(k): float(v) for k, v in entry["evaluation_provenance"]["success_per_seed"].items()}
        source = f"frozen_baselines.yaml {spec.baseline_key}.evaluation_provenance"
    if "success_mean_sd" in ev:
        mean, sd = (float(x) for x in ev["success_mean_sd"])
    else:
        mean, sd = _mean_sd(list(per_seed.values()))
        source += " (mean/sd computed from per-seed values)"
    return {"per_seed": per_seed, "mean": mean, "sd": sd,
            "classification": entry["classification"], "source": source}


def benchmark_ids(family: str, fb: dict | None = None) -> tuple[str, str]:
    fb = fb if fb is not None else frozen_baselines()
    spec = FAMILY_SPECS[family]
    entry = fb[spec.baseline_key]
    return entry[spec.train_field], entry[spec.eval_field]


# --------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------

def pretrained_checkpoints(path: str = PRETRAINED_CHECKPOINTS) -> dict | None:
    return _yaml(path) if os.path.isfile(path) else None


def canonical_checkpoints(family: str, meta: dict | None = None) -> list[dict]:
    """The benchmark-figure checkpoints of ``family`` from an internal record."""
    meta = meta if meta is not None else pretrained_checkpoints()
    if not meta:
        return []
    want = FAMILY_SPECS[family].baseline_key
    return [c for c in meta.get("checkpoints", [])
            if c.get("family") == family and c.get("registry_key") == want]


def local_checkpoint(entry: dict, root: str = ROOT) -> str | None:
    """Absolute path of ``entry``'s file if it is present on THIS machine, else None.

    Looked for at its ``local_path`` (repo-relative, where HSRLab's trainer writes it) and, if
    ``HSRLAB_CHECKPOINTS`` is set, at ``$HSRLAB_CHECKPOINTS/<run dir>/<file>``. Presence only;
    :func:`verify_sha256` is the identity check.
    """
    cands = []
    if entry.get("local_path"):
        cands.append(os.path.join(root, entry["local_path"]))
        extra = os.environ.get("HSRLAB_CHECKPOINTS")
        if extra:
            run_dir, fname = entry["local_path"].split("/")[-2:]
            cands.append(os.path.join(extra, run_dir, fname))
    for c in cands:
        if os.path.isfile(c):
            return c
    return None


def verify_sha256(path: str, expected: str) -> bool:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == expected


# --------------------------------------------------------------------------------------------
# The public table
# --------------------------------------------------------------------------------------------

def public_table(fb: dict | None = None, registered: list[str] | None = None,
                 meta: dict | None = None) -> list[dict]:
    """One row per family x fidelity: ids, status, checkpoint availability, reference figure."""
    fb = fb if fb is not None else frozen_baselines()
    registered = set(registered if registered is not None else registered_ids())
    meta = meta if meta is not None else pretrained_checkpoints()
    rows = []
    for fam in FAMILIES:
        spec = FAMILY_SPECS[fam]
        ref = reference_success(fam, fb)
        train, play = benchmark_ids(fam, fb)
        ckpts = canonical_checkpoints(fam, meta)
        local = [c for c in ckpts if local_checkpoint(c)]
        if not meta:
            ck = "metadata missing (run an internal tool)"
        else:
            ck = f"{len(ckpts)} seeds recorded, {len(local)} on this machine"
        rows.append({
            "family": fam, "fidelity": "benchmark", "robot_profile": ROBOT_PROFILE["benchmark"],
            "train_id": train, "play_id": play, "status": ref["classification"],
            "registered": train in registered and play in registered,
            "checkpoints": ck, "reference": ref,
        })
        phys = physical_ids(fam)
        for fid in ("physical", "stress"):
            if phys is None:
                rows.append({"family": fam, "fidelity": fid, "robot_profile": ROBOT_PROFILE[fid],
                             "train_id": None, "play_id": None, "status": spec.physical_note,
                             "registered": False, "checkpoints": "-", "reference": None})
                continue
            ok = phys[0] in registered and phys[1] in registered
            status = "experimental-v0.2-dev"
            if fid == "stress":
                status += " (+ perturbation modules)"
            if not ok:
                status += " [ids not registered yet]"
            rows.append({"family": fam, "fidelity": fid, "robot_profile": ROBOT_PROFILE[fid],
                         "train_id": phys[0], "play_id": phys[1], "status": status, "registered": ok,
                         "checkpoints": "none (no canonical physical-v1 checkpoint)", "reference": None})
        cal = calibrated_ids(fam)
        if cal is None:
            rows.append({"family": fam, "fidelity": "calibrated", "robot_profile": ROBOT_PROFILE["calibrated"],
                         "train_id": None, "play_id": None, "status": "not provided -- abstract planar base (not calibrated)",
                         "registered": False, "checkpoints": "-", "reference": None})
            continue
        ok = cal[0] in registered and cal[1] in registered
        rows.append({"family": fam, "fidelity": "calibrated", "robot_profile": ROBOT_PROFILE["calibrated"],
                     "train_id": cal[0], "play_id": cal[1],
                     "status": "released-v0.2.0" + ("" if ok else " [ids not registered yet]"), "registered": ok,
                     "checkpoints": "reference results are v0.2.0 release assets (docs/robot/calibrated_hsrb.md)",
                     "reference": None})
    return rows


def known_classes(fb: dict | None = None, pe: dict | None = None) -> dict[str, set[str]]:
    """task id -> result classes it carries in the registry (eval cells and frozen entries)."""
    fb = fb if fb is not None else frozen_baselines()
    pe = pe if pe is not None else {"cells": []}
    out: dict[str, set[str]] = {}
    # A sub-block's `tasks: [<-v0 id>, <-v1 id>]` pair carries the class of the PAIRED evaluation (e.g.
    # n45's physical-fidelity-only), not of each id; it is used only for ids nothing else classifies.
    fallback: dict[str, set[str]] = {}

    def add(tid, cls, into=out):
        if isinstance(tid, str) and _ID.match(tid) and cls:
            into.setdefault(tid, set()).add(cls)

    for cell in pe.get("cells", []):
        add(cell.get("task"), cell.get("classification"))

    def walk(node, inherited):
        if isinstance(node, dict):
            cls = node.get("classification", inherited)
            for k, v in node.items():
                if k == "supersedes":  # names the PREDECESSOR id, which this entry's class does not cover
                    continue
                if k in ("task", "play_task", "eval_task", "task_train", "task_eval"):
                    add(v, cls)
                elif k == "tasks" and isinstance(v, list):
                    for t in v:
                        add(t, cls, fallback)
                else:
                    walk(v, cls)
        elif isinstance(node, list):
            for v in node:
                walk(v, inherited)

    for key, entry in fb.items():
        walk(entry, None)
    for tid, classes in fallback.items():
        out.setdefault(tid, classes)
    for fam in FAMILIES:
        phys = physical_ids(fam)
        if phys:
            for t in phys:
                add(t, "experimental-v0.2-dev")
        for t in calibrated_ids(fam) or ():
            add(t, "calibrated-arm-v0.2.0")
    return out


def all_ids_by_family(registered: list[str] | None = None) -> dict[str, list[tuple[str, str]]]:
    """``--all``: family -> [(id, classes)] for every registered HSR-* id."""
    registered = registered if registered is not None else registered_ids()
    classes = known_classes()
    out: dict[str, list[tuple[str, str]]] = {f: [] for f in FAMILIES}
    out["(other)"] = []
    for tid in registered:
        fam = family_of(tid) or "(other)"
        out[fam].append((tid, ", ".join(sorted(classes.get(tid, ()))) or "-"))
    if not out["(other)"]:
        del out["(other)"]
    return out
