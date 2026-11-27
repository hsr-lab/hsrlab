# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Replay cases (real HSR-B trials + their JTC-emulated reference) and the studies' scoring metric.

- **HELD-OUT** cases: the release trace bundle's ``replay/<joint>.json`` (internal file build_trace_bundle.py (not released)),
  checked against the sha256 recorded with the release golden values (``tests/calibration/release_calarm_golden.json``).
- **FIT** cases: rebuilt from each calibration study's OWN fit spec (the trials that study fitted on:
  ``spec_dev.json`` for arm_lift, ``spec_calibration.json`` for the other three) and its raw logs, with the bundle
  builder's own field selection, so a fit case has exactly the held-out case's format. Study outputs are local and
  never in git; :func:`build_fit_cases` takes their root directory as an argument and records every input sha256.
- **Metric**: ``hsrlab.calibration.arm.response.compare_traces`` with each study's metric kwargs
  (``build_trace_bundle.STUDIES``), exactly as internal file test_release_calarm.py (not released)::score``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys

import numpy as np

from hsrlab_mujoco import CALIBRATED_JOINTS, ROOT

RESPONSE = os.path.join("source", "hsrlab", "hsrlab", "calibration", "arm", "response.py")
BUNDLE_BUILDER = os.path.join("scripts", "release", "build_trace_bundle.py")
GOLDEN = os.path.join("tests", "calibration", "release_calarm_golden.json")
#: the spec file of each study that holds exactly the trials the study fitted on (verified against the trial ids in
#: each study's committed selection results: arm_lift results/dev_selection.json 74 trials, the others
#: results/calib_refine.json 36 / 30 / 30 trials)
FIT_SPEC = {"arm_lift_joint": "spec_dev.json", "arm_roll_joint": "spec_calibration.json",
            "arm_flex_joint": "spec_calibration.json", "wrist_flex_joint": "spec_calibration.json"}
FIT_N = {"arm_lift_joint": 74, "arm_roll_joint": 36, "arm_flex_joint": 30, "wrist_flex_joint": 30}
HELDOUT_N = {"arm_lift_joint": 62, "arm_roll_joint": 62, "arm_flex_joint": 66, "wrist_flex_joint": 66}
#: raw-log dir of the fit trials, relative to the study-outputs root, when it is not ``<study>/outputs/raw``: the
#: arm_lift study fitted on study 1's trials (its PLAN, DATA SPLIT), whose raw logs are study 1's
FIT_RAW_DIR = {"arm_lift_joint": os.path.join("experiments", "real_sim", "2026-11-10-arm-lift-response", "outputs", "raw",
                                              "2026-11-10")}
#: committed hardware manifests (data/hardware/<date>/<script>/manifest.json): their ``notes`` carry each raw log's
#: sha256, against which every fit raw log is checked
MANIFEST_DIRS = ("data/hardware/2026-11-10/m17", "data/hardware/2026-11-10/m17_h", "data/hardware/2026-11-11/m18",
                 "data/hardware/2026-11-11/m19", "data/hardware/2026-11-11/m20")
#: fit trials whose raw log is in no committed manifest: the two arm_lift L6 ceiling probes (their CSVs are committed
#: in data/hardware/2026-11-10/m17/ but the manifest lists 72 datasets without them). The arm_lift study fitted on
#: them (results/dev_selection.json, 74 trials), so they stay in the FIT set, flagged.
UNMANIFESTED_FIT = {"arm_lift_joint": ("L6-T-down-r1@064950", "L6-T-up-r1@064932")}
_RAW_SHA = re.compile(r"raw sha256 ([0-9a-f]{64})")


def _load(name: str, rel: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
    return sys.modules[name]


def response():
    return _load("hsrlab_mujoco_arm_response", RESPONSE)


def bundle_builder():
    return _load("hsrlab_mujoco_bundle_builder", BUNDLE_BUILDER)


def study(joint: str) -> tuple[str, dict, float, str]:
    """(study dir, metric kwargs, published held-out median of the Isaac candidate, unit) of a calibrated joint."""
    return bundle_builder().STUDIES[joint]


def published_heldout(joint: str) -> float:
    return float(study(joint)[2])


def published_b0(joint: str) -> float:
    return float(bundle_builder().PUBLISHED_B0[joint])


def recorded_bundle_sha256() -> dict[str, str]:
    return json.load(open(os.path.join(ROOT, GOLDEN)))["_recorded"]["bundle_replay_sha256"]


def load_heldout(bundle_dir: str, joint: str) -> dict:
    """The held-out replay doc of ``joint`` from the release bundle; refuses a file whose sha256 is not the recorded one."""
    p = os.path.join(bundle_dir, "replay", f"{joint}.json")
    sha = bundle_builder().sha(p)
    want = recorded_bundle_sha256()[joint]
    if sha != want:
        raise RuntimeError(f"{p}: sha256 {sha} != the release's recorded {want}")
    doc = json.load(open(p))
    if doc["joint"] != joint or len(doc["cases"]) != HELDOUT_N[joint]:
        raise RuntimeError(f"{p}: joint {doc['joint']} n {len(doc['cases'])}")
    doc["_sha256"] = sha
    return doc


def committed_raw_sha256() -> dict[str, dict]:
    """raw-log sha256 -> {dataset path, split} from the committed hardware manifests."""
    out = {}
    for d in MANIFEST_DIRS:
        for ds in json.load(open(os.path.join(ROOT, d, "manifest.json")))["datasets"]:
            m = _RAW_SHA.search(ds.get("notes", ""))
            if m:
                out[m.group(1)] = {"path": ds["path"], "split": ds.get("split")}
    return out


def build_fit_cases(study_root: str, joint: str) -> dict:
    """FIT replay doc of ``joint``: the study's fit spec + its raw traces, in the bundle's case format.

    ``study_root`` is a checkout root whose internal studies<study>/outputs/`` holds that study's local
    outputs (spec + raw). Every input's sha256 is recorded in the doc."""
    BB = bundle_builder()
    R = response()
    sdir, kw, pub, unit = BB.STUDIES[joint]
    out_dir = os.path.join(study_root, sdir, "outputs")
    spec_path = os.path.join(out_dir, FIT_SPEC[joint])
    raw_dir = os.path.join(study_root, FIT_RAW_DIR[joint]) if joint in FIT_RAW_DIR else os.path.join(out_dir, "raw")
    committed = committed_raw_sha256()
    spec = json.load(open(spec_path))
    cases = []
    for tr in spec["trials"]:
        raw = os.path.join(raw_dir, tr["raw_file"])
        rt = R.load_m17_trial(raw, joint=joint)
        real = {k: BB._jsonable(rt[k]) for k in BB.REAL_KEYS}
        h = BB.sha(raw)
        if h not in committed and tr["id"] in UNMANIFESTED_FIT.get(joint, ()):
            committed[h] = {"path": None, "split": "not in a committed manifest (UNMANIFESTED_FIT)"}
        if h not in committed:
            raise RuntimeError(f"{joint} {tr['id']}: raw log sha256 {h} is in no committed hardware manifest")
        cases.append({"id": tr["id"], "q_start": tr["q_start"], "held": tr["held"], "t_end": tr["t_end"],
                      "ref_t": tr["ref_t"], "ref_q": tr["ref_q"], "real": real, "raw_sha256": h,
                      "dataset": committed[h]["path"], "dataset_split": committed[h]["split"]})
    if len(cases) != FIT_N[joint]:
        raise RuntimeError(f"{joint}: {len(cases)} fit cases, the study fitted {FIT_N[joint]}")
    return {"joint": joint, "study": sdir, "set": "fit", "metric_kw": kw, "latency_s": spec.get("latency"),
            "source_spec": f"{sdir}/outputs/{FIT_SPEC[joint]}", "source_spec_sha256": BB.sha(spec_path),
            "n": len(cases), "cases": cases}


def real_trace(case: dict) -> dict:
    r = dict(case["real"])
    for k in ("t", "t_hdr", "q", "qd"):
        r[k] = np.array([np.nan if v is None else v for v in r[k]], float)
    r["knots"] = [tuple(k) for k in r["knots"]]
    return r


def score(result: dict, doc: dict) -> list[dict]:
    """Per-trial compare_traces rows of a replay result (same as test_release_calarm.score, in memory)."""
    R = response()
    if result["joint"] != doc["joint"]:
        raise ValueError(f"result joint {result['joint']} != doc joint {doc['joint']}")
    by = {c["id"]: c for c in doc["cases"]}
    rows = []
    for e, tid in enumerate(result["trials"]):
        real = real_trace(by[tid])
        sim = dict(real)
        sim.update({"t": np.asarray(result["t"]), "t_hdr": np.asarray(result["t"]),
                    "q": np.asarray(result["Q"])[:, e].astype(float), "qd": np.asarray(result["V"])[:, e].astype(float),
                    "t_return": None})
        rows.append(dict(R.compare_traces(real, sim, **doc["metric_kw"]), trial=tid))
    return rows


def median_rmse(rows: list[dict]) -> float:
    return float(np.median([r["traj_rmse"] for r in rows]))


def sim_vs_sim_rmse(t_a, q_a, t_b, q_b, real_case: dict) -> float:
    """Isaac-vs-MuJoCo disagreement on one trial: the trajectory RMSE between two simulated traces, on the real
    trial's sample times and window, each relative to its own value at t = 0 (compare_traces' own convention)."""
    R = response()
    real = real_trace(real_case)
    w = R._fit_window(real) & (real["t"] >= 0)
    t = real["t"][w]
    a = np.interp(t, t_a, q_a) - float(np.interp(0.0, t_a, q_a))
    b = np.interp(t, t_b, q_b) - float(np.interp(0.0, t_b, q_b))
    return float(np.sqrt(np.mean((a - b) ** 2)))


__all__ = ["CALIBRATED_JOINTS", "FIT_N", "FIT_SPEC", "HELDOUT_N", "build_fit_cases", "load_heldout", "median_rmse",
           "published_b0", "published_heldout", "real_trace", "recorded_bundle_sha256", "response", "score",
           "sim_vs_sim_rmse", "study"]
