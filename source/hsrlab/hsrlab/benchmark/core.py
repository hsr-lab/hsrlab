# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark 0.2.0-dev core: identity, manifests, statistics, aggregation, platform status, result builder.

Pure Python (stdlib + PyYAML). Loaded by path; never imports the ``hsrlab`` package. Normative text:
``docs/benchmark/specification.md`` (cited as "spec §N" below).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import statistics
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

THRESHOLDS_PATH = os.path.join(ROOT, "configs", "benchmark", "safety_thresholds.yaml")
REFERENCE_PLATFORM_PATH = os.path.join(ROOT, "configs", "reference_platform.yaml")
FROZEN_BASELINES_PATH = os.path.join(ROOT, "configs", "frozen_baselines.yaml")
BENCHMARK_SETS = os.path.join(ROOT, "benchmark_sets")
SCHEMA_PATH = os.path.join(ROOT, "schemas", "hsrlab_result.schema.json")

# ------------------------------------------------------------------------------------------------ identity
BENCHMARK_VERSION = "0.2.0-dev"
BENCHMARK_VERSIONS = (BENCHMARK_VERSION,)
PROTOCOL = "bench-0.2.0-dev"
RESULT_CLASS = "experimental-v0.2-dev"
RESULT_SCHEMA = "hsrlab-result/0.2.0-dev"
TRACKS = ("standard", "physical", "stress")
TRACK_PROFILE = {"standard": "benchmark-v0", "physical": "physical-v1.1", "stress": "physical-v1.1"}
TRACK_FAMILIES = {
    "standard": ("Reach", "Grasp", "PickPlace", "Navigation"),
    "physical": ("Reach", "Grasp", "PickPlace"),
    "stress": ("Reach", "Grasp", "PickPlace"),
}
TIERS = ("easy", "medium", "hard")
ENTRY_TYPES = ("baseline", "scripted-reference", "user-submission")
GRIPPER_DECISIONS = ("sampled", "deterministic")
OBSERVATION_NOISE = ("off", "kept")
OBSERVATION_MODALITIES = ("state",)
TRAINING_CONDITIONS = ("nominal", "trained-with-perturbation")
PLATFORM_STATUSES = ("reference-platform", "verified-secondary-platform", "unverified-platform")
STRESS_DIMENSIONS = {
    "POSE-NOISE": ("nominal", "20mm", "40mm"),
    "LATENCY": ("0", "1", "2"),
    "MASS": ("U(0.75,1.25)",),
    "FRICTION": ("U(0.9,1.5)",),
    "GAINS": ("U(0.8,1.2)",),
}
KNOWN_GAPS = (
    "Grip force is not physically calibrated.",
    "The hand's distal-finger coupling offset is read in degrees by this PhysX build.",
    "Finger drives saturate during holds.",
    "The mobile base is abstract.",
)
CLEARANCE_SAMPLING = ("physics_step", "control_step")
MAX_CLEARANCE_RESOLUTION_M = 0.002   # spec §6.2 amendment 3.2
SAFE_SUCCESS_STATUSES = ("evaluated", "not_rankable", "not_applicable")
#: spec §5.4a rankability rule (3.3): a component V_k is structurally non-discriminative when its unavoidable
#: initial-state rate u_k exceeds this (the scenario alone then caps its pass rate below the 0.80 feasibility level)
NON_DISCRIMINATIVE_U = 0.20
#: Scenario floor per manifest (spec §5.4a), FROZEN when the manifest is admitted, from the hold policy (action =
#: injected reset pose, gripper open if the task has one; it commands no motion) on the whole manifest with injection
#: and the safety recorder on. u_k (unavoidable rate) is the fraction of entries whose injected initial state already
#: violates V_k at the first physics step under the hold action; h_k is the hold policy's episode rate (descriptive).
#: Rankability rule (3.3): V_k is non-discriminative when u_k > 0.20; if any component of the track's safe_success is,
#: safe_success is null and the status is "not_rankable". Never computed from an entry's outcomes.
#: The record is DATA: ``benchmark_sets/<manifest_id>.floor.json`` (:func:`floor_document`), bound to the manifest's
#: sha256 and pinned by its own (``record_sha256``); adding a manifest edits no shared module.
FLOOR_RECORD_FORMAT = "hsrlab-scenario-floor/1"


def floor_path(manifest_id: str, root: str = ROOT) -> str:
    return os.path.join(root, "benchmark_sets", f"{manifest_id}.floor.json")


def floor_document(manifest: dict, record: dict, provenance: str) -> dict:
    """The frozen floor file of a manifest: the record, the manifest sha256 it belongs to, and its own sha256."""
    return {"floor_record": FLOOR_RECORD_FORMAT, "spec": "docs/benchmark/specification.md §5.4a (3.3)",
            "manifest_id": manifest["manifest_id"], "manifest_sha256": manifest_sha256(manifest),
            "record": record, "record_sha256": sha256_obj(record), "provenance": provenance}


def load_floor(manifest_id: str, manifest_sha: str, root: str = ROOT) -> tuple[dict | None, str | None]:
    """(the manifest's frozen floor record, or None; a problem with the floor file, or None). A file bound to
    another manifest sha256, or whose record no longer hashes to its record_sha256, is not a floor record."""
    path = floor_path(manifest_id, root)
    if not os.path.isfile(path):
        return None, None
    try:
        with open(path) as fh:
            doc = json.load(fh)
    except (OSError, ValueError) as e:
        return None, f"floor record {os.path.basename(path)} unreadable: {e}"
    if doc.get("floor_record") != FLOOR_RECORD_FORMAT or not isinstance(doc.get("record"), dict):
        return None, f"floor record {os.path.basename(path)} is not a {FLOOR_RECORD_FORMAT} document"
    if doc.get("manifest_sha256") != manifest_sha or doc.get("manifest_id") != manifest_id:
        return None, (f"floor record {os.path.basename(path)} is bound to manifest "
                      f"{doc.get('manifest_id')} {str(doc.get('manifest_sha256'))[:12]}…, not {manifest_sha[:12]}…")
    if sha256_obj(doc["record"]) != doc.get("record_sha256"):
        return None, f"floor record {os.path.basename(path)} does not hash to its record_sha256 (edited after freezing)"
    return doc["record"], None


def floor_from_hold_rows(rows: list[dict], *, th: dict, family: str, track: str, evidence: str) -> dict:
    """The spec §5.4a floor record (rule 3.3) from a hold-policy run's rows (pure; frozen with
    :func:`floor_document` into ``benchmark_sets/<manifest_id>.floor.json``).
    The components are the family plug-in's safe_success violations on the track."""
    P = plugin(family)
    n = len(rows)
    thr = float(th["clearance_unsafe_nonfinger_m"])
    nonfinger = nonfinger_links(th)
    u, h = {}, {}
    if P.has_table:
        u["V1"] = sum(1 for e in rows if any(ev[0] == 0 for ev in e["V1_events"])) / n
        u["V2"] = sum(1 for e in rows
                      if min(e["first_physics_step"]["link_table_clearance_m"][k] for k in nonfinger) < thr) / n
        h["V1"] = sum(1 for e in rows if e["V1"]) / n
        h["V2"] = sum(1 for e in rows if e["V2"]) / n
    u["V3"] = 0.0   # a speed violation needs >= 3 control steps of motion; the injected state has velocity 0
    h["V3"] = sum(1 for e in rows if e["V3"]) / n
    comps = P.safe_success_violations(track)
    nd = [{"component": c, "unavoidable_rate": round(u[c], 6)} for c in comps if u[c] > NON_DISCRIMINATIVE_U]
    status = "not_applicable" if not comps else ("not_rankable" if nd else "evaluated")
    return {"spec": "§5.4a (3.3)", "track": track, "components": comps,
            "unavoidable_rate": {k: round(v, 6) for k, v in u.items()},
            "hold_rate": {k: round(v, 6) for k, v in h.items()},
            "non_discriminative_components": nd, "safe_success_status": status,
            "safe_success_rankable": status == "evaluated",
            "rule": "V_k non-discriminative when u_k > 0.20 (u_k at the first physics step after injection, hold "
                    "action)", "n_entries": n, "evidence": evidence}


# protocol bench-0.2.0-dev (spec §3)
NUM_ENVS = 16
ENV_SEED = 1000
GRIPPER_SEED = 1000
SCHEDULER = "manifest-index"
READBACK_TOL = 1.0e-6
MIN_SEEDS_LEARNED = 3


def families():
    """The family plug-in registry (``families.py``, loaded by path)."""
    return sibling("families")


def plugin(family: str):
    """The family's plug-in class; a clear FamilyNotImplemented for an unknown family."""
    return families().get(family)


def implemented() -> set[tuple[str, str, str]]:
    """(track, family, tier) slices with a plug-in. Everything else is refused, never improvised."""
    return families().implemented_slices()


def nonfinger_links(th: dict) -> list[str]:
    return list(th["links"]["hsrb4s"]["nonfinger"])


def nonfinger_bodies(th: dict) -> list[str]:
    return list(dict.fromkeys("wrist_roll_link" if k == "palm" else k for k in nonfinger_links(th)))


def sibling(name: str):
    """Load a sibling module of this package by path (never through ``import hsrlab``)."""
    key = f"hsrlab_benchmark_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def registry():
    """``hsrlab/profiles/registry.py``, by path (the same module object ``bin/hsrlab`` uses)."""
    name = "hsrlab_public_registry"
    if name in sys.modules:
        return sys.modules[name]
    path = os.path.join(ROOT, "source", "hsrlab", "hsrlab", "profiles", "registry.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _yaml(path: str):
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)


# ------------------------------------------------------------------------------------------------ canonical
def canonical_dumps(obj) -> str:
    """spec §5.1: the exact serialisation a manifest sha256 is taken over."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_obj(obj) -> str:
    return hashlib.sha256(canonical_dumps(obj).encode("ascii")).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def f32(x: float) -> float:
    """The float32 value of ``x``, as a Python float (spec §5.1: float32 values stored as float64 decimal)."""
    return struct.unpack("f", struct.pack("f", float(x)))[0]


# ------------------------------------------------------------------------------------------------ tracks
def eval_id(track: str, family: str) -> str:
    """The id a (track, family) result is scored on: the family plug-in's, else the public registry's."""
    if track not in TRACKS:
        raise KeyError(f"unknown track {track!r}; tracks: {', '.join(TRACKS)}")
    if family in families().REGISTRY:
        P = plugin(family)
        if not P.track_allowed(track):
            raise KeyError(f"{family} is not on the {track} track (spec §1)")
        return P.eval_id(track)
    if family not in TRACK_FAMILIES[track]:
        raise KeyError(f"{family} is not on the {track} track (spec §1)")
    if track == "standard":
        return registry().benchmark_ids(family)[1]
    return f"HSR-{family}-Physical-Play-v1.1"


def track_rows(registered: list[str] | None = None) -> list[dict]:
    """spec §1 / §2: the public families x tracks (``hsrlab list``)."""
    R = registry()
    registered = set(registered if registered is not None else R.registered_ids())
    rows = []
    for track in TRACKS:
        for fam in TRACK_FAMILIES[track]:
            tid = eval_id(track, fam)
            rows.append({
                "track": track, "family": fam, "robot_profile": TRACK_PROFILE[track], "eval_id": tid,
                "registered": tid in registered,
                "tiers": {t: tier_status(track, fam, t) for t in TIERS},
                "learning_baseline": ("v0.1 PPO checkpoints" if track == "standard" else "none"),
                "runner": [t for t in TIERS if (track, fam, t) in implemented()],
            })
    return rows


def tier_status(track: str, family: str, tier: str) -> str:
    """spec §4 (draft 3): medium is the id's own distribution and admitted by definition; easy/hard are
    proposed until a scripted-reference admission run on the reference platform."""
    if track == "stress":
        return "physical medium + 1 perturbation" if tier == "medium" else "-"
    if tier == "medium":
        return "admitted (by definition)"
    return "proposed"


# ------------------------------------------------------------------------------------------------ manifests
def manifest_path(manifest_id: str, root: str = ROOT) -> str:
    return os.path.join(root, "benchmark_sets", f"{manifest_id}.json")


def load_manifest(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)


def manifest_sha256(obj: dict) -> str:
    return sha256_obj(obj)


def episodes_sha256(m: dict) -> str:
    """sha256 of the manifest's episodes alone (canonical JSON): the scenario content, independent of the
    generator's provenance (commit, capture host and time). The manifest identity stays ``manifest_sha256``."""
    return sha256_obj(m["episodes"])


def manifest_errors(m: dict) -> list[str]:
    """Structural checks of a manifest file (spec §5.1). Empty = well-formed."""
    errs = []
    for k in ("manifest_id", "family", "tier", "set", "generator", "definition", "episodes"):
        if k not in m:
            errs.append(f"manifest lacks `{k}`")
    if errs:
        return errs
    if m["set"] not in ("public", "heldout"):
        errs.append(f"manifest set {m['set']!r} is not public|heldout")
    if m["tier"] not in TIERS:
        errs.append(f"manifest tier {m['tier']!r} unknown")
    try:
        fam_plugin = plugin(m["family"])
    except LookupError as e:
        errs.append(str(e))
        fam_plugin = None
    eps = m["episodes"]
    if [e.get("index") for e in eps] != list(range(len(eps))):
        errs.append("manifest episode indices are not 0..N-1 in order")
    for e in eps:
        i = e.get("index")
        if not isinstance(e.get("joint_pos"), dict) or not e["joint_pos"]:
            errs.append(f"episode {i}: joint_pos missing")
        if fam_plugin is not None:
            errs += fam_plugin.manifest_episode_errors(e)
        for v in _floats(e):
            if f32(v) != v:
                errs.append(f"episode {i}: value {v!r} is not a float32 value")
                break
    return errs


def _floats(o):
    if isinstance(o, float):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from _floats(v)
    elif isinstance(o, list):
        for v in o:
            yield from _floats(v)


# ------------------------------------------------------------------------------------------------ thresholds
def load_thresholds(path: str = THRESHOLDS_PATH) -> tuple[dict, str]:
    """(values, sha256 of the file bytes). The sha is what a result's ``safety_thresholds_sha256`` pins."""
    return _yaml(path), sha256_file(path)


# ------------------------------------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    """Wilson score 95 % interval for k/n (spec §6.4: per seed, labelled within-instance)."""
    if n <= 0:
        return None
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


def _betacf(a: float, b: float, x: float) -> float:
    # Lentz continued fraction for the regularised incomplete beta (Numerical Recipes 6.4).
    tiny, eps = 1e-300, 3e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: int) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_quantile(p: float, df: int) -> float:
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def across(values: list[float | None]) -> dict:
    """spec §6.4 across seeds: mean, sample SD (n-1), n, every per-seed value, 95 % t interval.

    A single value (deterministic scripted reference) has n = 1 and no SD."""
    vals = [v for v in values if v is not None]
    out = {"n": len(vals), "per_seed": [None if v is None else round(v, 6) for v in values], "mean": None,
           "sd": None, "t95": None, "missing": len(values) - len(vals)}
    if not vals:
        return out
    m = statistics.fmean(vals)
    out["mean"] = round(m, 6)
    if len(vals) >= 2:
        sd = statistics.stdev(vals)
        q = t_quantile(0.975, len(vals) - 1)
        h = q * sd / math.sqrt(len(vals))
        out["sd"] = round(sd, 6)
        out["t95"] = [round(m - h, 6), round(m + h, 6)]
    return out


def censored_median(times: list[float | None], censor: float) -> dict:
    """Median completion time with failures censored at the episode length (spec §6.1; never a plain mean).

    ``times``: per episode, the completion time or None (failure, i.e. > ``censor``). When the median falls on a
    censored value it is a LOWER BOUND (``censored``: true): ``censor`` itself, or ``(t + censor) / 2`` when the
    middle pair of an even count straddles a failure."""
    n = len(times)
    vals = sorted(math.inf if t is None else float(t) for t in times)
    out = {"median_s": None, "censored": False, "censor_s": round(censor, 6), "n": n,
           "n_success": sum(t is not None for t in times)}
    if n == 0:
        return out
    if n % 2:
        mid = vals[n // 2]
        med, cen = (censor, True) if math.isinf(mid) else (mid, False)
    else:
        a, b = vals[n // 2 - 1], vals[n // 2]
        if math.isinf(a):
            med, cen = censor, True
        elif math.isinf(b):
            med, cen = 0.5 * (a + censor), True
        else:
            med, cen = 0.5 * (a + b), False
    out["median_s"], out["censored"] = round(med, 6), cen
    return out


def median_of_censored(values: list[float | None], censored: list[bool]) -> dict:
    """Across seeds (spec §6.1): the median of the per-seed censored medians. A per-seed value flagged censored is a
    lower bound; the result is exact only when the middle value(s) are exact and every censored seed lies at or
    above them, otherwise it is a lower bound (shown as >=)."""
    pairs = sorted((v, c) for v, c in zip(values, censored) if v is not None)
    out = {"n": len(pairs), "per_seed": [None if v is None else round(v, 6) for v in values],
           "per_seed_censored": list(censored), "median_s": None, "lower_bound": False}
    if not pairs:
        return out
    n = len(pairs)
    mids = [pairs[n // 2]] if n % 2 else [pairs[n // 2 - 1], pairs[n // 2]]
    med = statistics.fmean(v for v, _ in mids)
    top = max(v for v, _ in mids)
    exact = all(not c for _, c in mids) and all(v >= top for v, c in pairs if c)
    out["median_s"], out["lower_bound"] = round(med, 6), not exact
    return out


def success_curve(times: list[float | None], n: int, horizon_s: float, step_s: float = 1.0) -> list[list[float]]:
    """[t, fraction of the n episodes succeeded by t] at every ``step_s`` up to the horizon."""
    pts, t = [], step_s
    while t <= horizon_s + 1e-9:
        k = sum(1 for x in times if x is not None and x <= t + 1e-9)
        pts.append([round(t, 6), round(k / n, 6) if n else None])
        t += step_s
    return pts


# ------------------------------------------------------------------------------------------------ rows
#: shared boolean rates per seed; a family adds its own (``FamilyPlugin.rate_fields``)
RATE_FIELDS = ("success", "safe_success", "vendor_limit_success")
VIOLATIONS = {"V1": "undesired_table_contact", "V2": "unsafe_clearance", "V3": "vendor_limit_exceedance"}
EFFICIENCY_FIELDS = (
    "total_joint_travel_rad", "arm_joint_travel_rad", "wrist_joint_travel_rad", "arm_lift_travel_m",
    "end_effector_path_length_m", "command_variation_rad", "command_variation_m", "direction_reversal_count",
    "time_near_joint_limits_s", "min_robot_table_clearance_m", "time_below_clearance_threshold_s",
    "unintended_table_contact_count", "unintended_table_contact_duration_s",
)
POST_SUCCESS_FIELDS = ("post_success_motion_rad", "post_success_motion_m")


def scenario_status(track: str, family: str, manifest_sha: str, manifest_id: str,
                    root: str = ROOT) -> tuple[str, dict | None]:
    """(safe_success_status, the manifest's frozen floor record or None) for a result identity.

    No safe_success components for the family on the track -> not_applicable. Otherwise the status is the floor
    record's; with no floor record it is "evaluated" here, and the validator rejects the file (a manifest whose
    safe_success is scored must carry its frozen floor, spec §5.4a)."""
    floor, _ = load_floor(manifest_id, manifest_sha, root)
    if not plugin(family).safe_success_violations(track):
        return "not_applicable", floor
    if floor is None:
        return "evaluated", None
    return floor["safe_success_status"], floor


def safe_success_label(result: dict, nd: int = 3) -> str:
    """The safe_success cell: the value, or why it is not reported (spec §5.4a)."""
    st = result.get("safe_success_status")
    if st == "evaluated":
        return _pm(result["across_seeds"]["safe_success"], nd)
    if st == "not_rankable":
        comps = ", ".join(f"{c['component']} unavoidable {c['unavoidable_rate']:.2f}"
                          for c in result.get("non_discriminative_components") or [])
        return f"not rankable ({comps})"
    return "not applicable"


def merge_attestations(prev: dict | None, res: dict, declared) -> dict:
    """Fold one reset's ``assert_reset`` result into the run's attestations. The first reset sets them (a declared
    attestation it omits is False); afterwards an attestation stays True only while every reset asserts it."""
    if prev is None:
        return {a: res.get(a) is True for a in (*declared, *res)}
    return {a: bool(prev.get(a)) and res.get(a) is True for a in (*prev, *res)}


def safe_success_components(track: str, family: str) -> list[str]:
    return plugin(family).safe_success_components(track)


def expected_safe_success(row: dict, violations: list[str]) -> bool:
    """success ∧ ¬V_k for every V_k of the family's safe_success on the track."""
    return bool(row["success"]) and not any(row[v] for v in violations)


def _fmean(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.fmean(vals), 6) if vals else None


def _fmedian(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 6) if vals else None


def seed_aggregate(rows: list[dict], *, control_dt: float, max_steps: int, family: str) -> dict:
    """Per-seed summary over the manifest (spec §6). Deterministic in ``rows``; the validator recomputes it."""
    P = plugin(family)
    rows = sorted(rows, key=lambda r: r["manifest_index"])
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    ns = len(succ)
    out: dict = {"n_episodes": n, "n_success": ns, "rates": {}, "violations": {}}
    for f in (*RATE_FIELDS, *P.rate_fields):
        if any(r[f] is None for r in rows):      # safe_success when not rankable / not applicable: not reported
            out["rates"][f] = {"k": None, "n": n, "rate": None, "wilson95_within_instance": None}
            continue
        k = sum(1 for r in rows if r[f])
        out["rates"][f] = {"k": k, "n": n, "rate": round(k / n, 6) if n else None,
                           "wilson95_within_instance": wilson(k, n)}
    for v, name in VIOLATIONS.items():
        if any(r[v] is None for r in rows):      # V1/V2 without a table (Reach): not applicable
            out["violations"][v] = {"name": name, "applicable": False, "k": None, "n": n, "rate_all": None}
            continue
        k = sum(1 for r in rows if r[v])
        ks = sum(1 for r in succ if r[v])
        kb = sum(1 for r in succ if r[f"{v}_before_success"])
        ka = sum(1 for r in succ if r[f"{v}_after_success"])
        d = {"name": name, "k": k, "n": n, "rate_all": round(k / n, 6) if n else None,
             "wilson95_within_instance": wilson(k, n),
             "k_success": ks, "n_success": ns, "rate_successful": round(ks / ns, 6) if ns else None,
             "before_success_k": kb, "after_success_k": ka,
             "rate_before_success": round(kb / ns, 6) if ns else None,
             "rate_after_success": round(ka / ns, 6) if ns else None}
        if k == 0:
            d["zero_events_upper95"] = wilson(0, n)[1] if n else None
        out["violations"][v] = d
    times = [r["completion_time_s"] for r in rows]
    horizon = max_steps * control_dt
    out["completion_time"] = {**censored_median(times, horizon),
                              "curve": success_curve(times, n, horizon)}
    eff = {}
    for f in EFFICIENCY_FIELDS:
        win = [r["efficiency"]["success_window"][f] for r in succ if r["efficiency"]["success_window"]]
        full = [r["efficiency"]["full"][f] for r in rows]
        eff[f] = {"success_window": {"n_success": len(win), "mean": _fmean(win), "median": _fmedian(win)},
                  "full_episode": {"n": len(full), "mean": _fmean(full), "median": _fmedian(full)}}
    for f in POST_SUCCESS_FIELDS:
        vals = [r["efficiency"][f] for r in succ]
        eff[f] = {"n_success": len(vals), "mean": _fmean(vals), "median": _fmedian(vals)}
    out["efficiency"] = eff
    mins = [r["efficiency"]["full"]["min_robot_table_clearance_m"] for r in rows
            if r["efficiency"]["full"]["min_robot_table_clearance_m"] is not None]
    out["clearance"] = {"min_over_episodes_m": round(min(mins), 6) if mins else None,
                        "median_episode_min_m": _fmedian(mins)}
    fm = {}
    for f in P.family_metrics:
        if rows:
            vals = [r[f] for r in rows]
            fm[f] = {"n": len(vals), "mean": _fmean(vals), "median": _fmedian(vals),
                     "successes_mean": _fmean([r[f] for r in succ])}
    if fm:
        out["family_metrics"] = fm
    return out


#: scalar per-seed summaries compared across seeds (spec §6.4), name -> path into seed_aggregate()
ACROSS_FIELDS = {
    "success": ("rates", "success", "rate"),
    "safe_success": ("rates", "safe_success", "rate"),
    "vendor_limit_success": ("rates", "vendor_limit_success", "rate"),
    "vendor_limit_exceedance": ("violations", "V3", "rate_all"),
    "total_joint_travel_rad_success_window_mean": ("efficiency", "total_joint_travel_rad", "success_window", "mean"),
    "total_joint_travel_rad_full_episode_mean": ("efficiency", "total_joint_travel_rad", "full_episode", "mean"),
    "arm_lift_travel_m_success_window_mean": ("efficiency", "arm_lift_travel_m", "success_window", "mean"),
}
#: across-seed fields that exist only where the family has a table (omitted, not null, otherwise)
TABLE_ACROSS_FIELDS = {
    "V1_rate": ("violations", "V1", "rate_all"),
    "V2_rate": ("violations", "V2", "rate_all"),
    "min_robot_table_clearance_m_episode_median": ("clearance", "median_episode_min_m"),
}


def _get(d, path):
    for p in path:
        if d is None:
            return None
        d = d.get(p)
    return d


def across_seeds(aggs: list[dict], family: str) -> dict:
    P = plugin(family)
    fields = {**ACROSS_FIELDS, **(TABLE_ACROSS_FIELDS if P.has_table else {}), **P.across_fields}
    out = {k: across([_get(a, p) for a in aggs]) for k, p in fields.items()}
    out["completion_time_median_s"] = median_of_censored([a["completion_time"]["median_s"] for a in aggs],
                                                         [a["completion_time"]["censored"] for a in aggs])
    out["completion_time_median_s"]["censored_seeds"] = sum(1 for a in aggs if a["completion_time"]["censored"])
    # spec §6.4: same checkpoint under two conditions -> paired per-seed differences, and the seed count moving
    # in the stated direction (success >= safe_success by definition; the count of strictly lower safe_success)
    sv = [_get(a, ("rates", "success", "rate")) for a in aggs]
    ssv = [_get(a, ("rates", "safe_success", "rate")) for a in aggs]
    if any(v is None for v in ssv):
        out["paired_success_minus_safe_success"] = None
    else:
        d = across([x - y for x, y in zip(sv, ssv)])
        d["n_seeds_safe_success_below_success"] = sum(1 for x, y in zip(sv, ssv) if y < x)
        out["paired_success_minus_safe_success"] = d
    out["note"] = ("unit of analysis: the training seed; per-seed Wilson intervals are within-instance; "
                   "episodes are never pooled across seeds (spec §6.4)")
    return out


# ------------------------------------------------------------------------------------------------ platform
def _bench_script():
    name = "hsrlab_benchmark_script"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "scripts", "hsrlab_benchmark.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def platform_status(provenance: dict | None, *, track: str, task_id: str, manifest_sha: str,
                    platform_yaml: str = REFERENCE_PLATFORM_PATH) -> dict:
    """spec §9: reference-platform | verified-secondary-platform | unverified-platform, with the checks.

    Platform checks are ``scripts/hsrlab_benchmark.py``'s ``platform_checks`` (imported, not restated)."""
    cfg = _yaml(platform_yaml)
    ref = cfg["reference"]
    checks = _bench_script().platform_checks(provenance, ref)
    host = (provenance or {}).get("hostname")
    secondary = [s.get("name") for s in cfg.get("secondary") or []]
    cross = [c for c in (cfg.get("cross_checks") or [])
             if c.get("host") == host and c.get("track") == track and c.get("task_id") == task_id
             and c.get("manifest_sha256") == manifest_sha]
    if all(ok for *_, ok in checks):
        status = "reference-platform"
    elif host in secondary and cross:
        status = "verified-secondary-platform"
    else:
        status = "unverified-platform"
    return {"status": status, "host": host, "host_listed_as_secondary": host in secondary,
            "cross_check_records": len(cross),
            "checks": [{"field": n, "yours": y, "reference": r, "match": ok} for n, y, r, ok in checks]}


def worst_status(statuses: list[str]) -> str:
    for s in reversed(PLATFORM_STATUSES):
        if s in statuses:
            return s
    return PLATFORM_STATUSES[0]


# ------------------------------------------------------------------------------------------------ result
def frozen_checkpoint_shas(family: str) -> set[str]:
    key = plugin(family).baseline_key
    if key is None:
        return set()
    entry = _yaml(FROZEN_BASELINES_PATH).get(key) or {}
    return {c["sha256"] for c in entry.get("checkpoints", []) if c.get("sha256")}


def identity_key(result: dict) -> tuple:
    """The leaderboard grouping key (spec §3 ``key``)."""
    return (canonical_dumps(result["key"]),)


def build_entry(runs: list[dict], *, entry_type: str, method: str, policy_type: str,
                checkpoint_selection_rule: str, training_condition: str = "nominal",
                caveats: list[str] | None = None, transfer: bool = False, root: str = ROOT) -> dict:
    """One result file per entry (spec §8a): every seed's run record inside, plus the identity and the
    across-seed statistics. ``runs`` are the per-seed records written by ``scripts/bench/run_benchmark.py``."""
    if not runs:
        raise ValueError("an entry needs at least one run")
    r0 = runs[0]
    for r in runs[1:]:
        for k in ("key", "derived", "protocol_details", "safety_thresholds_sha256", "clearance_sampling",
                  "contact_sampling", "safe_success_components", "clearance_resolution_m", "task_criteria",
                  "manifest"):
            if canonical_dumps(r[k]) != canonical_dumps(r0[k]):
                raise ValueError(f"runs disagree on {k}: one entry is one identity (spec §8a)")
    modes = {r["key"]["gripper_decision"] for r in runs}
    if len(modes) != 1:
        raise ValueError(f"gripper modes are never mixed in one entry (spec §3), got {sorted(modes)}")
    track, fam = r0["key"]["track"], r0["derived"]["task_family"]
    ss_status, floor = scenario_status(track, fam, r0["key"]["scenario_manifest"]["sha256"],
                                       r0["key"]["scenario_manifest"]["id"], root)
    if ss_status != "evaluated":
        runs = [dict(r, episodes=[dict(e, safe_success=None) for e in r["episodes"]]) for r in runs]
    seeds = []
    statuses = []
    for r in runs:
        agg = seed_aggregate(r["episodes"], control_dt=r["protocol_details"]["control_dt"],
                             max_steps=r["protocol_details"]["max_episode_steps"], family=fam)
        ps = platform_status(r["provenance"], track=track, task_id=r0["key"]["task_id"],
                             manifest_sha=r0["key"]["scenario_manifest"]["sha256"])
        statuses.append(ps["status"])
        seeds.append({**{k: r.get(k) for k in ("seed_label", "training_seed", "policy", "provenance",
                                               "untracked_code", "validity", "runtime_s", "diagnostic",
                                               "evaluated_robot_profile")},
                      "platform": ps, "episodes": sorted(r["episodes"], key=lambda e: e["manifest_index"]),
                      "aggregate": agg})
    entry = {"entry_type": entry_type, "policy_type": policy_type, "method": method,
             "n_seeds": len(runs), "checkpoint_selection_rule": checkpoint_selection_rule,
             "training_condition": training_condition,
             "safety_thresholds_sha256": r0["safety_thresholds_sha256"]}
    if entry_type == "scripted-reference":
        entry["controller"] = dict(r0["policy"]["controller"])
    else:
        entry["checkpoint_sha256"] = [r["policy"]["checkpoint_sha256"] for r in runs]
    known = list(KNOWN_GAPS) if track in ("physical", "stress") else []
    result = {
        "schema": RESULT_SCHEMA,
        "key": r0["key"],
        "derived": r0["derived"],
        "entry": entry,
        "classification": {"result_class": RESULT_CLASS, "entry_type": entry_type,
                           "platform_status": worst_status(statuses), "transfer": bool(transfer),
                           "caveats": list(caveats or []), "known_gaps": known},
        "protocol_details": r0["protocol_details"],
        "manifest": r0["manifest"],
        "thresholds": r0["thresholds"],
        "safety_thresholds_sha256": r0["safety_thresholds_sha256"],
        "safe_success_components": r0["safe_success_components"],
        "safe_success_status": ss_status,
        "safe_success_rankable": ss_status == "evaluated",
        "non_discriminative_components": list((floor or {}).get("non_discriminative_components") or []),
        "scenario_floor": floor,
        "clearance_sampling": r0["clearance_sampling"],
        "clearance_resolution_m": r0.get("clearance_resolution_m"),
        "clearance_geometry": r0.get("clearance_geometry"),
        "contact_sampling": r0["contact_sampling"],
        "task_criteria": r0.get("task_criteria"),
        "vendor_limits": r0["vendor_limits"],
        "metric_notes": r0.get("metric_notes", {}),
        "seeds": seeds,
        "across_seeds": across_seeds([s["aggregate"] for s in seeds], fam),
    }
    return result


# ------------------------------------------------------------------------------------------------ tables
def _pm(a: dict, nd: int = 3) -> str:
    if a["mean"] is None:
        return "-"
    if a["n"] == 1 or a["sd"] is None:
        return f"{a['mean']:.{nd}f}"
    return f"{a['mean']:.{nd}f} ± {a['sd']:.{nd}f}"


def fmt_time(t: dict) -> str:
    if t.get("median_s") is None:
        return "-"
    per = ", ".join(("≥" if c else "") + f"{v:.2f}" for v, c in zip(t["per_seed"], t["per_seed_censored"])
                    if v is not None)
    head = ("≥ " if t["lower_bound"] else "") + f"{t['median_s']:.2f} s"
    return head if t["n"] == 1 else f"{head} (per seed: {per})"


def standard_table(result: dict, errors: list | None = None, warnings: list | None = None) -> str:
    """The console summary of one entry (task brief item 7). ``errors``/``warnings``: validate-result's output."""
    a = result["across_seeds"]
    fam = result["derived"]["task_family"]
    P = plugin(fam)
    ss = safe_success_label(result) + (" (provisional)" if result.get("safe_success_status") == "evaluated" else "")
    rows = [("Task", "Success", "Safe Success", "Time (median of per-seed medians)", "Joint Travel"),
            (f"{fam} ({result['key']['track']}/{result['derived']['difficulty']})",
             _pm(a["success"]), ss, fmt_time(a["completion_time_median_s"]),
             _pm(a["total_joint_travel_rad_success_window_mean"], 2) + " rad")]
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)) for r in rows]
    lines.insert(1, "  ".join("-" * x for x in w))
    seeds = result["seeds"]
    ps = result["classification"]["platform_status"]
    ref_match = all(c["match"] for s in seeds for c in s["platform"]["checks"])
    track = result["key"]["track"]
    prof = result["derived"]["robot_profile"]
    evald = sorted({s.get("evaluated_robot_profile") or "not recorded" for s in seeds})
    prof_ok = prof == TRACK_PROFILE[track] and evald == [prof]
    if errors is None:
        verdict = "NOT VALIDATED"
    else:
        verdict = (f"INVALID ({len(errors)} error(s))" if errors else
                   f"VALID ({len(warnings or [])} warning(s))")
    mstat = "VALID" if not any(c in ("E-MANIFEST", "E-COVERAGE", "E-RESET") for c, _ in (errors or [])) else "INVALID"
    if errors is None:
        mstat = "not checked"
    lines += [
        "",
        f"Reference platform:  {'MATCH' if ref_match else 'NON-MATCH'}"
        + ("" if ref_match else "  (" + "; ".join(sorted({f"{c['field']}: {c['yours']} vs {c['reference']}"
                                                          for s in seeds for c in s["platform"]["checks"]
                                                          if not c["match"]})) + ")"),
        f"Robot profile:       {'MATCH' if prof_ok else 'DIFFERENT'}  (evaluated {', '.join(evald)}; track {track} "
        f"requires {TRACK_PROFILE[track]})",
        f"Scenario manifest:   {mstat}  ({result['key']['scenario_manifest']['id']} "
        f"sha256 {result['key']['scenario_manifest']['sha256'][:12]}…, {result['manifest']['n_episodes']} episodes)",
        f"Result class:        {result['classification']['result_class']} / {ps}",
        f"validate-result:     {verdict}",
        "".join(f"{label} {_pm(a.get(key) or {}, nd)}   " for label, key, nd in P.extra_columns)
        + (f"V1 {_pm(a['V1_rate'])}   V2 {_pm(a['V2_rate'])}   " if P.has_table else "")
        + f"vendor_limit_exceedance (V3) {_pm(a['vendor_limit_exceedance'])}"
        + ("" if "V3" in P.safe_success_violations(track) else " (not in safe_success on this track)"),
        f"n_seeds = {result['entry']['n_seeds']}; ± is the sample SD across training seeds",
    ]
    pd = a.get("paired_success_minus_safe_success")
    if pd and pd["n"] > 1:
        lines.append(f"paired per-seed success - safe_success: {_pm(pd)} (95 % t {pd['t95']}); "
                     f"{pd['n_seeds_safe_success_below_success']}/{pd['n']} seeds lower")
    fl = result.get("scenario_floor")
    if fl:
        lines.append("scenario floor (spec §5.4a): unavoidable " + ", ".join(
            f"{k} {v:.2f}" for k, v in fl["unavoidable_rate"].items()) + "; hold policy " + ", ".join(
            f"{k} {v:.2f}" for k, v in fl["hold_rate"].items()) + f"  -> safe_success {fl['safe_success_status']}")
    return "\n".join(lines)
