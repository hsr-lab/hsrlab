# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Load and schema-validate the physical-v1 provenance record.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

``configs/robot/hsr_physical_v1_provenance.yaml`` lists every physical parameter of the simulated HSR
with where its value came from, how much to trust it, and whether (and by which Python symbol) the
simulation encodes it. This module is pure Python -- it needs PyYAML and nothing from Isaac -- so the
schema can be checked anywhere.

    >>> from hsrlab.profiles.provenance import entries, summary_counts
    >>> [e.key for e in entries(set_by_physical_v1=True)]          # what apply_physical_v1 writes
    >>> summary_counts()["by_source_type"]

Schema rules enforced by :func:`validate` (every violation is reported, not just the first):

* the top level carries ``schema_version: 1``, ``profile: physical-v1`` and a non-empty ``parameters``;
* every entry has exactly the fields in :data:`FIELDS`, with the declared types and enum values;
* the key's first dotted segment equals ``group``;
* ``encoded_in_sim`` true  <=> ``encoded_by`` is a non-empty string;
* ``value`` null <=> ``source_type`` UNKNOWN <=> ``confidence`` none (no invented numbers, and no
  unknown dressed up as known);
* ``in_physical_v1_tasks`` implies ``encoded_in_sim`` and ``applies_to`` in {hsrb4s, both} (the
  Physical-v1 tasks run the HSR-B plant);
* ``set_by_physical_v1`` implies ``in_physical_v1_tasks`` and an ``encoded_by`` inside
  ``hsrlab.profiles.physical_v1``.
"""

from __future__ import annotations

import importlib
import os
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

#: Repository root: profiles/ -> hsrlab/ -> hsrlab (source pkg) -> source/ -> repo.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
DEFAULT_PATH = os.path.join(_REPO_ROOT, "configs", "robot", "hsr_physical_v1_provenance.yaml")

SOURCE_TYPES = ("VENDOR_SPEC", "LAB_MEASUREMENT", "DERIVED", "ENGINEERING_ESTIMATE", "ABSTRACTED", "UNKNOWN")
CONFIDENCE = ("high", "medium", "low", "none")
GROUPS = ("arm", "control", "hand", "contact", "base", "latency", "sensors")
APPLIES_TO = ("hsrb4s", "hsrc", "both")
PHYSICAL_V1_MODULE = "hsrlab.profiles.physical_v1"

#: field -> allowed Python types (``None`` in the tuple means null is allowed).
FIELDS: dict[str, tuple] = {
    "group": (str,),
    "value": (type(None), bool, int, float, str, list, dict),
    "unit": (type(None), str),
    "source": (str,),
    "source_type": (str,),
    "confidence": (str,),
    "encoded_in_sim": (bool,),
    "encoded_by": (type(None), str),
    "in_physical_v1_tasks": (bool,),
    "set_by_physical_v1": (bool,),
    "applies_to": (str,),
    "notes": (str,),
}


class ProvenanceError(ValueError):
    """The provenance file violates the schema. ``errors`` lists every violation."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("provenance schema violations:\n  " + "\n  ".join(self.errors))


@dataclass(frozen=True)
class Entry:
    key: str
    group: str
    value: Any
    unit: str | None
    source: str
    source_type: str
    confidence: str
    encoded_in_sim: bool
    encoded_by: str | None
    in_physical_v1_tasks: bool
    set_by_physical_v1: bool
    applies_to: str
    notes: str


def validate(raw: Any) -> list[str]:
    """Return every schema violation in a parsed provenance document (empty list = valid)."""
    errs: list[str] = []
    if not isinstance(raw, dict):
        return ["top level must be a mapping"]
    if raw.get("schema_version") != 1:
        errs.append(f"schema_version must be 1, got {raw.get('schema_version')!r}")
    if raw.get("profile") != "physical-v1":
        errs.append(f"profile must be 'physical-v1', got {raw.get('profile')!r}")
    params = raw.get("parameters")
    if not isinstance(params, dict) or not params:
        errs.append("parameters must be a non-empty mapping")
        return errs
    for key, e in params.items():
        where = f"{key}:"
        if not isinstance(e, dict):
            errs.append(f"{where} entry must be a mapping")
            continue
        missing = [f for f in FIELDS if f not in e]
        extra = [f for f in e if f not in FIELDS]
        if missing:
            errs.append(f"{where} missing fields {missing}")
        if extra:
            errs.append(f"{where} unknown fields {extra}")
        for f, types in FIELDS.items():
            if f in e and not isinstance(e[f], types):
                errs.append(f"{where} {f} has type {type(e[f]).__name__}, expected {[t.__name__ for t in types]}")
        if missing:
            continue
        if e["group"] not in GROUPS:
            errs.append(f"{where} group {e['group']!r} not in {GROUPS}")
        if str(key).split(".")[0] != e["group"]:
            errs.append(f"{where} key prefix does not match group {e['group']!r}")
        if e["source_type"] not in SOURCE_TYPES:
            errs.append(f"{where} source_type {e['source_type']!r} not in {SOURCE_TYPES}")
        if e["confidence"] not in CONFIDENCE:
            errs.append(f"{where} confidence {e['confidence']!r} not in {CONFIDENCE}")
        if e["applies_to"] not in APPLIES_TO:
            errs.append(f"{where} applies_to {e['applies_to']!r} not in {APPLIES_TO}")
        if not str(e["source"]).strip():
            errs.append(f"{where} source is empty")
        has_by = isinstance(e["encoded_by"], str) and bool(e["encoded_by"].strip())
        if e["encoded_in_sim"] is True and not has_by:
            errs.append(f"{where} encoded_in_sim is true but encoded_by is null")
        if e["encoded_in_sim"] is False and e["encoded_by"] is not None:
            errs.append(f"{where} encoded_in_sim is false but encoded_by is set")
        is_null = e["value"] is None
        is_unknown = e["source_type"] == "UNKNOWN"
        is_none = e["confidence"] == "none"
        if is_null != is_unknown:
            errs.append(f"{where} value null <=> source_type UNKNOWN violated (value={e['value']!r}, "
                        f"source_type={e['source_type']})")
        if is_unknown != is_none:
            errs.append(f"{where} source_type UNKNOWN <=> confidence none violated")
        if e["in_physical_v1_tasks"] is True:
            if e["encoded_in_sim"] is not True:
                errs.append(f"{where} in_physical_v1_tasks requires encoded_in_sim")
            if e["applies_to"] not in ("hsrb4s", "both"):
                errs.append(f"{where} in_physical_v1_tasks requires applies_to hsrb4s|both (HSR-B plant)")
        if e["set_by_physical_v1"] is True:
            if e["in_physical_v1_tasks"] is not True:
                errs.append(f"{where} set_by_physical_v1 requires in_physical_v1_tasks")
            if not (has_by and e["encoded_by"].startswith(PHYSICAL_V1_MODULE + ".")):
                errs.append(f"{where} set_by_physical_v1 requires encoded_by inside {PHYSICAL_V1_MODULE}")
    return errs


@lru_cache(maxsize=8)
def _load_cached(path: str, mtime: float) -> dict[str, Entry]:
    import yaml

    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    errs = validate(raw)
    if errs:
        raise ProvenanceError(errs)
    return {k: Entry(key=k, **v) for k, v in raw["parameters"].items()}


def load_provenance(path: str | None = None) -> dict[str, Entry]:
    """Parse and validate the record. Raises :class:`ProvenanceError` on any schema violation."""
    p = os.path.abspath(path or DEFAULT_PATH)
    return dict(_load_cached(p, os.path.getmtime(p)))


def get(key: str, path: str | None = None) -> Entry:
    return load_provenance(path)[key]


def entries(*, group: str | None = None, source_type: str | None = None, confidence: str | None = None,
            encoded_in_sim: bool | None = None, in_physical_v1_tasks: bool | None = None,
            set_by_physical_v1: bool | None = None, applies_to: str | None = None,
            path: str | None = None) -> list[Entry]:
    """Entries matching every given filter, in file order.

    ``applies_to="hsrb4s"`` (or ``"hsrc"``) also matches entries that apply to ``both``;
    ``applies_to="both"`` matches only those.
    """
    out = []
    for e in load_provenance(path).values():
        if group is not None and e.group != group:
            continue
        if source_type is not None and e.source_type != source_type:
            continue
        if confidence is not None and e.confidence != confidence:
            continue
        if encoded_in_sim is not None and e.encoded_in_sim != encoded_in_sim:
            continue
        if in_physical_v1_tasks is not None and e.in_physical_v1_tasks != in_physical_v1_tasks:
            continue
        if set_by_physical_v1 is not None and e.set_by_physical_v1 != set_by_physical_v1:
            continue
        if applies_to is not None and not (e.applies_to == applies_to
                                           or (applies_to != "both" and e.applies_to == "both")):
            continue
        out.append(e)
    return out


def summary_counts(path: str | None = None) -> dict[str, Any]:
    """Counts by source type, confidence, group and encoding, for reports and the docs table."""
    es = list(load_provenance(path).values())
    by_st_enc = {st: {"encoded": 0, "not_encoded": 0} for st in SOURCE_TYPES}
    for e in es:
        by_st_enc[e.source_type]["encoded" if e.encoded_in_sim else "not_encoded"] += 1
    return {
        "total": len(es),
        "by_source_type": {st: sum(e.source_type == st for e in es) for st in SOURCE_TYPES},
        "by_confidence": {c: sum(e.confidence == c for e in es) for c in CONFIDENCE},
        "by_group": {g: sum(e.group == g for e in es) for g in GROUPS},
        "by_applies_to": dict(Counter(e.applies_to for e in es)),
        "encoded_in_sim": {"true": sum(e.encoded_in_sim for e in es), "false": sum(not e.encoded_in_sim for e in es)},
        "in_physical_v1_tasks": sum(e.in_physical_v1_tasks for e in es),
        "set_by_physical_v1": sum(e.set_by_physical_v1 for e in es),
        "by_source_type_and_encoded": by_st_enc,
    }


def resolve_symbol(dotted: str) -> Any:
    """Import the longest importable module prefix of ``dotted`` and getattr the rest."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)
        return obj
    raise ImportError(f"no importable prefix in {dotted!r}")


# ------------------------------------------------------------------------------------- rendering
def _fmt(v: Any) -> str:
    if v is None:
        return "**null**"
    if isinstance(v, dict):
        return ", ".join(f"{k}: {_fmt(x)}" for k, x in v.items())
    if isinstance(v, list):
        return "[" + ", ".join(_fmt(x) for x in v) + "]"
    return str(v)


def render_markdown(path: str | None = None) -> str:
    """Summary tables plus one table per group, for ``docs/physical_profile.md``."""
    c = summary_counts(path)
    lines = ["#### Summary", "",
             f"{c['total']} parameters; {c['encoded_in_sim']['true']} encoded in a simulated plant, "
             f"{c['encoded_in_sim']['false']} reported only; {c['in_physical_v1_tasks']} active in the "
             f"Physical-v1 tasks; {c['set_by_physical_v1']} written by `apply_physical_v1` itself.", "",
             "| source_type | encoded | reported only | total |", "|---|---:|---:|---:|"]
    for st in SOURCE_TYPES:
        d = c["by_source_type_and_encoded"][st]
        lines.append(f"| {st} | {d['encoded']} | {d['not_encoded']} | {d['encoded'] + d['not_encoded']} |")
    lines += ["", "| confidence | count |", "|---|---:|"]
    lines += [f"| {k} | {v} |" for k, v in c["by_confidence"].items()]
    for g in GROUPS:
        es = entries(group=g, path=path)
        if not es:
            continue
        lines += ["", f"#### {g}", "",
                  "| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for e in es:
            enc = f"yes (`{e.encoded_by}`)" if e.encoded_in_sim else "no"
            if e.set_by_physical_v1:
                enc = f"**SET BY PHYSICAL-V1** (`{e.encoded_by}`)"
            src = e.source.replace("|", "/")
            lines.append(f"| `{e.key}` | {_fmt(e.value).replace('|', '/')} | {e.unit or ''} | {e.source_type} | "
                         f"{e.confidence} | {enc} | {'yes' if e.in_physical_v1_tasks else 'no'} | "
                         f"{e.applies_to} | {src} |")
    return "\n".join(lines) + "\n"


__all__ = ["APPLIES_TO", "CONFIDENCE", "DEFAULT_PATH", "Entry", "FIELDS", "GROUPS", "ProvenanceError",
           "SOURCE_TYPES", "entries", "get", "load_provenance", "render_markdown", "resolve_symbol",
           "summary_counts", "validate"]
