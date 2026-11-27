# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Calibration datasets: one recorded hardware run, identified by its content hash and split.

A :class:`CalibrationDataset` names one file (repo-relative) recorded by one script on one robot, for
one subsystem, and says whether it is ``fit`` or ``heldout`` data. The split is fixed before fitting;
a held-out dataset is never used in a fit. :func:`verify` checks the record and the file's sha256.

A manifest (YAML or JSON) is ``{"datasets": [<CalibrationDataset fields>, ...]}``; :func:`load` reads
and checks one. Pure Python (stdlib + PyYAML for YAML manifests); loaded by path.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, fields

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))

ROBOTS = ("hsrb", "hsrc")
SUBSYSTEMS = ("arm", "gripper", "torso", "base", "sensors")
SPLITS = ("fit", "heldout")

_ID = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class DatasetError(ValueError):
    """A dataset record or manifest is invalid. ``errors`` lists every violation."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("calibration dataset errors:\n  " + "\n  ".join(self.errors))


@dataclass(frozen=True)
class CalibrationDataset:
    id: str
    robot: str
    subsystem: str
    path: str          # repo-relative
    recorded_on: str   # ISO date, YYYY-MM-DD
    script: str        # repo-relative path of the script that recorded it
    sha256: str
    split: str
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


FIELDS = tuple(f.name for f in fields(CalibrationDataset))


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _relpath_errors(name: str, value) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return [f"{name} must be a non-empty string"]
    if os.path.isabs(value) or value.startswith("~") or ".." in value.split("/"):
        return [f"{name} {value!r} must be repo-relative (no absolute path, ~ or ..)"]
    return []


def check(ds: CalibrationDataset) -> list[str]:
    """Schema violations of one record (no file access; empty list = valid)."""
    where = f"{getattr(ds, 'id', ds)!r}:"
    errs = []
    if not isinstance(ds.id, str) or not _ID.match(ds.id):
        errs.append(f"{where} id must be lowercase [a-z0-9._-], starting alphanumeric")
    if ds.robot not in ROBOTS:
        errs.append(f"{where} robot {ds.robot!r} not in {ROBOTS}")
    if ds.subsystem not in SUBSYSTEMS:
        errs.append(f"{where} subsystem {ds.subsystem!r} not in {SUBSYSTEMS}")
    if ds.split not in SPLITS:
        errs.append(f"{where} split {ds.split!r} not in {SPLITS}")
    errs += [f"{where} {e}" for e in _relpath_errors("path", ds.path) + _relpath_errors("script", ds.script)]
    try:
        datetime.date.fromisoformat(str(ds.recorded_on))
    except ValueError:
        errs.append(f"{where} recorded_on {ds.recorded_on!r} is not an ISO date")
    if not isinstance(ds.sha256, str) or not _SHA.match(ds.sha256):
        errs.append(f"{where} sha256 must be 64 lowercase hex characters")
    return errs


def verify(ds: CalibrationDataset, root: str = ROOT) -> list[str]:
    """:func:`check`, plus: the file and the script exist under ``root`` and the file's sha256 matches."""
    errs = check(ds)
    if errs:
        return errs
    path = os.path.join(root, ds.path)
    if not os.path.isfile(path):
        return [f"{ds.id!r}: {ds.path} does not exist"]
    if not os.path.isfile(os.path.join(root, ds.script)):
        errs.append(f"{ds.id!r}: script {ds.script} does not exist")
    actual = sha256_of(path)
    if actual != ds.sha256:
        errs.append(f"{ds.id!r}: sha256 mismatch for {ds.path} (recorded {ds.sha256}, file {actual})")
    return errs


def record(path: str, *, id: str, robot: str, subsystem: str, recorded_on: str, script: str, split: str,
           notes: str = "", root: str = ROOT) -> CalibrationDataset:
    """A record for an existing file, its sha256 computed now. Raises :class:`DatasetError` if invalid."""
    full = os.path.join(root, path)
    if _relpath_errors("path", path) or not os.path.isfile(full):
        raise DatasetError([f"{path!r} is not an existing repo-relative file"])
    ds = CalibrationDataset(id=id, robot=robot, subsystem=subsystem, path=path, recorded_on=recorded_on,
                            script=script, sha256=sha256_of(full), split=split, notes=notes)
    errs = verify(ds, root)
    if errs:
        raise DatasetError(errs)
    return ds


def from_dict(d: dict) -> CalibrationDataset:
    if not isinstance(d, dict):
        raise DatasetError([f"dataset entry must be a mapping, got {type(d).__name__}"])
    missing = [f for f in FIELDS if f not in d and f != "notes"]
    extra = [k for k in d if k not in FIELDS]
    if missing or extra:
        raise DatasetError([f"{d.get('id')!r}: missing fields {missing}, unknown fields {extra}"])
    return CalibrationDataset(**{k: (str(v) if k == "recorded_on" else v) for k, v in d.items()})


def check_all(datasets) -> list[str]:
    """:func:`check` for every record, plus unique ids and no file listed under both splits."""
    errs = []
    seen: dict[str, CalibrationDataset] = {}
    splits: dict[tuple[str, str], set[str]] = {}
    for ds in datasets:
        errs += check(ds)
        if ds.id in seen:
            errs.append(f"{ds.id!r}: duplicate id")
        seen[ds.id] = ds
        splits.setdefault((ds.path, ds.sha256), set()).add(ds.split)
    for (path, _), s in splits.items():
        if len(s) > 1:
            errs.append(f"{path}: listed as both fit and heldout")
    return errs


def load(path: str, root: str = ROOT, verify_files: bool = True) -> list[CalibrationDataset]:
    """Read a manifest; raises :class:`DatasetError` listing every problem (incl. sha256, if ``verify_files``)."""
    with open(path, encoding="utf-8") as fh:
        if path.endswith(".json"):
            raw = json.load(fh)
        else:
            import yaml

            raw = yaml.safe_load(fh)
    entries = (raw or {}).get("datasets") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        raise DatasetError([f"{path}: expected a mapping with a 'datasets' list"])
    out = [from_dict(d) for d in entries]
    errs = check_all(out)
    if verify_files and not errs:
        for ds in out:
            errs += verify(ds, root)
    if errs:
        raise DatasetError(errs)
    return out


def split(datasets, which: str) -> tuple[CalibrationDataset, ...]:
    if which not in SPLITS:
        raise ValueError(f"split {which!r} not in {SPLITS}")
    return tuple(ds for ds in datasets if ds.split == which)


__all__ = ["CalibrationDataset", "DatasetError", "FIELDS", "ROBOTS", "SPLITS", "SUBSYSTEMS", "check", "check_all",
           "from_dict", "load", "record", "sha256_of", "split", "verify"]
