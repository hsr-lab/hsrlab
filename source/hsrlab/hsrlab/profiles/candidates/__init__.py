# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Candidate robot profiles: proposed, evidence-carrying changes on top of a FROZEN profile.

A candidate is how a calibrated profile enters HSRLab (``hsrlab.profiles.identities``): a name
``hsrb-candidate-<...>``, a frozen ``base_profile``, and one :class:`ParameterChange` per parameter it
alters, each with the :class:`Evidence` behind it (fit data, held-out data, scripts, method).

* :func:`validate` -- every rule a candidate must satisfy (list of violations, empty = valid).
* :func:`register` / :func:`get` / :func:`all_candidates` -- the in-process registry. It ships EMPTY;
  the calibration work registers its candidates from its own scripts.
* :func:`apply_candidate` -- apply one to an env cfg built from its base profile, for sim replay and
  fitting. Attribute access only: no Isaac Lab import here.

What a candidate may NOT do: change a frozen profile, take a frozen name, or get a public Gym id or
track. Gym ids for candidates are registered only by the maintainers, and promotion creates a NEW
identity (``promoted_to``) -- the candidate's base stays as it is.

Status ladder: ``proposed`` -> ``fitted`` (fit evidence) -> ``heldout-validated`` (held-out evidence,
disjoint from the fit data, for every change) -> ``promoted`` (maintainer decision; ``promoted_to``
names the new identity) | ``rejected``.

Pure Python (stdlib + PyYAML for the provenance keys); loaded by path, imports nothing from ``hsrlab``.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
PROVENANCE_PATH = os.path.join("configs", "robot", "hsr_physical_v1_provenance.yaml")

STATUSES = ("proposed", "fitted", "heldout-validated", "rejected", "promoted")
NEEDS_FIT = ("fitted", "heldout-validated", "promoted")
NEEDS_HELDOUT = ("heldout-validated", "promoted")
DEFAULT_PROPOSER = "calibration/hsrb"
#: Attribute :func:`apply_candidate` records the applied candidate under.
APPLIED_ATTR = "hsrlab_candidate"
#: Set by the CLI's gym.make hook on a public-fidelity run (``cli.py`` ``_install_make_hook``).
PUBLIC_RUN_ATTRS = ("hsrlab_fidelity", "hsrlab_robot_profile")


def _load_identities():
    name = "hsrlab_profile_identities"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "identities.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


I = _load_identities()


class CandidateError(ValueError):
    """A candidate is invalid, or cannot be registered or applied. ``errors`` lists every reason."""

    def __init__(self, errors: list[str]):
        self.errors = list(errors)
        super().__init__("candidate profile refused:\n  " + "\n  ".join(self.errors))


def _tuple(obj, *names):
    for n in names:
        v = getattr(obj, n)
        if isinstance(v, str):
            v = (v,)
        object.__setattr__(obj, n, tuple(v))


@dataclass(frozen=True)
class Evidence:
    """What a change rests on. Dataset entries are ``CalibrationDataset`` ids or repo-relative paths."""

    fit_datasets: tuple[str, ...] = ()
    heldout_datasets: tuple[str, ...] = ()
    measurement_scripts: tuple[str, ...] = ()
    fit_method: str = ""
    fit_script: str = ""
    notes: str = ""

    def __post_init__(self):
        _tuple(self, "fit_datasets", "heldout_datasets", "measurement_scripts")


@dataclass(frozen=True)
class ParameterChange:
    """One parameter, by its key in ``configs/robot/hsr_physical_v1_provenance.yaml``.

    A parameter the provenance record does not list is allowed only with ``new_parameter=True``.
    """

    key: str
    frozen_value: Any
    proposed_value: Any
    unit: str | None
    evidence: Evidence
    new_parameter: bool = False


@dataclass(frozen=True)
class CandidateProfile:
    """A proposed profile: ``base_profile`` (frozen) + ``changes``; ``apply(cfg)`` edits a cfg in place."""

    name: str
    base_profile: str
    status: str
    changes: tuple[ParameterChange, ...]
    proposer: str = DEFAULT_PROPOSER
    apply: Callable[[Any], Any] | None = field(default=None, compare=False, repr=False)
    promoted_to: str | None = None
    notes: str = ""

    def __post_init__(self):
        _tuple(self, "changes")


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------

def provenance_keys(root: str = ROOT) -> frozenset[str]:
    import yaml

    with open(os.path.join(root, PROVENANCE_PATH), encoding="utf-8") as fh:
        return frozenset((yaml.safe_load(fh) or {}).get("parameters") or {})


def _is_path(ref: str) -> bool:
    return "/" in ref or os.sep in ref


def _path_errors(where: str, refs, root: str) -> list[str]:
    errs = []
    for ref in refs:
        if not isinstance(ref, str) or not ref.strip():
            errs.append(f"{where}: empty or non-string reference {ref!r}")
        elif os.path.isabs(ref) or ref.startswith("~"):
            errs.append(f"{where}: {ref!r} must be repo-relative or a dataset id, not an absolute path")
        elif _is_path(ref) and not os.path.exists(os.path.join(root, ref)):
            errs.append(f"{where}: {ref!r} does not exist under the repository root")
    return errs


def validate(candidate: CandidateProfile, root: str = ROOT, known_keys: frozenset[str] | None = None) -> list[str]:
    """Every rule ``candidate`` violates (empty list = valid). See the module docstring."""
    if not isinstance(candidate, CandidateProfile):
        return [f"expected a CandidateProfile, got {type(candidate).__name__}"]
    c = candidate
    errs = list(I.check_candidate_name(c.name))
    if not I.is_frozen(c.base_profile):
        errs.append(f"base_profile {c.base_profile!r} is not a frozen identity ({', '.join(sorted(I.FROZEN_NAMES))})")
    if c.status not in STATUSES:
        errs.append(f"status {c.status!r} not in {STATUSES}")
    if not isinstance(c.proposer, str) or not c.proposer.strip():
        errs.append("proposer must be a non-empty role string")
    if c.apply is not None and not callable(c.apply):
        errs.append("apply must be a callable(cfg) or None")
    if not c.changes:
        errs.append("a candidate must carry at least one ParameterChange")
    keys = known_keys if known_keys is not None else provenance_keys(root)
    seen: set[str] = set()
    for ch in c.changes:
        if not isinstance(ch, ParameterChange):
            errs.append(f"change {ch!r} is not a ParameterChange")
            continue
        where = f"{ch.key}:"
        if ch.key in seen:
            errs.append(f"{where} parameter changed more than once")
        seen.add(ch.key)
        if ch.new_parameter and ch.key in keys:
            errs.append(f"{where} new_parameter=True but the key exists in {PROVENANCE_PATH}")
        if not ch.new_parameter and ch.key not in keys:
            errs.append(f"{where} not a key of {PROVENANCE_PATH}; flag it with new_parameter=True")
        if not isinstance(ch.evidence, Evidence):
            errs.append(f"{where} evidence must be an Evidence")
            continue
        ev = ch.evidence
        errs += _path_errors(f"{where} fit_datasets", ev.fit_datasets, root)
        errs += _path_errors(f"{where} heldout_datasets", ev.heldout_datasets, root)
        errs += _path_errors(f"{where} measurement_scripts", ev.measurement_scripts, root)
        if ev.fit_script:
            errs += _path_errors(f"{where} fit_script", (ev.fit_script,), root)
        if c.status in NEEDS_FIT and not ev.fit_datasets:
            errs.append(f"{where} status {c.status!r} requires fit_datasets")
        if c.status in NEEDS_HELDOUT:
            if not ev.heldout_datasets:
                errs.append(f"{where} status {c.status!r} requires heldout_datasets")
            shared = sorted(set(ev.heldout_datasets) & set(ev.fit_datasets))
            if shared:
                errs.append(f"{where} held-out data is also fit data: {shared}")
    if c.status == "promoted":
        target = c.promoted_to
        if not target:
            errs.append("status 'promoted' requires promoted_to (the NEW identity promotion creates)")
        elif I.is_frozen(target) or target in I.DERIVED_NAMES:
            errs.append(f"promoted_to {target!r} is an existing frozen identity; promotion creates a new one")
        elif target.startswith(I.CANDIDATE_PREFIX) or target == c.name:
            errs.append(f"promoted_to {target!r} must be a public identity, not a candidate name")
    elif c.promoted_to is not None:
        errs.append(f"promoted_to is set but status is {c.status!r}, not 'promoted'")
    return errs


# --------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------

class Registry:
    """Name -> validated :class:`CandidateProfile`. Refuses frozen names, duplicates and invalid entries."""

    def __init__(self, root: str = ROOT):
        self.root = root
        self._by_name: dict[str, CandidateProfile] = {}

    def register(self, candidate: CandidateProfile) -> CandidateProfile:
        errs = validate(candidate, self.root)
        if isinstance(candidate, CandidateProfile) and candidate.name in self._by_name:
            errs.append(f"{candidate.name!r} is already registered")
        if errs:
            raise CandidateError(errs)
        self._by_name[candidate.name] = candidate
        return candidate

    def get(self, name: str) -> CandidateProfile:
        try:
            return self._by_name[name]
        except KeyError:
            raise KeyError(f"no candidate profile {name!r} is registered") from None

    def all(self) -> tuple[CandidateProfile, ...]:
        return tuple(self._by_name[n] for n in sorted(self._by_name))


#: The process-wide registry. Ships empty: no candidate is registered by HSRLab itself.
REGISTRY = Registry()


def register(candidate: CandidateProfile) -> CandidateProfile:
    return REGISTRY.register(candidate)


def get(name: str) -> CandidateProfile:
    return REGISTRY.get(name)


def all_candidates() -> tuple[CandidateProfile, ...]:
    return REGISTRY.all()


# --------------------------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------------------------

def profile_tag(cfg) -> str:
    """The cfg's construction-time profile tag; absent means ``benchmark-v0`` (``physical_v1.profile_of``)."""
    return getattr(cfg, I.PROFILE_ATTR, I.DEFAULT_PROFILE)


def apply_candidate(cfg, candidate: CandidateProfile, root: str = ROOT):
    """Apply ``candidate`` to ``cfg`` in place and tag it; returns ``cfg``.

    Refuses (``CandidateError``, cfg untouched) an invalid candidate, a candidate without ``apply``, a
    cfg whose tag is not ``candidate.base_profile``, a cfg a candidate was already applied to, and a
    cfg the CLI already labelled for a public run. If ``candidate.apply`` itself raises, the cfg may
    be partly edited and must be discarded. On success both profile attributes (``robot_profile`` and
    ``hsrlab_robot_profile``) carry the candidate name -- so no reader reports the base profile for it --
    and ``cfg.hsrlab_candidate`` records the candidate and its changes.
    """
    errs = validate(candidate, root)
    if errs:
        raise CandidateError(errs)
    tag = profile_tag(cfg)
    if getattr(cfg, APPLIED_ATTR, None) is not None or (isinstance(tag, str) and tag.startswith(I.CANDIDATE_PREFIX)):
        raise CandidateError([f"a candidate was already applied to this cfg (robot_profile={tag!r})"])
    if tag != candidate.base_profile:
        raise CandidateError([f"{candidate.name} extends {candidate.base_profile!r}, got a cfg tagged {tag!r}"])
    labelled = [a for a in PUBLIC_RUN_ATTRS if getattr(cfg, a, None) is not None]
    if labelled:
        raise CandidateError([f"cfg already labelled for a public run ({', '.join(labelled)}); "
                              "candidates are applied before any public label, in calibration scripts only"])
    if candidate.apply is None:
        raise CandidateError([f"{candidate.name} has no apply callable; tagging an unchanged cfg would mislabel it"])
    candidate.apply(cfg)
    if profile_tag(cfg) != tag:
        raise CandidateError([f"{candidate.name}.apply changed robot_profile to {profile_tag(cfg)!r}; "
                              "only apply_candidate tags the cfg"])
    setattr(cfg, I.PROFILE_ATTR, candidate.name)
    setattr(cfg, I.RUN_LABEL_ATTR, candidate.name)
    setattr(cfg, APPLIED_ATTR, {
        "name": candidate.name, "base_profile": candidate.base_profile, "status": candidate.status,
        "proposer": candidate.proposer,
        "changes": [{"key": ch.key, "frozen_value": ch.frozen_value, "proposed_value": ch.proposed_value,
                     "unit": ch.unit, "new_parameter": ch.new_parameter} for ch in candidate.changes],
    })
    return cfg


__all__ = ["APPLIED_ATTR", "CandidateError", "CandidateProfile", "DEFAULT_PROPOSER", "Evidence", "ParameterChange",
           "REGISTRY", "Registry", "STATUSES", "all_candidates", "apply_candidate", "get", "profile_tag",
           "provenance_keys", "register", "validate"]
