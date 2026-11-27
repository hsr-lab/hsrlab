# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The frozen robot-profile identities, declared once, and the naming rule for candidates.

A profile identity is the name a cfg, a result or a public track carries for the simulated plant.
The identities below are FROZEN: they are never renamed and their definitions are never edited. Every
place that restates one (``tests/test_profile_identities.py`` lists them) must spell it as here.

The ``stress`` track is not a profile: it is a frozen profile plus perturbation modules applied at
env-cfg construction (``hsrlab.profiles.perturbations``), so it appears here as a derived identity.

A calibrated profile (e.g. from a calibration study) enters as a CANDIDATE
(:mod:`hsrlab.profiles.candidates`), named ``hsrb-candidate-<...>``, with a frozen identity as its
base. Promoting a candidate to a public track is an maintainer decision, and it creates a NEW
identity (e.g. ``physical-v1.2`` or ``physical-v2``) declared here; a candidate never mutates, renames
or replaces an existing identity.

How a cfg carries its profile today (attributes only, no Isaac types):

* ``env_cfg.robot_profile`` (:data:`PROFILE_ATTR`) -- the construction-time tag. Set to
  ``physical-v1`` by ``profiles/physical_v1.py`` ``apply_physical_v1`` and to ``physical-v1.1`` by
  ``tasks/manager_based/physical/physical_env_cfg.py`` ``_couple_torso``. ABSENT on benchmark-v0 cfgs
  (``profile_of`` reads absence as ``benchmark-v0``).
* ``env_cfg.hsrlab_robot_profile`` (:data:`RUN_LABEL_ATTR`) -- the run label the CLI's ``gym.make``
  hook writes (``cli.py`` ``_install_make_hook``) and ``benchmark/sim.py`` ``robot_profile_of`` reads.

Pure Python (stdlib only); loaded by path, imports nothing from the ``hsrlab`` package.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

FROZEN_STATUS = "frozen"
CANDIDATE_PREFIX = "hsrb-candidate-"
DEFAULT_PROFILE = "benchmark-v0"
PROFILE_ATTR = "robot_profile"
RUN_LABEL_ATTR = "hsrlab_robot_profile"

_NAME = re.compile(r"^[a-z0-9.-]+$")


@dataclass(frozen=True)
class Identity:
    """One frozen profile identity."""

    name: str
    meaning: str
    defined_in: tuple[str, ...]  # repo-relative paths
    status: str = FROZEN_STATUS
    #: The candidate this identity was created by promoting ("" for the original identities).
    promoted_from: str = ""


@dataclass(frozen=True)
class DerivedIdentity:
    """A track built from frozen profiles plus modules; not a profile and never a cfg tag."""

    name: str
    meaning: str
    bases: tuple[str, ...]
    modules_from: str  # dotted name of the tuple listing the modules
    defined_in: tuple[str, ...]
    status: str = FROZEN_STATUS
    notes: str = ""


FROZEN: tuple[Identity, ...] = (
    Identity("benchmark-v0", "v0.1 benchmark dynamics, unchanged; the canonical baselines' plant",
             ("source/hsrlab/hsrlab/profiles/physical_v1.py",)),
    Identity("physical-v1", "benchmark-v0 + the evidence-backed velocity tables of apply_physical_v1",
             ("source/hsrlab/hsrlab/profiles/physical_v1.py",
              "configs/robot/hsr_physical_v1_provenance.yaml")),
    Identity("physical-v1.1", "physical-v1 + the torso-coupling control-path fix (a label on the v1.1 cfgs)",
             ("source/hsrlab/hsrlab/tasks/manager_based/physical/physical_env_cfg.py",)),
    # HSRLab v0.2.0 (R-RELEASE-DECISIONS, 2026-11-19): the promoted calibrated-arm candidate, applied unchanged
    Identity("hsrb-calibrated-arm-v1",
             "physical-v1.1 + the HSR-B arm command path (emulated JTC) + the calibrated arm_lift / arm_roll / "
             "arm_flex / wrist_flex drives, ceilings and arm_flex delay; wrist_roll, gripper and base uncalibrated",
             ("source/hsrlab/hsrlab/profiles/hsrb_calibrated_arm_v1.py",
              "configs/robot/hsrb_calibrated_arm_v1.yaml"),
             promoted_from="hsrb-candidate-calibrated-arm-v3-dev"),
)

DERIVED: tuple[DerivedIdentity, ...] = (
    DerivedIdentity(
        "stress", "a frozen physical profile + perturbation modules applied at env-cfg construction",
        bases=("physical-v1", "physical-v1.1"),
        modules_from="hsrlab.profiles.perturbations.MODULES",
        defined_in=("source/hsrlab/hsrlab/profiles/perturbations.py",
                    "source/hsrlab/hsrlab/profiles/registry.py", "source/hsrlab/hsrlab/benchmark/core.py"),
        notes="profiles/registry.py ROBOT_PROFILE puts stress on physical-v1; benchmark/core.py "
              "TRACK_PROFILE puts the benchmark stress track on physical-v1.1"),
)

FROZEN_NAMES: frozenset[str] = frozenset(i.name for i in FROZEN)
DERIVED_NAMES: frozenset[str] = frozenset(d.name for d in DERIVED)


def get(name: str) -> Identity:
    for i in FROZEN:
        if i.name == name:
            return i
    raise KeyError(f"{name!r} is not a frozen profile identity ({', '.join(sorted(FROZEN_NAMES))})")


def is_frozen(name: str) -> bool:
    return name in FROZEN_NAMES


def is_candidate(name: str) -> bool:
    """True for a well-formed candidate name (see :func:`check_candidate_name`)."""
    return not check_candidate_name(name)


def check_candidate_name(name) -> list[str]:
    """Every violation of the candidate naming rule (empty list = valid)."""
    if not isinstance(name, str):
        return [f"candidate name must be a str, got {type(name).__name__}"]
    errs = []
    if not name.startswith(CANDIDATE_PREFIX):
        errs.append(f"candidate name {name!r} must start with {CANDIDATE_PREFIX!r}")
    elif len(name) == len(CANDIDATE_PREFIX):
        errs.append(f"candidate name {name!r} has nothing after {CANDIDATE_PREFIX!r}")
    if not _NAME.match(name):
        errs.append(f"candidate name {name!r} must be lowercase [a-z0-9.-] only")
    if name in FROZEN_NAMES or name in DERIVED_NAMES:
        errs.append(f"candidate name {name!r} is a frozen identity")
    return errs


__all__ = ["CANDIDATE_PREFIX", "DEFAULT_PROFILE", "DERIVED", "DERIVED_NAMES", "DerivedIdentity", "FROZEN",
           "FROZEN_NAMES", "FROZEN_STATUS", "Identity", "PROFILE_ATTR", "RUN_LABEL_ATTR", "check_candidate_name",
           "get", "is_candidate", "is_frozen"]
