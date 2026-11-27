# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Provenance-tagged datasheet for the HSR mobile base.

Reads ``configs/robot/hsr_realistic_base.yaml`` and hands out its numbers WITH their
provenance attached. The point is not convenience -- a dict would be more convenient -- it
is that a consumer cannot take a number out of this module without the module having had
the chance to object.

What that buys, concretely: :meth:`BaseSpec.value` REFUSES to return a field whose
provenance is ``UNKNOWN`` unless the datasheet supplies both an ``assumed_value`` and a
``justification`` for it. A limit nobody has measured and nobody has justified is exactly
the kind of number this project has been burned by (``sim2real/interface.py`` asserting
``base_velocity_limits = (0.8, 0.8, 1.5)`` uncited; internal note known_issues N8 recording
``max_lin_vel=0.3`` as a placeholder), so the loader makes it impossible to consume one
silently. Justified assumptions pass through, and :meth:`is_assumed` lets a caller that
cares tell them apart from verified facts.

NO ISAAC IMPORTS. Config code imports this before ``SimulationApp`` exists; importing
``isaaclab`` or ``omni`` here would either fail or start the app at the wrong moment. The
only third-party import is ``yaml``.

Typical use::

    from hsrlab.robots.base_spec import base_spec

    spec = base_spec()
    r = spec.wheel_radius                       # 0.040, verified
    spec.provenance("geometry.wheel_radius")    # 'VERIFIED_FROM_OFFICIAL_MODEL'
    spec.is_assumed("controller.command_rate_hz")  # True -- an assumption, not a measurement
"""

from __future__ import annotations

import functools
import os
from typing import Any

import yaml

__all__ = [
    "PROVENANCE_TAGS",
    "BaseSpec",
    "BaseSpecError",
    "UnjustifiedAssumptionError",
    "base_spec",
    "default_spec_path",
]

#: The complete provenance vocabulary. Any other tag in the datasheet is an error, not a
#: new category: the whole value of a four-word vocabulary is that it stays four words.
PROVENANCE_TAGS: frozenset[str] = frozenset(
    {
        "VERIFIED_FROM_OFFICIAL_MODEL",
        "VERIFIED_FROM_LAB_SYSTEM",
        "INFERRED",
        "UNKNOWN",
    }
)

#: Top-level keys that hold metadata rather than provenance-tagged leaves.
_NON_DATA_SECTIONS: frozenset[str] = frozenset({"schema_version", "meta"})


class BaseSpecError(Exception):
    """The datasheet is malformed, or a field was asked for that does not exist."""


class UnjustifiedAssumptionError(BaseSpecError):
    """An ``UNKNOWN`` field was requested without an ``assumed_value`` and ``justification``.

    Raised on *request*, not on load, and deliberately so: an incomplete ``UNKNOWN`` entry is
    a perfectly good to-do list item as long as nothing depends on it. It only becomes a bug
    at the moment some code tries to compute with it.
    """


def default_spec_path() -> str:
    """Absolute path to ``configs/robot/hsr_realistic_base.yaml`` in this checkout.

    Walks up from this file: ``source/hsrlab/hsrlab/robots/base_spec.py`` -> repo root.
    """
    here = os.path.abspath(__file__)
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(here)))))
    return os.path.join(repo_root, "configs", "robot", "hsr_realistic_base.yaml")


class BaseSpec:
    """A loaded base datasheet.

    Fields are addressed as ``"section.field"``. A bare ``"field"`` also works when the name
    is unique across sections, which it is for every leaf in the shipped datasheet; the
    dotted form is canonical and is what error messages use.
    """

    def __init__(self, data: dict[str, Any], source_path: str | None = None):
        if not isinstance(data, dict):
            raise BaseSpecError(f"base spec must be a mapping at the top level, got {type(data).__name__}")
        self._path = source_path or "<in-memory>"
        self._sections: dict[str, dict[str, Any]] = {}
        for section, body in data.items():
            if section in _NON_DATA_SECTIONS:
                continue
            if not isinstance(body, dict):
                raise BaseSpecError(
                    f"{self._path}: section '{section}' must be a mapping of field name -> entry, "
                    f"got {type(body).__name__}"
                )
            self._sections[section] = body
        self._schema_version = data.get("schema_version")
        self._meta = data.get("meta", {}) or {}
        self._validate_tags()
        self._bare: dict[str, str] = {}
        for section, body in self._sections.items():
            for field in body:
                self._bare.setdefault(field, f"{section}.{field}")
                if self._bare[field] != f"{section}.{field}":
                    # Ambiguous bare name: force callers of this name to be explicit.
                    self._bare[field] = ""

    def _validate_tags(self) -> None:
        """Reject an unknown provenance tag at LOAD time.

        Deliberately the one structural check that is eager rather than lazy. An incomplete
        ``UNKNOWN`` entry is a to-do item and only matters when something reads it; a tag
        outside the vocabulary is a typo or an invented fifth category, and either way the
        whole file's guarantee is void until it is fixed -- including for the fields nobody
        happened to ask for.
        """
        for section, body in self._sections.items():
            for name, entry in body.items():
                if isinstance(entry, dict) and "provenance" in entry:
                    self._provenance_of(f"{section}.{name}", entry)

    # -- loading -------------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | os.PathLike[str]) -> BaseSpec:
        """Load a datasheet from ``path``."""
        path = os.fspath(path)
        if not os.path.isfile(path):
            raise BaseSpecError(f"base spec not found at {path}")
        with open(path, encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        return cls(data, source_path=path)

    # -- structure -----------------------------------------------------------------------

    @property
    def path(self) -> str:
        """Where this spec was loaded from."""
        return self._path

    @property
    def schema_version(self) -> int | None:
        return self._schema_version

    @property
    def meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def sections(self) -> list[str]:
        """Data section names, in file order."""
        return list(self._sections)

    def fields(self, section: str | None = None) -> list[str]:
        """Dotted names of every leaf, optionally restricted to one section."""
        if section is not None:
            if section not in self._sections:
                raise BaseSpecError(f"{self._path}: no such section '{section}'")
            return [f"{section}.{field}" for field in self._sections[section]]
        return [f"{s}.{f}" for s, body in self._sections.items() for f in body]

    def _resolve(self, field: str) -> tuple[str, dict[str, Any]]:
        """Return ``(dotted_name, entry)`` for ``field``, raising if it is not a leaf."""
        dotted = field
        if "." not in field:
            resolved = self._bare.get(field)
            if resolved is None:
                raise BaseSpecError(
                    f"{self._path}: no field '{field}'. Address fields as 'section.field'; "
                    f"available sections: {', '.join(self._sections)}"
                )
            if resolved == "":
                where = [s for s, body in self._sections.items() if field in body]
                raise BaseSpecError(
                    f"{self._path}: field name '{field}' is ambiguous, it appears in "
                    f"{', '.join(where)}. Use the dotted form, e.g. '{where[0]}.{field}'."
                )
            dotted = resolved
        section, _, name = dotted.partition(".")
        body = self._sections.get(section)
        if body is None:
            raise BaseSpecError(
                f"{self._path}: no such section '{section}' (asking for '{dotted}'); "
                f"available: {', '.join(self._sections)}"
            )
        entry = body.get(name)
        if entry is None:
            raise BaseSpecError(
                f"{self._path}: no field '{name}' in section '{section}'. "
                f"Section '{section}' has: {', '.join(body)}"
            )
        if not isinstance(entry, dict):
            raise BaseSpecError(
                f"{self._path}: '{dotted}' is a bare {type(entry).__name__}, not a mapping. Every "
                "leaf in this datasheet must be a mapping carrying at least `value` (or "
                "`assumed_value`), `unit` and `provenance` -- a bare scalar has no provenance, "
                "which is the one thing this file exists to prevent."
            )
        return dotted, entry

    def entry(self, field: str) -> dict[str, Any]:
        """The raw mapping for ``field``, provenance and all. No UNKNOWN check."""
        return dict(self._resolve(field)[1])

    # -- values --------------------------------------------------------------------------

    def value(self, field: str) -> Any:
        """The value of ``field``, as recorded.

        For ``UNKNOWN`` fields this returns the ``assumed_value`` -- but only if the
        datasheet also justifies it. Otherwise it raises
        :class:`UnjustifiedAssumptionError`.
        """
        dotted, entry = self._resolve(field)
        provenance = self._provenance_of(dotted, entry)

        if provenance == "UNKNOWN":
            has_assumed = "assumed_value" in entry and entry["assumed_value"] is not None
            has_why = bool(str(entry.get("justification", "")).strip())
            if not (has_assumed and has_why):
                missing = []
                if not has_assumed:
                    missing.append("assumed_value")
                if not has_why:
                    missing.append("justification")
                raise UnjustifiedAssumptionError(
                    f"'{dotted}' is tagged UNKNOWN and is missing {' and '.join(missing)} "
                    f"(in {self._path}).\n"
                    f"This value is not derivable from the official model and nobody has "
                    f"measured it, so there is nothing here to return. Do one of two things:\n"
                    f"  (1) MEASURE it on the physical HSR, write the result into "
                    f"'{dotted}' as `value` with provenance VERIFIED_FROM_LAB_SYSTEM and a "
                    f"`source` naming the run or log; or\n"
                    f"  (2) SUPPLY A JUSTIFIED ASSUMPTION: give '{dotted}' an `assumed_value`, "
                    f"a `justification` saying why that number and not another, and a "
                    f"`measurement_procedure` for whoever closes it out later.\n"
                    f"Guessing at the call site is not a third option -- that is how "
                    f"base_velocity_limits = (0.8, 0.8, 1.5) got in with no citation."
                )
            return entry["assumed_value"]

        if "value" not in entry or entry["value"] is None:
            raise BaseSpecError(
                f"{self._path}: '{dotted}' is tagged {provenance} but has no `value`. Only "
                "UNKNOWN fields may stand on an `assumed_value` alone."
            )
        return entry["value"]

    def float_value(self, field: str) -> float:
        """:meth:`value`, as a float. Raises for categorical fields."""
        dotted, _ = self._resolve(field)
        raw = self.value(field)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise BaseSpecError(
                f"{self._path}: '{dotted}' is {raw!r}, which is categorical, not numeric. "
                f"Use value() for it."
            )
        return float(raw)

    def unit(self, field: str) -> str:
        """The unit string of ``field`` (``'none'`` for dimensionless and categorical)."""
        dotted, entry = self._resolve(field)
        if "unit" not in entry:
            raise BaseSpecError(f"{self._path}: '{dotted}' has no `unit`")
        return str(entry["unit"])

    def provenance(self, field: str) -> str:
        """The provenance tag of ``field``, one of :data:`PROVENANCE_TAGS`."""
        dotted, entry = self._resolve(field)
        return self._provenance_of(dotted, entry)

    def _provenance_of(self, dotted: str, entry: dict[str, Any]) -> str:
        tag = entry.get("provenance")
        if tag is None:
            raise BaseSpecError(
                f"{self._path}: '{dotted}' has no `provenance`. Every leaf in this datasheet "
                f"states where its number came from; one of: {', '.join(sorted(PROVENANCE_TAGS))}."
            )
        tag = str(tag)
        if tag not in PROVENANCE_TAGS:
            raise BaseSpecError(
                f"{self._path}: '{dotted}' has provenance '{tag}', which is not in the "
                f"vocabulary. Use exactly one of: {', '.join(sorted(PROVENANCE_TAGS))}."
            )
        return tag

    def source(self, field: str) -> str:
        """The citation for a verified field, or the justification for a reasoned one."""
        dotted, entry = self._resolve(field)
        tag = self._provenance_of(dotted, entry)
        if tag.startswith("VERIFIED"):
            cited = entry.get("source")
            if not cited:
                raise BaseSpecError(
                    f"{self._path}: '{dotted}' is tagged {tag} but cites no `source`. A "
                    "verification claim that names no file and no element is not a verification."
                )
            return str(cited)
        return str(entry.get("justification", "")).strip()

    def is_assumed(self, field: str) -> bool:
        """True when ``field`` rests on an assumption rather than a measurement or derivation."""
        return self.provenance(field) == "UNKNOWN"

    def is_verified(self, field: str) -> bool:
        """True when ``field`` came from the official model or the physical robot."""
        return self.provenance(field).startswith("VERIFIED")

    def fields_with_provenance(self, tag: str) -> list[str]:
        """Dotted names of every field carrying ``tag``."""
        if tag not in PROVENANCE_TAGS:
            raise BaseSpecError(f"'{tag}' is not a provenance tag; use one of {sorted(PROVENANCE_TAGS)}")
        return [f for f in self.fields() if self.provenance(f) == tag]

    def assumptions(self) -> list[str]:
        """Every field still resting on an assumption. The outstanding measurement list."""
        return self.fields_with_provenance("UNKNOWN")

    # -- typed accessors ----------------------------------------------------------------
    # Named properties for the numbers a base model actually reaches for. Each goes through
    # value()/float_value(), so the UNKNOWN check applies to these exactly as it does to a
    # by-name lookup -- these are spelling conveniences, not a back door.

    # geometry
    @property
    def wheel_radius(self) -> float:
        return self.float_value("geometry.wheel_radius")

    @property
    def wheel_width(self) -> float:
        return self.float_value("geometry.wheel_width")

    @property
    def half_tread(self) -> float:
        return self.float_value("geometry.half_tread")

    @property
    def wheel_separation(self) -> float:
        return self.float_value("geometry.wheel_separation")

    @property
    def axle_offset(self) -> float:
        return self.float_value("geometry.axle_offset")

    @property
    def caster_radius(self) -> float:
        return self.float_value("geometry.caster_radius")

    @property
    def ground_clearance(self) -> float:
        return self.float_value("geometry.ground_clearance")

    @property
    def base_collision_radius(self) -> float:
        return self.float_value("geometry.base_collision_radius")

    # actuation
    @property
    def drive_wheel_effort_limit(self) -> float:
        return self.float_value("actuation.drive_wheel_effort_limit")

    @property
    def drive_wheel_velocity_limit(self) -> float:
        return self.float_value("actuation.drive_wheel_velocity_limit")

    @property
    def drive_wheel_damping(self) -> float:
        return self.float_value("actuation.drive_wheel_damping")

    @property
    def turntable_effort_limit(self) -> float:
        return self.float_value("actuation.turntable_effort_limit")

    @property
    def turntable_velocity_limit(self) -> float:
        return self.float_value("actuation.turntable_velocity_limit")

    @property
    def turntable_damping(self) -> float:
        return self.float_value("actuation.turntable_damping")

    # friction
    @property
    def drive_wheel_friction(self) -> float:
        return self.float_value("friction.drive_wheel_mu1")

    @property
    def caster_friction(self) -> float:
        return self.float_value("friction.caster_mu1")

    @property
    def base_shell_friction(self) -> float:
        return self.float_value("friction.base_shell_mu")

    @property
    def ground_material_friction(self) -> float:
        return self.float_value("friction.ground_material_mu")

    @property
    def friction_combine_mode(self) -> str:
        return str(self.value("friction.friction_combine_mode"))

    # inertial
    @property
    def base_link_mass(self) -> float:
        return self.float_value("inertial.base_link_mass")

    @property
    def base_roll_link_mass(self) -> float:
        return self.float_value("inertial.base_roll_link_mass")

    @property
    def drive_wheel_mass(self) -> float:
        return self.float_value("inertial.drive_wheel_mass")

    @property
    def total_mass(self) -> float:
        return self.float_value("inertial.total_mass")

    # command semantics
    @property
    def drive_wheel_command_interface(self) -> str:
        return str(self.value("control_interface.drive_wheel_command_interface"))

    @property
    def turntable_command_interface(self) -> str:
        return str(self.value("control_interface.turntable_command_interface"))

    # derived
    @property
    def max_forward_speed(self) -> float:
        return self.float_value("derived.max_forward_speed")

    @property
    def max_wheel_traction_force(self) -> float:
        return self.float_value("derived.max_wheel_traction_force")

    @property
    def max_yaw_rate_counter_rotation(self) -> float:
        return self.float_value("derived.max_yaw_rate_counter_rotation")

    @property
    def max_yaw_rate_turntable(self) -> float:
        return self.float_value("derived.max_yaw_rate_turntable")

    # controller -- every one of these is an assumption; `is_assumed` says so.
    @property
    def max_angular_velocity(self) -> float:
        return self.float_value("controller.max_angular_velocity")

    @property
    def command_acceleration_limit_linear(self) -> float:
        return self.float_value("controller.command_acceleration_limit_linear")

    @property
    def command_acceleration_limit_angular(self) -> float:
        return self.float_value("controller.command_acceleration_limit_angular")

    @property
    def turntable_servo_lag(self) -> float:
        return self.float_value("controller.turntable_servo_lag")

    @property
    def command_rate_hz(self) -> float:
        return self.float_value("controller.command_rate_hz")

    @property
    def command_latency(self) -> float:
        return self.float_value("controller.command_latency")

    @property
    def spin_in_place_allocation(self) -> str:
        return str(self.value("controller.spin_in_place_allocation"))

    def __repr__(self) -> str:
        return (
            f"BaseSpec(path={self._path!r}, sections={len(self._sections)}, "
            f"fields={len(self.fields())}, assumptions={len(self.assumptions())})"
        )


@functools.lru_cache(maxsize=None)
def base_spec(path: str | None = None) -> BaseSpec:
    """The datasheet, loaded once per path and cached.

    Cached because config modules ask for it repeatedly at import time and the file does not
    change under a running process. Pass an explicit ``path`` for tests.
    """
    return BaseSpec.from_yaml(path or default_spec_path())
