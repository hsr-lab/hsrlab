# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The single source of truth for the PickPlace policy observation vector.

WHY THIS MODULE EXISTS
----------------------
The 29-D fixed-base policy observation is currently declared **three times**:

1. Executably, in ``tasks/manager_based/pickplace/pickplace_env_cfg.py``
   (``ObservationsCfg.PolicyCfg``). This is what training actually consumed.
2. Hand-copied, as ``OBS_TERMS`` in internal file validate_mobile_pickplace_modular.py (not released),
   because that script drives a fixed-base policy from a *mobile* environment and so
   cannot reuse the config's own observation manager.
3. As a *different abstraction* in ``sim2real/interface.py`` (``HSRObservation``), which
   is a structured per-field dataclass with no mapping onto the flat vector at all.

None of the three is authoritative. The de facto contract is **the checkpoint's first
linear layer**: a frozen policy consumes exactly ``actor_state_dict["mlp.0.weight"].shape[1]``
numbers in exactly the order the training config concatenated its terms, and no amount of
documentation elsewhere changes that. Everything in this module is therefore written to be
*checked against* that width rather than trusted on its own; see :func:`layout_for`.

This module is deliberately:

* **dependency-free** -- no ROS, no torch, no numpy, no Isaac Lab. It must import on the
  robot (which has no Isaac Lab) and in a bare test process (which has no ROS).
* **side-effect-free** -- nothing executes on import beyond the self-consistency asserts
  at the bottom, which only read this module's own constants.
* **ordered**. Term *order* is the whole content of the contract. A 29-D vector with the
  right terms in the wrong order is the failure mode that produces a policy which runs
  smoothly to the wrong place.

The intent recorded in the approved plan (Phase 5, item 3) is that the simulation config
imports *from here* rather than the reverse. That direction of dependency is not wired up
yet -- ``pickplace_env_cfg.py`` is outside this change -- so for now
:mod:`hsrlab.sim2real.tests.test_obs_layout` pins the two against each other by value.

STATUS: the layout numbers below are verified against the sim config and the validator.
The *hardware sources* annotated on each term are a design statement and are **untested
against the real robot** -- see :attr:`ObsTerm.hardware_source` and
:func:`unavailable_terms`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

__all__ = [
    "ARM_CHAIN_JOINTS",
    "ARM_HOME_POSITION",
    "FULL_OBS_DIM",
    "OBS_LAYOUTS",
    "ObsTerm",
    "PICK_ONLY_OBS_DIM",
    "TARGET_TERM_NAMES",
    "assemble",
    "layout_for",
    "slice_of",
    "term_of",
    "term_names",
    "unavailable_terms",
    "width_of",
]


# ---------------------------------------------------------------------------
# Joint ordering and the reference pose the observation is relative to
# ---------------------------------------------------------------------------

ARM_CHAIN_JOINTS: tuple[str, ...] = (
    "arm_lift_joint",
    "arm_flex_joint",
    "arm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
)
"""The five arm-chain joints, in the order the policy's ``joint_pos``/``joint_vel`` use.

This is ``H.ARM_CHAIN_JOINTS`` (``robots/hsr.py:57`` = ``ARM_JOINTS + WRIST_JOINTS``) and
it is also ``HSRRobotSpec.arm_joints`` (``sim2real/interface.py:40-43``). Restated here
rather than imported because ``robots/hsr.py`` imports Isaac Lab, which does not exist on
the robot. internal file test_obs_layout.py (not released) asserts the equality against ``interface.py``,
which is importable without a simulator.

The sim resolves this order through ``SceneEntityCfg("robot", joint_names=...,
preserve_order=...)``; on hardware it must be resolved by *name* out of
``/joint_states``, which publishes its own order (13 joints, see
`the lab hardware record` §11.2) and must never be indexed positionally.
"""

ARM_HOME_POSITION: tuple[float, ...] = (0.0, -0.05, 0.0, 0.0, 0.0)
"""Default arm-chain position, in :data:`ARM_CHAIN_JOINTS` order. Units: m, rad.

Needed because the observation terms are the ``_rel`` variants: Isaac Lab's
``mdp.joint_pos_rel`` returns ``joint_pos - default_joint_pos``, where the default is the
articulation's init state -- ``H.HOME_JOINT_POS`` (``robots/hsr.py:281-303``). Only
``arm_flex_joint`` is non-zero there (-0.05 rad), so a hardware bridge that forgets this
offset is wrong by 0.05 rad on exactly one input and will look almost right.

``joint_vel_rel`` subtracts the default *velocity*, which is zero for every joint, so no
velocity offset is needed.
"""


# ---------------------------------------------------------------------------
# The terms
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObsTerm:
    """One contiguous block of the flat policy observation vector."""

    name: str
    """Term name, matching the attribute name in ``ObservationsCfg.PolicyCfg``."""

    width: int
    """Number of scalars this term contributes."""

    sim_source: str
    """The ``hsrlab.mdp`` function the training config used, for traceability."""

    hardware_source: str | None
    """How the real robot can produce this term, or ``None`` if it cannot (yet).

    ``None`` is a hard statement, not a TODO marker: :func:`unavailable_terms` reports
    these and :mod:`hsrlab.sim2real.hardware_bridge` refuses to fabricate them. A zero
    silently substituted for a missing object position is a policy driving to the origin
    of its own base frame, which looks like plausible motion.
    """

    units: str
    """Units and frame, spelled out. The unit mistakes are the ones that reach hardware."""


_FULL_TERMS: tuple[ObsTerm, ...] = (
    ObsTerm(
        name="joint_pos",
        width=5,
        sim_source="mdp.joint_pos_rel(asset_cfg=SceneEntityCfg('robot', joint_names=H.ARM_CHAIN_JOINTS))",
        hardware_source="/joint_states position, resolved by name, minus ARM_HOME_POSITION",
        units="m (arm_lift) and rad, relative to ARM_HOME_POSITION",
    ),
    ObsTerm(
        name="joint_vel",
        width=5,
        sim_source="mdp.joint_vel_rel(asset_cfg=SceneEntityCfg('robot', joint_names=H.ARM_CHAIN_JOINTS))",
        hardware_source="/joint_states velocity, resolved by name (default velocity is zero)",
        units="m/s (arm_lift) and rad/s",
    ),
    ObsTerm(
        name="object_position",
        width=3,
        sim_source="mdp.object_position_b  ->  mobile.object_position_base",
        hardware_source=None,  # see the lab hardware record 11.1
        units="m; x,y in base_link, z as HEIGHT ABOVE THE FLOOR (mobile._to_base takes z from the world)",
    ),
    ObsTerm(
        name="object_ee_offset",
        width=3,
        sim_source="mdp.object_ee_offset  ->  mobile.object_ee_offset_base",
        hardware_source=None,  # depends on object_position
        units="m; (object - palm), rotated into base-frame axes. Sign: FROM the palm TO the object",
    ),
    ObsTerm(
        name="fingertip_span",
        width=1,
        sim_source="mdp.fingertip_span (frame-independent)",
        hardware_source="/gripper_controller/fingertip_distance, UNCALIBRATED on HSR-C -- see below",
        units="m, distance between the two finger pads",
    ),
    ObsTerm(
        name="target_position",
        width=3,
        sim_source="mdp.target_position_b  ->  mobile.target_position_base",
        hardware_source=None,  # task specification + localisation; neither is wired up
        units="m; x,y in base_link, z as height above the floor",
    ),
    ObsTerm(
        name="object_target_offset",
        width=3,
        sim_source="mdp.object_target_offset  ->  mobile._vec_to_base(target_w - object_w)",
        hardware_source=None,  # depends on object_position and target_position
        units="m; (target - object), rotated into base-frame axes. Sign: FROM the object TO the target",
    ),
    ObsTerm(
        name="actions",
        width=6,
        sim_source="mdp.last_action  (5 arm + 1 gripper, the policy's own previous output)",
        hardware_source="the bridge's own previous policy output; zeros before the first step",
        units="dimensionless, nominally [-1, 1] (76.6 % of raw arm actions fall outside it; see "
        "pickplace_env_cfg.py's EMA arm notes)",
    ),
)
"""The 29-D fixed-base policy group, term by term, in concatenation order.

Order and widths taken from ``ObservationsCfg.PolicyCfg``
(``pickplace_env_cfg.py:129-154``), which declares the terms in exactly this sequence and
sets ``concatenate_terms = True``. Cross-checked against ``OBS_TERMS`` in
internal file validate_mobile_pickplace_modular.py (not released):215-216``, which is the assembly that has
actually been run against the frozen checkpoints.

``fingertip_span`` is the one term whose hardware source exists but whose *scale does
not*: ``/gripper_controller/fingertip_distance`` reads -56.33 mm holding a 35 mm cube and
-70.26 mm bottomed out empty (`the lab hardware record` §10.2), i.e. it is not a physical
gap once the fingers contact, and the sim's span range is 0.0632-0.1432 m
(``robots/hsr.py:245-246``, measured in simulation on HSR-B geometry). §10.3 records this
explicitly: *"grasp_min_span has no calibrated meaning on this robot yet"*, and calibrating
it needs the 5 cm task cube. The bridge therefore requires an explicit calibration and
will not guess one.
"""

TARGET_TERM_NAMES: tuple[str, ...] = ("target_position", "object_target_offset")
"""The two terms the 23-D pick-only layout drops. See :data:`PICK_ONLY_OBS_DIM`."""

_PICK_ONLY_TERMS: tuple[ObsTerm, ...] = tuple(t for t in _FULL_TERMS if t.name not in TARGET_TERM_NAMES)
"""Derived from :data:`_FULL_TERMS` by filtering, never restated.

This follows ``validate_mobile_pickplace_modular.py:234-236``, which does the same and
says why: *"Derived from OBS_TERMS rather than restated, so the two layouts cannot drift
apart."* Writing the 23-D list out by hand would reintroduce exactly the duplication this
module exists to remove.
"""


def width_of(terms: Iterable[ObsTerm]) -> int:
    """Total width of a term sequence."""
    return sum(t.width for t in terms)


FULL_OBS_DIM: int = width_of(_FULL_TERMS)
"""29. Width of ``HSR-PickPlace-v0``'s policy observation group.

    joint_pos            5
    joint_vel            5
    object_position      3
    object_ee_offset     3
    fingertip_span       1
    target_position      3
    object_target_offset 3
    actions              6
                        ---
                         29
"""

PICK_ONLY_OBS_DIM: int = width_of(_PICK_ONLY_TERMS)
"""23. Width of ``HSR-PickPlace-PickOnly-v0``'s ACTOR group.

The 29-D layout with :data:`TARGET_TERM_NAMES` removed. The critic keeps both terms, so it
is unchanged at 56-D.

This layout exists because of what gate G7 measured: the 29-D policy failed on a mobile
composition not on its reach but on those six numbers -- a mobile target sits 0.4-1.0 m
away where the policy only ever trained on 7-15 cm, at mean |z| 4.49 against its own
normaliser. Retraining with them removed grasps identically while ``placed`` collapses
exactly as pre-registered, so the conditioning was accidental. See
an internal record and ``validate_mobile_pickplace_modular.py:219-232``.
"""

OBS_LAYOUTS: dict[int, tuple[ObsTerm, ...]] = {
    FULL_OBS_DIM: _FULL_TERMS,
    PICK_ONLY_OBS_DIM: _PICK_ONLY_TERMS,
}
"""Observation width -> layout.

Keyed by *dimension* on purpose. The caller does not declare which layout it has; the
checkpoint's first linear layer does, and that width is the lookup key. This mirrors
``validate_mobile_pickplace_modular.py:293``, which is the only observation assembly in
this repository that has been run against the frozen checkpoints -- and the reason the
modular pipeline is trustworthy is that a checkpoint which is neither 29-D nor 23-D is
*rejected* rather than fed a vector of the wrong shape.
"""

_LAYOUT_LABELS: dict[int, str] = {FULL_OBS_DIM: "fixed-base", PICK_ONLY_OBS_DIM: "pick-only"}


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def layout_for(dim: int) -> tuple[ObsTerm, ...]:
    """The layout a policy of observation width ``dim`` consumes.

    Args:
        dim: Observation width, which should come from the policy's own first linear
            layer and not from a command-line flag.

    Returns:
        The terms, in concatenation order.

    Raises:
        ValueError: ``dim`` is not a layout this module can assemble. The message names
            the known layouts, because the two things this failure actually means are
            "that is not a PickPlace policy" and "a PickPlace observation group changed
            and this module is stale", and the reader needs to be able to tell which.
    """
    terms = OBS_LAYOUTS.get(int(dim))
    if terms is None:
        known = ", ".join(f"{w}-D ({_LAYOUT_LABELS[w]})" for w in sorted(OBS_LAYOUTS))
        raise ValueError(
            f"A policy expecting a {dim}-D observation is not a layout this module can assemble. "
            f"Known layouts: {known}. Either the checkpoint is not a PickPlace policy, or a PickPlace "
            f"observation group has changed and hsrlab/sim2real/obs_layout.py is stale."
        )
    return terms


def term_names(dim: int) -> tuple[str, ...]:
    """Term names, in order, for the layout of width ``dim``."""
    return tuple(t.name for t in layout_for(dim))


def slice_of(name: str, dim: int = FULL_OBS_DIM) -> slice:
    """The slice of a ``dim``-wide observation vector occupied by term ``name``.

    Raises:
        KeyError: the term is absent from that layout. A 23-D pick-only observation has no
            ``target_position``, and silently returning an empty slice would let a caller
            read six numbers belonging to ``actions`` and call them a target.
    """
    at = 0
    for term in layout_for(dim):
        if term.name == name:
            return slice(at, at + term.width)
        at += term.width
    raise KeyError(
        f"{name!r} is not a term of the {dim}-D layout, whose terms are {term_names(dim)}."
    )


def term_of(index: int, dim: int = FULL_OBS_DIM) -> str:
    """Name the scalar at ``index``, as ``"term[offset]"``.

    For diagnostics -- in particular the per-dimension z-score report against a
    checkpoint's observation normaliser, which is the instrument that diagnosed G7.

    ``dim`` is not optional in spirit even though it has a default: a 23-D pick-only
    policy has no target terms, so naming an index off the 29-D table would attribute
    every z-score past index 16 to the wrong term, and a mislabelled axis on that report
    is worse than no report. The default exists only so the common case reads cleanly.

    Raises:
        IndexError: ``index`` is outside the layout.
    """
    terms = layout_for(dim)
    if not 0 <= index < dim:
        raise IndexError(f"index {index} is outside the {dim}-D layout.")
    at = 0
    for term in terms:
        if index < at + term.width:
            return f"{term.name}[{index - at}]"
        at += term.width
    raise AssertionError("unreachable: widths sum to dim")  # pragma: no cover


def unavailable_terms(dim: int = FULL_OBS_DIM) -> tuple[str, ...]:
    """Terms of this layout that no real-robot topic can currently produce.

    As of 2026-10-09 this is the scene block: the head camera gives no object estimate and
    the hand camera published no ``camera_info`` at all, so its intrinsics and mount pose
    are unknown (`the lab hardware record` §11.1). The placement target is a task
    specification plus localisation, and neither is wired up.

    Returns:
        Term names, in layout order. An empty tuple would mean the bridge can assemble a
        full observation from topics alone, which is not true today for either layout.
    """
    return tuple(t.name for t in layout_for(dim) if t.hardware_source is None)


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def assemble(parts: Mapping[str, Sequence[float] | float], dim: int) -> list[float]:
    """Concatenate named term values into a flat ``dim``-wide observation.

    This is the hardware-side counterpart of ``PolicyArm.observation()``
    (``validate_mobile_pickplace_modular.py:377-417``) and deliberately reproduces its
    contract: the caller supplies a mapping from term name to value, the *order* comes
    from the layout rather than from the mapping, and a width mismatch is a hard failure
    that names what was supplied against what was expected.

    Args:
        parts: Term name -> value. A scalar is accepted for a width-1 term. Any sequence
            works, including a numpy array, since only ``len`` and iteration are used --
            this module must not import numpy.
        dim: Target width, from the policy's own first linear layer.

    Returns:
        ``dim`` floats, in layout order.

    Raises:
        ValueError: ``dim`` is unknown, a term is missing, a term has the wrong width, or
            an extra term was supplied. Extra terms are an error rather than ignored: a
            caller that hands over ``target_position`` to a 23-D pick-only policy has
            misunderstood which policy it loaded, and dropping the value silently is how
            that misunderstanding survives to the robot.
    """
    terms = layout_for(dim)
    expected = {t.name for t in terms}
    supplied = set(parts)
    if missing := expected - supplied:
        raise ValueError(
            f"Cannot assemble a {dim}-D observation: no value for {sorted(missing)}. "
            f"The layout is [{', '.join(f'{t.name} {t.width}' for t in terms)}]."
        )
    if extra := supplied - expected:
        raise ValueError(
            f"Cannot assemble a {dim}-D observation: {sorted(extra)} is not part of this layout "
            f"({term_names(dim)}). A {dim}-D policy does not consume it, so supplying it means the "
            f"wrong layout was assumed somewhere upstream."
        )

    out: list[float] = []
    for term in terms:
        value = parts[term.name]
        block = [float(value)] if isinstance(value, (int, float)) else [float(v) for v in value]
        if len(block) != term.width:
            got = ", ".join(
                f"{t.name} {1 if isinstance(parts[t.name], (int, float)) else len(parts[t.name])}"
                for t in terms
            )
            want = ", ".join(f"{t.name} {t.width}" for t in terms)
            raise ValueError(
                f"Term {term.name!r} is {len(block)} wide, but the {dim}-D layout expects {term.width}. "
                f"Supplied [{got}]; the expected layout is [{want}] = {width_of(terms)}."
            )
        out.extend(block)

    if len(out) != dim:  # pragma: no cover - unreachable given the per-term check above
        raise ValueError(f"Assembled {len(out)}-D, expected {dim}-D.")
    return out


# ---------------------------------------------------------------------------
# Self-consistency. Reads only this module's own constants; no side effects.
# ---------------------------------------------------------------------------

assert FULL_OBS_DIM == 29, FULL_OBS_DIM
assert PICK_ONLY_OBS_DIM == 23, PICK_ONLY_OBS_DIM
assert len(ARM_HOME_POSITION) == len(ARM_CHAIN_JOINTS) == 5
assert len({t.name for t in _FULL_TERMS}) == len(_FULL_TERMS), "duplicate term name"
assert all(t.name in {x.name for x in _FULL_TERMS} for t in _PICK_ONLY_TERMS)
