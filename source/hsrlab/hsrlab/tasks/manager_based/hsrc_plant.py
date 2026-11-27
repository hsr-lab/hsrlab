# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Repoint any HSR-B task config at the HSR-C (``hsrc1s``) plant.

Shared by every task's ``hsrc_variants`` module. One implementation, because the swap is the
same swap each time and four copies of it would be four chances to drift -- the reason
:func:`hsrlab.robots.hsr_c._body_rel_paths` derives its 20-link chain instead of retyping it.

What the swap is
----------------
Three things change, and nothing else:

1. ``scene.robot`` spawns the ``hsrc1s`` USD.
2. Every HSR-B wrist body name in the config becomes HSR-C's surviving one.
3. The end-effector offset becomes HSR-C's palm offset.

Everything else -- rewards, terminations, observations, actions, events, curricula, episode
timing, the scene's objects -- is left exactly as the parent built it. That is a **result**, not
an economy: the two robots share every joint name, so the observation and action layouts are
identical and a frozen HSR-B checkpoint runs here with no adapter (`the lab hardware record`,
N22). Had that not held, the robot-swap gap measurement would have needed a policy conversion and
would no longer be measuring only the robot.

Why it edits in place instead of rebuilding
-------------------------------------------
``env_cfg.scene.robot = C.hsr_c_articulation_cfg(...)`` looks equivalent and is not: it discards
whatever the parent configured on the articulation and silently reinstates HSR-B's defaults.
PickPlace already has to re-apply :data:`pickplace_env_cfg.BASE_HOLD_STIFFNESS` by hand for that
reason, and ``HSRPickPlaceEMAVelLimitEnvCfg`` sets ``actuators["arm"].velocity_limit_sim`` the
same way -- a rebuild would drop it without a word, and the HSR-C arm would run at a speed
ceiling the config says it does not have.

So the robot is repointed by setting ``spawn.usd_path``. That is exactly what
:func:`hsrlab.robots.hsr_c.hsr_c_articulation_cfg` does differently from HSR-B's -- it passes
``default_usd_path(robot="hsrc1s")`` into the same builder and changes nothing else -- so the
result is the same articulation with none of the loss. :func:`assert_only_asset_differs` checks
that claim against the two builders rather than trusting this paragraph.

The wrist body
--------------
Fixed-joint merging removes ``wrist_roll_link`` on HSR-C, so an HSR-B prim path resolves to
nothing. A ``FrameTransformer`` built from one fails at startup rather than silently, which is
the good outcome, but it does mean the rewrite is mandatory. ``wrist_roll_JOINT`` exists on both
robots and is left alone: the rewritten token is the full ``wrist_roll_link``, which is not a
prefix of it.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from ...assets.hsr_usd import default_usd_path
from ...robots import hsr as _b
from ...robots import hsr_c as _c

#: The body HSR-B hangs the end-effector off, and the one HSR-C keeps in its place.
B_WRIST_BODY = _b.EE_PARENT_BODY
C_WRIST_BODY = _c.EE_PARENT_BODY

assert B_WRIST_BODY != C_WRIST_BODY, "the wrist swap is the whole point; these must differ"
assert C_WRIST_BODY not in B_WRIST_BODY, "the rewrite must not be able to apply twice"


@dataclasses.dataclass
class SwapReport:
    """What :func:`use_hsrc1s` actually changed. Returned so a caller can assert on it."""

    usd_path: str
    """The ``hsrc1s`` asset the robot now spawns."""

    wrist_rewrites: list[str] = dataclasses.field(default_factory=list)
    """Dotted paths of every string field whose HSR-B wrist body was rewritten."""

    ee_offsets: list[str] = dataclasses.field(default_factory=list)
    """Dotted paths of every end-effector offset moved to HSR-C's palm."""


def assert_only_asset_differs() -> None:
    """Check that HSR-C's articulation builder differs from HSR-B's in the asset alone.

    This module repoints the robot by writing ``spawn.usd_path``, which is correct only while
    that sentence is true. It is cheap to verify and expensive to assume, so it is verified:
    build both configs, swap the one field, and require the rest to match.
    """
    b = _b.hsr_articulation_cfg()
    c = _c.hsr_c_articulation_cfg()
    b.spawn.usd_path = c.spawn.usd_path
    if b.to_dict() != c.to_dict():
        raise AssertionError(
            "hsr_c_articulation_cfg no longer differs from hsr_articulation_cfg by the USD path "
            "alone, so repointing `spawn.usd_path` no longer produces the HSR-C articulation. "
            "Whatever else it now changes has to be applied here too."
        )


def carry_over_actuators(previous, rebuilt) -> None:
    """Move ``previous``'s actuator configs onto ``rebuilt``, in place.

    For the cases a rebuild is genuinely unavoidable -- binding surface friction needs the spawn
    hook, and the parent may have chosen the plain ``UsdFileCfg`` that has no field for it. A
    rebuild reinstates ``hsr.py``'s actuator defaults and so silently drops whatever the config
    chain had set, which is how every HSR-C `FullyDeployable` variant came to run with no
    ``velocity_limit_sim`` while the HSR-B arm it is compared against declares one, and why the
    base-hold stiffness had to be re-applied by hand at every rebuild site.

    Requires the two to carry the same actuator GROUPS -- the groups come from one factory, so a
    mismatch means the rebuild went through a different robot and the carry-over would be
    comparing actuators across plants.
    """
    if set(previous.actuators) != set(rebuilt.actuators):
        raise AssertionError(
            f"actuator groups differ: {sorted(previous.actuators)} vs "
            f"{sorted(rebuilt.actuators)}. The rebuild did not go through the same factory, so "
            "carrying the configs over would mix two plants."
        )
    rebuilt.actuators = previous.actuators


def _walk(obj: Any, path: str, out: list[str], seen: set[int]) -> None:
    """Rewrite ``B_WRIST_BODY`` out of every string reachable from ``obj``, in place.

    A whole-config sweep rather than a list of known fields, because the fields that carry a body
    name are spread over sensors, commands, rewards and terminations and a missed one is silent on
    HSR-B and fatal on HSR-C. ``seen`` guards against the shared sub-configs Isaac Lab's configs
    are full of, so a field is never rewritten twice.
    """
    if id(obj) in seen:
        return
    seen.add(id(obj))

    if isinstance(obj, dict):
        for key, value in list(obj.items()):
            if isinstance(value, str):
                if B_WRIST_BODY in value:
                    obj[key] = value.replace(B_WRIST_BODY, C_WRIST_BODY)
                    out.append(f"{path}[{key!r}]")
            else:
                _walk(value, f"{path}[{key!r}]", out, seen)
        return

    if isinstance(obj, (list, tuple)):
        if isinstance(obj, tuple):
            # A tuple of strings cannot be rewritten in place, and the ones that carry body names
            # (`body_names`, `prim_path_expr`) are lists in every config here. Flag rather than
            # silently skip: a tuple that holds the wrist body is a case this needs to grow.
            if any(isinstance(v, str) and B_WRIST_BODY in v for v in obj):
                raise TypeError(
                    f"{path} is a tuple containing {B_WRIST_BODY!r}; tuples are immutable so this "
                    "sweep cannot rewrite it. Make the field a list, or handle it explicitly."
                )
            for i, value in enumerate(obj):
                _walk(value, f"{path}[{i}]", out, seen)
            return
        for i, value in enumerate(list(obj)):
            if isinstance(value, str):
                if B_WRIST_BODY in value:
                    obj[i] = value.replace(B_WRIST_BODY, C_WRIST_BODY)
                    out.append(f"{path}[{i}]")
            else:
                _walk(value, f"{path}[{i}]", out, seen)
        return

    # Only `configclass` objects from here on. `configclass` is `dataclasses.dataclass`, so this
    # is a precise test, and it keeps the sweep inside the config tree: a field holding a module
    # or a reward function would otherwise expose its `__dict__` to rewriting.
    if isinstance(obj, type) or not dataclasses.is_dataclass(obj):
        return
    for name, value in list(vars(obj).items()):
        if name.startswith("__"):
            continue
        child = f"{path}.{name}"
        if isinstance(value, str):
            if B_WRIST_BODY in value:
                setattr(obj, name, value.replace(B_WRIST_BODY, C_WRIST_BODY))
                out.append(child)
        else:
            _walk(value, child, out, seen)


def rewrite_wrist_body(env_cfg) -> list[str]:
    """Replace HSR-B's wrist body with HSR-C's everywhere in ``env_cfg``. Returns what changed."""
    out: list[str] = []
    _walk(env_cfg, "cfg", out, set())
    return out


def move_ee_offsets_to_hsrc(env_cfg) -> list[str]:
    """Move every end-effector offset from HSR-B's palm to HSR-C's.

    Applied only where the offset is *exactly* HSR-B's committed ``EE_OFFSET_POS``, so a config
    that deliberately uses some other offset is left alone rather than quietly overwritten.
    HSR-C's palm sits 14.5 mm further out along the wrist axis and 12 mm less forward; an
    end-effector observation left on HSR-B's offset would be reporting a point 19 mm from where
    the hand is, against a 50 mm success threshold.
    """
    moved: list[str] = []
    frame = getattr(env_cfg.scene, "ee_frame", None)
    for i, target in enumerate(getattr(frame, "target_frames", None) or ()):
        offset = getattr(target, "offset", None)
        if offset is None or tuple(offset.pos) != tuple(_b.EE_OFFSET_POS):
            continue
        offset.pos = _c.EE_OFFSET_POS
        offset.rot = _c.EE_OFFSET_ROT
        moved.append(f"cfg.scene.ee_frame.target_frames[{i}].offset")
    return moved


def use_hsrc1s(env_cfg) -> SwapReport:
    """Repoint an HSR-B task config at the HSR-C plant, in place.

    Call from ``__post_init__`` *after* ``super().__post_init__()``, so the parent has finished
    building the scene and this overwrites rather than races it.

    Raises if the config has no ``scene.robot`` yet, or if it declares an ``ee_frame`` that this
    could not repoint -- both of which mean the swap is incomplete, and an incomplete swap on
    HSR-C is worse than none because the failure surfaces as a wrong number rather than a crash.
    """
    assert_only_asset_differs()

    robot = getattr(env_cfg.scene, "robot", None)
    spawn = getattr(robot, "spawn", None)
    if spawn is None or not getattr(spawn, "usd_path", None):
        raise AttributeError(
            "scene.robot has no spawned asset to repoint. use_hsrc1s() runs after the parent's "
            "__post_init__, which is what assigns it."
        )
    usd_path = default_usd_path(robot=_c.ROBOT)
    spawn.usd_path = usd_path

    report = SwapReport(usd_path=usd_path)
    report.wrist_rewrites = rewrite_wrist_body(env_cfg)
    report.ee_offsets = move_ee_offsets_to_hsrc(env_cfg)

    if getattr(env_cfg.scene, "ee_frame", None) is not None and not report.ee_offsets:
        raise AssertionError(
            "the config declares an ee_frame but no end-effector offset matched HSR-B's "
            f"{_b.EE_OFFSET_POS}, so none was moved to HSR-C's {_c.EE_OFFSET_POS}. Either the "
            "parent changed its offset -- in which case the HSR-C value has to be derived for it "
            "too -- or this ran twice."
        )
    return report


#: HSR-C-v2's asset key (N44; :mod:`hsrlab.assets.hsrc_v2`). ``use_hsrc1s`` stays HSR-C-v1.
HSRC_V2 = "hsrc_v2"


def use_hsrc_v2(env_cfg) -> SwapReport:
    """Repoint an HSR-B task config at HSR-C-v2, in place.

    Exactly :func:`use_hsrc1s` -- same wrist body, same palm offset, same drives, because v2's
    geometry and joints are v1's -- with only the asset path moved to the corrected-inertial
    build. Anything that differs between a v1 and a v2 config is therefore the hand's inertials.
    """
    report = use_hsrc1s(env_cfg)
    env_cfg.scene.robot.spawn.usd_path = default_usd_path(robot=HSRC_V2)
    report.usd_path = env_cfg.scene.robot.spawn.usd_path
    return report


# --------------------------------------------------------------------------------------------
# B2c: the joint window as a separate factor
# --------------------------------------------------------------------------------------------

#: The only two joint windows that differ between the plants (diffed over every revolute and
#: prismatic joint of the two patched URDFs, 2026-10-30; ``tests/test_hsrc_variants.py`` re-checks
#: it against the URDFs whenever both are built). HSR-C's is a strict subset of HSR-B's.
ARM_WINDOW_B = {"arm_roll_joint": (-2.09, 3.84), "wrist_flex_joint": (-1.92, 1.22)}
ARM_WINDOW_C = {"arm_roll_joint": (-1.92, 3.67), "wrist_flex_joint": (-1.75, 1.22)}

#: The name the override event is registered under, so a test can find it and a second call can refuse.
ARM_WINDOW_EVENT = "b2c_arm_window"


def use_arm_window(env_cfg, window: dict[str, tuple[float, float]]) -> None:
    """Run ``env_cfg``'s robot under ``window`` instead of its own joint limits, from startup.

    The arm action is ``JointPositionToLimitsAction(rescale_to_limits=True)``, which maps an action
    onto whatever ``soft_joint_pos_limits`` holds at that step. So a plant swap changes two things
    at once -- the links, and the action-to-pose map through the window -- and B2a's Grasp loss is
    their sum. Overriding only the window separates them without a third asset: HSR-B links under
    HSR-C's window, and HSR-C links under HSR-B's. Observations are ``joint_pos_rel`` against a
    default of 0 on both joints, inside both windows, so the observation side is untouched.

    Evaluation only. An HSR-C robot running HSR-B's window is not a robot that exists.
    """
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    from ... import mdp

    if getattr(env_cfg.events, ARM_WINDOW_EVENT, None) is not None:
        raise AssertionError(f"{ARM_WINDOW_EVENT} is already set; use_arm_window() ran twice")
    setattr(env_cfg.events, ARM_WINDOW_EVENT, EventTermCfg(
        func=mdp.set_joint_position_limits,
        mode="startup",
        params={"limits": dict(window), "asset_cfg": SceneEntityCfg("robot")},
    ))


# --------------------------------------------------------------------------------------------
# B2d: body and hand as separate factors (evaluation instruments, never plants)
# --------------------------------------------------------------------------------------------

#: asset key -> (body, hand). Built by internal file build_hybrid_hsr.py (not released) from the two patched URDFs.
HYBRIDS = {
    "hyb_bbody_chand": ("B", "C"),
    "hyb_cbody_bhand": ("C", "B"),
    "hyb_c_bhandinertia": ("C", "C"),  # HSR-C geometry, HSR-B hand inertials
}


def use_hybrid(env_cfg, asset: str) -> SwapReport:
    """Repoint an HSR-B task config at a B2d hybrid asset, in place.

    The wrist body follows the BODY (it is the body's chain that fixed-joint merging collapses), and
    the end-effector offset follows the HAND (it is ``hand_palm_joint``'s origin, which travels
    with the hand subtree). Everything else is left as the parent built it, exactly as
    :func:`use_hsrc1s` does.
    """
    body, hand = HYBRIDS[asset]
    robot = getattr(env_cfg.scene, "robot", None)
    spawn = getattr(robot, "spawn", None)
    if spawn is None or not getattr(spawn, "usd_path", None):
        raise AttributeError("scene.robot has no spawned asset to repoint; call after the parent's __post_init__")
    if str(spawn.usd_path) != default_usd_path():
        raise AssertionError(f"use_hybrid() expects an HSR-B parent, found {spawn.usd_path}")
    spawn.usd_path = default_usd_path(robot=asset)
    report = SwapReport(usd_path=spawn.usd_path)
    if body == "C":
        report.wrist_rewrites = rewrite_wrist_body(env_cfg)
    if hand == "C":
        report.ee_offsets = move_ee_offsets_to_hsrc(env_cfg)
        if getattr(env_cfg.scene, "ee_frame", None) is not None and not report.ee_offsets:
            raise AssertionError("no end-effector offset matched HSR-B's, so none was moved to HSR-C's")
    return report


__all__ = [
    "HYBRIDS",
    "HSRC_V2",
    "ARM_WINDOW_B",
    "ARM_WINDOW_C",
    "ARM_WINDOW_EVENT",
    "B_WRIST_BODY",
    "carry_over_actuators",
    "C_WRIST_BODY",
    "SwapReport",
    "assert_only_asset_differs",
    "move_ee_offsets_to_hsrc",
    "rewrite_wrist_body",
    "use_arm_window",
    "use_hsrc1s",
    "use_hsrc_v2",
    "use_hybrid",
]
