# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Convert the patched HSR URDF into a USD that Isaac Lab can spawn.

This is deliberately thin. Isaac Lab's :class:`~isaaclab.sim.converters.UrdfConverter`
already wraps Isaac Sim's importer and handles fixed-joint merging, fix-base
insertion, joint-drive configuration and link density -- all the things the
predecessor ``hsr_sim`` project had to hand-roll with ``pxr`` surgery after the
fact. Everything HSRLab needs beyond stock behaviour is expressed upstream, in
:mod:`hsrlab.assets.urdf_patch`, where it is plain reviewable XML.

Importing this module requires a running ``SimulationApp`` (the converter
enables a Kit extension), so it must not be imported at package import time.
"""

from __future__ import annotations

import os

from .urdf_patch import PLANAR_JOINTS, urdf_fingerprint

# Directory holding every generated artifact (patched URDF + converted USD).
# Gitignored: these embed or reference the CC BY-NC-ND meshes.
GENERATED_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsr", "generated")

PATCHED_URDF_NAME = "hsrb4s_hsrlab.urdf"

# ----------------------------------------------------------------------------
# Import-time joint drive gains.
#
# These are NOT the gains the policy runs with. `hsrlab.robots.hsr.HSR_CFG`
# declares `ImplicitActuatorCfg` groups, and Isaac Lab writes those to PhysX on
# every `Articulation` initialization, overriding whatever the USD carries. The
# values here only decide how the asset behaves if someone opens it in Isaac Sim
# directly, so they are deliberately bland and conservative.
#
# Worth knowing: the Isaac Sim URDF importer authors NO drive stiffness at all
# on its own (only damping, from <dynamics>, and maxForce from <limit effort>).
# `hsr_sim` had to patch stiffness onto every joint by hand post-import;
# `UrdfConverterCfg.JointDriveCfg` is the supported way to do it.
# ----------------------------------------------------------------------------
_IMPORT_STIFFNESS = 1000.0
_IMPORT_DAMPING = 100.0


KNOWN_ROBOT_MODELS = ("hsrb4s", "hsrc1s", "hyb_bbody_chand", "hyb_cbody_bhand", "hyb_c_bhandinertia",
                      "hsrc_v2")
"""Robot models this project knows how to name an asset for.

``hsrb4s`` is HSR-B 4S, the model every asset in this repository is built from and the one the
frozen MobilePickPlace V1 checkpoints were trained against. ``hsrc1s`` is HSR-C, which
`the lab hardware record` establishes is the lab's actual deployment target (N22).

Both are buildable. This paragraph read "``vendor.HSRB_URDF_PATH`` is still the only source URDF,
so ``hsrc1s`` is nameable but not yet buildable" until 2026-10-30, which had been false since the
HSR-C asset work landed: ``vendor.ROBOT_SOURCES`` carries an entry per robot, ``hsrc1s`` resolving
to ``vendor.HSRC_URDF_PATH`` (the expanded URDF read off the lab robot, so *locate* rather than
*clone*), and ``scripts/setup_hsr_assets.py --robot hsrc1s`` builds it. The name is still reserved
for the original reason -- ``generated_dir_for`` keeps HSR-C's conversion out of the directory
whose ``.asset_hash`` governs V1's asset.

The three ``hyb_*`` names are benchmark B2d's evaluation instruments, grafted from the two patched
URDFs by :mod:`hsrlab.assets.hybrid` -- never plants. None starts with ``hsrb4s``, deliberately:
:func:`convert_hsr_urdf_to_usd` checks a stem by prefix, so a hybrid named ``hsrb4s_*`` could be
converted under ``robot="hsrb4s"`` into V1's directory.

``hsrc_v2`` is HSR-C-v2 (:mod:`hsrlab.assets.hsrc_v2`, N44): HSR-C with its hand's placeholder
inertials corrected. A plant, not an instrument; ``hsrc1s`` stays HSR-C-v1, unchanged. For the same
reason as the hybrids it is not named ``hsrc1s_*``: the prefix check would accept it under
``robot="hsrc1s"`` and route the conversion into v1's cache slot.
"""


def generated_dir_for(robot: str = "hsrb4s") -> str:
    """Conversion output directory for ``robot``. **This isolation is load-bearing.**

    Isaac Lab's converter caches on two files written to ``UrdfConverterCfg.usd_dir`` itself --
    ``.asset_hash`` and ``config.yaml`` -- not to the per-stem subdirectory it writes the USD
    into. ``AssetConverterBase`` sets ``self._dest_hash_path = os.path.join(self.usd_dir,
    ".asset_hash")`` and reconverts whenever the stored hash does not match the current config
    plus source-URDF bytes.

    So with one shared ``usd_dir`` the two robots fight over a single cache slot: building
    ``hsrc1s`` rewrites ``.asset_hash`` and ``config.yaml``, and the next ``hsrb4s`` build then
    sees a mismatch and **reconverts V1's asset in place** -- the asset the frozen
    MobilePickPlace V1 checkpoints were trained against, whose hash
    ``configs/frozen_baselines.yaml`` now pins. The ``robot`` key in :func:`usd_filename` does
    not protect against this; it isolates the output *stem*, one layer above the cache.

    ``hsrb4s`` deliberately keeps the bare ``GENERATED_DIR``, so V1's path is byte-identical to
    what it has always been and ``tests/test_v1_frozen.py``'s pinned literals still hold. Every
    other robot gets its own subdirectory, and therefore its own cache slot. Same
    "encode only when it differs from the default" rule :func:`usd_filename` uses for ``robot``
    and ``fix_base``.
    """
    if robot not in KNOWN_ROBOT_MODELS:
        raise ValueError(f"robot must be one of {KNOWN_ROBOT_MODELS}, not {robot!r}.")
    return GENERATED_DIR if robot == "hsrb4s" else os.path.join(GENERATED_DIR, robot)


def usd_filename(*, use_real_base_mass: bool, fix_inertias: bool, add_planar_base: bool,
                 merge_fixed_joints: bool, fix_base: bool = True,
                 robot: str = "hsrb4s") -> str:
    """Cache-key the USD by the robot model and by the patch/convert flags that produced it.

    ``robot`` is part of the key for the same reason ``fix_base`` is, and with a sharper failure.
    The stem used to be the literal ``f"hsrb4s_hsrlab_{tag}"`` with no robot parameter at all, so
    converting a *different robot's* URDF emitted a path that still said ``hsrb4s`` -- overwriting
    the frozen V1 asset with another robot's geometry, under a filename asserting it was HSR-B.
    That is worse than the ``fix_base`` collision it mirrors: the flag collision produced a wrong
    asset, this one produces a wrong asset that also lies about which robot it is.

    This is not hypothetical. `the lab hardware record` establishes that the lab's robot is an
    HSR-C and that closing the gap means building ``hsrc1s``; the first person to try it would have
    destroyed V1's asset. The standing project rule is that V1's asset is never regenerated, and
    before this key existed nothing enforced it.

    ``hsrb4s`` is the default and is encoded as the stem prefix, so the existing
    ``hsrb4s_hsrlab_mipj`` stem is byte-identical to what it was and no built asset is invalidated.
    ``tests/test_v1_frozen.py`` pins that stem; ``tests/test_task_configs.py`` pins that a
    different robot yields a different stem and that an unknown one raises.

    The flags are keyed for a related but distinct reason: without them, flipping one silently
    reuses a stale conversion -- the converter's own laziness keys on the source file's hash, and
    the patched URDF is regenerated every run, so its timestamp alone is not a safe signal.

    ``fix_base`` is the precedent. It is a CONVERSION flag, like ``merge_fixed_joints``, not a
    patch flag, so it does not belong in :func:`urdf_fingerprint`. Before it was keyed here, a
    floating-base conversion resolved to the same stem as the fixed-base one and OVERWROTE it --
    which for this project means overwriting the asset the frozen MobilePickPlace V1 checkpoints
    were trained against, with no visible signal: the filename is identical, so nothing downstream
    notices. Like ``robot``, it is encoded only when it differs from the default, which is what
    keeps the V1 stem unchanged.
    """
    tag = urdf_fingerprint(
        use_real_base_mass=use_real_base_mass,
        fix_inertias=fix_inertias,
        add_planar_base=add_planar_base,
    )
    tag += "j" if merge_fixed_joints else "J"
    if not fix_base:
        tag += "f"
    # Raise rather than fall back to hsrb4s. A silent fallback is exactly the failure this key
    # exists to prevent: a typo would resolve to V1's stem and overwrite it. Same reasoning as
    # `grasp_gate`, which was changed from a boolean to a validated choice for the same reason.
    if robot not in KNOWN_ROBOT_MODELS:
        raise ValueError(
            f"robot must be one of {KNOWN_ROBOT_MODELS}, not {robot!r}. Add the model to "
            "KNOWN_ROBOT_MODELS deliberately; do not pass an unlisted name, because an "
            "unrecognised robot silently resolving to the hsrb4s stem would overwrite the "
            "frozen MobilePickPlace V1 asset."
        )
    return f"{robot}_hsrlab_{tag}"


def convert_hsr_urdf_to_usd(
    patched_urdf: str,
    *,
    merge_fixed_joints: bool = True,
    fix_base: bool = True,
    force: bool = False,
    robot: str = "hsrb4s",
) -> str:
    """Run Isaac Lab's URDF -> USD conversion on an already-patched URDF.

    Args:
        patched_urdf: Output of :func:`hsrlab.assets.urdf_patch.patch_urdf`.
        merge_fixed_joints: Collapse fixed-joint children into their parents.
            Strongly preferred: 14 links in this URDF have no ``<inertial>`` at
            all, two of which (``base_range_sensor_link``,
            ``head_rgbd_sensor_link``) nevertheless carry collision meshes.
            PhysX reports those as *"a possibly invalid inertia tensor ... and a
            negative mass"* and substitutes a guess. All 14 are fixed-joint
            children, so merging removes the problem at the source rather than
            papering over it with invented inertias. The frames it absorbs are
            recovered as ``FrameTransformerCfg`` targets and ``CameraCfg``
            offsets.
        fix_base: Weld the root link to the world. True is correct here: the
            patched URDF's root is the virtual ``odom_root_link``, and the three
            planar joints below it provide the base's motion. A floating root
            would double up the base DOFs and break the fixed-base Jacobian
            convention.
        force: Reconvert even if the USD already exists.
        robot: Which robot the patched URDF describes, checked against its filename. Replaces a
            ``usd_stem`` parameter that was declared, documented and **never read** -- the output
            directory has always come from ``patched_urdf``'s basename. A dead parameter that looks
            like it controls the output path is dangerous here specifically: someone building an
            HSR-C asset would reasonably pass ``usd_stem="hsrc1s_hsrlab"``, see it accepted, and
            still overwrite V1's asset. Nothing in the repository passed it.

    Returns:
        Absolute path to the generated ``.usda``.
    """
    # UrdfConverter names its output from the SOURCE stem, so the patched URDF's filename is what
    # decides which directory this asset lands in. That makes the filename load-bearing: a
    # floating-base conversion whose source is named like a fixed-base one overwrites the
    # fixed-base asset. Callers build that name from `usd_filename`, which encodes `fix_base` with
    # a trailing "f", so the two must agree. Checked rather than trusted, because the failure is
    # silent and the asset it would destroy is a frozen baseline (see tests/test_v1_frozen.py).
    _stem = os.path.splitext(os.path.basename(patched_urdf))[0]
    # Same check for the robot model, and it matters more than the flag check: a wrong flag makes a
    # wrong asset, a wrong robot makes a wrong asset that also lies about which robot it is. The
    # stem is what names the output directory, so if it says hsrb4s the conversion lands on V1's
    # asset no matter which URDF was fed in.
    if robot not in KNOWN_ROBOT_MODELS:
        raise ValueError(f"robot must be one of {KNOWN_ROBOT_MODELS}, not {robot!r}.")
    if not _stem.startswith(f"{robot}_"):
        raise ValueError(
            f"robot={robot!r} but the patched URDF is named {_stem!r}, which is not a {robot} "
            f"stem. UrdfConverter names its output from this stem, so converting under it would "
            f"write a {robot} asset into another robot's directory -- for the default flags that "
            f"is 'hsrb4s_hsrlab_mipj', the asset MobilePickPlace V1's frozen checkpoints were "
            f"trained against. Build the name with usd_filename(..., robot={robot!r})."
        )
    if fix_base and _stem.endswith("f"):
        raise ValueError(
            f"fix_base=True but the patched URDF is named {_stem!r}, whose trailing 'f' marks a "
            "floating-base build. Rebuild the name with usd_filename(..., fix_base=True)."
        )
    if not fix_base and not _stem.endswith("f"):
        raise ValueError(
            f"fix_base=False but the patched URDF is named {_stem!r}, which is a FIXED-base stem. "
            "Converting under this name would overwrite the fixed-base asset -- for the default "
            "flags that is 'hsrb4s_hsrlab_mipj', the asset MobilePickPlace V1's frozen checkpoints "
            "were trained against. Build the name with usd_filename(..., fix_base=False)."
        )

    # Imported lazily: pulls in Kit, so it must not run at package import time.
    from isaaclab.sim.converters import UrdfConverter, UrdfConverterCfg

    cfg = UrdfConverterCfg(
        asset_path=os.path.abspath(patched_urdf),
        # Per-robot, so the two robots do not share one .asset_hash cache slot and silently
        # reconvert each other's asset. See generated_dir_for().
        usd_dir=generated_dir_for(robot),
        fix_base=fix_base,
        merge_fixed_joints=merge_fixed_joints,
        force_usd_conversion=force,
        # Instanceable meshes are the whole point for a vectorized benchmark:
        # 1024 envs must share one copy of the HSR's 16 collision meshes.
        make_instanceable=True,
        # Belt-and-braces for any link that still lacks inertial data after
        # merging: derive it from the geometry rather than leaving it undefined.
        link_density=500.0,
        joint_drive=UrdfConverterCfg.JointDriveCfg(
            drive_type="force",
            target_type="position",
            gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(
                stiffness=_IMPORT_STIFFNESS,
                damping=_IMPORT_DAMPING,
            ),
        ),
    )
    # UrdfConverter derives its own output filename from the source stem, so
    # the stem is what actually controls where the USD lands.
    converter = UrdfConverter(cfg)
    return converter.usd_path


__all__ = ["GENERATED_DIR", "KNOWN_ROBOT_MODELS", "PATCHED_URDF_NAME", "PLANAR_JOINTS",
           "convert_hsr_urdf_to_usd", "default_usd_path", "generated_dir_for", "usd_filename"]


def default_usd_path(
    *,
    use_real_base_mass: bool = True,
    fix_inertias: bool = True,
    add_planar_base: bool = True,
    merge_fixed_joints: bool = True,
    fix_base: bool = True,
    robot: str = "hsrb4s",
) -> str:
    """Path the default asset build lands at, without needing Isaac Sim loaded."""
    stem = usd_filename(
        use_real_base_mass=use_real_base_mass,
        fix_inertias=fix_inertias,
        add_planar_base=add_planar_base,
        merge_fixed_joints=merge_fixed_joints,
        fix_base=fix_base,
        robot=robot,
    )
    # Must use the same directory rule as the converter, or the path this resolves to and the
    # path the build writes to diverge for any robot other than hsrb4s.
    return os.path.join(generated_dir_for(robot), stem, f"{stem}.usda")
