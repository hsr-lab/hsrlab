# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Produce an HSRLab-specific patched copy of Toyota's ``hsrb4s.urdf``.

Why patch the URDF at all, rather than fixing things in USD after conversion?

- ``hsr_description`` is **Clear BSD**, which explicitly permits modification.
  ``hsr_meshes`` is CC BY-NC-ND and is *never* touched -- only referenced.
- XML surgery is reviewable and diffable. The alternative (post-hoc ``pxr``
  edits on a converted stage) is what the predecessor ``hsr_sim`` project did,
  and its own module docstring is a multi-paragraph postmortem of how fragile
  that turned out to be.
- Every fix below then flows automatically through Isaac Lab's stock
  :class:`~isaaclab.sim.converters.UrdfConverter`, so HSRLab does not maintain
  a parallel importer.

The output is written under a gitignored ``generated/`` directory: it embeds
absolute paths to the CC BY-NC-ND meshes, so it is a local build artifact, not
a distributable file.

Seven patches are applied. Each is independently toggleable so that
``scripts/validate_robot.py`` can A/B them, and each is reported back to the
caller so tests can assert on counts rather than trusting that it "probably
worked".
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

# ============================================================================
# Patch 1 -- upstream typo
# ============================================================================
# ``torso_lift_link``'s collision mesh is declared as ``torso_v0/torso.std``.
# There is no such file; the real one is ``torso.stl`` (``torso.collision.obj``
# also exists). Left alone, the importer silently drops the collider and the
# HSR's entire torso column -- the thing the head is mounted on -- has no
# collision geometry at all. Confirmed missing on disk before patching.
_MESH_FILENAME_FIXES = {
    "torso_v0/torso.std": "torso_v0/torso.stl",
}

# ============================================================================
# Patch 2 -- the fake base mass
# ============================================================================
# ``base_link`` carries ``<mass value="50.00"/>`` with the upstream comment
# ``use dummy weight to stabilize gazebo move base (real value: 11.017971)``.
# It is a Gazebo-era stability hack, and it is ~4.5x the true mass. For a
# sim-to-real benchmark the fake value is actively harmful: it changes every
# base acceleration, every contact force, and every torque the arm sees.
_BASE_LINK_REAL_MASS = 11.017971

# ============================================================================
# Patch 3 -- placeholder inertia tensors
# ============================================================================
# 17 links ship ``ixx=iyy=izz=0.015`` regardless of size. For a 0.15 kg part a
# few centimetres across that implies a radius of gyration of ~0.32 m -- about
# four orders of magnitude too large. Inside the finger chain it sits next to
# ``hand_l_distal_link``'s genuine 4.5e-6, a ~3300:1 spread within one
# articulation, which is exactly the conditioning PhysX solvers handle worst.
#
# Replacements are deliberately ISOTROPIC (solid-sphere equivalent,
# I = 2/5 m r^2, with `r` the link's characteristic half-size). Isotropy means
# the value is independent of the inertial frame's orientation, which sidesteps
# the whole class of bugs where a URDF inertial origin's rpy is misread. These
# are engineering estimates for simulation stability, NOT Toyota hardware data
# -- see docs/hsr_model.md.
@dataclass(frozen=True)
class _InertiaFix:
    mass: float
    radius: float
    """Characteristic half-size in metres, used as the sphere radius."""

    @property
    def inertia(self) -> float:
        return 0.4 * self.mass * self.radius**2


_PLACEHOLDER_INERTIA_FIXES: dict[str, _InertiaFix] = {
    # -- base wheels and casters -------------------------------------------
    # Drive wheels: 0.04 m radius, 0.03 m wide. Casters: 0.03 m spheres.
    # Mass left at the upstream 0.2 kg (no better number is available); only
    # the tensor is corrected, ~100x down from the placeholder.
    "base_r_drive_wheel_link": _InertiaFix(0.2, 0.04),
    "base_l_drive_wheel_link": _InertiaFix(0.2, 0.04),
    "base_r_passive_wheel_z_link": _InertiaFix(0.2, 0.03),
    "base_l_passive_wheel_z_link": _InertiaFix(0.2, 0.03),
    # Caster gimbal frames carry no geometry -- they are the x/y hinges of a
    # 3-DOF ball caster. Upstream gives each 0.2 kg; that is fictitious.
    "base_r_passive_wheel_x_frame": _InertiaFix(0.01, 0.01),
    "base_r_passive_wheel_y_frame": _InertiaFix(0.01, 0.01),
    "base_l_passive_wheel_x_frame": _InertiaFix(0.01, 0.01),
    "base_l_passive_wheel_y_frame": _InertiaFix(0.01, 0.01),
    # -- gripper -----------------------------------------------------------
    # The palm is the only one of these with real geometry (palm.stl).
    "hand_palm_link": _InertiaFix(0.15, 0.04),
    # The rest are dummy/frame links. `hand_motor_dummy_link` in particular is
    # a leaf that `hand_motor_joint` drives and that has no geometry at all.
    # The three `*_frame` entries matter most: they hang off FIXED joints, so
    # under fixed-joint merging their mass and inertia are folded into
    # `hand_l/r_distal_link` (0.021-0.028 kg) -- 0.15 kg and 0.015 kg*m^2 would
    # swamp the real link by 5x in mass and 3000x in inertia.
    "hand_motor_dummy_link": _InertiaFix(0.01, 0.01),
    # `hand_l/r_proximal_link` carry no geometry of their own (the URDF attaches
    # the proximal mesh to their sibling `*_spring_proximal_link`), so the frame
    # default is used. Raising them to match that sibling -- 0.04 kg / 1.0e-5,
    # on the theory that a 65:1 inertia step mid-chain was ill-conditioning the
    # solver -- was TESTED AND MADE THINGS WORSE: divergence under a fixed
    # grasping policy went from 14.45% to 20.70% of environments, and started
    # earlier (step 38 against 46). Measured with
    # internal file measure_divergence_rate.py (not released); do not repeat it.
    "hand_l_proximal_link": _InertiaFix(0.01, 0.01),
    "hand_r_proximal_link": _InertiaFix(0.01, 0.01),
    "hand_l_mimic_distal_link": _InertiaFix(0.01, 0.01),
    "hand_r_mimic_distal_link": _InertiaFix(0.01, 0.01),
    "hand_l_finger_tip_frame": _InertiaFix(0.01, 0.01),
    "hand_r_finger_tip_frame": _InertiaFix(0.01, 0.01),
    "hand_l_finger_vacuum_frame": _InertiaFix(0.01, 0.01),
}

# ============================================================================
# Patch 4 -- the planar (holonomic) base chain
# ============================================================================
# The URDF's real base is a differential drive on a steerable turntable
# (`base_roll_joint` + two driven wheels + two 3-DOF casters), so lateral
# motion is only reachable by first rotating the drive unit. HSRLab -- like
# HSR's own Gazebo model, like the predecessor `hsr_sim` project, and like
# Isaac Lab's own `RIDGEBACK_FRANKA_PANDA_CFG` -- instead exposes three
# orthogonal virtual joints and leaves the real wheels present but undriven.
# This removes wheel slip as a failure mode and gives a genuinely holonomic
# (vx, vy, wz) command that a stock `JointVelocityActionCfg` can drive; Isaac
# Lab ships no holonomic action term, and its `NonHolonomicAction` bakes in
# vy = 0, which is wrong for HSR.
#
# The chain REPLACES `base_footprint` (an empty, inertia-less link fixed to
# `base_link` at identity) rather than sitting above it. Keeping it would make
# `base_link` a fixed-joint child, and fixed-joint merging would then fold
# `base_link` into `base_footprint` and the name `base_link` -- referenced
# throughout HSRLab, hsr_sim, and Toyota's own ROS stack -- would vanish from
# the articulation. Attaching `odom_t_joint` straight to `base_link` keeps it a
# movable-joint child, so it survives merging as a real body.
PLANAR_ROOT_LINK = "odom_root_link"
PLANAR_JOINTS = ("odom_x_joint", "odom_y_joint", "odom_t_joint")
_PLANAR_LINKS = ("odom_root_link", "odom_x_link", "odom_y_link")

# Travel limits for the virtual joints. Generous enough for room-scale
# navigation; they exist because PhysX prismatic joints need finite limits.
PLANAR_XY_LIMIT = 10.0  # m, each direction
# Carrier link mass. These bodies are fictitious, but they are not free: PhysX
# solves them as part of the articulation, and a carrier that is far lighter
# than what it pushes conditions badly. Sized to the same order as the real
# base (~11 kg) rather than to zero.
_PLANAR_CARRIER_MASS = 5.0
_PLANAR_CARRIER_INERTIA = 0.05
# Effort/velocity limits. Velocity control writes through `damping`, so these
# caps bound how hard the virtual base may push.
_PLANAR_LINEAR_EFFORT = 2000.0
_PLANAR_LINEAR_VELOCITY = 2.0  # m/s
_PLANAR_ANGULAR_EFFORT = 500.0
_PLANAR_ANGULAR_VELOCITY = 3.0  # rad/s


@dataclass
class PatchReport:
    """What :func:`patch_urdf` actually changed, so callers can assert on it."""

    mesh_paths_rewritten: int = 0
    mesh_filenames_fixed: list[str] = field(default_factory=list)
    base_mass_changed: tuple[float, float] | None = None
    inertias_fixed: list[str] = field(default_factory=list)
    planar_base_added: bool = False
    links_removed: list[str] = field(default_factory=list)
    mesh_substitutions: list[str] = field(default_factory=list)
    joints_fixed_zero_range: list[str] = field(default_factory=list)
    output_path: str = ""

    def summary(self) -> str:
        lines = [f"patched URDF -> {self.output_path}"]
        lines.append(f"  mesh package:// paths rewritten : {self.mesh_paths_rewritten}")
        lines.append(f"  mesh filename typos fixed       : {len(self.mesh_filenames_fixed)} {self.mesh_filenames_fixed}")
        if self.base_mass_changed:
            old, new = self.base_mass_changed
            lines.append(f"  base_link mass                  : {old} -> {new} kg")
        lines.append(f"  placeholder inertias corrected  : {len(self.inertias_fixed)}")
        lines.append(f"  planar base chain added         : {self.planar_base_added}")
        if self.links_removed:
            lines.append(f"  links removed                   : {self.links_removed}")
        if self.mesh_substitutions:
            lines.append(f"  mesh SUBSTITUTIONS (deviation)  : {self.mesh_substitutions}")
        if self.joints_fixed_zero_range:
            lines.append(f"  zero-range joints made fixed    : {self.joints_fixed_zero_range}")
        return "\n".join(lines)


# ============================================================================
# Individual patches
# ============================================================================
def _rewrite_mesh_paths(
    root: ET.Element,
    meshes_dir: str,
    report: PatchReport,
    mesh_packages: dict[str, str] | None = None,
    mesh_substitutions: dict[str, str] | None = None,
) -> None:
    """Turn ``package://<pkg>/...`` URIs into absolute filesystem paths.

    The Isaac Sim URDF importer can be handed a ROS package search path, but
    Isaac Lab's :class:`UrdfConverterCfg` exposes no equivalent field, so the
    references are resolved here instead. This is also what makes the generated
    URDF a machine-local artifact -- it hard-codes a path into the gitignored
    ``third_party/`` clone -- and hence why it is never committed.

    Also applies :data:`_MESH_FILENAME_FIXES` (the ``torso.std`` typo).

    ``mesh_packages`` maps a ROS package name to the directory it resolves to. It replaced a
    single hard-coded ``"package://hsr_meshes/"`` prefix, which could not serve a second robot:
    HSR-C's URDF names *two* packages, ``hsrc_description`` (30 refs) and the shared
    ``hsrb_parts_description`` (6 refs), and the latter's files live in the ``hsr_meshes`` clone,
    so the package name is not the directory name. Under the old prefix test every HSR-C
    reference fell through unrewritten and the importer then found no meshes at all.

    The default preserves HSR-B exactly. ``{"hsr_meshes": meshes_dir}`` resolves
    ``package://hsr_meshes/meshes/x`` to ``<meshes_dir>/meshes/x``, which is the identical
    normalised path the previous ``dirname(meshes_dir) + uri`` arithmetic produced -- checked
    before this was unified, precisely so HSR-B's generated URDF stays byte-identical and V1's
    pinned asset hash still matches.

    ``mesh_substitutions`` maps ``"<pkg>/<relpath>"`` to a replacement relative to ``meshes_dir``,
    for references whose file is genuinely unavailable. Substitutions are recorded in the report
    as deviations rather than applied silently.
    """
    if mesh_packages is None:
        mesh_packages = {"hsr_meshes": meshes_dir}
    mesh_substitutions = mesh_substitutions or {}

    for mesh in root.iter("mesh"):
        filename = mesh.get("filename")
        if filename is None:
            continue

        for bad, good in _MESH_FILENAME_FIXES.items():
            if filename.endswith(bad):
                filename = filename[: -len(bad)] + good
                report.mesh_filenames_fixed.append(f"{bad} -> {good}")

        if not filename.startswith("package://"):
            mesh.set("filename", filename)
            continue

        ref = filename[len("package://") :]
        pkg, _, rel = ref.partition("/")
        if pkg not in mesh_packages:
            raise FileNotFoundError(
                f"URDF references {filename!r}, but package {pkg!r} is not in the mesh package "
                f"map {sorted(mesh_packages)}. Add it to vendor.ROBOT_SOURCES for this robot -- "
                "leaving it unmapped would pass the reference through unrewritten and the "
                "importer would fail later with no indication which mesh was missing."
            )

        resolved = os.path.normpath(os.path.join(mesh_packages[pkg], rel))
        if not os.path.isfile(resolved) and ref in mesh_substitutions:
            substitute = os.path.normpath(os.path.join(meshes_dir, mesh_substitutions[ref]))
            if os.path.isfile(substitute):
                report.mesh_substitutions.append(f"{ref} -> {mesh_substitutions[ref]}")
                resolved = substitute

        if not os.path.isfile(resolved):
            raise FileNotFoundError(
                f"URDF references {filename!r} which resolves to {resolved!r}, but that file does not "
                "exist. Re-run the asset fetch (scripts/setup_hsr_assets.py --force) or check that "
                "upstream hsr_meshes still has this layout."
            )
        mesh.set("filename", resolved)
        report.mesh_paths_rewritten += 1


def _fix_base_mass(root: ET.Element, report: PatchReport) -> None:
    """Restore ``base_link``'s real mass in place of the Gazebo stability hack."""
    for link in root.findall("link"):
        if link.get("name") != "base_link":
            continue
        mass = link.find("inertial/mass")
        if mass is None:
            raise ValueError("base_link has no <inertial><mass>; upstream URDF layout changed.")
        old = float(mass.get("value"))
        mass.set("value", f"{_BASE_LINK_REAL_MASS}")
        report.base_mass_changed = (old, _BASE_LINK_REAL_MASS)
        return
    raise ValueError("No link named 'base_link' found; upstream URDF layout changed.")


def _fix_placeholder_inertias(root: ET.Element, report: PatchReport) -> None:
    """Replace the ``ixx=iyy=izz=0.015`` placeholders with sane isotropic tensors."""
    for link in root.findall("link"):
        name = link.get("name")
        fix = _PLACEHOLDER_INERTIA_FIXES.get(name)
        if fix is None:
            continue
        inertial = link.find("inertial")
        if inertial is None:
            continue
        mass = inertial.find("mass")
        inertia = inertial.find("inertia")
        if mass is None or inertia is None:
            continue
        # Only touch links that really do carry the placeholder, so that an
        # upstream fix silently supersedes this patch instead of being undone.
        if abs(float(inertia.get("ixx")) - 0.015) > 1e-12:
            continue
        value = fix.inertia
        mass.set("value", f"{fix.mass}")
        for axis in ("ixx", "iyy", "izz"):
            inertia.set(axis, f"{value:.9g}")
        for axis in ("ixy", "ixz", "iyz"):
            inertia.set(axis, "0.0")
        report.inertias_fixed.append(name)


def _make_link(name: str, mass: float, inertia: float) -> ET.Element:
    link = ET.Element("link", {"name": name})
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", {"xyz": "0.0 0.0 0.0", "rpy": "0.0 0.0 0.0"})
    ET.SubElement(inertial, "mass", {"value": f"{mass}"})
    ET.SubElement(
        inertial,
        "inertia",
        {
            "ixx": f"{inertia}", "iyy": f"{inertia}", "izz": f"{inertia}",
            "ixy": "0.0", "ixz": "0.0", "iyz": "0.0",
        },
    )
    return link


def _make_joint(
    name: str, jtype: str, parent: str, child: str, axis: str,
    lower: float, upper: float, effort: float, velocity: float,
) -> ET.Element:
    joint = ET.Element("joint", {"name": name, "type": jtype})
    ET.SubElement(joint, "origin", {"xyz": "0.0 0.0 0.0", "rpy": "0.0 0.0 0.0"})
    ET.SubElement(joint, "axis", {"xyz": axis})
    ET.SubElement(
        joint, "limit",
        {"lower": f"{lower}", "upper": f"{upper}", "effort": f"{effort}", "velocity": f"{velocity}"},
    )
    ET.SubElement(joint, "parent", {"link": parent})
    ET.SubElement(joint, "child", {"link": child})
    # Zero joint damping: the base is velocity-controlled through the actuator
    # model's own `damping`, and a nonzero URDF <dynamics damping> would be
    # imported as an additional drive damping term and fight it.
    ET.SubElement(joint, "dynamics", {"damping": "0.0", "friction": "0.0"})
    return joint


def _fix_zero_range_joints(root: ET.Element, report: PatchReport) -> None:
    """Convert ``revolute`` joints whose lower limit equals their upper limit into ``fixed``.

    A revolute joint with ``lower == upper`` is a fixed joint written the long way round, but
    PhysX does not read it that way: the importer creates a real articulated DOF for it. Each one
    then costs solver work, appears in the DOF ordering, and shifts every joint index after it --
    and two of HSR-C's three also declare ``effort="0"``, so they are DOFs that cannot even hold
    themselves.

    HSR-C has three, none of which exist on HSR-B:

    - ``base_f_bumper_joint`` and ``base_b_bumper_joint`` -- the front/rear bumpers, ``effort=0``,
      range ``[0, 0]``. On the real robot these are contact sensors, not actuators.
    - ``wrist_ft_sensor_frame_joint`` -- the force/torque sensor mount, ``effort=100``,
      range ``[0, 0]``.

    Converting them to ``fixed`` also lets ``merge_fixed_joints`` absorb the links entirely, which
    is what HSR-B already does with its equivalent sensor frames. Without this the HSR-C
    articulation would report a different DOF count than HSR-B for reasons that have nothing to do
    with the robot's actual kinematics, and ``scripts/inspect_hsr.py``'s "0 unconfigured joints"
    check would fail on joints no actuator group should ever claim.

    Runs for both robots: HSR-B has no such joints, so it is a no-op there and the generated URDF
    is unchanged.
    """
    for joint in root.findall("joint"):
        if joint.get("type") != "revolute":
            continue
        limit = joint.find("limit")
        if limit is None:
            continue
        lower, upper = limit.get("lower"), limit.get("upper")
        if lower is None or upper is None:
            continue
        try:
            if float(lower) != float(upper):
                continue
        except ValueError:
            continue

        name = joint.get("name", "<unnamed>")
        joint.set("type", "fixed")
        # A fixed joint takes no limit, axis or dynamics; leaving them is harmless to the
        # importer but misleading to anyone reading the generated URDF.
        for tag in ("limit", "axis", "dynamics"):
            child = joint.find(tag)
            if child is not None:
                joint.remove(child)
        report.joints_fixed_zero_range.append(name)


def _add_planar_base(root: ET.Element, report: PatchReport) -> None:
    """Replace ``base_footprint`` with an x/y/yaw virtual joint chain.

    Result::

        odom_root_link --odom_x_joint(prismatic X)--> odom_x_link
                       --odom_y_joint(prismatic Y)--> odom_y_link
                       --odom_t_joint(revolute Z)-->  base_link

    ``odom_root_link`` becomes the URDF root and is welded to the world by the
    converter's ``fix_base=True``. The real wheel and caster subtree stays
    exactly where it is, attached to ``base_link`` and undriven.
    """
    # Drop base_footprint and its fixed joint. It is an empty link (no
    # inertial, no visual, no collision) positioned at identity relative to
    # base_link, so nothing is lost geometrically; it is recovered as a
    # FrameTransformer target when a named ground-projected frame is wanted.
    for joint in list(root.findall("joint")):
        if joint.get("name") == "base_footprint_joint":
            root.remove(joint)
    for link in list(root.findall("link")):
        if link.get("name") == "base_footprint":
            root.remove(link)
            report.links_removed.append("base_footprint")

    for link_name in _PLANAR_LINKS:
        root.append(_make_link(link_name, _PLANAR_CARRIER_MASS, _PLANAR_CARRIER_INERTIA))

    root.append(_make_joint(
        "odom_x_joint", "prismatic", "odom_root_link", "odom_x_link", "1.0 0.0 0.0",
        -PLANAR_XY_LIMIT, PLANAR_XY_LIMIT, _PLANAR_LINEAR_EFFORT, _PLANAR_LINEAR_VELOCITY,
    ))
    root.append(_make_joint(
        "odom_y_joint", "prismatic", "odom_x_link", "odom_y_link", "0.0 1.0 0.0",
        -PLANAR_XY_LIMIT, PLANAR_XY_LIMIT, _PLANAR_LINEAR_EFFORT, _PLANAR_LINEAR_VELOCITY,
    ))
    # Continuous would be more faithful to "the base can spin forever", but a
    # bounded revolute keeps the joint-position observation well-defined and
    # avoids unwrapping logic in the MDP. +/-pi covers any reachable heading.
    root.append(_make_joint(
        "odom_t_joint", "revolute", "odom_y_link", "base_link", "0.0 0.0 1.0",
        -3.141592653589793, 3.141592653589793, _PLANAR_ANGULAR_EFFORT, _PLANAR_ANGULAR_VELOCITY,
    ))
    report.planar_base_added = True


# ============================================================================
# Entry point
# ============================================================================
def patch_urdf(
    src_urdf: str,
    dst_urdf: str,
    meshes_dir: str,
    *,
    use_real_base_mass: bool = True,
    fix_inertias: bool = True,
    add_planar_base: bool = True,
    mesh_packages: dict[str, str] | None = None,
    mesh_substitutions: dict[str, str] | None = None,
    fix_zero_range_joints: bool = True,
) -> PatchReport:
    """Write an HSRLab-patched copy of ``src_urdf`` to ``dst_urdf``.

    Args:
        src_urdf: Upstream ``hsrb4s.urdf`` (read-only; never modified).
        dst_urdf: Destination path. Parent directories are created.
        meshes_dir: Local ``hsr_meshes`` clone, used to resolve ``package://``.
        use_real_base_mass: Replace the 50 kg Gazebo hack with 11.017971 kg.
        fix_inertias: Correct the 17 placeholder inertia tensors.
        add_planar_base: Replace ``base_footprint`` with the x/y/yaw chain.
        mesh_packages: ROS package name -> directory, from ``vendor.ROBOT_SOURCES``. The
            default resolves ``hsr_meshes`` against ``meshes_dir``, which is HSR-B's
            historical behaviour exactly.
        mesh_substitutions: ``"<pkg>/<relpath>"`` -> replacement relative to ``meshes_dir``,
            for references that are genuinely unavailable. Recorded as deviations.
        fix_zero_range_joints: Convert ``revolute`` joints whose lower == upper into
            ``fixed``. HSR-C has three; PhysX would otherwise carry them as real DOFs.

    Returns:
        A :class:`PatchReport` describing every change made.
    """
    if not os.path.isfile(src_urdf):
        raise FileNotFoundError(f"Source URDF not found: {src_urdf}")

    tree = ET.parse(src_urdf)
    root = tree.getroot()
    report = PatchReport(output_path=os.path.abspath(dst_urdf))

    # Mesh rewriting must run first: it is the one patch that can legitimately
    # fail (missing file), and failing before mutating anything else keeps the
    # error message pointing at the real cause.
    _rewrite_mesh_paths(root, meshes_dir, report, mesh_packages, mesh_substitutions)
    if use_real_base_mass:
        _fix_base_mass(root, report)
    if fix_inertias:
        _fix_placeholder_inertias(root, report)
    if fix_zero_range_joints:
        _fix_zero_range_joints(root, report)
    if add_planar_base:
        _add_planar_base(root, report)

    os.makedirs(os.path.dirname(os.path.abspath(dst_urdf)), exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(dst_urdf, encoding="utf-8", xml_declaration=True)
    return report


def urdf_fingerprint(
    *, use_real_base_mass: bool, fix_inertias: bool, add_planar_base: bool
) -> str:
    """Short, stable tag describing a patch configuration.

    Used to name the generated USD so that flipping a patch flag produces a
    different cache entry instead of silently reusing a stale conversion.
    """
    flags = [
        "m" if use_real_base_mass else "M",
        "i" if fix_inertias else "I",
        "p" if add_planar_base else "P",
    ]
    return "".join(flags)
