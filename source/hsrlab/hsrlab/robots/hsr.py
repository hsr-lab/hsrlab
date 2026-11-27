# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Toyota HSR (HSR-B, ``hsrb4s``) articulation configuration for Isaac Lab.

Every name and limit below was read off the *converted articulation* via
``scripts/inspect_hsr.py``, not off the URDF and not from a tutorial. The two
differ: fixed-joint merging removes bodies (notably ``hand_palm_link``, which
folds into ``wrist_roll_link``), and the importer normalises joint limits and
axis conventions.

Actuator gains are seeded from the predecessor ``hsr_sim`` project, which tuned
them empirically against this exact robot on this exact machine, with one
correction: ``hsr_sim`` drove raw USD ``DriveAPI`` attributes, where angular
gains are *per degree*, so it divided every revolute gain by ``degrees(1)``.
Isaac Lab's :class:`ImplicitActuatorCfg` works in radians, so the raw values are
used here directly. Copying the scaled numbers would make every revolute joint
~57x too soft.
"""

from __future__ import annotations

from collections.abc import Callable

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils.configclass import configclass
from isaaclab_physx.sim.schemas import (
    PhysxArticulationRootPropertiesCfg,
    PhysxRigidBodyPropertiesCfg,
)

from ..assets.hsr_usd import default_usd_path

# ============================================================================
# Joint groups
# ============================================================================
# The three virtual planar joints injected by hsrlab.assets.urdf_patch. Driven
# in VELOCITY mode, which is what makes the base holonomic: Isaac Lab ships no
# omnidirectional action term, and its NonHolonomicAction hard-codes vy = 0.
BASE_JOINTS = ["odom_x_joint", "odom_y_joint", "odom_t_joint"]

# Prismatic, 0 -> 0.345 m. On hardware this is mechanically coupled to
# arm_lift_joint at exactly half its travel (URDF: <mimic joint="arm_lift_joint"
# multiplier="0.5"/>). The mimic imports as a NewtonMimicAPI that PhysX
# ENFORCES (measured 0.4999; N19 refuted). The robot has no torso actuator (no
# <transmission>), but the sim torso also has its own drive below: Physical-v1
# leaves its target at 0 so it fights the mimic (N32); Physical-v1.1 writes
# 0.5 x lift target (TorsoCoupledEMAJointPositionToLimitsAction), which is
# within 0.87 mm of a passive follower (DEV02-TORSO,
# the internal DEV02-TORSO plan).
TORSO_JOINTS = ["torso_lift_joint"]
TORSO_LIFT_JOINT = "torso_lift_joint"
ARM_LIFT_JOINT = "arm_lift_joint"
TORSO_LIFT_RATIO = 0.5

ARM_JOINTS = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint"]
WRIST_JOINTS = ["wrist_flex_joint", "wrist_roll_joint"]
ARM_CHAIN_JOINTS = ARM_JOINTS + WRIST_JOINTS

HEAD_JOINTS = ["head_pan_joint", "head_tilt_joint"]

# One actuated DOF (hand_motor_joint) plus eight coupled ones -- but they are
# NOT all coupled the same way, and the difference matters a great deal.
#
# Four carry real <mimic> tags against hand_motor_joint and are commanded here.
# The other four (the two spring-proximal joints and the two mimic-distal joints
# that cancel them) form a COMPLIANT SUB-LOOP: on hardware the spring joints are
# passive springs whose deflection comes from contact force, and they carry no
# <mimic> tag at all.
#
# Driving all nine, as the predecessor project did, over-constrains the linkage.
# Solving the per-joint limits for a mutually consistent command shows why: with
# all nine driven, hand_motor_joint is confined to [0.000, 0.698] out of its real
# [-0.798, 1.240] range -- and the binding constraints are exactly the two spring
# sub-loops. Measured consequence: the motor settled 0.64 rad away from its
# target while nine drives fought each other. Leaving the sub-loop passive widens
# the consistent range to [-0.798, 1.153] and drops the tracking error to
# 0.026 rad.
GRIPPER_DRIVE_JOINT = "hand_motor_joint"
GRIPPER_DRIVEN_JOINTS = [
    "hand_motor_joint",
    "hand_l_proximal_joint", "hand_r_proximal_joint",
    "hand_l_distal_joint", "hand_r_distal_joint",
]
GRIPPER_PASSIVE_JOINTS = [
    "hand_l_spring_proximal_joint", "hand_r_spring_proximal_joint",
    "hand_l_mimic_distal_joint", "hand_r_mimic_distal_joint",
]
GRIPPER_JOINTS = GRIPPER_DRIVEN_JOINTS + GRIPPER_PASSIVE_JOINTS

# Real wheels and casters. Present in the articulation but never commanded:
# with a fixed root and the planar chain carrying the base, they are along for
# the ride. They still get an actuator entry -- with zero stiffness, so they
# spin freely -- because Isaac Lab warns when any joint lacks one, and an
# explicit "passive" group documents the intent better than a warning does.
PASSIVE_BASE_JOINTS = [
    "base_roll_joint",
    "base_r_drive_wheel_joint", "base_l_drive_wheel_joint",
    "base_r_passive_wheel_x_frame_joint", "base_r_passive_wheel_y_frame_joint",
    "base_r_passive_wheel_z_joint",
    "base_l_passive_wheel_x_frame_joint", "base_l_passive_wheel_y_frame_joint",
    "base_l_passive_wheel_z_joint",
]

# ============================================================================
# Frames
# ============================================================================
# hand_palm_link is NOT a body after fixed-joint merging: it is welded to
# wrist_roll_link, so its geometry and its 0.15 kg fold into that body (verified
# arithmetically -- wrist_roll_link's mass is 0.761692 + 0.15 = 0.911692). The
# end effector is therefore expressed as an offset from wrist_roll_link, using
# the URDF's own hand_palm_joint origin.
EE_PARENT_BODY = "wrist_roll_link"
# <joint name="hand_palm_joint"> origin xyz="0.012 0.0 0.1405" rpy="0 0 pi"
EE_OFFSET_POS = (0.012, 0.0, 0.1405)
# rpy (0, 0, pi) as an XYZW quaternion. Isaac Lab 3.0 uses XYZW, NOT the WXYZ
# of 2.x and of hsr_sim; the identity here is (0,0,0,1), and a 180 deg yaw is
# (0,0,1,0). Getting this backwards silently mirrors the gripper frame.
EE_OFFSET_ROT = (0.0, 0.0, 1.0, 0.0)

# Fingertips survive merging inside the distal links they are welded to.
LEFT_FINGER_BODY = "hand_l_distal_link"
RIGHT_FINGER_BODY = "hand_r_distal_link"
# <joint name="hand_l_finger_tip_frame_joint"> origin xyz="0.01675 0.0193 0.0379"
# These are the URDF's own fingertip frames. They are the right thing for
# reporting a fingertip SEPARATION -- the value they give cross-validates
# against the predecessor project's independent measurement (0.1458 m open here
# vs 0.141 m there) -- and the WRONG thing for deciding whether an object is
# between the fingers.
LEFT_FINGER_TIP_OFFSET = (0.01675, 0.0193, 0.0379)
RIGHT_FINGER_TIP_OFFSET = (0.01675, -0.0193, 0.0379)

# Centres of the finger PADS -- the collision geometry that actually touches an
# object -- in each distal link's own frame. MEASURED from the collider bounds
# on the converted asset, not read from the URDF, because the URDF has no frame
# at the pad centre.
#
# They are nowhere near the fingertip frames above, and the difference is not
# subtle: even the sign of y is opposite (pad left -0.038 vs frame +0.019), and
# in the closed pose the two fingertip FRAMES cross past each other while the
# pads stay 1.3 cm apart. Measured in the closed pose:
#
#   pad centres      world y = 0.1016 and 0.0604   -> 1.3 cm gap, centred y=0.078
#   fingertip frames world y = 0.0447 and 0.1124   -> crossed, 6.8 cm "apart"
#
# A grasp criterion anchored to the fingertip frames therefore measures a point
# roughly 3 cm outside the space between the fingers. Observed consequence: a
# scripted close on a 5 cm cube placed at the fingertip midpoint drove the
# fingers shut to a 0.004 m span without ever touching it, and a policy trained
# against that criterion reached 0.85 on approach while lifting stayed near
# zero. Use these for anything about grasping.
LEFT_FINGER_PAD_OFFSET = (0.04418, -0.03775, 0.02932)
RIGHT_FINGER_PAD_OFFSET = (0.04450, 0.03250, 0.02979)

# Head RGB-D. head_rgbd_sensor_link merges into head_tilt_link, so the camera is
# mounted as an offset from that body.
HEAD_CAMERA_PARENT_BODY = "head_tilt_link"
# <joint name="head_rgbd_sensor_joint"> origin xyz="-0.079796 0.022 0.215172"
HEAD_CAMERA_OFFSET_POS = (-0.079796, 0.022, 0.215172)
# Mounting orientation, as an XYZW quaternion in the "world" frame convention
# (forward +X, up +Z) relative to head_tilt_link. Identity is correct here
# because head_tilt_link's own axes already are forward-+X / up-+Z.
#
# Use convention="world". The ROS convention is the tempting choice -- it is
# what the real HSR publishes -- but the offset quaternion it wants is the
# composition of the URDF's optical-frame chain, Isaac Lab 3.0's WXYZ->XYZW
# switch, and CameraCfg's internal ros->USD conversion. All 16 sign
# combinations of (+/-0.5, +/-0.5, +/-0.5, +/-0.5) were rendered and scored
# against coloured landmarks placed ahead of and above the robot; none produced
# a correct forward-facing upright view, while "world" + identity does, on the
# first try. Convention conversion is a place to let the library do the work.
#
# Do NOT calibrate this against Camera.data.quat_w_world or .pos_w. Those
# readbacks are stale in this build: they report the pose the camera was
# spawned with and never update, even as the head moves. Calibrating against
# them produced a camera aimed backwards into the robot's own head -- which
# still rendered a sharp, high-variance, fully-valid-depth image, of the inside
# of the tablet housing. The rendering itself is correct and does track the
# head; only the pose readback lies. Verified by rendering: with the head at
# rest a landmark 1.5 m ahead sits at image centre (row 0.52, col 0.51); tilting
# the head -0.9 rad or panning +1.2 rad removes it from frame entirely; raising
# the torso 0.345 m moves it down the image to row 0.74.
HEAD_CAMERA_OFFSET_ROT = (0.0, 0.0, 0.0, 1.0)
HEAD_CAMERA_CONVENTION = "world"
# Near plane of 0.02 m rather than the more usual 0.05: the sensor sits inside
# the head's tablet housing (the tablet base mesh spans x[-0.132, -0.051] and
# z[0.084, 0.249] in head_tilt_link's frame, and the sensor origin is at
# x=-0.0798, z=0.2152, i.e. within it), so a larger near plane clips into the
# robot's own shell.
HEAD_CAMERA_CLIPPING = (0.02, 20.0)

# ============================================================================
# Gripper coupling
# ============================================================================
# The HSR gripper is one motor plus a coupled linkage. The URDF expresses this
# with <mimic> tags, which PhysX ignores, so HSRLab evaluates them itself.
#
# Per-joint limits are real, independent hardware constraints, and the mimic
# ratios do not map hand_motor_joint's full range onto every coupled joint's
# full range -- at hand_motor_joint = 1.20, hand_l_distal_joint's derived target
# is -1.287, past its own -1.24 limit. On hardware that cannot happen (it is one
# mechanism, not nine independent joints); here each joint has its own drive, so
# the derived targets are clamped. Without the clamp the commanded value would
# claim a position PhysX will never reach, and any "did the gripper arrive?"
# check becomes unfalsifiable.
_GRIPPER_LIMITS = {
    "hand_motor_joint": (-0.798, 1.24),
    "hand_l_proximal_joint": (-0.798, 1.24),
    "hand_r_proximal_joint": (-0.798, 1.24),
    "hand_l_distal_joint": (-1.24, 0.798),
    "hand_r_distal_joint": (-1.24, 0.798),
    "hand_l_spring_proximal_joint": (0.0, 0.698),
    "hand_r_spring_proximal_joint": (0.0, 0.698),
    "hand_l_mimic_distal_joint": (-0.698, 0.0),
    "hand_r_mimic_distal_joint": (-0.698, 0.0),
}

# (multiplier, offset) relative to hand_motor_joint, from hsrb4s.urdf's own
# <mimic> tags. Only the four genuinely mimicking joints appear: the compliant
# spring sub-loop is left passive (see GRIPPER_PASSIVE_JOINTS).
_GRIPPER_MIMIC = {
    "hand_l_proximal_joint": (1.0, 0.0),
    "hand_r_proximal_joint": (1.0, 0.0),
    "hand_l_distal_joint": (-1.0, -0.087),
    "hand_r_distal_joint": (-1.0, -0.087),
}

# Motor angles for the two commanded states. Chosen to sit inside the range over
# which every driven joint's mimic target stays within its own limits --
# [-0.798, 1.153] -- so no target is ever clamped and the drives never fight.
# (The upper bound comes from hand_l/r_distal_joint: -1.0 * 1.153 - 0.087 is
# exactly its -1.24 lower limit.)
GRIPPER_OPEN_MOTOR = 1.10
GRIPPER_CLOSED_MOTOR = -0.70

# Fingertip separations, MEASURED in simulation by scripts/validate_robot.py
# rather than assumed. The open value cross-validates well against hsr_sim's
# independent runtime-FK measurement on the same robot (0.141 m vs 0.1432 m
# here). The closed value is deliberately tighter than hsr_sim's 0.087 m:
# freeing the spring sub-loop lets the fingers actually close instead of
# deadlocking against each other. That matters practically -- hsr_sim had to
# enlarge its target object from 6 cm to 10 cm because its gripper could not
# close far enough to grasp the smaller one.
GRIPPER_FINGERTIP_SPAN_OPEN = 0.1432
GRIPPER_FINGERTIP_SPAN_CLOSED = 0.0632


def gripper_targets(motor_value: float) -> dict[str, float]:
    """Target dict for the five DRIVEN gripper joints at a motor angle.

    The four passive spring-sub-loop joints are deliberately absent: they are
    free DOFs, and commanding them is what over-constrains the linkage.
    """
    lo, hi = _GRIPPER_LIMITS["hand_motor_joint"]
    motor = min(max(motor_value, lo), hi)
    targets = {"hand_motor_joint": motor}
    for name, (mult, offset) in _GRIPPER_MIMIC.items():
        j_lo, j_hi = _GRIPPER_LIMITS[name]
        targets[name] = min(max(mult * motor + offset, j_lo), j_hi)
    return targets


GRIPPER_OPEN_TARGETS = gripper_targets(GRIPPER_OPEN_MOTOR)
GRIPPER_CLOSED_TARGETS = gripper_targets(GRIPPER_CLOSED_MOTOR)


def torso_target(arm_lift_value: float) -> float:
    """Torso-lift position implied by an arm-lift position (URDF mimic, x0.5)."""
    return TORSO_LIFT_RATIO * arm_lift_value


# ============================================================================
# Home pose
# ============================================================================
# arm_flex_joint sits at -0.05 rather than 0.0 on purpose. Its range is
# [-2.62, 0.0], so 0.0 is the joint's own UPPER LIMIT, not an interior point.
# hsr_sim reproduced a concrete failure from starting there: a differential-IK
# solve seeded exactly on a limit has every exploratory step clamped straight
# back onto the boundary, and its orientation error grew over 2000 iterations
# instead of shrinking. The nudge is visually identical ("arm up") and costs
# nothing, so HSRLab keeps it for the IK action variants.
HOME_JOINT_POS = {
    "odom_x_joint": 0.0,
    "odom_y_joint": 0.0,
    "odom_t_joint": 0.0,
    "arm_lift_joint": 0.0,
    "arm_flex_joint": -0.05,
    "arm_roll_joint": 0.0,
    "wrist_flex_joint": 0.0,
    "wrist_roll_joint": 0.0,
    "head_pan_joint": 0.0,
    "head_tilt_joint": 0.0,
    "torso_lift_joint": torso_target(0.0),
    **GRIPPER_OPEN_TARGETS,
    # Passive spring sub-loop starts undeflected.
    "hand_l_spring_proximal_joint": 0.0,
    "hand_r_spring_proximal_joint": 0.0,
    "hand_l_mimic_distal_joint": 0.0,
    "hand_r_mimic_distal_joint": 0.0,
    # Wheels and casters are passive; start them at rest.
    "base_roll_joint": 0.0,
    "base_.*_drive_wheel_joint": 0.0,
    "base_.*_passive_wheel_.*": 0.0,
}

# ============================================================================
# Articulation configuration
# ============================================================================
# Gains below come from hsr_sim's URDF_DRIVE_GAINS, which were sized empirically
# against this robot's real per-link masses. Its comment on the damping is worth
# preserving: raising damping only on the two joints that visibly oscillated
# (arm_lift, arm_roll) reduced but did not remove a sustained ~0.03-0.04 rad/s
# limit cycle, because the oscillation was sustained by energy exchange through
# the kinematic chain rather than confined to one joint. Damping is therefore
# raised across the whole arm/wrist chain, not selectively.
_ARM_STIFFNESS = {
    "arm_lift_joint": 1.0e4,
    "arm_flex_joint": 4.0e3,
    "arm_roll_joint": 2.0e3,
    "wrist_flex_joint": 1.5e3,
    "wrist_roll_joint": 1.5e3,
}
_ARM_DAMPING = {
    "arm_lift_joint": 4.5e3,
    "arm_flex_joint": 1.8e3,
    "arm_roll_joint": 9.0e2,
    "wrist_flex_joint": 7.0e2,
    "wrist_roll_joint": 7.0e2,
}
_ARM_EFFORT = {
    "arm_lift_joint": 1.5e3,
    "arm_flex_joint": 8.0e2,
    "arm_roll_joint": 4.0e2,
    "wrist_flex_joint": 2.0e2,
    "wrist_roll_joint": 1.5e2,
}


# --- On velocity limits (deliberately NOT set here) --------------------------
# HSRLab does not set `velocity_limit_sim` on any actuator, and that is a
# considered decision rather than an omission.
#
# A 512-env Grasp run diverged (joint speeds of order 2.6e11 rad/s, critic value
# loss `inf`, NaN observation, training aborted at iteration 91 of 400), and the
# obvious response was to add velocity rails. Two attempts, both wrong:
#
#   1. Rails at 5x the URDF's declared limits BOUND healthy motion. `arm_lift`
#      and `torso_lift` run above their URDF values in sim, so the rails clipped
#      the arm and cost real performance: HSR-Reach-v0 fell from 0.70 +/- 0.07
#      to 0.61 +/- 0.10 success across the same three seeds and checkpoints.
#
#   2. Rails at ~10x the measured peaks did not bind -- because they RELAXED the
#      limits the converted USD already enforces. Measured with no rails set,
#      arm_roll peaks at exactly 2.001, wrist at 1.500, arm_flex at 1.201: the
#      USD's own limits, binding. Setting 20/15/12 removed them, producing a
#      faster and less faithful robot and shifting the baseline again (seed 43
#      0.76 -> 0.90, seed 44 0.71 -> 0.64).
#
# The USD's limits are correct and already active; leave them alone. Divergence
# is caught instead by the `robot_diverged` termination in the task config,
# which resets an environment while its state is still finite -- and which is
# the only intervention here shown to address the actual failure. Verify with
# `scripts/measure_joint_velocities.py` before revisiting this.


def spawn_hsr_from_usd(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Clone-aware entry point; see :func:`_spawn_hsr_with_contact_reports`.

    The ``clone`` decorator is applied here, at call time, not at import: touching
    ``isaaclab.sim.utils`` imports ``pxr``, and this module is imported when the
    trainer registers tasks, BEFORE the app launches. Decorating at import aborted
    every training run with ``free(): invalid pointer``.
    """
    from isaaclab.sim.utils import clone

    return clone(_spawn_hsr_with_contact_reports)(prim_path, cfg, translation, orientation, **kwargs)


#: Surface friction the URDF's own Gazebo tags specify, which the URDF importer DROPS.
#:
#: Verified absent from the converted asset rather than assumed: across
#: ``hsrb4s_hsrlab_mipj.usda`` and all four of its payload layers, ``staticFriction`` appears 0
#: times and ``PhysicsMaterial`` 0 times, and the only ``material:binding`` entries are visual. So
#: every robot contact runs on the PhysX scene default while the robot's own description says
#: otherwise. Recorded as gap 6 in ``docs/sim_to_real.md``; measured consequence in
#: ``sim_to_real_critical_path.md`` §0n.
#:
#: Extracted from both URDFs, which agree exactly: 13 links at 1.0 (every hand link and both drive
#: wheels), 19-20 at 0.9 (the shell), 2 at 0.1 (the passive caster rollers). ``mu1 == mu2``
#: throughout, so the surfaces are isotropic.
#:
#: **Stated interpretation, not a measurement:** Gazebo's ``mu`` does not distinguish static from
#: dynamic friction, so each value is used for both. A real surface has static > dynamic; nothing
#: in the robot's description says by how much, and inventing a ratio would be worse than using
#: the one number it does give.
#:
#: Only bodies that SURVIVE fixed-joint merging are listed -- a frame that gets merged has no
#: collider of its own to bind, and its geometry lands in the body that absorbed it.
URDF_SURFACE_FRICTION: dict[str, float] = {
    # 1.0 -- the gripping surfaces and the drive wheels
    "hand_l_proximal_link": 1.0,
    "hand_r_proximal_link": 1.0,
    "hand_l_spring_proximal_link": 1.0,
    "hand_r_spring_proximal_link": 1.0,
    "hand_l_mimic_distal_link": 1.0,
    "hand_r_mimic_distal_link": 1.0,
    "hand_l_distal_link": 1.0,
    "hand_r_distal_link": 1.0,
    "base_l_drive_wheel_link": 1.0,
    "base_r_drive_wheel_link": 1.0,
    # 0.9 -- the shell. `hand_palm_link` is merged into the wrist body, whose own value is also
    # 0.9, so the absorbed geometry ends up correct either way.
    "base_link": 0.9,
    "base_roll_link": 0.9,
    "torso_lift_link": 0.9,
    "arm_lift_link": 0.9,
    "arm_flex_link": 0.9,
    "arm_roll_link": 0.9,
    "wrist_flex_link": 0.9,
    "head_pan_link": 0.9,
    "head_tilt_link": 0.9,
    # 0.1 -- the passive caster rollers, which are meant to slide
    "base_l_passive_wheel_z_link": 0.1,
    "base_r_passive_wheel_z_link": 0.1,
}


def _spawn_hsr_with_contact_reports(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn the HSR, then enable PhysX contact reporting on ``cfg.contact_report_bodies``.

    Needed because this USD NESTS its rigid bodies along the kinematic chain
    (Geometry/odom_root_link/.../wrist_roll_link/hand_l_proximal_link/...), and
    Isaac Lab's ``activate_contact_sensors`` stops descending at the first rigid
    body it meets on the assumption that bodies never nest. Measured: a
    ContactSensor on ``hand_l_distal_link`` failed at startup with "could not
    find any bodies with contact reporter API". Applied here, before the clone
    decorator copies the prim to the other environments, so every copy has it.
    """
    from pxr import Sdf, UsdPhysics

    from isaaclab.sim.spawners.from_files.from_files import _spawn_from_usd_file

    prim = _spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
    stage = prim.GetStage()
    for name in cfg.contact_report_bodies:
        # Resolved by SEARCHING the spawned subtree, not by indexing BODY_REL_PATHS.
        #
        # A live stage exists here, so the config-time path map buys nothing -- and it was what
        # made this function HSR-B-only. BODY_REL_PATHS encodes HSR-B's chain, in which the wrist
        # body is `wrist_roll_link`; on HSR-C fixed-joint merging keeps `wrist_ft_sensor_mount_link`
        # instead, so every hand path differs below the wrist and the lookup resolved to an invalid
        # prim. Measured as `HSR contact reporting: 'hand_l_distal_link' is not a rigid body at .`
        # -- an empty path, because `GetPrimAtPath` on a non-existent path returns an invalid prim
        # rather than raising.
        #
        # The search returns the identical prim for HSR-B, so its behaviour is unchanged; it just
        # stops asserting which robot this is. `resolve_body_prim_path` also raises with a message
        # naming fixed-joint merging, which is the usual reason a body is absent.
        try:
            body = stage.GetPrimAtPath(resolve_body_prim_path(stage, prim_path, name))
        except LookupError as exc:
            raise ValueError(f"HSR contact reporting: {exc}") from exc
        if not body.IsValid() or not body.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(f"HSR contact reporting: {name!r} is not a rigid body at {body.GetPath()}.")
        applied = body.GetAppliedSchemas()
        for schema in ("PhysxRigidBodyAPI", "PhysxContactReportAPI"):
            if schema not in applied:
                body.AddAppliedSchema(schema)
        body.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float).Set(0.0)
    _bind_surface_friction(stage, prim_path, getattr(cfg, "surface_friction", None))
    return prim


def _bind_surface_friction(stage, prim_path: str, friction: dict[str, float] | None) -> None:
    """Bind PhysX materials to the robot's colliders, from the URDF's dropped Gazebo friction.

    One material per DISTINCT value rather than one per body, so a 21-body map creates 3 prims.

    ``stronger_than_descendants=False`` on every binding, which matters because this USD nests its
    rigid bodies along the kinematic chain: ``base_link`` is an ancestor of the fingers. With the
    stronger form, binding the shell's 0.9 to ``base_link`` would override the fingers' 1.0 no
    matter what order the bindings happen in. The weaker form gives nearest-ancestor semantics --
    the closest binding wins -- so each body gets its own value and bodies absent from the map
    inherit their nearest listed ancestor's, which is the right default for a merged frame.
    """
    if not friction:
        return
    from pxr import UsdShade

    from isaaclab.sim import spawners as _spawners

    materials_root = f"{prim_path}/HSRLabSurfaceMaterials"
    made: dict[float, str] = {}
    # SHALLOWEST FIRST. `bind_physics_material` is `apply_nested`, so it writes a DIRECT binding
    # onto every collider beneath the prim -- not an inheritable one. In a USD that nests its rigid
    # bodies along the kinematic chain, `base_link` is an ancestor of the fingers and the wheels, so
    # binding it after them overwrites what they were given. Measured before this sort existed:
    # `base_l_drive_wheel_link` came out bound to `mu_0_9` when its own value is 1.0, because
    # `base_link` (0.9) happened to be bound later. Sorting by path depth makes the deepest binding
    # the last one written, so each body ends up with its own value.
    resolved: list[tuple[int, str, str, float]] = []
    for name, mu in friction.items():
        try:
            body_path = resolve_body_prim_path(stage, prim_path, name)
        except LookupError as exc:
            raise ValueError(
                f"HSR surface friction: {exc} Remove it from URDF_SURFACE_FRICTION, or pass a "
                "surface_friction map that matches this robot's surviving bodies."
            ) from exc
        resolved.append((str(body_path).count("/"), name, str(body_path), mu))
    for _, name, body_path, mu in sorted(resolved):
        if mu not in made:
            # Isotropic, zero restitution: the URDF gives mu1 == mu2 and says nothing about bounce.
            path = f"{materials_root}/mu_{str(mu).replace('.', '_')}"
            _spawners.materials.spawn_rigid_body_material(
                path,
                _spawners.materials.RigidBodyMaterialCfg(
                    static_friction=mu, dynamic_friction=mu, restitution=0.0
                ),
            )
            made[mu] = path
        body = stage.GetPrimAtPath(body_path)
        material = UsdShade.Material(stage.GetPrimAtPath(made[mu]))
        # Bound on the BODY prim, with purpose "physics", and left to INHERIT down to the
        # colliders. Isaac Lab's `bind_physics_material` cannot do this job: it is `apply_nested`
        # and writes a direct binding onto each collider it finds, but 16 of this robot's 21
        # colliders are the collision MESHES, and those are USD *instance proxies*
        # (`/__Prototype_7/l_distal` and friends) which USD forbids authoring on. Measured with
        # that helper: 5 of 21 colliders bound -- the non-instanced primitive shapes only, so the
        # wheels and casters got their values and **every finger silently kept the scene
        # default**, which is the one surface this whole change exists for.
        #
        # Inheritance is the supported mechanism for exactly this: a physics material bound to an
        # ancestor applies to descendant colliders, instanced or not. `weakerThanDescendants` keeps
        # nearest-ancestor semantics so a deeper body still overrides a shallower one.
        UsdShade.MaterialBindingAPI(body).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )


@configclass
class HSRUsdFileCfg(sim_utils.UsdFileCfg):
    """UsdFileCfg that can enable contact reporting on nested HSR bodies. See :func:`spawn_hsr_from_usd`."""

    func: Callable = spawn_hsr_from_usd
    contact_report_bodies: list[str] = []
    surface_friction: dict[str, float] | None = None
    """Body name -> friction coefficient, bound as a PhysX material at spawn.

    ``None`` (the default) leaves the asset exactly as it is, so every published number keeps its
    plant. :data:`URDF_SURFACE_FRICTION` is the robot's own description."""


def hsr_articulation_cfg(usd_path: str | None = None, prim_path: str = "{ENV_REGEX_NS}/Robot",
                         contact_report_bodies: list[str] | None = None,
                         surface_friction: dict[str, float] | None = None) -> ArticulationCfg:
    """Build the HSR :class:`ArticulationCfg`, optionally against a custom USD.

    ``contact_report_bodies`` enables PhysX contact reporting on those bodies
    (names from ``BODY_REL_PATHS``), for ContactSensors. Off by default, so the
    published Reach and Grasp tasks spawn exactly as before.

    ``surface_friction`` binds PhysX materials to the robot's colliders --
    :data:`URDF_SURFACE_FRICTION` is the robot's own Gazebo values, which the URDF importer
    drops. Also off by default, and for the same reason: every published number was measured on
    an asset with no physics material at all, and this changes the plant.
    """
    needs_hook = bool(contact_report_bodies) or bool(surface_friction)
    spawn_cls = HSRUsdFileCfg if needs_hook else sim_utils.UsdFileCfg
    extra: dict = {}
    if needs_hook:
        # Both fields always present on the hook path, so the hook never reads a missing attribute.
        extra["contact_report_bodies"] = list(contact_report_bodies or [])
        extra["surface_friction"] = dict(surface_friction) if surface_friction else None
    return ArticulationCfg(
        prim_path=prim_path,
        spawn=spawn_cls(
            **extra,
            usd_path=usd_path or default_usd_path(),
            activate_contact_sensors=True,
            # The PhysX-specific schema cfgs, not the deprecated
            # sim_utils.RigidBodyPropertiesCfg / ArticulationRootPropertiesCfg.
            # Isaac Lab 3.0 split these into solver-common base classes and
            # backend-specific subclasses; the old names still work but warn on
            # every import and are removed in 4.0. Solver iteration counts and
            # self-collision are PhysX properties, so they belong here.
            rigid_props=PhysxRigidBodyPropertiesCfg(
                disable_gravity=False,
                max_depenetration_velocity=5.0,
            ),
            articulation_props=PhysxArticulationRootPropertiesCfg(
                # HSR's own arms and torso pass close to its body; self-collision
                # makes the 30-body articulation far more expensive and, with the
                # coarse convex-hull colliders derived from the visual meshes,
                # produces false contacts. Off by default, matching Isaac Lab's
                # own manipulator configs; scripts/validate_robot.py exercises a
                # self-collision case explicitly with it enabled.
                enabled_self_collisions=False,
                # hsr_sim traced a catastrophic articulation blow-up (joint
                # values reaching 1e7-1e13 within ~130 physics steps) to PhysX's
                # default solver iteration counts (4 position / 1 velocity) being
                # too low for this ~30-body / 29-DOF chain. It confirmed the
                # diagnosis by reproducing the explosion with a fully rigid,
                # driveless variant -- ruling out gains and mass ratios -- and
                # confirmed the fix by raising the counts alone.
                solver_position_iteration_count=32,
                solver_velocity_iteration_count=8,
            ),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            # XYZW in Isaac Lab 3.0. Identity is (0,0,0,1), not (1,0,0,0).
            rot=(0.0, 0.0, 0.0, 1.0),
            joint_pos=dict(HOME_JOINT_POS),
            joint_vel={".*": 0.0},
        ),
        actuators={
            # Velocity control: stiffness 0 means the drive tracks a velocity
            # target through `damping` alone. This is Isaac Lab's own convention
            # for a holonomic base (cf. RIDGEBACK_FRANKA_PANDA_CFG) and is what
            # lets a stock JointVelocityActionCfg deliver (vx, vy, wz).
            "base": ImplicitActuatorCfg(
                joint_names_expr=BASE_JOINTS,
                stiffness=0.0,
                damping=1.0e4,
                effort_limit_sim=2.0e3,
            ),
            # Position-controlled, but never commanded independently: its target
            # is written as 0.5 x arm_lift by hsrlab.mdp.actions.HSRArmAction.
            # The URDF's own effort limit here is a flat placeholder (100 N, the
            # same value it gives every non-base joint), so it is overridden.
            "torso": ImplicitActuatorCfg(
                joint_names_expr=TORSO_JOINTS,
                stiffness=5.0e3,
                damping=1.0e3,
                effort_limit_sim=1.0e3,
            ),
            "arm": ImplicitActuatorCfg(
                joint_names_expr=ARM_CHAIN_JOINTS,
                stiffness=_ARM_STIFFNESS,
                damping=_ARM_DAMPING,
                effort_limit_sim=_ARM_EFFORT,
            ),
            "head": ImplicitActuatorCfg(
                joint_names_expr=HEAD_JOINTS,
                stiffness=5.0e2,
                damping=5.0e1,
                effort_limit_sim=5.0e1,
            ),
            # Force-limited so the fingers squeeze rather than crush or launch.
            #
            # `armature` is load-bearing here, not decoration. Correcting the
            # gripper links' bogus placeholder inertias (0.015 kg*m^2 on parts a
            # few centimetres across) dropped them to ~4e-7 kg*m^2, and driving
            # a 4e-7 inertia at stiffness 500 gives an undamped natural
            # frequency of ~35,000 rad/s -- roughly 290 times the physics rate.
            # Measured result: the linkage diverged 0.035 -> 744 -> 3.3e6 -> NaN
            # within 200 steps, the same exponential signature hsr_sim traced to
            # solver iteration counts. Armature adds inertia at the JOINT, which
            # is physically what a geared actuator's reflected rotor inertia is,
            # and it restores stability without falsifying any link mass. Swept
            # SWEPT TWICE, and the first sweep was wrong. It moved a gripper
            # opening and closing in FREE SPACE and concluded "every value
            # >= 1e-3 is stable", so 1e-2 was chosen for margin. That never
            # tested the loaded case -- squeezing an object while the arm lifts
            # against it -- where the stability cliff sits between 1e-2 and
            # 2e-2, an order of magnitude above where the free-space sweep said
            # it was.
            #
            # Measured with `scripts/measure_divergence_rate.py`, 256 envs x 600
            # steps under a fixed grasping policy (the instability only appears
            # once a policy actually grasps; random actions peak at a harmless
            # 8 rad/s and reveal nothing):
            #
            #     armature   envs diverged   peak |joint velocity|
            #     1e-2           15.62%        1.3e13 rad/s
            #     2e-2            0.78%        106.4 rad/s
            #     5e-2            0.78%         67.5 rad/s
            #     1e-1            1.17%         72.2 rad/s
            #
            # 1e-2 is what crashed five 512-env training runs with NaN
            # observations, NaN rewards and an `inf` critic. 5e-2 is chosen for
            # the lowest peak velocity; the instrument carries about +/-1.5
            # points of run-to-run noise, so 2e-2 and 5e-2 are indistinguishable
            # on rate alone. The scripted grasp still lifts the cube at 5e-2
            # (+0.2047 m, held at 0.0303 m), so the added joint inertia does not
            # cost the grasp.
            "gripper": ImplicitActuatorCfg(
                joint_names_expr=GRIPPER_DRIVEN_JOINTS,
                stiffness=5.0e2,
                damping=1.0e2,
                effort_limit_sim=2.0e1,
                armature=5.0e-2,
            ),
            # The compliant spring sub-loop: free DOFs with light damping, which
            # is what they are on hardware. Commanding them over-constrains the
            # linkage (see GRIPPER_PASSIVE_JOINTS).
            "gripper_passive": ImplicitActuatorCfg(
                joint_names_expr=GRIPPER_PASSIVE_JOINTS,
                stiffness=0.0,
                damping=5.0e-1,
                effort_limit_sim=2.0e1,
                armature=5.0e-2,
            ),
            # Free-spinning. An explicit zero-stiffness group is clearer than
            # leaving these unconfigured, which only produces a runtime warning.
            "passive_wheels": ImplicitActuatorCfg(
                joint_names_expr=PASSIVE_BASE_JOINTS,
                stiffness=0.0,
                damping=1.0,
                effort_limit_sim=1.0e1,
            ),
        },
    )


HSR_CFG: ArticulationCfg = hsr_articulation_cfg()
"""Default HSR articulation: real base mass, corrected inertias, holonomic
planar base, fixed-joint merging on, PhysX backend."""


# ============================================================================
# Prim path resolution
# ============================================================================
# The converted USD does NOT put bodies directly under the spawn prim. The
# importer nests everything under a "Geometry" scope and mirrors the kinematic
# tree, so `base_link` lives at
#   /World/Robot/Geometry/odom_root_link/odom_x_link/odom_y_link/base_link
# Hard-coding those paths is how the predecessor project ended up with a
# 9-segment string constant that had to be re-derived whenever the chain
# changed. Resolving them from the live stage instead means the code keeps
# working if the importer's layout shifts.
BODY_SCOPE = "Geometry"


def resolve_body_prim_path(stage, root_prim_path: str, body_name: str) -> str:
    """Find the full prim path of a rigid body inside a spawned HSR.

    Args:
        stage: The USD stage (``SimulationContext.stage``).
        root_prim_path: Where the robot was spawned, e.g. ``/World/Robot``.
        body_name: Articulation body name, e.g. ``wrist_roll_link``.

    Raises:
        LookupError: If the body is absent -- which for a merged-away frame
            such as ``hand_palm_link`` is the expected outcome, and the message
            says so rather than leaving the caller to guess.
    """
    from pxr import Usd, UsdPhysics

    root = stage.GetPrimAtPath(root_prim_path)
    if not root.IsValid():
        raise LookupError(f"No prim at {root_prim_path!r}; was the robot spawned?")
    for prim in Usd.PrimRange(root):
        if prim.GetName() == body_name and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            return str(prim.GetPath())
    raise LookupError(
        f"No rigid body named {body_name!r} under {root_prim_path!r}. If this is a frame welded by a "
        "fixed joint (hand_palm_link, head_rgbd_sensor_link, the *_finger_tip_frames), fixed-joint "
        "merging folded it into its parent -- use the parent body plus an offset instead."
    )


# ----------------------------------------------------------------------------
# Config-time prim paths
# ----------------------------------------------------------------------------
# :func:`resolve_body_prim_path` needs a live stage, but ``FrameTransformerCfg``
# and ``CameraCfg`` need their paths when the CONFIG is built, before anything
# is spawned. So the kinematic chain is also expressed statically here.
#
# These are checked, not trusted: ``scripts/inspect_hsr.py`` asserts that every
# entry resolves to the same prim the stage-based lookup finds, so a change in
# the importer's layout fails loudly instead of silently pointing a sensor at
# nothing.
_CHAIN = {
    "odom_root_link": f"{BODY_SCOPE}/odom_root_link",
}
_CHAIN["odom_x_link"] = f"{_CHAIN['odom_root_link']}/odom_x_link"
_CHAIN["odom_y_link"] = f"{_CHAIN['odom_x_link']}/odom_y_link"
_CHAIN["base_link"] = f"{_CHAIN['odom_y_link']}/base_link"
_CHAIN["torso_lift_link"] = f"{_CHAIN['base_link']}/torso_lift_link"
_CHAIN["head_pan_link"] = f"{_CHAIN['torso_lift_link']}/head_pan_link"
_CHAIN["head_tilt_link"] = f"{_CHAIN['head_pan_link']}/head_tilt_link"
_CHAIN["arm_lift_link"] = f"{_CHAIN['base_link']}/arm_lift_link"
_CHAIN["arm_flex_link"] = f"{_CHAIN['arm_lift_link']}/arm_flex_link"
_CHAIN["arm_roll_link"] = f"{_CHAIN['arm_flex_link']}/arm_roll_link"
_CHAIN["wrist_flex_link"] = f"{_CHAIN['arm_roll_link']}/wrist_flex_link"
_CHAIN["wrist_roll_link"] = f"{_CHAIN['wrist_flex_link']}/wrist_roll_link"
for _side in ("l", "r"):
    _CHAIN[f"hand_{_side}_proximal_link"] = f"{_CHAIN['wrist_roll_link']}/hand_{_side}_proximal_link"
    _CHAIN[f"hand_{_side}_spring_proximal_link"] = (
        f"{_CHAIN[f'hand_{_side}_proximal_link']}/hand_{_side}_spring_proximal_link")
    _CHAIN[f"hand_{_side}_mimic_distal_link"] = (
        f"{_CHAIN[f'hand_{_side}_spring_proximal_link']}/hand_{_side}_mimic_distal_link")
    _CHAIN[f"hand_{_side}_distal_link"] = (
        f"{_CHAIN[f'hand_{_side}_mimic_distal_link']}/hand_{_side}_distal_link")

BODY_REL_PATHS: dict[str, str] = dict(_CHAIN)
"""Prim path of each body, relative to the robot's spawn prim."""


# ----------------------------------------------------------------------------
# HSR-Reach-v0 command sampling box
# ----------------------------------------------------------------------------
# Position ranges are the 10th-90th percentile of the end effector's MEASURED
# reachable envelope, in the base_link frame -- produced by
# `scripts/measure_workspace.py` sampling the five arm/wrist joints uniformly
# with the torso coupled as on hardware. Percentiles rather than min/max
# because uniform joint sampling concentrates points in the middle of the
# envelope: the extremes are reachable from only a handful of configurations,
# so commanding them would give a task that is unsolvable most of the time and
# would look like an RL failure rather than a specification error.
#
# Measured envelope (3000 samples, base_link frame, arm-only, base at origin):
#   x full [+0.012, +0.627]   p10-p90 [+0.251, +0.596]
#   y full [-0.063, +0.219]   p10-p90 [-0.009, +0.177]
#   z full [+0.043, +1.418]   p10-p90 [+0.308, +1.174]
# The y envelope is strikingly asymmetric, and that is real hardware geometry,
# not a bug: hsrb4s.urdf mounts arm_flex_joint at y=+0.078 off the base
# centreline, so the arm sweeps to the robot's left. A symmetric +/-0.35 m
# guess -- which is what these ranges were before they were measured -- would
# have put most commanded targets outside the arm's reach entirely, and the
# resulting flat success rate would have looked like an RL failure.
#
# The box below is the p10-p90 range shrunk to 80% about its centre, because a
# per-axis box around a non-convex envelope still includes unreachable corners.
#
# Regenerate with:
#     ./hsrlab.sh -p scripts/measure_workspace.py --samples 4000
REACH_COMMAND_RANGES = {
    "pos_x": (0.285, 0.562),
    "pos_y": (0.01, 0.158),
    "pos_z": (0.394, 1.087),
    # Orientation is held FIXED, and is not scored. The HSR's arm is 5-DOF and
    # cannot in general achieve an arbitrary 6-DOF pose -- the predecessor
    # project documented its own IK as "structurally over-determined, not a
    # bug". Rewarding an unsatisfiable orientation target is a permanent
    # gradient pulling against position; measured, it degraded reach
    # performance. An orientation-conditioned reach belongs as its own task
    # with a reachable orientation set.
    "roll": (0.0, 0.0),
    "pitch": (0.0, 0.0),
    "yaw": (-3.14, 3.14),
}
