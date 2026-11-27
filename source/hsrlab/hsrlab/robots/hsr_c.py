# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Toyota HSR-C (``hsrc1s``) articulation configuration -- the lab's actual robot.

Every other HSRLab asset and every published HSRLab number is **HSR-B 4S** (``hsrb4s``). On
2026-10-09 the lab robot was read directly and reports ``ROBOT_VERSION=HSRC-PHASE1``, with
``hsrb_bringup/launch/robot.launch.py`` loading ``hsrc1s.urdf.xacro``. So the deployment target is
a different robot from the one simulated -- recorded as **N22** in internal note known_issues, with
the measurements in `the lab hardware record`.

This module exists so HSR-C can be built and measured **beside** HSR-B rather than instead of it.
:mod:`hsrlab.robots.hsr` is not touched, ``HSR_CFG`` still means HSR-B, and every frozen result
keeps the plant it was measured on.

What is reused and why that is safe
-----------------------------------
The two robots are structurally near-identical: 46 vs 45 links, 45 vs 44 joints, and **every**
joint-name group, body path and ``<mimic>`` relationship in :mod:`hsrlab.robots.hsr` exists in
both, verified against ``third_party/hsrc1s_robot_description.urdf``. The 13 joints the real robot
publishes over ROS are exactly the 13 the policy uses. So the joint groups, the gripper mimic map,
the gripper targets and the body-path chain are imported rather than restated -- a copy would be
13 opportunities to drift apart for no benefit.

What differs, and how each number here was obtained
---------------------------------------------------
Only *geometry* differs, not structure. Each constant below was derived by exact forward kinematics
along the relevant chain of the **expanded** URDF (the one ``robot_state_publisher`` actually
published, so it cannot disagree with the hardware over a macro substitution), and the same
procedure was first run on HSR-B where it reproduced ``hsr.py``'s existing committed constants --
``EE_OFFSET_POS``, ``LEFT_FINGER_TIP_OFFSET`` and ``HEAD_CAMERA_OFFSET_POS`` -- digit for digit.
That agreement is the reason to trust the HSR-C column.

======================================  ======================  ======================
quantity                                HSR-B                   HSR-C
======================================  ======================  ======================
EE parent body                          ``wrist_roll_link``     ``wrist_ft_sensor_mount_link``
palm offset in that body                (0.012, 0, 0.1405)      (0, 0, 0.155)
finger tip offset                       (0.01675, .0193, .0379) (0.0195, .0226, .0409)
head RGBD offset                        (-.079796, .022, .2152) (-.0786, .022, .248)
``arm_lift_link`` height                0.340                   0.350
``arm_roll_joint`` range                [-2.09, 3.84] (5.93)    [-1.92, 3.67] (5.59)
``wrist_flex_joint`` range              [-1.92, 1.22]           [-1.75, 1.22]
======================================  ======================  ======================

**The EE parent body changes, and that is not cosmetic.** HSR-C adds a
``wrist_ft_sensor_mount_link`` and a ``wrist_ft_sensor_frame_inverse_joint``, so fixed-joint
merging collapses the wrist chain differently: ``wrist_roll_link`` does **not** survive on HSR-C,
while ``wrist_ft_sensor_mount_link`` does. Measured on the converted asset with
``scripts/inspect_hsr.py`` -- HSR-B reports ``ok wrist_roll_link``, HSR-C reports ``absent``. Both
still yield 30 bodies and 0 unconfigured joints. The two surviving bodies are **coincident in
position** and differ only by the 180 deg yaw that both robots already carry into the palm, which
is why the offset is a clean (0, 0, 0.155) rather than something that also has to undo a rotation.

Had this gone unnoticed, every end-effector observation and reward on HSR-C would have silently
attached to a body that does not exist, or to the wrong one.

**`arm_roll_joint` is narrowed, not rotated.** HSR-B spans 5.93 rad, HSR-C 5.59: 0.17 rad is
pulled in at EACH end about an unchanged midpoint of +0.875 rad. So a *span* check catches it and a
midpoint check does not, and HSR-C's travel is a strict subset of HSR-B's on every arm joint --
meaning an HSR-B-trained policy overshoots at both ends but never under-explores. The converted
asset carries the correct HSR-C limits -- confirmed in the ``inspect_hsr.py`` joint table, which
reports ``arm_roll [-1.920, 3.670]`` and ``wrist_flex [-1.750, 1.220]``.

What is NOT yet validated for this robot
----------------------------------------
Stated explicitly, because reusing a number is not the same as having checked it:

- **Actuator gains.** ``hsr.py``'s per-joint stiffness/damping/effort were tuned against HSR-B's
  per-link masses. They are reused here unchanged so that the HSR-B -> HSR-C comparison has one
  variable, not two. HSR-C's ``arm_lift_joint`` and ``torso_lift_joint`` declare 300 N effort
  against HSR-B's 100, so the real actuators are not identical and these gains should be
  revisited once the geometry swap has been measured.
- **``REACH_COMMAND_RANGES``.** Deliberately NOT re-exported. HSR-B's ranges came from a measured
  reachable envelope; HSR-C's hand sits ~24 mm further out with a narrower ``arm_roll`` window,
  so they do not transfer. Re-measure before training Reach on this robot.
- **Finger pad offsets.** ``hsr.py``'s ``LEFT/RIGHT_FINGER_PAD_OFFSET`` were measured from HSR-B
  collider bounds. They are not re-exported here. They currently have no consumers -- the live
  grasp criterion reads distal-link body positions with no offset
  (``mdp/rewards.py:249-277``), which is the robot-portable choice -- so nothing is broken by
  their absence, and inventing HSR-C values without measuring colliders would be worse.
- **Grasp span constants.** ``grasp_min_span`` and friends are keyed to HSR-B's hand. Measured
  finger separation at the home pose is 0.137847 m on HSR-C against 0.138894 m on HSR-B, so they
  are close but not equal, and a hardware calibration against the 5 cm task cube is still owed
  (`the lab hardware record` §10.3).
"""

from __future__ import annotations

from isaaclab.assets import ArticulationCfg

from ..assets.hsr_usd import default_usd_path
from . import hsr as _b

# ----------------------------------------------------------------------------
# Reused verbatim from HSR-B. Every name verified present in
# third_party/hsrc1s_robot_description.urdf.
# ----------------------------------------------------------------------------
BASE_JOINTS = _b.BASE_JOINTS
TORSO_JOINTS = _b.TORSO_JOINTS
TORSO_LIFT_JOINT = _b.TORSO_LIFT_JOINT
ARM_LIFT_JOINT = _b.ARM_LIFT_JOINT
TORSO_LIFT_RATIO = _b.TORSO_LIFT_RATIO
ARM_JOINTS = _b.ARM_JOINTS
WRIST_JOINTS = _b.WRIST_JOINTS
ARM_CHAIN_JOINTS = _b.ARM_CHAIN_JOINTS
HEAD_JOINTS = _b.HEAD_JOINTS
GRIPPER_DRIVE_JOINT = _b.GRIPPER_DRIVE_JOINT
GRIPPER_DRIVEN_JOINTS = _b.GRIPPER_DRIVEN_JOINTS
GRIPPER_PASSIVE_JOINTS = _b.GRIPPER_PASSIVE_JOINTS
PASSIVE_BASE_JOINTS = _b.PASSIVE_BASE_JOINTS
HOME_JOINT_POS = _b.HOME_JOINT_POS

LEFT_FINGER_BODY = _b.LEFT_FINGER_BODY
RIGHT_FINGER_BODY = _b.RIGHT_FINGER_BODY
HEAD_CAMERA_PARENT_BODY = _b.HEAD_CAMERA_PARENT_BODY
HEAD_CAMERA_OFFSET_ROT = _b.HEAD_CAMERA_OFFSET_ROT
HEAD_CAMERA_CONVENTION = _b.HEAD_CAMERA_CONVENTION

ROBOT = "hsrc1s"

# ----------------------------------------------------------------------------
# HSR-C geometry. See the module docstring for how each was derived.
# ----------------------------------------------------------------------------
EE_PARENT_BODY = "wrist_ft_sensor_mount_link"
"""The body the end-effector frame hangs off.

NOT ``wrist_roll_link``, which fixed-joint merging removes on HSR-C. This body is coincident with
where HSR-B's ``wrist_roll_link`` sits; only the name and the surviving chain differ.
"""

EE_OFFSET_POS = (0.0, 0.0, 0.155)
"""``hand_palm_link`` relative to :data:`EE_PARENT_BODY`.

From the expanded URDF chain ``wrist_ft_sensor_frame_joint`` ->
``wrist_ft_sensor_frame_inverse_joint`` -> ``hand_palm_joint``. The first two cancel exactly -- the
inverse joint's +0.1 m is applied through a 180 deg x-rotation -- so the net is the raw
``hand_palm_joint`` origin. HSR-B's equivalent is (0.012, 0, 0.1405): HSR-C's palm sits 14.5 mm
further out and 12 mm less forward.
"""

EE_OFFSET_ROT = _b.EE_OFFSET_ROT
"""Identical to HSR-B: 180 deg about yaw, XYZW. Both robots mount the palm flipped."""

LEFT_FINGER_TIP_OFFSET = (0.0195, 0.0226, 0.0409)
RIGHT_FINGER_TIP_OFFSET = (0.0195, -0.0226, 0.0409)
"""``hand_{l,r}_finger_tip_frame`` relative to ``hand_{l,r}_distal_link``.

HSR-B: (0.01675, +/-0.0193, 0.0379). HSR-C's fingers are 3.3 mm wider per side and 3.0 mm longer,
and its distal links sit 16.0 mm further along the wrist axis -- measured on the converted asset,
not only derived.
"""

HAND_CAMERA_POS = (-0.026, 0.0, 0.1584)
"""Hand camera origin in :data:`EE_PARENT_BODY`, composed from the hsrc1s URDF.

HSR-B's committed value is ``(-0.027, 0.0, 0.136)`` in ``wrist_roll_link``
(``pickplace_env_cfg.HAND_CAMERA_POS``), so **the two differ by 22.4 mm in z** -- consistent with
the ~+24 mm shift of the whole vertical chain. A hand-camera arm run on HSR-C with HSR-B's offset
would be looking from 22 mm below where the camera is.

Derivation, which reproduces HSR-B's committed number by the same route: ``hand_palm_joint`` sits
at (0, 0, 0.155) with rpy (0, 0, pi), and ``hand_camera_frame_joint`` at (0.026, 0, 0.0034) in the
palm, so the camera is (0, 0, 0.155) + Rz(pi) (0.026, 0, 0.0034) = (-0.026, 0, 0.1584). Applying
the identical composition to hsrb4s -- palm (0.012, 0, 0.1405), camera (0.039, 0, -0.0045) -- gives
(-0.027, 0, 0.136), the committed value exactly, which is what validates the method.

Expressed in ``wrist_ft_sensor_mount_link`` rather than ``wrist_roll_link``, and the two coincide
on HSR-C: ``wrist_ft_sensor_frame_joint`` (0, 0, 0.1) rpy (pi, 0, 0) followed by
``wrist_ft_sensor_frame_inverse_joint`` (0, 0, 0.1) rpy (-pi, 0, 0) composes to the identity. That
is also why :data:`EE_OFFSET_POS` can be the palm offset unchanged.

**Nominal, not measured.** Both URDFs carry a ``hand_camera_frame``, so the frame was never
missing -- an earlier note that the hand camera is "absent from the URDF" was conflating the frame
with the sensor. What is genuinely unknown is whether the lab's **retrofitted RealSense** sits at
Toyota's nominal frame; the lab hardware record 5 and the 2026-10-14 session item. This value is
the prior to verify against, which makes that a verification rather than a discovery."""

HEAD_CAMERA_OFFSET_POS = (-0.0786, 0.022, 0.248)
"""``head_rgbd_sensor_link`` relative to ``head_tilt_link``.

HSR-B: (-0.079796, 0.022, 0.215172). **HSR-C's head RGBD sits 32.8 mm higher**, which changes
what the camera sees of a table at a given head tilt.

Two cautions for anything that uses this. The real sensor is a **retrofitted RealSense**, not the
Xtion this frame was authored for (``HEAD_RGBD_SENSOR_TYPE=realsense``), so its true mount pose is
unmeasured; and the live intrinsics are fx 386.71 / HFOV 79.22 deg, which is **not** what the
calibration file on the robot says (`the lab hardware record` §11.1). Do not build a perception
model on this frame plus that file.
"""

HEAD_CAMERA_CLIPPING = _b.HEAD_CAMERA_CLIPPING
"""Reused. HSR-B's 0.02 m near plane was chosen because the sensor sits inside the tablet housing;
HSR-C's housing has not been checked, so this is inherited rather than verified."""


def _body_rel_paths() -> dict[str, str]:
    """HSR-C's config-time prim paths, derived from HSR-B's by one substitution.

    ``FrameTransformerCfg`` and ``ContactSensorCfg`` need a prim path at config time, before any
    stage exists, which is why :data:`hsrlab.robots.hsr.BODY_REL_PATHS` is a hard-coded chain
    rather than a call to ``resolve_body_prim_path``.

    Verified against the built asset rather than assumed: every HSR-C body resolves to exactly
    HSR-B's path with ``wrist_roll_link`` replaced by ``wrist_ft_sensor_mount_link``, and the whole
    hand chain below it is unchanged. So the map is derived with a substitution and an assertion,
    not retyped -- a second hard-coded 20-link chain would be 20 chances to drift from the first.

    ``wrist_roll_link`` is dropped from the result because it does not exist on HSR-C; a lookup
    should raise ``KeyError`` rather than silently hand back a path to a body that was merged away.
    """
    out: dict[str, str] = {}
    for name, path in _b.BODY_REL_PATHS.items():
        if name == _b.EE_PARENT_BODY:
            continue
        out[name] = path.replace(_b.EE_PARENT_BODY, EE_PARENT_BODY)
    out[EE_PARENT_BODY] = _b.BODY_REL_PATHS[_b.EE_PARENT_BODY].replace(
        _b.EE_PARENT_BODY, EE_PARENT_BODY
    )
    assert EE_PARENT_BODY in out and _b.EE_PARENT_BODY not in out
    return out


BODY_REL_PATHS: dict[str, str] = _body_rel_paths()
"""Body name -> prim path under the robot root. HSR-B's chain with the wrist body swapped."""


def hsr_c_articulation_cfg(
    usd_path: str | None = None,
    prim_path: str = "{ENV_REGEX_NS}/Robot",
    contact_report_bodies: list[str] | None = None,
    surface_friction: dict[str, float] | None = None,
) -> ArticulationCfg:
    """HSR-C articulation config.

    Delegates to :func:`hsrlab.robots.hsr.hsr_articulation_cfg` with the ``hsrc1s`` asset. The
    actuator groups, PhysX schemas and contact-report hook are HSR-B's, reused deliberately so
    that an HSR-B -> HSR-C comparison changes the robot and nothing else. See the module docstring
    for what that leaves unvalidated.

    ``surface_friction`` is threaded through for the same reason it exists on HSR-B: the converted
    asset carries no physics material, and both URDFs give the same values (1.0 on every hand link
    and both drive wheels, 0.9 shell, 0.1 casters). :data:`hsr.URDF_SURFACE_FRICTION` lists only
    bodies that survive merging on BOTH robots, so it applies unchanged here.
    """
    return _b.hsr_articulation_cfg(
        usd_path=usd_path or default_usd_path(robot=ROBOT),
        prim_path=prim_path,
        contact_report_bodies=contact_report_bodies,
        surface_friction=surface_friction,
    )


HSR_C_CFG: ArticulationCfg = hsr_c_articulation_cfg()
"""Module-level HSR-C articulation. The HSR-B analogue is ``hsr.HSR_CFG``, which is unchanged."""


__all__ = [
    "ARM_CHAIN_JOINTS",
    "BASE_JOINTS",
    "EE_OFFSET_POS",
    "EE_OFFSET_ROT",
    "EE_PARENT_BODY",
    "HEAD_CAMERA_OFFSET_POS",
    "HSR_C_CFG",
    "LEFT_FINGER_TIP_OFFSET",
    "RIGHT_FINGER_TIP_OFFSET",
    "ROBOT",
    "hsr_c_articulation_cfg",
]
