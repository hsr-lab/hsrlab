# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-PickPlace-v0: pick a cube up from the table and place it on a target elsewhere on the table.

Task 3 of the HSRLab benchmark. It reuses HSR-Grasp-v0's scene, object, robot,
grasp geometry and action space unchanged -- a PickPlace policy and a Grasp
policy drive the same joints through the same controller -- and replaces
everything that decides what counts as success:

- **Success is placed-and-released**, not lifted. The stages and thresholds
  live in one tracker (hsrlab.mdp.pickplace), read by the reward, the
  termination and the evaluator alike.
- **A grasp is secure only with bilateral finger contact**, from contact
  sensors on both distal links filtered to the object, held while the object
  is off the table.
- **Height saturates.** Lift pays up to a transport clearance and nothing
  above it; carrying the object much higher is penalised.

Validated by scripted execution before any training: internal file validate_pickplace.py (not released),
internal note pickplace_validation.

The base is fixed, as in Grasp. The target is sampled on the same table, in
the same region the object is, at least 15 cm away from it.
"""

from __future__ import annotations

from dataclasses import MISSING

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import hsrlab.mdp as mdp
from hsrlab.robots import hsr as H
from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

##
# Task geometry
##
OBJECT_REST_Z = G.TABLE_HEIGHT + G.OBJECT_SIZE / 2
"""World z of the cube's centre when it rests on the table."""

ARM_PLANE_Y = 0.078
"""hsrb4s.urdf mounts arm_flex_joint 0.078 m left of the base centreline."""

PICK_REGION = {"x": (0.45, 0.54), "y": (ARM_PLANE_Y - 0.05, ARM_PLANE_Y + 0.05)}
"""Environment-frame box both the object and the target are drawn from.

Narrower in y than HSR-Grasp-v0's (+/-0.12 m), and set by scripted validation,
not chosen. With the base fixed, the HSR's 5-DOF arm keeps the hand vertical
only in its own plane: lateral reach comes from arm_roll, which tilts the hand
by about asin(dy / 0.2 m). A grasp can tolerate that tilt; a PLACE cannot. At
the old +/-0.12 m band a scripted place needed ~40 degrees of tilt, and the
fingertips reached the table before the cube did. +/-0.05 m keeps the tilt
under ~15 degrees. Wider placement is what the mobile task's base is for.

The near edge is x = 0.45 m, also from validation. Over 60 scripted trials
every object spawned at x 0.36-0.40 m was never reached; with the edge at
0.42 m, all 8 remaining grasp failures in 60 trials were objects at x
0.421-0.436 m; and grasps carried toward near targets tilted until the cube
rotated out of the fingers: keeping the hand vertical that close to the robot needs the arm
pointing steeply down with arm_lift near its 0.69 m limit, which barely clears
the table.

The far edge is x = 0.54 m, 2 cm inside the arm's measured 0.562 m reach: with
it at 0.56 m, 9 of the 12 failures in 60 trials started at x 0.52-0.56 m, where
the arm is nearly straight and cannot hold the hand's angle while carrying."""

PLACE_MIN_DISTANCE = 0.07
"""Minimum horizontal distance between the object's start and the target, metres.

1.4 object widths. The region is 0.09 x 0.10 m, so larger separations exist only
near its corners; the command falls back to the farthest of 64 samples when none
qualifies, and validation reports how often."""

BASE_HOLD_STIFFNESS = 1.0e6
"""Position gain holding odom_x/y/t at the reset pose in this fixed-base task (N/m, N*m/rad)."""

TRANSPORT_CLEARANCE = 0.10
"""Height above rest at which the lift reward saturates, metres. Clears the 5 cm cube with margin."""

PICKPLACE_CRITERIA = dict(
    rest_z=OBJECT_REST_Z,
    grasp_threshold=G.GRASP_THRESHOLD,
    grasp_max_span=G.GRASP_MAX_SPAN,
    grasp_min_span=0.06,
    contact_force=0.5,
    lift_min=0.02,
    secure_steps=10,
    place_xy_tolerance=0.03,
    place_z_tolerance=0.01,
    rest_speed=0.05,
    stable_steps=30,
    knock_distance=0.03,
)
"""The success detector. See hsrlab.mdp.pickplace and internal note pickplace_validation for each value."""


@configclass
class PickPlaceSceneCfg(G.HSRGraspSceneCfg):
    finger_contact_l: ContactSensorCfg = MISSING
    finger_contact_r: ContactSensorCfg = MISSING


@configclass
class CommandsCfg:
    place_target = mdp.PlaceTargetCommandCfg(
        resampling_time_range=(1.0e6, 1.0e6),
        debug_vis=True,
        x_range=PICK_REGION["x"],
        y_range=PICK_REGION["y"],
        z=OBJECT_REST_Z,
        min_distance=PLACE_MIN_DISTANCE,
        tolerance=PICKPLACE_CRITERIA["place_xy_tolerance"],
        marker_depth=G.OBJECT_SIZE / 2 - 0.002,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Only quantities a real HSR could produce: encoders, a perceived object position, the task spec."""

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        object_position = ObsTerm(func=mdp.object_position_b, noise=Unoise(n_min=-0.005, n_max=0.005))
        object_ee_offset = ObsTerm(func=mdp.object_ee_offset, noise=Unoise(n_min=-0.005, n_max=0.005))
        fingertip_span = ObsTerm(func=mdp.fingertip_span)
        target_position = ObsTerm(func=mdp.target_position_b)
        object_target_offset = ObsTerm(func=mdp.object_target_offset, noise=Unoise(n_min=-0.005, n_max=0.005))
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            G._sanitise_terms(self)

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Simulator ground truth for the critic. Never available on hardware."""

        ee_pose = ObsTerm(func=mdp.ee_pose_b)
        object_position = ObsTerm(func=mdp.object_position_b)
        object_orientation = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("object")})
        object_lin_vel = ObsTerm(func=mdp.root_lin_vel_w, params={"asset_cfg": SceneEntityCfg("object")})
        object_target_offset = ObsTerm(func=mdp.object_target_offset)
        finger_forces = ObsTerm(func=mdp.finger_object_forces)
        stage_flags = ObsTerm(func=mdp.pickplace_stage_flags)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            G._sanitise_terms(self)

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class RewardsCfg:
    """Staged. Weights are per-step and multiplied by the 1/60 s step time; see internal note pickplace_validation.

    Ordering the rewards a trajectory can collect is what matters, and it is
    checked by the scripted validator rather than argued: holding the object
    on the target pays at most grasped + secure + transport + descend = 38 per
    second, lifting it high over the target about 30, and a released object
    resting on the target pays `placed` = 80. See TerminationsCfg for why the
    episode must not end on success for that ordering to hold.
    """

    # -- before grasp: approach (as HSR-Grasp-v0)
    reaching_far = RewTerm(func=mdp.object_ee_distance_l2, weight=-0.5)
    reaching_coarse = RewTerm(func=mdp.object_ee_distance, weight=1.0, params={"std": 0.30})
    reaching_fine = RewTerm(func=mdp.object_ee_distance, weight=3.0, params={"std": 0.08})
    # -- before grasp: HOW the hand arrives. All four are OFF (weight 0.0) here and in every config that
    #    existed before them, so every published result stays reproducible; HSRPickPlaceApproachEnvCfg is the
    #    only config that switches them on. See hsrlab.mdp.pickplace's "Approach terms" section for the
    #    definitions and outputs/pickplace_behaviour/approach_and_table_contact.md for the measurements.
    #    Each is gated on ~secure_grasp, so none of them appears on either side of the hold-versus-release
    #    ordering (hsrlab.tuning.space) and none can tax the carry, the place-down or the release.
    pregrasp_displacement = RewTerm(func=mdp.pp_pregrasp_displacement, weight=0.0,
                                    params={"max_displacement": 0.30})
    pregrasp_env_contact = RewTerm(func=mdp.pp_pregrasp_env_contact, weight=0.0, params={"min_force": 5.0})
    approach_speed = RewTerm(func=mdp.pp_approach_speed, weight=0.0,
                             params={"near": 0.10, "speed_ref": 0.10, "max_rate": 1.0})
    approach_tilt = RewTerm(func=mdp.pp_approach_tilt, weight=0.0,
                            params={"near": 0.10, "band": 0.03, "speed_ref": 0.10, "max_rate": 1.0})
    # -- grasp
    grasped = RewTerm(func=mdp.pp_grasped, weight=10.0)
    secure_hold = RewTerm(func=mdp.pp_secure_hold, weight=5.0)
    # -- after grasp: lift to clearance, never beyond
    lift_to_clearance = RewTerm(func=mdp.pp_lift_to_clearance, weight=5.0,
                                params={"clearance": TRANSPORT_CLEARANCE})
    overshoot = RewTerm(func=mdp.pp_overshoot, weight=-5.0, params={"height": 0.25, "band": 0.10})
    # -- transport
    transport_coarse = RewTerm(func=mdp.pp_transport, weight=5.0, params={"std": 0.20})
    transport_fine = RewTerm(func=mdp.pp_transport, weight=10.0, params={"std": 0.04})
    # -- place and release
    place_descend = RewTerm(func=mdp.pp_place_descend, weight=8.0, params={"std": 0.03})
    place_descend_coarse = RewTerm(func=mdp.pp_place_descend, weight=4.0, params={"std": 0.10})
    """Added after training: trained policies held the object over the target where the 3 cm term is flat
    (1 - tanh(0.08 / 0.03) = 0.01), so nothing pulled it down. Same coarse/fine pairing as reach and transport."""
    release_on_target = RewTerm(func=mdp.pp_release_on_target, weight=20.0)
    """See hsrlab.mdp.pickplace.pp_release_on_target. On the target, holding pays grasped + secure + transport
    + descend = 42 per second; commanding open pays 20 at once and 100 with ``placed``."""
    placed = RewTerm(func=mdp.pp_placed, weight=80.0)
    success_bonus = RewTerm(func=mdp.pickplace_progress, weight=200.0)
    # -- smoothness and stability (the Grasp stabilisation config's values)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=G.ACTION_RATE_WEIGHT)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2_bounded, weight=-1.0e-4,
        params={"max_velocity": 20.0, "asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)},
    )


@configclass
class TerminationsCfg(G.TerminationsCfg):
    """Grasp's failure terminations. Success deliberately does NOT terminate the episode.

    Measured by scripted validation (seed 11): with a success termination, a
    script that places the cube earned a mean return of 287, one that held it
    on the target without letting go earned 483, and one that lifted it to
    1.2 m and held it earned 439. Ending the episode on success throws away
    every later reward, so at PPO's gamma = 0.99 per step, holding on the target
    is worth ~63 in discounted value against ~26 for the terminal success step,
    bonus included. A policy trained against that learns never to let go.

    Without the termination a placed, released object keeps paying `placed`
    every step, which is what makes releasing the best thing to do. Success is
    still latched by the tracker and still what evaluation reports.
    """


@configclass
class CurriculumCfg:
    joint_vel = G.CurriculumCfg().joint_vel
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": G.ACTION_RATE_LATE_WEIGHT, "num_steps": G.ACTION_RATE_LATE_STEP},
    )
    """Grasp gate winner G5's smoothing: -5e-3 from the start, -1e-1 after iteration 400 (internal note grasp_stabilization)."""


@configclass
class HSRPickPlaceEnvCfg(G.HSRGraspSmoothEnvCfg):
    """HSR-PickPlace-v0. Inherits robot, object, table, physics and actions from the Grasp G1 configuration."""

    scene: PickPlaceSceneCfg = PickPlaceSceneCfg(num_envs=512, env_spacing=2.5)
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # HSRGraspSmoothEnvCfg removes the action-rate curriculum; PickPlace takes the gate winner's (G5) back.
        self.curriculum.action_rate = CurriculumCfg().action_rate
        # 24 s, from scripted validation. The scripted nominal sequence (ready, approach, descend, close,
        # lift, transport, lower, release, settle) latched success at 12-19.5 s, and at 20 s most of the
        # remaining failures were time-outs with the object already on or beside the target. Shortening
        # the script's own phases instead made its grasps fail (secure grasp 1.00 -> 0.58). A learned
        # policy is expected to be faster; the limit is sized so a deliberate controller is not cut off.
        self.episode_length_s = 24.0
        # Same robot as Grasp, plus contact reporting on the two distal links for the finger sensors.
        self.scene.robot = H.hsr_articulation_cfg(
            prim_path="{ENV_REGEX_NS}/Robot", contact_report_bodies=["hand_l_distal_link", "hand_r_distal_link"]
        )
        # Hold the base in place. The shared HSR config drives the odom joints by velocity through damping
        # alone (stiffness 0), which suits a mobile base but lets a fixed-base task slide: measured, a
        # scripted grasp pushed the base 11 cm backwards and 0.03 rad in yaw within 6.5 s once the fingers
        # met the table. A position hold at the reset pose is what a braked HSR does.
        self.scene.robot.actuators["base"].stiffness = BASE_HOLD_STIFFNESS
        self.pickplace_criteria = dict(PICKPLACE_CRITERIA)
        # Same box as Grasp; restated so the two tasks cannot drift silently.
        self.events.reset_object.params["pose_range"] = {
            "x": (PICK_REGION["x"][0] - G.TABLE_CENTRE[0], PICK_REGION["x"][1] - G.TABLE_CENTRE[0]),
            "y": (PICK_REGION["y"][0] - G.TABLE_CENTRE[1], PICK_REGION["y"][1] - G.TABLE_CENTRE[1]),
            "yaw": (-3.14, 3.14),
        }
        for side in ("l", "r"):
            setattr(self.scene, f"finger_contact_{side}", ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + H.BODY_REL_PATHS[f"hand_{side}_distal_link"],
                filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
                update_period=0.0,
                history_length=1,
            ))


@configclass
class HSRPickPlaceEnvCfg_PLAY(HSRPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceEnvCfg_DEMO(HSRPickPlaceEnvCfg_PLAY):
    """Play variant framed for video capture (see HSRGraspEnvCfg_DEMO)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.viewer.eye = (1.70, -1.25, 1.40)
        self.viewer.lookat = (0.45, 0.06, 0.80)


@configclass
class HSRPickPlaceDeltaEnvCfg(HSRPickPlaceEnvCfg):
    """HSR-PickPlace-v0 with Grasp G6's rate-bounded arm interface (hsrlab.mdp.DeltaJointPositionActionCfg).

    Validated by script BEFORE the Grasp gate decides between the absolute and rate-bounded
    interfaces, so neither outcome leaves PickPlace training waiting on validation.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = mdp.DeltaJointPositionActionCfg(
            asset_name="robot", joint_names=H.ARM_CHAIN_JOINTS, step=dict(G.ARM_DELTA_STEP))


@configclass
class HSRPickPlaceDeltaEnvCfg_PLAY(HSRPickPlaceDeltaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


RELEASE_DROP_HEIGHT = 0.12
"""Height above the table from which HSR-PickPlace-Drop-v0 pays the release command (the object falls the rest)."""


@configclass
class HSRPickPlaceDropEnvCfg(HSRPickPlaceEnvCfg):
    """Release arm: the open command pays from up to 12 cm above the target, not only within 1 cm of the table.

    Every arm of the previous launch carried the object over the target and hovered there; the release
    reward required the object already lowered into the 1 cm placement band. This tests whether the
    vertical condition is what the policies cannot find.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.release_on_target.params = {"max_height": RELEASE_DROP_HEIGHT}


@configclass
class HSRPickPlaceDropEnvCfg_PLAY(HSRPickPlaceDropEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


RELEASE_GRADED_SPAN = 2.0
"""Width of the graded open command, in raw action units. Covers the whole on-target gripper command
distribution of the sixth-launch prescribed-critic policies (seed 43 @1700: p10 -1.14, p50 -0.75), so the
term has a gradient wherever those policies actually sat. Holding at raw just below 0 pays 42 + 20 per second;
releasing pays 20 + 80, so opening stays the better strategy (checked by internal file validate_pickplace.py (not released))."""


@configclass
class HSRPickPlaceOpenGradEnvCfg(HSRPickPlaceEnvCfg):
    """Graded release arm: the open command pays in proportion to how far it has moved toward open.

    Single change against HSR-PickPlace-v0 (same zone, weight, critic and every other term). Tests the sixth
    finding: release was never sampled on the target, so a binary reward for it was never observed.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.release_on_target.params = {"graded_span": RELEASE_GRADED_SPAN}


@configclass
class HSRPickPlaceOpenGradEnvCfg_PLAY(HSRPickPlaceOpenGradEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


RELEASE_START_FRACTION = 0.3
"""Share of TRAINING episodes that start from a recorded placed-and-gripped state (HSR-PickPlace-ReleaseCurriculum-v0)."""

RELEASE_STATE_BANK = "generated/pickplace_release_states.pt"
"""Repository-relative, gitignored; written by internal file record_release_states.py (not released). Same default as
hsrlab.mdp.release_curriculum.DEFAULT_BANK, restated here so this config does not import that module before the app."""


@configclass
class HSRPickPlaceReleaseCurriculumEnvCfg(HSRPickPlaceEnvCfg):
    """Release curriculum arm: 30 % of training episodes start with the cube on the target, still gripped.

    Single change against HSR-PickPlace-v0: the start-state distribution of training episodes. Reward, action
    interface, critic and success detector are unchanged. Tests blocking issue B3 (internal note known_issues): every
    earlier arm met the release decision too rarely to learn it. See hsrlab.mdp.release_curriculum.
    """

    def __post_init__(self):
        super().__post_init__()
        # Declared last so it runs after reset_arm and reset_object and overrides them for the chosen episodes.
        self.events.release_start = EventTerm(
            func=mdp.reset_to_release_state,
            mode="reset",
            params={"bank_path": RELEASE_STATE_BANK, "fraction": RELEASE_START_FRACTION},
        )


@configclass
class HSRPickPlaceReleaseCurriculumEnvCfg_PLAY(HSRPickPlaceReleaseCurriculumEnvCfg):
    """Evaluation: the curriculum is removed, so the number measures the whole task from a normal start."""

    def __post_init__(self):
        super().__post_init__()
        self.events.release_start = None
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceReleaseCurriculum10EnvCfg(HSRPickPlaceReleaseCurriculumEnvCfg):
    """Same arm with 10 % curriculum starts. Added after the 30 % arm's early check (iteration ~270): normal episodes
    reached the cube on 10 % (seed 42) against 93-98 % for the arm without a curriculum at the same iteration. A
    placed episode pays ~80/s for most of 24 s and may drown the pick-and-carry signal; this tests the share."""

    def __post_init__(self):
        super().__post_init__()
        self.events.release_start.params["fraction"] = 0.1


@configclass
class HSRPickPlaceReleaseCurriculum10EnvCfg_PLAY(HSRPickPlaceReleaseCurriculum10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.release_start = None
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False



GRIPPER_OPEN_HOLD_STEPS = 30
"""0.5 s at 60 Hz: covers the hand opening and the object coming to rest; equals the success detector's stable_steps."""


def _latch_gripper(env_cfg, permanent_after_grasp: bool = False, freeze_arm: bool = False,
                   latch_before_grasp: bool = True) -> None:
    g = env_cfg.actions.gripper_action
    env_cfg.actions.gripper_action = mdp.LatchedOpenBinaryJointPositionActionCfg(
        asset_name=g.asset_name, joint_names=g.joint_names, open_command_expr=g.open_command_expr,
        close_command_expr=g.close_command_expr, open_hold_steps=GRIPPER_OPEN_HOLD_STEPS,
        permanent_after_grasp=permanent_after_grasp, latch_before_grasp=latch_before_grasp,
        freeze_joint_names=list(H.ARM_CHAIN_JOINTS) if freeze_arm else None,
    )
    # The freeze writes its held targets in `apply_actions`, so the gripper term must run AFTER the arm term.
    # The action manager iterates the config's fields in declaration order. Same guard as the mobile variant.
    order = [f for f in env_cfg.actions.__dict__ if not f.startswith("_")]
    if freeze_arm and order[-1] != "gripper_action":
        raise ValueError(f"gripper_action must be the last action term for the freeze to win, got {order}")


@configclass
class HSRPickPlaceLatchedEnvCfg(HSRPickPlaceEnvCfg):
    """Latched-open gripper arm (B3): an open command holds the hand open for 0.5 s. Single change against
    HSR-PickPlace-v0: the gripper action interface (hsrlab.mdp.LatchedOpenBinaryJointPositionActionCfg)."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self)


@configclass
class HSRPickPlaceLatchedEnvCfg_PLAY(HSRPickPlaceLatchedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceLatchedReleaseCurriculum10EnvCfg(HSRPickPlaceReleaseCurriculum10EnvCfg):
    """Latched-open gripper with 10 % release-curriculum starts."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self)


# ============================================================================
# Hand depth camera (D405-like) arms
# ============================================================================
HAND_CAMERA_POS = (-0.027, 0.0, 0.136)
"""Camera origin in ``wrist_roll_link``, the body the palm is welded to. It is the stock HSR-B ``hand_camera_frame``
(hsrb4s.urdf: hand_palm_joint xyz (0.012, 0, 0.1405) rpy (0, 0, pi), then hand_camera_frame_joint xyz
(0.039, 0, -0.0045)). PLACEHOLDER for the lab's D405: replace with its measured mount before any sim-to-real claim."""
HAND_CAMERA_ROT = (0.0, 0.0, 1.0, 0.0)
"""ROS optical convention (+z forward, along the fingers), XYZW: the palm's yaw of pi about the wrist's z axis."""
HAND_DEPTH_WIDTH, HAND_DEPTH_HEIGHT = 80, 48
"""D405 depth field of view 87 x 58 deg (aspect 1.71), downsampled 16x from 1280 x 720 for a batched CNN."""


def _add_hand_depth_camera(env_cfg) -> None:
    import math

    from isaaclab.sensors.ray_caster import MultiMeshRayCasterCameraCfg, patterns

    targets = ["{ENV_REGEX_NS}/Object", "{ENV_REGEX_NS}/Table"] + [
        "{ENV_REGEX_NS}/Robot/" + H.BODY_REL_PATHS[f"hand_{s}_{part}_link"] for s in ("l", "r") for part in ("proximal", "distal")
    ]
    env_cfg.scene.hand_depth = MultiMeshRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + H.BODY_REL_PATHS[H.EE_PARENT_BODY],
        mesh_prim_paths=[
            # The table has no rigid body, so it cannot (and need not) be tracked: it never moves.
            MultiMeshRayCasterCameraCfg.RaycastTargetCfg(prim_expr=p, is_shared=False, track_mesh_transforms=not p.endswith("/Table"))
            for p in targets
        ],
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(pos=HAND_CAMERA_POS, rot=HAND_CAMERA_ROT, convention="ros"),
        update_period=1.0 / 30.0,  # D405 depth stream
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            width=HAND_DEPTH_WIDTH, height=HAND_DEPTH_HEIGHT, focal_length=1.0,
            horizontal_aperture=2.0 * math.tan(math.radians(87.0 / 2)),
            vertical_aperture=2.0 * math.tan(math.radians(58.0 / 2)),
        ),
        data_types=["distance_to_image_plane"],
        max_distance=2.0,
        depth_clipping_behavior="zero",
    )

    @configclass
    class DepthCfg(ObsGroup):
        image = ObsTerm(func=mdp.hand_depth_image)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    env_cfg.observations.depth = DepthCfg()


@configclass
class HSRPickPlaceHandDepthEnvCfg(HSRPickPlaceEnvCfg):
    """Camera ADDED: every existing policy observation plus the hand depth image (``depth`` group)."""

    def __post_init__(self):
        super().__post_init__()
        _add_hand_depth_camera(self)


@configclass
class HSRPickPlaceHandDepthEnvCfg_PLAY(HSRPickPlaceHandDepthEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.observations.depth.enable_corruption = False


OBJECT_COARSE_NOISE = 0.02
"""Uniform noise (m) on the object position in the vision arm: a coarse head-camera estimate, not ground truth."""


@configclass
class HSRPickPlaceHandDepthVisionEnvCfg(HSRPickPlaceHandDepthEnvCfg):
    """Camera REPLACES precise object state: the policy keeps encoders, fingertip span, the target and its last
    action, gets the object position only as a coarse (+-2 cm) estimate, and loses the exact object-to-hand and
    object-to-target offsets. Fine alignment, grasp and release must come from the hand depth image."""

    def __post_init__(self):
        super().__post_init__()
        pol = self.observations.policy
        pol.object_ee_offset = None
        pol.object_target_offset = None
        pol.object_position.noise = Unoise(n_min=-OBJECT_COARSE_NOISE, n_max=OBJECT_COARSE_NOISE)


@configclass
class HSRPickPlaceHandDepthVisionEnvCfg_PLAY(HSRPickPlaceHandDepthVisionEnvCfg):
    """Evaluation keeps the coarse object noise on (it stands for the perception error), depth noise off."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.depth.enable_corruption = False
        self.evaluation_keeps_observation_noise = True


@configclass
class HSRPickPlaceHandDepthLatchedEnvCfg(HSRPickPlaceHandDepthEnvCfg):
    """Camera added + latched-open gripper."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self)


@configclass
class HSRPickPlaceHandDepthLatchedEnvCfg_PLAY(HSRPickPlaceHandDepthEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self)


@configclass
class HSRPickPlaceHandDepthVisionLatchedEnvCfg(HSRPickPlaceHandDepthVisionEnvCfg):
    """Camera replaces precise object state + latched-open gripper: the sim-to-real candidate."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self)


@configclass
class HSRPickPlaceHandDepthVisionLatchedEnvCfg_PLAY(HSRPickPlaceHandDepthVisionEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self)


@configclass
class HSRPickPlaceReleaseEnvCfg(HSRPickPlaceEnvCfg):
    """One-way release: after a secure grasp, one open command releases for the rest of the episode (latched)."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


@configclass
class HSRPickPlaceReleaseEnvCfg_PLAY(HSRPickPlaceEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


@configclass
class HSRPickPlaceReleaseCurriculum10OneWayEnvCfg(HSRPickPlaceReleaseCurriculum10EnvCfg):
    """One-way release with 10 % release-curriculum starts (also used, at fraction 1.0, to validate the release)."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


@configclass
class HSRPickPlaceHandDepthOneWayEnvCfg(HSRPickPlaceHandDepthEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


@configclass
class HSRPickPlaceHandDepthOneWayEnvCfg_PLAY(HSRPickPlaceHandDepthEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


@configclass
class HSRPickPlaceHandDepthVisionOneWayEnvCfg(HSRPickPlaceHandDepthVisionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


@configclass
class HSRPickPlaceHandDepthVisionOneWayEnvCfg_PLAY(HSRPickPlaceHandDepthVisionEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


@configclass
class HSRPickPlaceReleaseCurriculum30OneWayEnvCfg(HSRPickPlaceReleaseCurriculumEnvCfg):
    """One-way release with 30 % release-curriculum starts. For warm starts that already pick and carry: the
    post-release part of the task (open, keep the cube undisturbed, back away) is otherwise almost never practised."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True)


PLACE_DESCEND_LINEAR_SPAN = 0.15
PLACE_DESCEND_LINEAR_WEIGHT = 10.0
"""15 cm covers the measured hover (p90 17 cm); 10 per second from the hover to the table, on top of the tanh terms.
Holding low still pays less than a release (43 + ~10 vs 80 per second), so the ordering of the task is unchanged."""


@configclass
class HSRPickPlaceDescendOneWayRC30EnvCfg(HSRPickPlaceReleaseCurriculum30OneWayEnvCfg):
    """One-way release, 30 % placed starts, plus a linear descent reward over the target."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.place_descend_linear = RewTerm(
            func=mdp.pp_place_descend_linear, weight=PLACE_DESCEND_LINEAR_WEIGHT,
            params={"span": PLACE_DESCEND_LINEAR_SPAN},
        )


@configclass
class HSRPickPlaceDescendOneWayEnvCfg(HSRPickPlaceReleaseEnvCfg):
    """One-way release plus the linear descent reward, no curriculum."""

    def __post_init__(self):
        super().__post_init__()
        self.rewards.place_descend_linear = RewTerm(
            func=mdp.pp_place_descend_linear, weight=PLACE_DESCEND_LINEAR_WEIGHT,
            params={"span": PLACE_DESCEND_LINEAR_SPAN},
        )


@configclass
class HSRPickPlaceReleaseStopEnvCfg(HSRPickPlaceDescendOneWayEnvCfg):
    """One-way release that also STOPS the arm (targets held at release), plus the linear descent reward."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True, freeze_arm=True)


@configclass
class HSRPickPlaceReleaseStopEnvCfg_PLAY(HSRPickPlaceReleaseStopEnvCfg):
    """Evaluation config: the TRAINING config minus observation noise, as every other PLAY pair in this file.

    It derived from HSRPickPlaceEnvCfg_PLAY until 2026-09-18, which silently dropped `place_descend_linear`; the
    success detector is identical either way, so published numbers are unaffected, but a diagnostic run through the
    PLAY id was comparing a different reward set from training."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceReleaseStopRC30EnvCfg(HSRPickPlaceDescendOneWayRC30EnvCfg):
    """Release-and-stop, linear descent reward, 30 % placed starts."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True, freeze_arm=True)


def _release_stop_and_descent(env_cfg) -> None:
    """The recipe that unblocked B3: one-way release, arm stopped after it, linear descent reward."""
    _latch_gripper(env_cfg, permanent_after_grasp=True, freeze_arm=True)
    env_cfg.rewards.place_descend_linear = RewTerm(
        func=mdp.pp_place_descend_linear, weight=PLACE_DESCEND_LINEAR_WEIGHT,
        params={"span": PLACE_DESCEND_LINEAR_SPAN},
    )


@configclass
class HSRPickPlaceHandDepthRSEnvCfg(HSRPickPlaceHandDepthEnvCfg):
    """Hand depth camera ADDED to the state observations, with the B3 recipe."""

    def __post_init__(self):
        super().__post_init__()
        _release_stop_and_descent(self)


@configclass
class HSRPickPlaceHandDepthRSEnvCfg_PLAY(HSRPickPlaceHandDepthEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _release_stop_and_descent(self)


@configclass
class HSRPickPlaceHandDepthVisionRSEnvCfg(HSRPickPlaceHandDepthVisionEnvCfg):
    """Hand depth camera REPLACES the precise object state (coarse ±2 cm position only), with the B3 recipe."""

    def __post_init__(self):
        super().__post_init__()
        _release_stop_and_descent(self)


@configclass
class HSRPickPlaceHandDepthVisionRSEnvCfg_PLAY(HSRPickPlaceHandDepthVisionEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _release_stop_and_descent(self)


@configclass
class HSRPickPlaceReleaseStopEnvCfg_DEMO(HSRPickPlaceReleaseStopEnvCfg_PLAY):
    """Release-and-stop PLAY variant framed for video capture (same camera as HSRPickPlaceEnvCfg_DEMO)."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.viewer.eye = (1.70, -1.25, 1.40)
        self.viewer.lookat = (0.45, 0.06, 0.80)


@configclass
class HSRPickPlaceFreeGraspEnvCfg(HSRPickPlaceReleaseStopEnvCfg):
    """Release-and-stop with the open latch DISABLED until the object is securely grasped.

    Single change against HSRPickPlaceReleaseStopEnvCfg. The latch costs a third of the scripted controller's
    grasps (0.775 -> 0.68 fixed base, 0.94 -> 0.48 mobile) by delaying the closing of the hand, and the
    from-scratch arms of that recipe reached transported <= 0.08 in 2000 iterations. Release semantics after the
    grasp are unchanged."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True, freeze_arm=True, latch_before_grasp=False)


@configclass
class HSRPickPlaceFreeGraspEnvCfg_PLAY(HSRPickPlaceFreeGraspEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceHandDepthFreeGraspEnvCfg(HSRPickPlaceHandDepthRSEnvCfg):
    """Hand depth camera added to the state observations, on the recipe that learns from scratch."""

    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True, freeze_arm=True, latch_before_grasp=False)


@configclass
class HSRPickPlaceHandDepthFreeGraspEnvCfg_PLAY(HSRPickPlaceHandDepthRSEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _latch_gripper(self, permanent_after_grasp=True, freeze_arm=True, latch_before_grasp=False)


APPROACH_WEIGHTS = dict(
    pregrasp_displacement=-200.0,
    pregrasp_env_contact=-10.0,
    approach_speed=-5.0,
    approach_tilt=-10.0,
)
"""Starting weights for the four approach terms, MEASURED against both references, not chosen.

The budget these are sized in: the scripted reference earns a whole-episode return of 1112 dominated by
`placed` = 625, and its two existing cost terms return -0.001 (`action_rate`) and -0.002 (`joint_vel`) --
i.e. the current penalties are 1e-6 of a correct episode and cannot have shaped anything. The trained
policy's whole-episode `action_rate` return is about -12, roughly 1 % of what a correct trajectory earns,
against 15 per second available from reaching the grasp sooner. The existing penalties are therefore not a
scale to match; they are the reason the approach is unshaped.

Sized instead so the SANE reference pays about 1 % of its return and the measured failure pays four to seven
times as much. Both columns are measured, not estimated -- the trained checkpoint
(`hsr_pickplace/2026-09-19_03-01-20_fg2_s42/model_2999.pt`, 32 envs, seed 11, deterministic, which reproduces
the published knock 0.84 / grasp 0.69 / success 0.38) and the scripted reference
(internal file validate_pickplace.py (not released), 20 trials, seed 11, success 0.90, knock 0.00), both rolled out under
HSR-PickPlace-DGCN-Approach-Play-v0 and reported as reward per EPISODE:

    term                    weight   policy p50   policy mean   scripted mean
    pregrasp_displacement   -200.0      -18.6        -28.8          -2.4
    pregrasp_env_contact     -10.0       -0.8        -20.7          -1.7
    approach_speed            -5.0      -18.2        -21.4          -3.7
    approach_tilt            -10.0      -11.3        -15.7          -4.9
    total                               -48.9        -86.6         -12.7   (1.2 % of its 1112 return)

All four are exactly 0.00 after the secure grasp in the same rollouts -- the gate is not an argument, it is
measured.

Two bounds were checked against, and both hold with margin:

- The penalties must never make NOT approaching the cube the better option. At their worst they cost tens of
  reward once; approaching earns `grasped` + `secure_hold` = 15 per second for the remaining ~22 s, whose
  discounted value at PPO's gamma = 0.99 per step is ~150-200, and not approaching earns `reaching_far`
  = -0.04/s and nothing else.
- No per-second penalty may exceed what the reaching terms pay near the cube (about 4/s), or "back away"
  becomes locally optimal there. `pregrasp_env_contact` is the only flat per-second term, at -10/s: while a
  finger is pressing the table before the grasp, backing off IS locally optimal, which is the intent, and it
  is transient (a median 0.11 s of pre-grasp table contact) rather than a standing tax. The other three are
  weighted by the approach rate, so they vanish as the hand slows and cannot tax a stationary hand at all.

They are a starting point for the reward search, not a tuned answer. Note from the table that
`approach_tilt` separates the two controllers by 3.2x against `approach_speed`'s 5.7x, i.e. it is largely a
correlated duplicate of it and its marginal content is the tilt dependence; whether it earns its dimension is
exactly the sort of question the search should answer. The search should report `knocked` and
`env_contact_steps` alongside success, so a configuration cannot buy success by knocking harder."""


@configclass
class HSRPickPlaceApproachEnvCfg(HSRPickPlaceFreeGraspEnvCfg):
    """The adopted task plus the four pre-grasp approach terms, switched on.

    Single change against HSRPickPlaceFreeGraspEnvCfg: four reward weights that are 0.0 there move to
    APPROACH_WEIGHTS. Action interface, observations, success detector, terminations, episode length and
    scene are untouched, so a checkpoint trained on either task can be rolled out on the other and the
    benchmark numbers remain comparable.

    Why: a physics diagnosis of the best FreeGrasp checkpoint found the APPROACH, not the release, is now the
    dominant loss. 75 % of episodes displace the cube more than 3 cm before any grasp; those succeed 0.29
    against 0.88 for the clean quarter, and the reported 0.44 is exactly that mixture
    (0.75 x 0.292 + 0.25 x 0.875 = 0.438). Nothing in the reward set referred to arrival speed, to contact
    with anything that is not the cube, or to whether the cube had moved -- the tracker computed `knocked` and
    `env_contact_steps` every step and no term read either.
    """

    def __post_init__(self):
        super().__post_init__()
        for name, weight in APPROACH_WEIGHTS.items():
            getattr(self.rewards, name).weight = weight


@configclass
class HSRPickPlaceApproachEnvCfg_PLAY(HSRPickPlaceApproachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceApproachEMAEnvCfg(HSRPickPlaceApproachEnvCfg):
    """The approach-reward arm with the arm's joint targets LOW-PASS FILTERED (Grasp G2's interface).

    The lever the reward weights cannot reach. Measured on the adopted arm
    (`outputs/pickplace_behaviour/approach_and_table_contact.md`): 76.6 % of the policy's raw arm actions fall
    outside the [-1, 1] clamp and it commands 53 m of travel on `arm_lift` to achieve 1.0 m, i.e. the arm is
    driven bang-bang and the trajectory is the mechanical low-pass of a square wave. That is why there is no
    deceleration before contact, and no reward weighting changes it: with `rescale_to_limits`, one action unit
    spans half a joint's range and nothing bounds the rate. `alpha = 0.3` at 60 Hz is a ~40 ms time constant
    against grasp motions of about a second (`grasp_env_cfg.ARM_ACTION_EMA_ALPHA`).

    Single change against HSRPickPlaceApproachEnvCfg, so the pair measures the interface, not the rewards.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = mdp.EMAJointPositionToLimitsActionCfg(
            asset_name="robot", joint_names=H.ARM_CHAIN_JOINTS, scale=1.0, rescale_to_limits=True,
            alpha=G.ARM_ACTION_EMA_ALPHA,
        )


@configclass
class HSRPickPlaceApproachEMAEnvCfg_PLAY(HSRPickPlaceApproachEMAEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceFreeGraspEMAEnvCfg(HSRPickPlaceFreeGraspEnvCfg):
    """The adopted arm with ONLY the arm interface changed: joint targets low-pass filtered (Grasp G2's alpha).

    The control the first attempt lacked. Jobs 165/166 changed the rewards and the interface at once and both
    collapsed to transported 0.000 on every seed, so neither says anything about the interface. This arm isolates
    it: same rewards as the 0.43-0.53 baseline, filtered commands.
    """

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = mdp.EMAJointPositionToLimitsActionCfg(
            asset_name="robot", joint_names=H.ARM_CHAIN_JOINTS, scale=1.0, rescale_to_limits=True,
            alpha=G.ARM_ACTION_EMA_ALPHA,
        )


@configclass
class HSRPickPlaceFreeGraspEMAEnvCfg_PLAY(HSRPickPlaceFreeGraspEMAEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


# ======================================================================================
# Sim-to-real arms, on top of the adopted EMA interface
# ======================================================================================
# Both are single controlled changes against HSRPickPlaceFreeGraspEMAEnvCfg, which is the
# best-measured fixed-base arm (mean success 0.601 over nine seeds against the unfiltered
# 0.412, and no dead seed). Neither changes a reward, so neither can be confused with the
# reward search that closed negative on 2026-09-25.

#: Object-position error a real perception stack delivers, metres. The policy observation
#: currently carries +-5 mm on the three object-derived terms, which is simulator ground
#: truth with a token perturbation. An RGB-D pose estimate for a small box on a table at
#: about a metre is off by one to a few centimetres, so +-20 mm is the optimistic end of
#: realistic rather than a worst case. an internal record gap 6 ("no sensor noise model").
PERCEPTION_OBJECT_NOISE_M = 0.02

#: The policy-observation terms that are object-derived, and so carry perception error on
#: hardware. Joint states come from encoders and are left at their configured noise.
PERCEIVED_OBJECT_TERMS = ("object_position", "object_ee_offset", "object_target_offset")


def _apply_perception_noise(env_cfg, magnitude: float = PERCEPTION_OBJECT_NOISE_M) -> None:
    """Widen the object-derived policy observations to a realistic perception error."""
    from isaaclab.utils.noise import UniformNoiseCfg as _Unoise

    for name in PERCEIVED_OBJECT_TERMS:
        term = getattr(env_cfg.observations.policy, name, None)
        if term is None:
            raise KeyError(f"policy observation {name!r} is not on this task")
        term.noise = _Unoise(n_min=-magnitude, n_max=magnitude)


@configclass
class HSRPickPlaceEMADREnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The EMA arm with Grasp's adopted `medium` domain randomisation.

    PickPlace -- the headline task -- has never carried any domain randomisation, while on
    Grasp `medium` cost nothing in nominal success (0.78 -> 0.78) and collapsed the seed
    spread (sd 0.17 -> 0.07) while halving the loss under held-out perturbation. PickPlace
    is seed-dominated (sd 0.155 on the EMA arm, 0.235 unfiltered), so the seed-spread effect
    alone would be worth having even if robustness were not the point.
    """

    def __post_init__(self):
        super().__post_init__()
        from hsrlab.randomization import apply_domain_randomization

        apply_domain_randomization(self, "medium", H.ARM_CHAIN_JOINTS)


@configclass
class HSRPickPlaceEMADREnvCfg_PLAY(HSRPickPlaceEMADREnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceEMAPerceptionEnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The EMA arm with object-position error at a realistic perception magnitude.

    The single most informative sim-to-real question that costs nothing to ask: the policy is
    handed the object's position to within 5 mm, which no perception stack delivers. If success
    survives +-20 mm, the observation set is deployable given a camera and a pose estimator. If
    it collapses, then the measured 0.601 is a number about simulator ground truth and the
    hand-camera work (which scored WORSE, and whose D405 cannot focus at grasp distance --
    internal note known_issues, near clip 7 cm against fingers at 3.5-8.8 cm) is on the critical path
    rather than an optional extra.
    """

    def __post_init__(self):
        super().__post_init__()
        _apply_perception_noise(self)


@configclass
class HSRPickPlaceEMAPerceptionEnvCfg_PLAY(HSRPickPlaceEMAPerceptionEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        # Perception error is a property of the hardware, not a training aid: unlike the
        # other PLAY configs this one KEEPS corruption on, or the evaluation would measure
        # a policy that is never deployed.
        self.observations.policy.enable_corruption = True


#: A pessimistic perception error, metres. ``PERCEPTION_OBJECT_NOISE_M`` (20 mm) turned out to
#: be free -- mean success 0.577 against 0.593 at the nominal 5 mm, three seeds -- so the useful
#: question is no longer "does it survive realistic error" but "how bad may the perception stack
#: be". 40 mm is about the error of a cheap estimator, or a good one on a partly occluded object.
#: Knowing where the cliff is tells the hardware work how much accuracy it actually has to buy.
PERCEPTION_OBJECT_NOISE_COARSE_M = 0.04


@configclass
class HSRPickPlaceEMAPerceptionCoarseEnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The perception arm at 40 mm instead of 20 mm. See :data:`PERCEPTION_OBJECT_NOISE_COARSE_M`."""

    def __post_init__(self):
        super().__post_init__()
        _apply_perception_noise(self, PERCEPTION_OBJECT_NOISE_COARSE_M)


@configclass
class HSRPickPlaceEMAPerceptionCoarseEnvCfg_PLAY(HSRPickPlaceEMAPerceptionCoarseEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = True  # hardware property, not a training aid


#: Policy steps of command delay. At 60 Hz, 2 steps is 33 ms.
#:
#: Written as "the middle of a plausible ROS command path", and cited to "docs/sim_to_real.md
#: gap 5", which is `base_link`'s mass -- the latency material is that document's "Measured,
#: 2026-09-27" section. Both corrected here; the VALUE is deliberately unchanged, because the two
#: published latency arms are measured results on this plant and must keep reproducing.
#:
#: The measurement, 2026-10-09: command-to-motion onset is ~29 ms at the actuator and ~57 ms at
#: the body (the lab hardware record 9.1, 10.6), i.e. **1.7 to 3.4 steps**. So 33 ms is not the
#: middle of the range, it is the BOTTOM of it, and this constant understates the real delay. The
#: HSR-C deployment arms model the spread as a randomised range instead -- (2, 4) at 60 Hz and
#: (1, 2) at 30 Hz, both bracketing the same milliseconds (`pickplace/hsrc_variants.py`).
ACTION_DELAY_STEPS = 2


@configclass
class HSRPickPlaceEMALatencyEnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The EMA arm with the ARM command delayed, the third untested sim-to-real gap.

    Perception error turned out to be affordable up to about 20 mm; latency is the next thing the
    simulated plant gets for free and hardware does not. Only the arm command is delayed: it is the
    one the servo path actually lags, and delaying the gripper too would confound this with a change
    to the release timing, which the whole B3 recipe is built around.
    """

    def __post_init__(self):
        super().__post_init__()
        inner = self.actions.arm_action
        self.actions.arm_action = mdp.DelayedActionCfg(
            asset_name=inner.asset_name, wrapped=inner, delay_steps=ACTION_DELAY_STEPS,
        )


@configclass
class HSRPickPlaceEMALatencyEnvCfg_PLAY(HSRPickPlaceEMALatencyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


#: The arm chain's DECLARED velocity limits, rad/s (m/s for the prismatic lift), read off the
#: simulation's own joint table (internal file measure_joint_velocities.py (not released), job 323).
#:
#: Measured against them on the adopted EMA arm, the policy exceeds four of five:
#:
#:   joint          declared   measured   ratio
#:   arm_lift         11.459      5.166    0.45
#:   arm_flex          1.200      1.301    1.08  OVER
#:   arm_roll          2.000      5.132    2.57  OVER
#:   wrist_flex        1.500      2.911    1.94  OVER
#:   wrist_roll        1.500      3.850    2.57  OVER
#:
#: ``hsr.py`` records the opposite conclusion -- "arm_roll peaks at exactly 2.001 ... the USD's own
#: limits, binding" -- but that was measured on Grasp, whose policy happened to peak at the declared
#: number. PhysX does not enforce a USD velocity limit on a drive-controlled joint unless
#: ``velocity_limit_sim`` is set, and PickPlace's policy shows it: 5.132 against a declared 2.000.
VELOCITY_LIMITS_DECLARED = {
    "arm_lift_joint": 11.459,
    "arm_flex_joint": 1.200,
    "arm_roll_joint": 2.000,
    "wrist_flex_joint": 1.500,
    "wrist_roll_joint": 1.500,
}


@configclass
class HSRPickPlaceEMAVelLimitEnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The EMA arm with the arm chain held to the velocity limits the robot declares.

    This is a FIDELITY correction, not a tuning knob, and it is deliberately different from the two
    attempts ``hsr.py`` warns off. Those set rails at 5x the URDF's values (which bound healthy motion
    and cost Reach 0.70 -> 0.61) and at 10x the measured peaks (which RELAXED limits and produced a
    faster, less faithful robot). This sets the declared values themselves, and the measurement shows
    the two joints the 5x attempt broke are clear of them: arm_lift and torso_lift both run at 0.45x
    their limits.

    Why it is worth the run. The 0.43 m/s plunge that strikes the table in 75 % of episodes is produced
    by three joints turning at 2-2.6x the speed the robot declares. Every previous attempt on that
    behaviour -- three reward studies, the approach penalties, the EMA filter, domain randomisation and
    gamma = 0.998 -- aimed at the policy while leaving it a plant with no speed ceiling to exploit.

    Expect a real cost in success: cutting arm_roll by 2.6x removes authority the policy currently uses.
    The question this asks is not "is it better" but "does it trade success for a trajectory the robot
    could actually execute", which is the trade sim-to-real needs.
    """

    def __post_init__(self):
        super().__post_init__()
        arm = self.scene.robot.actuators["arm"]
        arm.velocity_limit_sim = dict(VELOCITY_LIMITS_DECLARED)


@configclass
class HSRPickPlaceEMAVelLimitEnvCfg_PLAY(HSRPickPlaceEMAVelLimitEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceEMALatency1EnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """One step of arm-command delay -- 17 ms at 60 Hz -- instead of two.

    2 steps (33 ms) cost 0.345 success, worse on 6 of 6 seeds, which makes latency the worst
    sim-to-real gap measured. The useful follow-up is the same one the perception ladder answered:
    not "does it hurt" but "how much may the command path cost", because that is the number the
    hardware integration has to hit. 17 ms is about the best a ROS command path plausibly achieves.
    """

    def __post_init__(self):
        super().__post_init__()
        inner = self.actions.arm_action
        self.actions.arm_action = mdp.DelayedActionCfg(
            asset_name=inner.asset_name, wrapped=inner, delay_steps=1,
        )


@configclass
class HSRPickPlaceEMALatency1EnvCfg_PLAY(HSRPickPlaceEMALatency1EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRPickPlaceDeployableEnvCfg(HSRPickPlaceEMAVelLimitEnvCfg):
    """Everything sim-to-real has measured as affordable, applied at once.

    Each ingredient was measured alone first, on matched seeds against the same baseline:

      * the EMA arm-target filter          +0.19 over the unfiltered interface (9 seeds)
      * the declared joint velocity limits -0.122, t = -1.09, worse on 3 of 6 -- not significant,
        and it makes the trajectory one the real arm can execute
      * object-position error at +-20 mm   -0.032, t = -0.47 (9 seeds) -- free, and it TIGHTENS
        the seed spread (0.155 -> 0.128) and lifts the worst seed from 0.26 to 0.40

    So this is not a hopeful stack of untested changes; it is the intersection of what has been shown
    to cost little. What it does NOT include is latency, which is the one measured gap that is not
    affordable (-0.345 at 33 ms, -0.203 at 17 ms): that needs the command path to be fast or the
    policy to observe its own command history, and neither is settled.

    The honest expectation is that the costs do not simply add -- the velocity limits reduce the
    authority the policy has to correct a late or noisy estimate, so this arm could be worse than the
    sum of its parts. That is the question it asks.
    """

    def __post_init__(self):
        super().__post_init__()
        _apply_perception_noise(self)


@configclass
class HSRPickPlaceDeployableEnvCfg_PLAY(HSRPickPlaceDeployableEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        # Perception error is a hardware property, not a training aid: keep it on at evaluation.
        self.observations.policy.enable_corruption = True


# ======================================================================================
# Pick-only: is the fixed-base pick actually target-conditioned, or incidentally so?
# ======================================================================================


def _stage_target_after_grasp(env_cfg) -> None:
    """Withhold the target from the ACTOR until the grasp latches; the critic keeps both throughout.

    The fix N21 implies. Dropping the target outright cuts the pre-grasp knock from 0.863 to 0.692
    over nine matched seeds (paired -0.1711, ``t = -4.07``, lower on 8 of 9) at no measurable cost in
    grasping -- the first intervention to move that behaviour after six failures -- but it also
    destroys placing (success 0.01), because release is the one genuinely target-conditioned stage.

    So the target is withheld only while it can distort the approach, and supplied once the object is
    in hand. The actor keeps its 29-D width: the two terms are present and zero before the latch,
    which is what lets the policy learn the staging rather than meet an unfamiliar value at evaluation
    time.

    The critic is untouched, so the value function still sees the target throughout and the advantage
    estimate does not degrade along with the policy's input.
    """
    env_cfg.observations.policy.target_position.func = mdp.target_position_b_after_grasp
    env_cfg.observations.policy.object_target_offset.func = mdp.object_target_offset_after_grasp


def _drop_target_from_actor(env_cfg) -> None:
    """Remove the two target-derived terms from the ACTOR's observation. Critic keeps them.

    Gate G7 (internal note base_v2) found that the frozen fixed-base PickPlace policy will not grasp at
    all when handed a mobile task's target, and recovers to 0.85 the moment that target is clamped
    into the arm's dexterous box. Against the checkpoint's own observation normaliser the target sits
    at a mean |z| of 4.49, peaking at 18.6, because this task samples its place target INSIDE
    ``PICK_REGION`` at ``PLACE_MIN_DISTANCE = 0.07`` -- always within reach -- while a mobile task's
    target is 0.4-1.0 m away and never is.

    So the policy's *reach* depends on where the object must eventually go. The open question is
    whether that dependence is necessary or incidental: does the pick need the target, or did it
    merely come to rely on a quantity that happened to be informative?

    This asks it with the smallest possible change. Only ``target_position`` and
    ``object_target_offset`` leave the actor's group (29-D -> 23-D). The critic keeps both, so the
    value function can still represent the full task and the comparison isolates the ACTOR's
    conditioning rather than confounding it with a weaker critic. Rewards, terminations, success
    criterion, action space and the scene are all untouched.

    What to expect, written down before the run:

    * **Place will fail.** A policy that cannot see the target cannot place on it. That is not the
      measurement; it is arithmetic.
    * **Grasp is the measurement.** If ``secure_grasp`` holds near the 0.86 the EMA arm reaches, the
      pick is target-INDEPENDENT and this is the pick skill the mobile pipeline needs. If grasp
      collapses too, the pick genuinely requires target conditioning, and composing a pick skill out
      of this task is not possible without also changing what the task trains on.
    """
    env_cfg.observations.policy.target_position = None
    env_cfg.observations.policy.object_target_offset = None


@configclass
class HSRPickPlacePickOnlyEnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The adopted EMA arm with the target removed from the actor. See :func:`_drop_target_from_actor`."""

    def __post_init__(self):
        super().__post_init__()
        _drop_target_from_actor(self)


@configclass
class HSRPickPlacePickOnlyEnvCfg_PLAY(HSRPickPlaceFreeGraspEMAEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _drop_target_from_actor(self)


@configclass
class HSRPickPlaceStagedTargetEnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """The adopted EMA arm, with the target staged behind the grasp latch.

    See :func:`_stage_target_after_grasp`. This is the candidate shippable configuration: it aims to
    keep the knock reduction N21 measured without losing the place that a fully target-free policy
    gives up.
    """

    def __post_init__(self):
        super().__post_init__()
        _stage_target_after_grasp(self)


@configclass
class HSRPickPlaceStagedTargetEnvCfg_PLAY(HSRPickPlaceFreeGraspEMAEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _stage_target_after_grasp(self)


@configclass
class HSRPickPlaceDeployableStagedEnvCfg(HSRPickPlaceDeployableEnvCfg):
    """The deployable configuration with the target staged behind the grasp latch.

    **This is the candidate shippable policy**, and it is the configuration the approach fix actually
    needs to be tested on. The hardware risk is not uniform across arms: the fraction of episodes in
    which a finger is loaded against the tabletop for more than ten seconds is **13.3 % on the
    deployable arm against 3.8 % on the EMA baseline** (600 episodes each), because a velocity-limited
    arm has less authority to correct and ends up resting on the table. That is the same interaction
    that makes the perturbation costs sub-additive.

    Staging the target was measured on the EMA arm first and changed neither the knock (paired −0.162,
    ``t = −2.22``, short of significance) nor the loading (paired −0.014, ``t = −0.38``) — but on an arm
    whose loading was already 3.8 %, there was little to remove. Here there is.

    See :func:`_stage_target_after_grasp` for the mechanism and N21 for the nine-seed evidence that
    withholding the target gentles the approach.
    """

    def __post_init__(self):
        super().__post_init__()
        _stage_target_after_grasp(self)


@configclass
class HSRPickPlaceDeployableStagedEnvCfg_PLAY(HSRPickPlaceDeployableEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _stage_target_after_grasp(self)


def _deployable_grasp_gate(env_cfg) -> None:
    """Gate the latched release on the deployable detector rather than the privileged one.

    The last privileged dependency in the deployment path. ``secure_grasp`` needs per-finger contact
    force filtered to the object plus the true object pose; the deployable detector needs the gripper's
    own joint position and a perception estimate at the ±20 mm the ladder validated. See
    ``hsrlab.mdp.pickplace`` for the substitution and why scoring stays privileged.
    """
    # "proprioceptive", not "perceived": measured agreement with the privileged detector is 0.677
    # against 0.490, and it needs no camera at all. A +-20 mm pose estimate against a 0.07 m proximity
    # threshold is half the threshold, which is why the camera-based variant is the worse option even
    # though it uses strictly more information.
    # `gripper_action`, which is what this ActionsCfg calls the term -- an earlier version wrote
    # `gripper` and failed in 60 s with AttributeError, the same class of mistake as the omitted
    # mdp/__init__.pyi export. Asserted rather than assumed, so a rename fails here with a readable
    # message instead of silently leaving the gate privileged on a task named FullyDeployable.
    term = getattr(env_cfg.actions, "gripper_action", None)
    if term is None or not hasattr(term, "grasp_gate"):
        raise AttributeError(
            "actions.gripper_action with a `grasp_gate` field is required; got "
            f"{type(term).__name__}. The deployable gate cannot be applied."
        )
    term.grasp_gate = "proprioceptive"


@configclass
class HSRPickPlaceFullyDeployableEnvCfg(HSRPickPlaceDeployableStagedEnvCfg):
    """The recommended configuration with no privileged signal left in the policy's own loop.

    Deployable plant (declared joint velocity limits, ±20 mm pose error), the approach fix, and a
    release gate a real HSR can actually compute. Task success is still scored on ground truth.
    """

    def __post_init__(self):
        super().__post_init__()
        _deployable_grasp_gate(self)


@configclass
class HSRPickPlaceFullyDeployableEnvCfg_PLAY(HSRPickPlaceDeployableStagedEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _deployable_grasp_gate(self)
