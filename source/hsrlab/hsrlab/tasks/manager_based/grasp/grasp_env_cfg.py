# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-Grasp-v0: reach an object on a table, close on it, and lift it.

Task 2 of the HSRLab benchmark, and the first that involves contact. Success is
staged, following the brief's reasoning that a binary success metric hides
failure modes:

    reached  -- the object is between the fingertips
    lifted   -- the object is above a height threshold WHILE held
    success  -- both

The stages are logged separately (``Metrics/stage_reached``,
``Metrics/stage_lifted``, ``Metrics/grasp_success_rate``) so a failure can be
attributed to approach, closure, or the lift.

The base is fixed; the torso follows the arm lift. Object placement is
randomised on the table each episode.
"""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.markers.config import FRAME_MARKER_CFG
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg

import hsrlab.mdp as mdp
from hsrlab.robots import hsr as H

##
# Scene geometry
##
TABLE_HEIGHT = 0.60
"""Table top height. Lower than a real HSR worktop (~0.74 m) on purpose: the arm's
MEASURED reachable envelope is x in [0.012, 0.627] and z in [0.043, 1.418], but
the useful, densely-reachable region sits lower and closer than a full-height
worktop, and a task whose objects are technically reachable from one contorted
configuration is not a task -- it is a trap. Raising this is a curriculum
stage, not a default."""

TABLE_SIZE = (0.50, 0.60, 0.04)
TABLE_CENTRE = (0.45, 0.08, TABLE_HEIGHT - TABLE_SIZE[2] / 2)
"""Centred on y = +0.08, not y = 0. hsrb4s.urdf mounts arm_flex_joint 0.078 m
off the base centreline, so the arm's workspace is measurably biased to the
robot's left (measured y envelope [-0.063, +0.219]). A table centred on the base
would put half its surface outside the arm's reach."""

OBJECT_SIZE = 0.05
"""A 5 cm cube. The gripper's MEASURED fingertip separation is 0.146 m open and
0.018 m closed, so 5 cm is comfortably inside its capture range. Worth noting
against the predecessor project, which had to enlarge its object from 6 cm to
10 cm because its gripper could not close far enough to grasp the smaller one --
a consequence of driving all nine gripper joints, which HSRLab does not do."""

LIFT_HEIGHT = TABLE_HEIGHT + 0.08
"""Counts as lifted at 8 cm of clearance: high enough to be unambiguous, low
enough to be reachable within an episode."""

GRASP_THRESHOLD = 0.07
"""How close the object's centre must be to the midpoint of the two distal
finger links to count as held. A verified successful grasp measures 0.011-0.028 m
here, so this leaves margin without admitting poses that are merely nearby."""

GRASP_MAX_SPAN = 0.105
"""Distal-link separation below which the gripper counts as closed ON the object.

Set from a MEASURED grasp, not estimated. internal file validate_grasp.py (not released) performs a
scripted grasp that lifts the cube, and the separation at which the fingers
stall on it is 0.085-0.087 m (against 0.029 m closing on nothing and 0.180 m
open). This threshold was 0.08 m before that measurement existed -- just below
the real stall -- so `object_grasped` could never fire, and the policy had no
reward signal for closing at all no matter how well it grasped."""


# `gpu_found_lost_aggregate_pairs_capacity` is raised from the 2**25 default
# because PhysX reported needing 63,888,912 during a 512-env run:
#   "The application needs to increase
#    PxGpuDynamicsMemoryConfig::foundLostAggregatePairsCapacity to 63888912,
#    otherwise, the simulation will miss interactions"
# Missing interactions in a contact-rich grasp task means tunnelling, and
# tunnelling means the large corrective impulses that feed a divergence.
_PHYSX_SETTINGS = dict(bounce_threshold_velocity=0.2, gpu_found_lost_aggregate_pairs_capacity=2**26)


@configclass
class HSRPhysicsCfg(PresetCfg):
    """PhysX settings. Contact-rich, so the defaults are not sufficient."""

    default: PhysxCfg = PhysxCfg(**_PHYSX_SETTINGS)
    physx: PhysxCfg = PhysxCfg(**_PHYSX_SETTINGS)


@configclass
class HSRGraspSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.95), intensity=2500.0),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=TABLE_CENTRE, rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.47, 0.32)),
        ),
    )

    object: RigidObjectCfg = MISSING
    robot: ArticulationCfg = MISSING
    ee_frame: FrameTransformerCfg = MISSING


@configclass
class ActionsCfg:
    arm_action: ActionTerm = MISSING
    gripper_action: ActionTerm = MISSING


def _sanitise_terms(group) -> None:
    """Append the `finite` modifier to every ObsTerm in an observation group.

    Third and last layer of the stability defence, after the state guards in
    TerminationsCfg and the bounded penalty in RewardsCfg. rsl_rl raises on a
    single NaN anywhere in the policy group, so one bad environment out of 512
    ends the whole run -- observed twice, at iteration 91 both times, once with
    a guard already in place that could not see the joints it had excluded.

    Applied by iterating the group rather than by hand per term, so a term added
    later is covered automatically instead of quietly reopening the hole.
    """
    from isaaclab.utils import modifiers

    for name, term in vars(group).items():
        if name.startswith("_") or not isinstance(term, ObsTerm):
            continue
        term.modifiers = [*(term.modifiers or []), modifiers.ModifierCfg(func=mdp.finite)]


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Only quantities a real HSR could produce."""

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
        # Object pose from the head RGB-D camera on hardware; ground truth here,
        # because the initial benchmark is deliberately not visual RL.
        object_position = ObsTerm(func=mdp.object_position_b, noise=Unoise(n_min=-0.005, n_max=0.005))
        object_ee_offset = ObsTerm(func=mdp.object_ee_offset, noise=Unoise(n_min=-0.005, n_max=0.005))
        fingertip_span = ObsTerm(func=mdp.fingertip_span)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            _sanitise_terms(self)

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Simulator ground truth. Never available on hardware."""

        ee_pose = ObsTerm(func=mdp.ee_pose_b)
        object_position = ObsTerm(func=mdp.object_position_b)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            _sanitise_terms(self)

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    reset_arm = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.9, 1.1),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS),
        },
    )
    reset_hand = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            # Exactly the default pose, no scaling: the hand's opening is an action, not an initial condition.
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=H.GRIPPER_JOINTS),
        },
    )
    """Added 2026-09-19. The hand was never reset, so an episode began with whatever opening the previous one
    ended in -- open after a release, closed after a carry. Found while A/B-testing the PickPlace arm freeze:
    episodes following a released episode behaved measurably differently from episodes following a failed one."""
    reset_object = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            # Additive, in the asset's default frame. Kept well inside the
            # table so the object never starts hanging over an edge.
            "pose_range": {"x": (-0.10, 0.10), "y": (-0.12, 0.12), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )
    reset_joint_targets = EventTerm(func=mdp.reset_joint_targets_to_state, mode="reset")
    """Declared LAST so it reads the state the resets above wrote. Isaac Lab resets joint STATE and leaves the
    position TARGET alone, so without this the robot starts each episode driving back toward the previous
    episode's last command. See hsrlab.mdp.events.reset_joint_targets_to_state for the measurement that found it.
    Task configs that add their own reset events (the PickPlace release curriculum) must stay ahead of it."""


@configclass
class RewardsCfg:
    """Staged and separately logged: approach, then hold, then lift."""

    # Two scales, as in HSR-Reach-v0 and for the same measured reason: at the
    # 0.20-0.48 m distances that actually occur at episode start, a std=0.10
    # tanh evaluates to 0.036-0.0002, which is no gradient at all.
    reaching_far = RewTerm(func=mdp.object_ee_distance_l2, weight=-0.5)
    reaching_coarse = RewTerm(
        func=mdp.object_ee_distance, weight=1.0, params={"std": 0.30}
    )
    reaching_fine = RewTerm(
        func=mdp.object_ee_distance, weight=3.0, params={"std": 0.08}
    )
    # Proximity: the object is between the fingertips. Modest weight -- this is
    # an approach milestone, not the goal.
    holding = RewTerm(
        func=mdp.object_between_fingers, weight=2.0, params={"threshold": GRASP_THRESHOLD}
    )
    # Actual closure. Without a term that requires the fingers to be CLOSED, a
    # policy parks an open gripper around the object and collects `holding`
    # forever: measured, stage_reached reached 0.585 while stage_lifted stayed
    # at 0.007.
    grasped = RewTerm(
        func=mdp.object_grasped, weight=10.0,
        params={"threshold": GRASP_THRESHOLD, "max_span": GRASP_MAX_SPAN},
    )
    """Weight 10 is load-bearing, and lowering it was TESTED AND MUCH WORSE.

    Reading iterations 50-100 of the successful run in isolation makes this term
    look like a trap: `grasped` climbed 2.18 -> 3.68 while `stage_lifted` FELL
    0.0137 -> 0.0039, which is exactly what a hold-still local optimum looks
    like. It was not one. `stage_lifted` turned up sharply after iteration 200
    and the run finished at 0.42 evaluated success.

    Acting on that misreading -- `grasped` 10 -> 3, with `lifting` 15 -> 25 and
    `lift_height` 5 -> 15 both gated on the grasp -- was run as a full A/B
    against it, same seed and schedule, and lost badly:

        reward config                    success  reached  grasped  lifted
        grasped 10, lift terms ungated      0.42     0.97     0.97    0.42
        grasped  3, lift terms gated        0.06     0.91     0.91    0.06

    The reason is that this term does two jobs, not one. It is a hold-still
    incentive, and it is also the only signal that teaches the policy to CLOSE
    on the object at all. Cutting it removed the ladder before the policy had
    climbed it: `reached` decayed 0.92 -> 0.42 across the run, so there were
    ever fewer grasps for a raised lift reward to act on.

    The A/B changed weights AND gating together, so the two are not separable
    from this experiment alone. Gating the lift terms on the grasp remains
    defensible on correctness grounds -- `grasp_success`, the metric, has always
    required grasped AND lifted -- and is untested in isolation. It is NOT
    applied here, because the configuration that produced 0.42 is the one that
    ships."""

    lifting = RewTerm(
        func=mdp.object_is_lifted, weight=15.0, params={"minimal_height": LIFT_HEIGHT}
    )
    lift_height = RewTerm(
        func=mdp.object_lift_height, weight=5.0,
        params={"minimal_height": TABLE_HEIGHT + 0.01, "max_height": LIFT_HEIGHT},
    )

    # One-off, and weighted large. Reward terms are multiplied by the step time
    # (1/60 s here), so a one-shot bonus needs a weight two orders of magnitude
    # above a per-step shaping term to matter at all -- see an internal record.
    success_bonus = RewTerm(
        func=mdp.grasp_success, weight=100.0,
        params={"minimal_height": LIFT_HEIGHT, "grasp_threshold": GRASP_THRESHOLD,
                "max_span": GRASP_MAX_SPAN},
    )

    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-4)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2_bounded, weight=-1.0e-4,
        params={"max_velocity": 20.0,
                "asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)},
    )
    """Bounded, because the unbounded form destroyed a training run.

    An `l2` penalty on an unstable joint is quadratic in a quantity that can
    reach 1e10: measured at -1.4e19 for this term while every other term stayed
    normal, taking PPO's value loss to `inf` and the policy with it. Clamping at
    20 rad/s caps the term at 5 * 400 = 2000, i.e. -0.2 per step at this weight,
    against ~-0.0006 in healthy operation."""


# Joints the divergence guard watches: every driven joint, with the free-spinning
# wheels and casters excluded (they reach 189 rad/s in normal operation).
_GUARD_JOINTS = (
    H.BASE_JOINTS + H.TORSO_JOINTS + H.ARM_CHAIN_JOINTS + H.HEAD_JOINTS
    + H.GRIPPER_DRIVEN_JOINTS + H.GRIPPER_PASSIVE_JOINTS
)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    object_dropped = DoneTerm(
        func=mdp.root_height_below_minimum,
        params={"minimum_height": TABLE_HEIGHT - 0.25, "asset_cfg": SceneEntityCfg("object")},
    )
    """Ends the episode if the object is knocked off the table. Without this the
    policy can spend most of an episode reaching toward an object that is
    already on the floor, which both wastes samples and teaches nothing."""

    robot_diverged = DoneTerm(
        func=mdp.robot_state_unstable,
        params={"max_velocity": 50.0, "asset_cfg": SceneEntityCfg("robot", joint_names=_GUARD_JOINTS)},
    )
    """Resets an environment whose articulation has gone numerically unstable.

    Not hypothetical: a 512-env run diverged at iteration 70 with joint speeds
    of order 2.6e11 rad/s (`joint_vel_l2` reached -6.8e18), which sent the
    critic's value loss to `inf` and eventually put NaN in the policy
    observation, aborting training 91 iterations into 400. The actuator
    Uses `robot_state_unstable`, not Isaac Lab's stock
    `joint_vel_out_of_manual_limit`. The stock term was tried first and did not
    work: it tests `abs(v) > max_velocity`, which is False for NaN, so it goes
    silent exactly when it is needed. A run with it in place kept firing on only
    0.39% of episodes while the velocity penalty climbed through -1.4e19, and
    still died on a NaN observation at iteration 91.

    This guard is necessary but NOT sufficient on its own. Terminations are
    computed BEFORE rewards, so a diverging step's reward reaches the rollout
    buffer no matter how promptly the environment resets -- which is why the
    `joint_vel` penalty is bounded as well. The two fixes address different
    halves of the same failure: this one keeps NaN out of the observations, the
    bounded penalty keeps a single bad environment from destroying the critic.

    Both the threshold and the joint set are measured, not assumed. A first
    attempt -- 20 rad/s over *every* joint -- fired on 44% of episodes, because
    the free-spinning wheels and casters legitimately reach 189 rad/s and are
    not part of the articulation's stability at all. Over the driven joints,
    400 steps x 64 envs of uniform-random actions peak at 15.6 rad/s
    (`arm_roll_joint`); 50 rad/s leaves 3.2x margin over that while staying ten
    orders of magnitude below the divergence it exists to catch."""

    object_diverged = DoneTerm(func=mdp.object_state_unstable,
                               params={"asset_cfg": SceneEntityCfg("object")})
    """The robot guard cannot see the object's own state, and grasp observations
    include the object's position in the robot frame."""

    object_out_of_range = DoneTerm(
        func=mdp.root_pos_out_of_range,
        params={"max_distance": 2.0, "asset_cfg": SceneEntityCfg("object")},
    )
    """Ends the episode if the object leaves the neighbourhood entirely.

    The drop termination alone only catches objects that fall. A light object
    struck by a fast-moving gripper can be launched sideways or upward instead,
    and the episode then continues with the object receding. Combined with the
    clamp on `object_ee_distance_l2`, this bounds what a single bad contact can
    do to a training batch."""


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -1.0e-3, "num_steps": 8000},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -1.0e-3, "num_steps": 8000},
    )


@configclass
class HSRGraspEnvCfg(ManagerBasedRLEnvCfg):
    scene: HSRGraspSceneCfg = HSRGraspSceneCfg(num_envs=512, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 10.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.physics = HSRPhysicsCfg()
        self.viewer.eye = (2.0, 2.0, 1.6)
        self.viewer.lookat = (0.4, 0.0, 0.7)

        self.scene.robot = H.hsr_articulation_cfg(prim_path="{ENV_REGEX_NS}/Robot")

        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=(TABLE_CENTRE[0], TABLE_CENTRE[1], TABLE_HEIGHT + OBJECT_SIZE / 2),
                rot=(0.0, 0.0, 0.0, 1.0),
            ),
            spawn=sim_utils.CuboidCfg(
                size=(OBJECT_SIZE,) * 3,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False,
                    max_depenetration_velocity=5.0,
                    # A light object needs many solver iterations to be held
                    # stably by two soft, force-limited fingers.
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
                collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.15, 0.10)),
                # High friction. The gripper is force-limited to 20 N deliberately
                # (it should squeeze, not crush), so the grasp is friction-held
                # rather than pinch-held, and the predecessor project's own
                # experience was that this is the difference between a grasp that
                # holds through a transport and one that slips.
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.2, dynamic_friction=1.0, restitution=0.0
                ),
            ),
        )

        marker = FRAME_MARKER_CFG.copy()
        marker.markers["frame"].scale = (0.04, 0.04, 0.04)
        marker.prim_path = "/Visuals/EEFrame"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/" + H.BODY_REL_PATHS["base_link"],
            debug_vis=False,
            visualizer_cfg=marker,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + H.BODY_REL_PATHS[H.EE_PARENT_BODY],
                    name="end_effector",
                    offset=OffsetCfg(pos=H.EE_OFFSET_POS, rot=H.EE_OFFSET_ROT),
                ),
                # No finger frames here. Grasp geometry is read directly from
                # the distal links' body state (see hsrlab.mdp.rewards.
                # _pad_positions) because a FrameTransformer offset is applied
                # in the target prim's frame and getting it wrong is both easy
                # and silent.
            ],
        )

        self.actions.arm_action = mdp.JointPositionToLimitsActionCfg(
            asset_name="robot",
            joint_names=H.ARM_CHAIN_JOINTS,
            scale=1.0,
            rescale_to_limits=True,
        )
        # Binary open/close over the five DRIVEN gripper joints. The four
        # compliant spring-sub-loop joints are deliberately absent: commanding
        # them over-constrains the linkage (see hsrlab.robots.hsr).
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=H.GRIPPER_DRIVEN_JOINTS,
            open_command_expr=dict(H.GRIPPER_OPEN_TARGETS),
            close_command_expr=dict(H.GRIPPER_CLOSED_TARGETS),
        )


ACTION_RATE_WEIGHT = -5.0e-3
"""Action-rate penalty for the stabilised Grasp configurations, applied from iteration 0.

The published configuration used -1e-4, raised to -1e-3 only after 8000 env
steps. Measured in its seed-43 run, the term logged -0.012 per second against
2-7 per second for `grasped` and `lifting`: three orders of magnitude too small
to matter. Deterministic evaluation of the resulting policies shows actions
reversing direction on 19-61% of steps (internal file measure_action_chatter.py (not released)),
with 30-75% of raw actions beyond the [-1, 1] clamp.

-5e-3 is fifty times the old value. At that run's late-training action rate
(sum of squared action changes ~120 per second) it would cost ~0.6 per second,
comparable to the smaller task terms, while a smooth policy pays almost
nothing. It is deliberately below the -1e-2 to -1e-1 that Isaac Lab's Franka
lift config reaches, because it applies from the first iteration, when
exploration noise alone (std 1.0) makes the term large."""

ARM_ACTION_EMA_ALPHA = 0.3
"""Low-pass weight on the arm joint targets in G2: target = 0.3 * new + 0.7 * previous.

At 60 Hz that is a ~40 ms time constant, a cutoff around 4 Hz, against grasp
motions that take ~1 s. Justified by the measured mechanism, not by taste:
JointPositionToLimits maps an action straight onto a joint's FULL range, so a
policy flip between two outputs moves the PD target by up to several radians in
one step. The filter is a property of the controller, not of the observation,
so it deploys unchanged as a first-order filter in front of the HSR's joint
trajectory interface. The gripper stays binary and unfiltered."""


@configclass
class HSRGraspSmoothEnvCfg(HSRGraspEnvCfg):
    """G1 of the Grasp stabilisation experiment: a real action-rate penalty from iteration 0.

    Identical to HSR-Grasp-v0 except the action-rate weight and the removal of
    its curriculum term, which would otherwise LOWER it to -1e-3 at step 8000.
    Paired with the privileged, unnormalised critic in the agent config.
    See internal note grasp_stabilization.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.action_rate.weight = ACTION_RATE_WEIGHT
        self.curriculum.action_rate = None


@configclass
class HSRGraspSmoothEMAEnvCfg(HSRGraspSmoothEnvCfg):
    """G2: G1 plus a first-order low-pass filter on the arm joint targets."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = mdp.EMAJointPositionToLimitsActionCfg(
            asset_name="robot",
            joint_names=H.ARM_CHAIN_JOINTS,
            scale=1.0,
            rescale_to_limits=True,
            alpha=ARM_ACTION_EMA_ALPHA,
        )


ACTION_RATE_LATE_WEIGHT = -1.0e-1
ACTION_RATE_LATE_STEP = 400 * 32
"""G5: the action-rate weight rises to Isaac Lab's Franka-lift final value at iteration 400.

Measured on G1 (seed 42, last 20 iterations): `action_rate` logged -0.018 against
+15 for the grasp and lift terms, 0.1% of the return, and the evaluated policy
still reversed direction on 64% of steps. -1e-1 is twenty times G1's weight. It
starts at G1's -5e-3 and switches only after iteration 400, by which the
fastest-learning configuration (G4) had already learned to lift."""

ARM_DELTA_STEP = {
    "arm_lift_joint": 0.004,
    "arm_flex_joint": 0.025,
    "arm_roll_joint": 0.025,
    "wrist_flex_joint": 0.025,
    "wrist_roll_joint": 0.025,
}
"""G6: maximum joint target change per env step (60 Hz): 0.24 m/s on the lift, 1.5 rad/s elsewhere.

Placeholders of the same order as the scripted PickPlace controller's 0.06 rad
step limit, not measured HSR limits. A reach across the arm_flex range takes
about 1.7 s at full command, inside the grasp episode."""


@configclass
class HSRGraspSmoothLateEnvCfg(HSRGraspSmoothEnvCfg):
    """G5: G1's action-rate penalty from iteration 0, raised to -1e-1 at iteration 400."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.action_rate = CurrTerm(
            func=mdp.modify_reward_weight,
            params={"term_name": "action_rate", "weight": ACTION_RATE_LATE_WEIGHT,
                    "num_steps": ACTION_RATE_LATE_STEP},
        )


@configclass
class HSRGraspDeltaEnvCfg(HSRGraspSmoothEnvCfg):
    """G6: G1's reward, arm actions as bounded increments of an integrated joint target."""

    def __post_init__(self):
        super().__post_init__()
        self.actions.arm_action = mdp.DeltaJointPositionActionCfg(
            asset_name="robot", joint_names=H.ARM_CHAIN_JOINTS, step=dict(ARM_DELTA_STEP))


@configclass
class HSRGraspEnvCfg_PLAY(HSRGraspEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRGraspEnvCfg_DEMO(HSRGraspEnvCfg_PLAY):
    """Play variant framed for video capture and figures.

    Identical dynamics to `HSRGraspEnvCfg_PLAY`; only the camera moves. The
    benchmark viewer sits back far enough to keep tiled environments in frame,
    which makes a recording useless for showing a grasp -- the 5 cm cube is a few
    pixels across. This frames the table and the gripper.

    Separate config rather than a flag because Isaac Lab 3.0 silently drops Hydra
    overrides and `scripts/_launcher.py` refuses to run rather than let that
    happen.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        # Close three-quarter view of the tabletop. The table centre is
        # (0.45, 0.08, 0.60) and the cube sits on top of it.
        self.viewer.eye = (1.70, -1.25, 1.40)
        self.viewer.lookat = (0.45, 0.06, 0.80)


@configclass
class HSRGraspSmoothEnvCfg_PLAY(HSRGraspSmoothEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRGraspSmoothEMAEnvCfg_PLAY(HSRGraspSmoothEMAEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRGraspSmoothLateEnvCfg_PLAY(HSRGraspSmoothLateEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


@configclass
class HSRGraspDeltaEnvCfg_PLAY(HSRGraspDeltaEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


# ---------------------------------------------------------------------------
# Sim-to-real: domain randomisation on the frozen Grasp baseline G5 (hsrlab.randomization)
# ---------------------------------------------------------------------------


@configclass
class HSRGraspSmoothLateDREnvCfg(HSRGraspSmoothLateEnvCfg):
    """G5 trained under ``medium`` domain randomisation: object mass and friction, arm/wrist actuator gains,
    2x observation noise. Single change against G5; evaluated on the nominal G5 Play config and on the held-out
    ``perturbed`` config below."""

    def __post_init__(self):
        super().__post_init__()
        from hsrlab.randomization import apply_domain_randomization

        apply_domain_randomization(self, "medium", H.ARM_CHAIN_JOINTS)


@configclass
class HSRGraspSmoothLateEnvCfg_PERTURBED(HSRGraspSmoothLateEnvCfg_PLAY):
    """Held-out robustness evaluation (sim-to-real proxy): ``perturbed`` randomisation, wider than training on every
    dimension, WITH 3x observation noise. No policy is trained on this config."""

    evaluation_keeps_observation_noise: bool = True

    def __post_init__(self):
        super().__post_init__()
        from hsrlab.randomization import apply_domain_randomization

        self.observations.policy.enable_corruption = True
        apply_domain_randomization(self, "perturbed", H.ARM_CHAIN_JOINTS)

