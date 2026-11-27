# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-Reach-v0: drive the HSR's end effector to a commanded pose.

Task 0 of the HSRLab benchmark. Its purpose is not the skill itself -- reaching
is easy -- but to exercise the whole pipeline end to end on real HSR hardware
kinematics: action space, the two observation groups, a decomposed reward,
resets, termination, curriculum, and PPO. Everything later (grasp, pick-place,
mobile pick-place) reuses this skeleton, so it is worth getting exactly right.

The base is held fixed here. HSR-Reach-WholeBody-v0 adds the base and torso.
"""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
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
# Physics
##


@configclass
class HSRPhysicsCfg(PresetCfg):
    """PhysX settings for HSR tasks.

    PhysX only, deliberately. Isaac Lab 3.0 ships a Newton backend too, but it
    is beta, has no wheeled or mobile-base assets, and no validated
    manipulation-with-gripper tasks. Structured as a PresetCfg so a
    ``newton_mjwarp`` branch can be added later without touching task code.
    """

    default: PhysxCfg = PhysxCfg(bounce_threshold_velocity=0.2)
    physx: PhysxCfg = PhysxCfg(bounce_threshold_velocity=0.2)


##
# Scene
##


@configclass
class HSRReachSceneCfg(InteractiveSceneCfg):
    """Bare scene: ground, light, HSR, and an end-effector frame sensor."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0)),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.95), intensity=2500.0),
    )

    robot: ArticulationCfg = MISSING
    ee_frame: FrameTransformerCfg = MISSING


##
# MDP
##


@configclass
class CommandsCfg:
    """Goal poses for the end effector."""

    # Ranges are filled in from the MEASURED workspace (scripts/measure_workspace.py)
    # in HSRReachEnvCfg.__post_init__, not guessed here.
    ee_pose = mdp.PositionGoalCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        position_success_threshold=0.05,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=MISSING, pos_y=MISSING, pos_z=MISSING,
            roll=MISSING, pitch=MISSING, yaw=MISSING,
        ),
    )


@configclass
class ActionsCfg:
    arm_action: ActionTerm = MISSING


@configclass
class ObservationsCfg:
    """Two groups, split for sim-to-real from the outset (see hsrlab.mdp.observations)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Only quantities a real HSR can measure."""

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
        pose_command = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Simulator ground truth. Never available on hardware."""

        ee_pose = ObsTerm(func=mdp.ee_pose_b)
        ee_position_error = ObsTerm(func=mdp.ee_position_error_vec, params={"command_name": "ee_pose"})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    reset_arm = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            # A narrow band around the home pose rather than Isaac Lab's usual
            # (0.5, 1.5). The HSR's arm_flex_joint range is [-2.62, 0.0], so
            # scaling its default of -0.05 by 1.5 lands at -0.075 while scaling
            # arm_lift's default of 0.0 does nothing at all -- multiplicative
            # scaling is a poor fit for joints whose neutral value is zero or
            # sits on a limit. Randomisation of the START pose is added as an
            # explicit curriculum stage instead.
            "position_range": (0.9, 1.1),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS),
        },
    )


@configclass
class RewardsCfg:
    """Each term is weighted and logged independently (Episode_Reward/<name>).

    Two things about the weights are not obvious and were established by
    watching a run fail:

    **Isaac Lab multiplies every reward term by the environment step time.** At
    60 Hz that is a factor of 1/60, which matters enormously for a ONE-OFF term
    like the success bonus: a weight of 5.0 is worth 0.083 per goal reached,
    against shaping terms worth several units per episode. The first version of
    this config did exactly that, and the result was a policy that optimised the
    shaping perfectly while having almost no incentive to close the last five
    centimetres -- return climbed to 9.9 while the success rate sat near 0.1.
    The bonus is now weighted so that reaching the goal is worth more than
    hovering near it.

    **There is no orientation term.** The HSR's arm is 5-DOF, so it cannot in
    general achieve an arbitrary 6-DOF pose; penalising orientation error
    against a uniformly-sampled yaw is a permanent, unsatisfiable gradient
    pulling against position. Measured: mean orientation error stayed near
    0.8 rad throughout while position performance degraded after iteration ~170.
    HSR-Reach-v0 is a POSITION task, and the commanded orientation is therefore
    held fixed. An orientation-conditioned variant belongs as its own task, with
    a reachable orientation set.
    """

    # -- task ------------------------------------------------------------
    # Three position terms at different scales, deliberately. The unbounded one
    # provides a gradient from anywhere in the workspace; the wide tanh shapes
    # the approach; the narrow tanh is the only term with real gradient inside
    # 10 cm, which is where the task is actually won or lost.
    ee_position_tracking = RewTerm(
        func=mdp.ee_position_error, weight=-1.0, params={"command_name": "ee_pose"}
    )
    ee_position_tracking_coarse = RewTerm(
        func=mdp.ee_position_error_tanh, weight=1.0, params={"command_name": "ee_pose", "std": 0.2}
    )
    ee_position_tracking_fine = RewTerm(
        func=mdp.ee_position_error_tanh, weight=3.0, params={"command_name": "ee_pose", "std": 0.05}
    )
    success_bonus = RewTerm(
        func=mdp.ee_position_success, weight=50.0,
        params={"command_name": "ee_pose", "threshold": 0.05},
    )

    # -- regularisation --------------------------------------------------
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-4)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)},
    )
    joint_limits = RewTerm(
        func=mdp.joint_pos_limit_margin, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)},
    )


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """Loosen the regularisers once the task itself is being solved.

    Applied late on purpose: penalising action rate from step zero suppresses
    the exploration the policy needs to find the goal at all, while leaving it
    weak forever gives a policy that reaches accurately but jitters -- which
    transfers badly to hardware.
    """

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -1.0e-3, "num_steps": 8000},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -1.0e-3, "num_steps": 8000},
    )


##
# Environment
##


@configclass
class HSRReachEnvCfg(ManagerBasedRLEnvCfg):
    """Arm-only reach with the HSR."""

    scene: HSRReachSceneCfg = HSRReachSceneCfg(num_envs=1024, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 12.0
        self.sim.dt = 1.0 / 120.0
        self.sim.render_interval = self.decimation
        self.sim.physics = HSRPhysicsCfg()
        self.viewer.eye = (2.5, 2.5, 2.0)
        self.viewer.lookat = (0.0, 0.0, 0.7)

        # -- robot -------------------------------------------------------
        self.scene.robot = H.hsr_articulation_cfg(prim_path="{ENV_REGEX_NS}/Robot")

        # -- end-effector frame -----------------------------------------
        # hand_palm_link does not survive fixed-joint merging, so the palm is
        # reconstructed as an offset from wrist_roll_link using hsrb4s.urdf's
        # own hand_palm_joint origin. See hsrlab.robots.hsr for the details.
        marker = FRAME_MARKER_CFG.copy()
        marker.markers["frame"].scale = (0.06, 0.06, 0.06)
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
            ],
        )

        # -- actions -----------------------------------------------------
        # JointPositionToLimits, NOT the JointPositionAction the Franka
        # reference uses. That term computes `target = default + scale * action`,
        # which assumes joints with comparable ranges and mid-range defaults.
        # The HSR has neither. Measured coverage with scale=0.5:
        #
        #   arm_lift_joint    [ 0.00, 0.69] m   -> reachable [ 0.00, 0.50]   72%
        #   arm_flex_joint    [-2.62, 0.00] rad -> reachable [-0.55, 0.00]   21%
        #   arm_roll_joint    [-2.09, 3.84] rad -> reachable [-0.50, 0.50]   17%
        #   wrist_flex_joint  [-1.92, 1.22] rad -> reachable [-0.50, 0.50]   32%
        #   wrist_roll_joint  [-1.92, 3.67] rad -> reachable [-0.50, 0.50]   18%
        #
        # So four of five joints were confined to under a third of their travel,
        # while the command box is drawn from a workspace measured over their
        # FULL ranges -- most goals were simply unreachable. Observed as a
        # position error that plateaued near 0.145 m against a 0.05 m success
        # threshold while the return kept rising: the policy was optimising
        # correctly inside a box that did not contain the answer.
        #
        # rescale_to_limits maps action [-1, 1] onto each joint's actual limits,
        # which is what makes a 0.69 m prismatic and a 5.93 rad revolute
        # commandable by the same normalised action vector.
        self.actions.arm_action = mdp.JointPositionToLimitsActionCfg(
            asset_name="robot",
            joint_names=H.ARM_CHAIN_JOINTS,
            scale=1.0,
            rescale_to_limits=True,
        )

        # -- command -----------------------------------------------------
        # The rewards and the evaluator measure against ee_frame (the palm), and
        # the debug drawing marks that point too (PositionGoalCommandCfg).
        # body_name is still read by Isaac Lab's own logged
        # Metrics/position_error and Metrics/success_rate, which therefore
        # measure to wrist_roll_link, 14.1 cm short of the palm.
        self.commands.ee_pose.body_name = H.EE_PARENT_BODY
        r = H.REACH_COMMAND_RANGES
        self.commands.ee_pose.ranges.pos_x = r["pos_x"]
        self.commands.ee_pose.ranges.pos_y = r["pos_y"]
        self.commands.ee_pose.ranges.pos_z = r["pos_z"]
        # Orientation is held fixed: this is a position task (see RewardsCfg).
        # The command keeps its 7-D shape so an orientation-conditioned variant
        # can reuse the same observation layout.
        self.commands.ee_pose.ranges.roll = (0.0, 0.0)
        self.commands.ee_pose.ranges.pitch = (0.0, 0.0)
        self.commands.ee_pose.ranges.yaw = (0.0, 0.0)


@configclass
class HSRReachEnvCfg_PLAY(HSRReachEnvCfg):
    """Smaller, noise-free variant for visual inspection and evaluation."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        # ONE goal per episode, sampled at reset and never resampled, so that
        # "final error" is a meaningful evaluation quantity.
        #
        # The interval must be strictly LONGER than the episode, not equal to
        # it. With the training config's 4 s resampling inside a 12 s episode
        # the terminal error is measured against a goal drawn moments earlier;
        # setting the interval to exactly the episode length merely moves the
        # resample onto the terminal step itself. Both report a mean final error
        # near 0.35 m for every checkpoint regardless of policy quality -- a
        # constant that is a property of the measurement, not of the policy.
        self.commands.ee_pose.resampling_time_range = (1.0e6, 1.0e6)


@configclass
class HSRReachNoCurriculumEnvCfg(HSRReachEnvCfg):
    """HSR-Reach-v0 with the reward-weight curriculum removed.

    Diagnostic only. Evaluated success on this task falls 0.70 -> 0.52 -> 0.38
    across checkpoints 150/300/599 while the episodic return falls with it. The
    curriculum raises the action_rate and joint_vel penalties tenfold at
    iteration 333 (8000 steps / 24 per iteration) and the `action_rate` term
    does grow 13x after it, so this variant isolates how much of the late
    collapse the curriculum is responsible for.
    """

    def __post_init__(self):
        super().__post_init__()
        self.curriculum.action_rate = None
        self.curriculum.joint_vel = None


@configclass
class HSRReachNullSpaceAnchorEnvCfg(HSRReachEnvCfg):
    """HSR-Reach-v0 with the one task-irrelevant joint anchored to its default.

    Diagnostic only, not part of the benchmark.

    Tests whether the late unlearning is ultimately caused by the policy
    random-walking through a direction the reward does not constrain.

    ``wrist_roll_joint`` rotates about its own z axis while the palm sits at
    ``xyz=(0.012, 0.0, 0.1405)`` in that frame, so it sweeps the end effector
    around a circle of radius 12 mm and does not move it in z at all. Against a
    50 mm success threshold and a 43 mm mean final error that is a real but very
    weak lever -- enough to wander, nowhere near enough to be pinned. (The repo
    previously described this joint as contributing no translation at all, which
    is the right intuition and the wrong number; 12 mm is what the URDF says.)

    Measured consequence, read straight out of the shipped run's
    stored checkpoints: between checkpoints 150 and 599 the actor's observation
    normaliser mean for that joint shifts 2.370 standard deviations and its spread
    nearly triples (0.600 -> 1.771), while the pose command -- sampled from a fixed
    distribution -- moves less than 0.014. It is by a wide margin the most mobile
    thing in the observation.

    That matters because the normaliser chases it. Disabling observation
    normalisation removes most of the degradation (checkpoint 599: 0.0833 ->
    0.5333 over three seeds), which establishes the non-stationary input transform
    as the transmission path. This variant asks the question one step further
    back: if the policy is not free to wander in the first place, is there
    anything left to transmit?

    A weak anchor is deliberate, and the 12 mm lever is exactly why the weight
    matters. The joint is nearly task-irrelevant, so pulling it toward its default
    should cost little -- but "little" is not "nothing", and if this term
    measurably hurts reach accuracy then 12 mm is being used and the premise is
    wrong. That is worth knowing either way.

    Train it with ``--max_iterations 600``; the shipped 200 stops before the
    degradation under study begins.
    """

    def __post_init__(self):
        super().__post_init__()
        self.rewards.wrist_roll_anchor = RewTerm(
            func=mdp.joint_deviation_l1,
            weight=-0.05,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=["wrist_roll_joint"])},
        )


@configclass
class HSRReachEnvCfg_DEMO(HSRReachEnvCfg_PLAY):
    """Play variant framed for video capture and paper figures.

    Identical dynamics to `HSRReachEnvCfg_PLAY` -- same policy, same command
    distribution, same evaluation semantics. The only change is where the camera
    sits, so a recording shows the arm rather than a wide shot of tiled
    environments.

    The benchmark's own viewer is deliberately pulled back to keep several
    environments in frame while training; that framing is unreadable as a figure,
    where the reader needs to see the end effector approach the goal marker. Kept
    as a separate config rather than a flag because `scripts/play.py` cannot
    accept Hydra overrides -- Isaac Lab 3.0 drops them silently, and
    `scripts/_launcher.py` refuses to run rather than let that happen.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        # Front-right three-quarter view of the reachable workspace, which is
        # x [0.285, 0.562], y [0.01, 0.158], z [0.394, 1.087] m.
        self.viewer.eye = (1.58, -1.18, 1.28)
        self.viewer.lookat = (0.40, 0.08, 0.66)
