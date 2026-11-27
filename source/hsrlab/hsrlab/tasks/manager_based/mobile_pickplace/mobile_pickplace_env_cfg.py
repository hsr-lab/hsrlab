# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-MobilePickPlace-v0: drive to a table, pick a cube, carry it along the table, place it.

The first-version headline task. It combines the two validated halves:

1. **start** 1.3-2.0 m from the table, heading within +/-pi/2;
2. **navigate** so the object enters the arm's validated dexterous box in the
   base frame (HSR-PickPlace-v0's region) and **align** the base;
3. **reach, grasp, secure hold** -- PickPlace's tracker and thresholds, unchanged;
4. **transport**: the target is 0.4-1.0 m along the table, outside the arm's
   reach from the pick pose, so the base has to carry the object;
5. **place and release** inside the 3 cm tolerance.

Success decomposition: ``navigation_success`` (hsrlab.mdp.mobile), then
``reach``, ``secure_grasp``, ``transport``, ``released_in_target`` and
``success`` from hsrlab.mdp.pickplace.

Actions (9-D): base (vx, vy, wz) in the base frame with position hold, the five
arm-chain joints rescaled to limits (Grasp's G1 action semantics), binary
gripper. arm_lift carries the torso. Success does not terminate the episode.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils.configclass import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

import hsrlab.mdp as mdp
from hsrlab.robots import hsr as H
from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G
from hsrlab.tasks.manager_based.pickplace import pickplace_env_cfg as P

TABLE_CENTRE_XY = (2.00, 0.00)
TABLE_SIZE = (0.50, 1.60, 0.04)
TABLE_NEAR_EDGE_X = TABLE_CENTRE_XY[0] - TABLE_SIZE[0] / 2

OBJECT_STRIP = {"x": (TABLE_NEAR_EDGE_X + 0.10, TABLE_NEAR_EDGE_X + 0.20), "y": (-0.60, 0.60)}
"""Where objects and targets are drawn: a 10 cm strip along the near edge, reachable from a base beside the table."""

DEXTEROUS_BOX_BASE = {"x": P.PICK_REGION["x"], "y": P.PICK_REGION["y"]}
"""The fixed-base PickPlace region, now in the BASE frame: where the arm is validated to pick and place."""

MOBILE = dict(
    base_joints=H.BASE_JOINTS,
    dexterous_x=DEXTEROUS_BOX_BASE["x"],
    dexterous_y=DEXTEROUS_BOX_BASE["y"],
    ready_speed=0.05,
    base_radius=0.28,
    table_x=(TABLE_NEAR_EDGE_X, TABLE_CENTRE_XY[0] + TABLE_SIZE[0] / 2),
    table_y=(TABLE_CENTRE_XY[1] - TABLE_SIZE[1] / 2, TABLE_CENTRE_XY[1] + TABLE_SIZE[1] / 2),
)

BASE_POSITION_STIFFNESS = 1.0e5


@configclass
class MobileSceneCfg(P.PickPlaceSceneCfg):
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(TABLE_CENTRE_XY[0], TABLE_CENTRE_XY[1], G.TABLE_HEIGHT - TABLE_SIZE[2] / 2), rot=(0.0, 0.0, 0.0, 1.0)),
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.47, 0.32)),
        ),
    )


@configclass
class ActionsCfg:
    base_velocity = mdp.HSRBaseVelocityActionCfg(
        asset_name="robot", joint_names=H.BASE_JOINTS, max_lin_vel=0.3, max_ang_vel=0.6, hold_position=True)
    arm_action = mdp.JointPositionToLimitsActionCfg(
        asset_name="robot", joint_names=H.ARM_CHAIN_JOINTS, scale=1.0, rescale_to_limits=True)
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot", joint_names=H.GRIPPER_DRIVEN_JOINTS,
        open_command_expr=dict(H.GRIPPER_OPEN_TARGETS), close_command_expr=dict(H.GRIPPER_CLOSED_TARGETS))


@configclass
class CommandsCfg:
    place_target = mdp.PlaceTargetCommandCfg(
        resampling_time_range=(1.0e6, 1.0e6),
        debug_vis=True,
        x_range=OBJECT_STRIP["x"],
        y_range=OBJECT_STRIP["y"],
        z=P.OBJECT_REST_Z,
        min_distance=0.40,
        tolerance=P.PICKPLACE_CRITERIA["place_xy_tolerance"],
        marker_depth=G.OBJECT_SIZE / 2 - 0.002,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Encoders, odometry, and object and target positions in the BASE frame."""

        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01),
                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01),
                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)})
        base_velocity = ObsTerm(func=mdp.base_velocity_base, noise=Unoise(n_min=-0.02, n_max=0.02))
        object_position = ObsTerm(func=mdp.object_position_base, noise=Unoise(n_min=-0.005, n_max=0.005))
        object_ee_offset = ObsTerm(func=mdp.object_ee_offset_base, noise=Unoise(n_min=-0.005, n_max=0.005))
        target_position = ObsTerm(func=mdp.target_position_base, noise=Unoise(n_min=-0.005, n_max=0.005))
        fingertip_span = ObsTerm(func=mdp.fingertip_span)
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True
            G._sanitise_terms(self)

    @configclass
    class PrivilegedCfg(ObsGroup):
        base_pose = ObsTerm(func=mdp.base_pose_env)
        ee_pose = ObsTerm(func=mdp.ee_pose_b)
        object_position_env = ObsTerm(func=mdp.object_position_b)
        object_orientation = ObsTerm(func=mdp.root_quat_w, params={"asset_cfg": SceneEntityCfg("object")})
        object_lin_vel = ObsTerm(func=mdp.root_lin_vel_w, params={"asset_cfg": SceneEntityCfg("object")})
        object_target_offset = ObsTerm(func=mdp.object_target_offset)
        finger_forces = ObsTerm(func=mdp.finger_object_forces)
        pickplace_flags = ObsTerm(func=mdp.pickplace_stage_flags)
        mobile_flags = ObsTerm(func=mdp.mobile_stage_flags)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True
            G._sanitise_terms(self)

    policy: PolicyCfg = PolicyCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    reset_base = EventTerm(
        func=mdp.reset_mobile_base, mode="reset",
        params={"joint_names": H.BASE_JOINTS, "x_range": (-0.20, 0.20), "y_range": (-0.40, 0.40),
                "yaw_range": (-1.5708, 1.5708)},
    )
    reset_arm = EventTerm(
        func=mdp.reset_joints_by_scale, mode="reset",
        params={"position_range": (0.9, 1.1), "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=H.ARM_CHAIN_JOINTS)},
    )
    reset_object = EventTerm(
        func=mdp.reset_root_state_uniform, mode="reset",
        params={
            "pose_range": {"x": (OBJECT_STRIP["x"][0] - sum(OBJECT_STRIP["x"]) / 2,
                                 OBJECT_STRIP["x"][1] - sum(OBJECT_STRIP["x"]) / 2),
                           "y": OBJECT_STRIP["y"], "yaw": (-3.14, 3.14)},
            "velocity_range": {}, "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class RewardsCfg(P.RewardsCfg):
    """PickPlace's staged rewards, plus base shaping toward the pick and place poses."""

    base_approach_coarse = RewTerm(func=mdp.base_approach_object, weight=3.0, params={"std": 0.8})
    base_approach_fine = RewTerm(func=mdp.base_approach_object, weight=3.0, params={"std": 0.10})
    base_carry_coarse = RewTerm(func=mdp.base_carry_to_target, weight=4.0, params={"std": 0.8})
    base_carry_fine = RewTerm(func=mdp.base_carry_to_target, weight=4.0, params={"std": 0.10})
    mobile_progress = RewTerm(func=mdp.mobile_progress, weight=0.0)
    table_collision = RewTerm(func=mdp.base_into_table, weight=-300.0)


@configclass
class TerminationsCfg(P.TerminationsCfg):
    table_collision = DoneTerm(func=mdp.base_into_table)
    object_out_of_range = DoneTerm(func=mdp.root_pos_out_of_range,
                                   params={"max_distance": 3.5, "asset_cfg": SceneEntityCfg("object")})


@configclass
class HSRMobilePickPlaceEnvCfg(P.HSRPickPlaceEnvCfg):
    scene: MobileSceneCfg = MobileSceneCfg(num_envs=512, env_spacing=6.0)
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 40.0
        self.mobile = dict(MOBILE)
        self.viewer.eye = (0.3, -2.6, 2.4)
        self.viewer.lookat = (1.6, 0.0, 0.6)
        # The object default sits at the strip centre; reset_object adds the offsets. Restated here because
        # HSRPickPlaceEnvCfg.__post_init__ rewrites reset_object's range to the fixed-base region.
        self.scene.object.init_state.pos = (sum(OBJECT_STRIP["x"]) / 2, 0.0, P.OBJECT_REST_Z)
        half_x = (OBJECT_STRIP["x"][1] - OBJECT_STRIP["x"][0]) / 2
        self.events.reset_object.params["pose_range"] = {"x": (-half_x, half_x), "y": OBJECT_STRIP["y"],
                                                         "yaw": (-3.14, 3.14)}
        # Base: position-tracking velocity control (see HSRBaseVelocityActionCfg.hold_position).
        self.scene.robot.actuators["base"].stiffness = BASE_POSITION_STIFFNESS
        # Action smoothness applies to the whole 9-D action.
        self.rewards.action_rate.weight = G.ACTION_RATE_WEIGHT


@configclass
class HSRMobilePickPlaceEnvCfg_PLAY(HSRMobilePickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False


# ============================================================================
# Release-and-stop: the recipe that unblocked fixed-base PickPlace (B3)
# ============================================================================
def _release_stop_and_descent(env_cfg, freeze_base: bool = True) -> None:
    """The B3 recipe (internal note pickplace_validation, "B3 unblocked") on the mobile task.

    Mirrors ``pickplace_env_cfg._release_stop_and_descent`` and reuses its constants:

    1. the open command is latched for ``P.GRIPPER_OPEN_HOLD_STEPS`` and made ONE-WAY after a secure
       grasp, so a release is a single sampled decision instead of ~30 consecutive ones;
    2. the joint targets are HELD at their release values ("release, then stop"), so the robot cannot
       knock the object it has just let go of;
    3. a linear descent reward over the target, which is what makes lowering onto it worth doing.

    ``latch_before_grasp=False``: the latch re-arms while open is commanded, so before a grasp exists it delays
    CLOSING by up to 0.48 s and costs grasps (this task's scripted controller fell 0.94 -> 0.48 through that path
    alone). Release semantics after the grasp are unaffected.

    The freeze list is the one difference from the fixed-base recipe. There it is the arm chain; here
    the BASE joints are frozen too, because the mobile action interface can drive the whole robot away
    after the release, which sweeps the (frozen) hand through the placed object -- the same failure the
    arm freeze fixes, one link further up. The freeze is only a position-target hold, and
    ``HSRBaseVelocityAction`` keeps writing a velocity target the same step, so a policy that keeps
    commanding full speed after releasing still gets a bounded steady-state offset of
    ``damping / stiffness * v = 0.1 s * v`` (<= 3 cm), not a stop; unbounded travel is what it prevents.
    Same mechanism as the arm, no new one.
    """
    g = env_cfg.actions.gripper_action
    env_cfg.actions.gripper_action = mdp.LatchedOpenBinaryJointPositionActionCfg(
        asset_name=g.asset_name, joint_names=g.joint_names, open_command_expr=g.open_command_expr,
        close_command_expr=g.close_command_expr, open_hold_steps=P.GRIPPER_OPEN_HOLD_STEPS,
        permanent_after_grasp=True, latch_before_grasp=False,
        freeze_joint_names=list(H.ARM_CHAIN_JOINTS) + (list(H.BASE_JOINTS) if freeze_base else []),
    )
    env_cfg.rewards.place_descend_linear = RewTerm(
        func=mdp.pp_place_descend_linear, weight=P.PLACE_DESCEND_LINEAR_WEIGHT,
        params={"span": P.PLACE_DESCEND_LINEAR_SPAN},
    )
    # The freeze writes its held targets in `apply_actions`, so the gripper term has to run AFTER the
    # terms it overrides. The action manager iterates the config's fields in declaration order.
    order = [f for f in env_cfg.actions.__dict__ if not f.startswith("_")]
    if order[-1] != "gripper_action":
        raise ValueError(f"gripper_action must be the last action term for the freeze to win, got {order}")


@configclass
class HSRMobilePickPlaceReleaseStopEnvCfg(HSRMobilePickPlaceEnvCfg):
    """MobilePickPlace with the B3 recipe: one-way latched release, robot stopped after it, descent reward."""

    def __post_init__(self):
        super().__post_init__()
        _release_stop_and_descent(self)


@configclass
class HSRMobilePickPlaceReleaseStopEnvCfg_PLAY(HSRMobilePickPlaceEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _release_stop_and_descent(self)


# ============================================================================
# Arm-first: the base's fine approach term removed (job 145 diagnosis)
# ============================================================================
def _drop_base_approach_fine(env_cfg) -> None:
    """Set ``base_approach_fine`` to zero. ONE change against HSRMobilePickPlaceReleaseStopEnvCfg.

    Measured on job 145 seed 42 at iteration 2150 (nav 0.98, reached 0.001), rolled out deterministically
    on 64 envs for one 40 s episode:

    - navigation latches at 4.6 s (11 % of the episode) and the base then stops: 0.003 m/s median. The
      remaining 35 s are spent parked with the cube 0.9 mm from the dexterous box CENTRE and the fingertip
      midpoint 0.104 m from the cube, never closer than 0.094 m against a 0.07 m grasp threshold.
    - the reward collected in those 35 s is base_approach_coarse 2.996 + base_approach_fine 2.971 out of a
      3.000 maximum each -- both SATURATED, so neither carries any learning signal -- against reaching
      coarse + fine + far = 1.02 of a possible 4.0. The base terms are 85 % of the post-navigation return.
    - worse, ``base_approach_fine``'s std is 0.10 and it is evaluated at d ~ 0, where its slope against cube
      displacement is 3.0 / 0.10 = 30 per metre. The three reach terms, evaluated at the 0.104 m standoff the
      policy actually sits at, sum to 13.1 per metre toward the cube. Any arm motion that brushes the 5 cm
      cube -- which a blind 10 cm reach must -- is therefore punished 2.6 : 1. Removing this one term leaves
      base_approach_coarse's 3.0 / 0.80 = 3.75 per metre, and the ratio reverses to 1 : 3.5 in favour of
      reaching.

    Navigation does not need it: ``nav_success`` only asks that the cube be anywhere inside the 9 x 10 cm
    dexterous box while the base is slow, and ``base_approach_coarse`` is itself saturated at 2.996/3.000.
    """
    env_cfg.rewards.base_approach_fine.weight = 0.0


@configclass
class HSRMobilePickPlaceReleaseStopArmFirstEnvCfg(HSRMobilePickPlaceReleaseStopEnvCfg):
    """ReleaseStop with ``base_approach_fine`` removed. See ``_drop_base_approach_fine``."""

    def __post_init__(self):
        super().__post_init__()
        _drop_base_approach_fine(self)


@configclass
class HSRMobilePickPlaceReleaseStopArmFirstEnvCfg_PLAY(HSRMobilePickPlaceReleaseStopEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _drop_base_approach_fine(self)


def _ema_arm(env_cfg) -> None:
    """Low-pass the arm's joint targets, at the same alpha Grasp and fixed-base PickPlace use.

    Ported here because on fixed-base PickPlace this was the single largest effect measured in
    the whole development phase, and it came from the action interface rather than from any
    reward. Over nine seeds it raised mean success from 0.390 to 0.601, and -- the part that
    matters more for a task with this one's seed spread -- it removed the failure mode where a
    seed carries the object and never releases it. It also cut the cost of a knocked approach
    from about 0.59 success to 0.18.

    MobilePickPlace is the weakest link in the stack (0.34, one of three seeds) and has never
    seen this change, so it is the obvious thing to try before anything more elaborate.
    """
    env_cfg.actions.arm_action = mdp.EMAJointPositionToLimitsActionCfg(
        asset_name="robot", joint_names=H.ARM_CHAIN_JOINTS, scale=1.0, rescale_to_limits=True,
        alpha=G.ARM_ACTION_EMA_ALPHA,
    )


@configclass
class HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg(HSRMobilePickPlaceReleaseStopArmFirstEnvCfg):
    """ArmFirst with the arm's joint targets low-pass filtered. See :func:`_ema_arm`."""

    def __post_init__(self):
        super().__post_init__()
        _ema_arm(self)


@configclass
class HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg_PLAY(HSRMobilePickPlaceReleaseStopArmFirstEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _ema_arm(self)


# ======================================================================================
# V2, constrained tier: the real base mechanism's command mapping, on V1's own asset
# ======================================================================================


def _constrained_base(env_cfg) -> None:
    """Route the base command through the real mechanism's kinematics.

    V1 writes the policy's ``(vx, vy, omega)`` straight onto three virtual planar joints, so it can
    strafe at the wheel-limited 0.832 m/s in any direction at any moment. The real HSR is a
    differential drive on a steerable turntable (internal note hsr_base_audit): lateral velocity is
    available immediately -- the turntable yaws while the chassis does not -- but SUSTAINING it needs
    ``phidot = vy*cos(phi)/d <= 2.5 rad/s``, which caps lateral speed at ``2.5*d = 0.275`` m/s while
    the drive unit faces forward, rising to the wheel limit once it already points sideways.

    This wraps the frozen V1 action term rather than replacing it, so the plant-facing code path is
    literally V1's and the only difference is which twist reaches it. The ASSET is V1's, unmodified:
    no floating base, no wheel contact. That is deliberate --

        ConstrainedV2 - V1      = the command mapping
        WheelV2 - ConstrainedV2 = contact, slip, load transfer, tipping

    and because the action dimension, the observation groups and the asset are all unchanged, V1's
    FROZEN checkpoints can be evaluated under this tier with no training at all. That evaluation is
    the cheapest informative experiment in the V2 programme and it is why this tier exists before the
    wheel model.
    """
    inner = env_cfg.actions.base_velocity
    env_cfg.actions.base_velocity = mdp.ConstrainedPlanarBaseV2Cfg(
        asset_name=inner.asset_name,
        planar=inner,
        max_lin_vel=inner.max_lin_vel,
        max_ang_vel=inner.max_ang_vel,
        # turntable_lag and the acceleration limits are left at their defaults (perfect tracker, no
        # rate limit) because both are CONTROLLER properties that no local file constrains. That makes
        # this arm a lower bound on the mapping's cost rather than a guess at it.
    )


@configclass
class HSRMobilePickPlaceConstrainedV2EnvCfg(HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg):
    """The V1 task with the real base command mapping. See :func:`_constrained_base`."""

    def __post_init__(self):
        super().__post_init__()
        _constrained_base(self)


@configclass
class HSRMobilePickPlaceConstrainedV2EnvCfg_PLAY(HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _constrained_base(self)


# ======================================================================================
# The approach-shaping trap, and one controlled change against it
# ======================================================================================


def _progress_base_approach(env_cfg) -> None:
    """Replace the dense base-approach attractor with a bounded progress signal.

    Diagnosis (internal note v1_abstract_base): ``base_approach_object`` is gated only on
    ``~secure_grasp``, so a policy that never grasps collects it for the entire 24 s episode. Two of
    three V1 seeds do exactly that -- and they are the two that navigate CORRECTLY, settling with the
    object inside the dexterous box and then failing to close on it in every one of 100 episodes.
    Their final per-episode reward is 2.575 from ``base_approach_coarse`` (86 % of its ceiling) against
    0.000 from ``grasped``. The one scoring seed collects 0.506 from that term and 16.40 from
    ``placed``.

    So the dense term is not merely unhelpful, it is an attractor with a comfortable fixed point that
    two seeds in three fall into. :func:`~hsrlab.mdp.mobile.base_approach_progress` removes the fixed
    point instead of reweighting it: the total available is bounded by the initial distance, standing
    still pays zero, and the only way to keep earning is to reach the next stage.

    ONE change against the EMA arm. ``base_carry_to_target`` is deliberately left alone -- it is gated
    on ``secure_now``, so it cannot be collected by a policy that never grasps, and it does not have
    this defect.
    """
    env_cfg.rewards.base_approach_coarse = RewTerm(
        func=mdp.base_approach_progress, weight=3.0, params={"std": 0.8})
    env_cfg.rewards.base_approach_fine = RewTerm(
        func=mdp.base_approach_progress, weight=0.0, params={"std": 0.10})


@configclass
class HSRMobilePickPlaceProgressEnvCfg(HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg):
    """The EMA arm with a bounded base-approach signal. See :func:`_progress_base_approach`."""

    def __post_init__(self):
        super().__post_init__()
        _progress_base_approach(self)


@configclass
class HSRMobilePickPlaceProgressEnvCfg_PLAY(HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _progress_base_approach(self)


# ======================================================================================
# The two reset events MobilePickPlace never had
# ======================================================================================


def _add_missing_resets(env_cfg) -> None:
    """Restore ``reset_hand`` and ``reset_joint_targets_to_state``, which this task has never had.

    MobilePickPlace replaces PickPlace's ``EventCfg`` wholesale rather than extending it, and the
    replacement declares only ``reset_base``, ``reset_arm`` and ``reset_object``. Both of the events
    added to the fixed-base tasks in September are therefore absent here, and both were added because
    they were measured to matter:

    * ``reset_hand`` (``grasp_env_cfg.py``): without it an episode "began with whatever opening the
      previous one ended in -- open after a release, closed after a carry".
    * ``reset_joint_targets_to_state`` (``hsrlab.mdp.events``): Isaac Lab's reset writes joint STATE
      and leaves ``joint_pos_target`` alone, so the previous episode's last command survives the
      boundary and the robot drives back toward it on the first step. On fixed-base PickPlace this
      moved secure grasp 0.61 -> 0.85 and success 0.25 -> 0.60 in one A/B. (An earlier note here said
      it also collapsed Reach's and Navigation's seed spreads; it did not reach them -- they do not use
      the Grasp event configuration. Withdrawn 2026-10-31, internal note claim_audit_v0.1.)

    Why this is the leading candidate for "reached 0.95, grasp 0.00". MobilePickPlace runs 40 s
    episodes with a one-way latched release and an arm freeze after it, which is exactly the
    configuration the target-leak note describes as worst. And a hand that begins a closed episode
    still closed cannot satisfy the grasp criterion at all: ``pp_grasped`` requires
    ``span > grasp_min_span = 0.06`` and ``between`` requires the object to sit between the distal
    links. A policy whose gripper starts closed and has no reason to open it would reach the cube and
    never grasp it -- which is precisely the measured signature, in every one of 100 episodes, on the
    two seeds that navigate correctly.

    This is a hypothesis, not a diagnosis. It is cheap to test and has the strongest precedent of any
    remaining candidate, which is why it is tried before more reward surgery.

    V1 keeps its own configuration untouched -- these go on a new task id, because V1 is frozen and an
    event change is a plant change.
    """
    env_cfg.events.reset_hand = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=H.GRIPPER_JOINTS),
        },
    )
    # Declared LAST on purpose: it reads the state the other reset events wrote, so it must run after
    # them (see hsrlab.mdp.events.reset_joint_targets_to_state).
    env_cfg.events.reset_joint_targets = EventTerm(
        func=mdp.reset_joint_targets_to_state, mode="reset",
    )


@configclass
class HSRMobilePickPlaceResetFixEnvCfg(HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg):
    """The EMA arm with the two missing reset events restored. See :func:`_add_missing_resets`."""

    def __post_init__(self):
        super().__post_init__()
        _add_missing_resets(self)


@configclass
class HSRMobilePickPlaceResetFixEnvCfg_PLAY(HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _add_missing_resets(self)


# ======================================================================================
# The sustained table press: the measured pathology of the two dead seeds
# ======================================================================================

#: Object strip that keeps the legal base window UNIFORM, instead of clipping at the far end.
#:
#: The committed strip spans 0.10-0.20 m from the table's near edge, and the legal base window is
#: not constant across it. The base must sit `dexterous_x` behind the object (0.45-0.54 m, a 9 cm
#: band set by scripted validation) and must also keep its 0.28 m footprint off the table, i.e.
#: `base_x < 1.75 - 0.28 = 1.47`:
#:
#:     object 0.10 m from the edge (x=1.85) -> base 1.31-1.40, the full 9 cm
#:     object 0.20 m from the edge (x=1.95) -> base 1.41-1.47, clipped to 6 cm
#:
#: So the "6 cm window" on record is the WORST CASE of the strip, not the task. Pulling the far
#: end in to 0.15 m removes the clip and makes the window a uniform 9 cm, using the validated
#: dexterous box unchanged and adding no reward term.
UNIFORM_WINDOW_OBJECT_STRIP = {
    "x": (TABLE_NEAR_EDGE_X + 0.10, TABLE_NEAR_EDGE_X + 0.15),
    "y": OBJECT_STRIP["y"],
}
"""Pull in the FAR end only. The near end stays where the committed strip has it.

Measured correction. The first version of this moved the near end to 0.05 m as well, which gives
the same uniform 9 cm window but puts the object -- and, because the target is drawn from the same
strip, the PLACE -- within 5 cm of the table's near edge. Scripted validation, 25 trials against
the baseline at the same seed:

    baseline  strip 0.10-0.20   grasp 0.96  transported 0.76  success 0.72  drops 7
    0.05-0.15 strip             grasp 0.92  transported 0.64  success 0.60  drops 9

Worse, and the failures are drops and failed transports, which is what placing a 5 cm cube 5 cm
from a table edge with a 3 cm tolerance looks like. The window was never the binding constraint
for the SCRIPTED controller; moving the near end only introduced a new failure.

Any strip whose far end is at or inside 0.15 m gives the uniform 9 cm, so 0.10-0.15 is the
minimal change: it never places the object closer to the edge than the committed baseline already
does, and it removes the clip.
"""


def _narrow_object_strip(env_cfg, strip=None) -> None:
    """Draw the object and the target from a strip whose legal base window never clips.

    **MPP-DECIDE, answered 2026-10-10 on hardware evidence that did not exist when the question
    was posed.** The lab robot was driven on 2026-10-09 and its base positioning precision is now
    measured rather than assumed: Toyota's own ``omni_base_controller`` declares a trajectory
    tolerance of **0.05 m** on ``odom_x``/``odom_y``, and the measured stopping distance is 8-9 mm
    at 0.2 m/s but **44 mm at 0.5 m/s** (`the lab hardware record` §3, §9.5, §11.5).

    A controller with a +/-5 cm arrival tolerance cannot reliably stop inside a 6 cm band that has
    a -300 termination at one edge. That is not a tuning problem and no reward shaping fixes it:
    the task as specified asks for base precision this robot does not have.

    Why this change and not the alternatives that were on the board:

    * **A ramping footprint penalty instead of a termination** softens the cliff but leaves the
      band 6 cm wide, so the robot still cannot hit it -- and it adds a reward term after the
      reward search closed negative (internal file README.md (not released), t = 0.49, df 4).
    * **A larger dexterous box** would widen the band past 9 cm, but ``P.PICK_REGION`` is "set by
      scripted validation, not chosen" and also sets the fixed-base task's place tolerance.
      Widening it changes a validated constant and the geometry of a different task.
    * **This change** uses the validated box unchanged, adds no reward term, and removes the
      clip -- the cheapest option that makes the task physically sensible.

    **Honest limits.** 9 cm is uniform but still only +/-4.5 cm against that +/-5 cm controller
    tolerance, so the task stays demanding for this base and the approach has to be slow: at
    0.2 m/s the overshoot is 9 mm (15 % of the window), at 0.5 m/s it is 44 mm (73 %). And this is
    **not** claimed as the fix for the learning failure -- N18 was withdrawn as the *explanation*
    even though the geometry stands, so widening the window is a necessary condition for the task
    to be achievable on hardware, not a demonstrated cause of the 2-of-3 seeds that never grasp.
    """
    strip = strip or UNIFORM_WINDOW_OBJECT_STRIP
    centre = sum(strip["x"]) / 2
    half_x = (strip["x"][1] - strip["x"][0]) / 2
    env_cfg.scene.object.init_state.pos = (centre, 0.0, P.OBJECT_REST_Z)
    env_cfg.events.reset_object.params["pose_range"] = {
        "x": (-half_x, half_x), "y": strip["y"], "yaw": (-3.14, 3.14),
    }
    # The target is drawn from the same strip, so a carry never has to end somewhere the base
    # cannot legally stand either.
    cmd = getattr(env_cfg.commands, "place_target", None)
    if cmd is None or not hasattr(cmd, "x_range"):
        raise AttributeError(
            "commands.place_target with an x_range is expected. If the command was renamed, this "
            "helper would silently leave the TARGET drawn from the wide strip while the object "
            "came from the narrow one -- so a carry could end where the base cannot legally stand, "
            "which is the failure this whole change exists to remove."
        )
    cmd.x_range = strip["x"]
    cmd.y_range = strip["y"]
    # `min_distance` (0.40 m) still has to be satisfiable: with x pinned to a 0.10 m strip the
    # separation has to come from y, which spans +/-0.60 m, so it is.
    if getattr(cmd, "min_distance", 0.0) > (strip["y"][1] - strip["y"][0]):
        raise ValueError(
            f"place_target.min_distance {cmd.min_distance} exceeds the strip's y extent "
            f"{strip['y']}; no target could be drawn far enough from the object."
        )


TABLE_PRESS_WEIGHT = -10.0
"""Per second, while a finger presses something that is not the object and no grasp is latched.

The value is the one `pickplace_env_cfg.APPROACH_WEIGHTS` already uses for this term, taken rather
than tuned so this arm tests the HYPOTHESIS and not a new hyperparameter."""


def _penalise_table_press(env_cfg) -> None:
    """Switch on ``pregrasp_env_contact``, which this task inherits at weight 0.0.

    WHY, measured. ``finger_env_contact_steps`` counts the steps on which a finger's net contact
    force exceeds its force on the object by more than 5 N -- i.e. the finger is loaded against
    something that is not the cube, and the only other surface in reach is the tabletop. Over the
    three frozen V1 seeds, 100 episodes each (job 412), in a 40 s episode of ~2400 steps:

    | seed | median finger-env contact | lifted > 1 cm | secure grasp |
    |------|---------------------------|---------------|--------------|
    | 42   | **2181 steps (~91 %)**    | 3 / 100       | 0.00         |
    | 43   | 140 steps (~6 %)          | 83 / 100      | 0.67         |
    | 44   | **2159 steps (~90 %)**    | 3 / 100       | 0.00         |

    So the two seeds that never grasp spend nine tenths of every episode with a fingertip pressed
    into the table, and the one that grasps does not. That is the first quantity measured on this
    task which separates the working seed from the dead ones by more than an order of magnitude --
    base pose, approach distance and navigation stage all fail to (N18 update).

    It also explains the rest of the signature at once: the object is nudged in 90 % of episodes
    (knock) because the fingers sweep it, it is never lifted (mean peak height 0.6259 m against a
    rest height of 0.625 m) because the hand is loaded against the table rather than closed around
    the cube, ``reaching_fine`` stays high because the hand IS near the object, and ``pp_grasped``
    reads exactly 0.0000 while ``pp_secure_hold`` reads ~0.013 because contact with the cube is
    glancing rather than a grasp.

    The term is already implemented, already gated on ``~secure_grasp`` so the place-down and the
    release stay untaxed, and already deliberately binary rather than force-proportional (a
    single-step penetration recovery produces kilonewton spikes on the SCRIPTED reference too, so
    the force is not a discriminator -- whether the finger is loaded at all, pre-grasp, is).

    THE RISK, stated because the repository records it. The fixed-base approach-penalty arm, which
    included this term, cost a seed and did not survive confirmation. That arm moved four terms at
    once against a behaviour present in 75 % of episodes. This moves one term against a behaviour
    present in ~91 % of steps, diagnosed first. If it fails it fails as a hypothesis test, and the
    pre-registered reading is that the press is a symptom rather than the cause.
    """
    env_cfg.rewards.pregrasp_env_contact.weight = TABLE_PRESS_WEIGHT


@configclass
class HSRMobilePickPlaceNoTablePressEnvCfg(HSRMobilePickPlaceResetFixEnvCfg):
    """The reset-fixed EMA arm, plus a penalty on pre-grasp table loading.

    Built on the reset-fixed arm rather than the raw EMA one so the two known config omissions are
    both closed and the only open variable is the press. The resets alone were tested and refuted
    (both seeds flat at ``grasped`` 0.0000 through iteration 705), so they cost nothing here.
    """

    def __post_init__(self):
        super().__post_init__()
        _penalise_table_press(self)


@configclass
class HSRMobilePickPlaceNoTablePressEnvCfg_PLAY(HSRMobilePickPlaceResetFixEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _penalise_table_press(self)


@configclass
class HSRMobilePickPlaceUniformWindowEnvCfg(HSRMobilePickPlaceResetFixEnvCfg):
    """MPP-DECIDE: draw the object from a strip whose legal base window never clips.

    Built on the reset-fixed arm so the two known config omissions are already closed and the
    object strip is the only open variable. See :func:`_narrow_object_strip` for the hardware
    evidence behind the choice, the alternatives rejected, and the honest limits -- in particular
    that 9 cm is uniform but still only +/-4.5 cm against the real controller's +/-5 cm arrival
    tolerance, and that this is a necessary condition for the task to be achievable on hardware
    rather than a demonstrated fix for the learning failure.
    """

    def __post_init__(self):
        super().__post_init__()
        _narrow_object_strip(self)


@configclass
class HSRMobilePickPlaceUniformWindowEnvCfg_PLAY(HSRMobilePickPlaceResetFixEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        _narrow_object_strip(self)
