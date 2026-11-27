# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Reward terms for HSR tasks.

Every term here is a single, separately-weighted, separately-logged quantity.
Isaac Lab's RewardManager logs each term's mean contribution per episode under
``Episode_Reward/<term_name>``, so an ablation is a config edit rather than a
code change -- which is the point: a monolithic reward function cannot be
ablated, and a benchmark whose reward cannot be ablated cannot support the
comparisons a paper needs.

Why these use an ``ee_frame`` FrameTransformer instead of a body name
------------------------------------------------------------------------
Isaac Lab's stock ``position_command_error`` measures to a rigid BODY. The HSR
has no body at its end effector: ``hand_palm_link`` is welded to
``wrist_roll_link`` by a fixed joint and is folded into it during conversion.
Measuring to ``wrist_roll_link`` instead would silently move the task's goal
14 cm back up the forearm, which is roughly a fifth of the arm's whole reach.
A FrameTransformer reconstructs the palm frame properly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import FrameTransformer



_FINITE_BOUND = 1.0e6


def _f(t: torch.Tensor) -> torch.Tensor:
    """Sanitise simulator state before it enters reward arithmetic.

    Applied at every read of a position, orientation or joint value rather than
    at the terms that consume them. Patching consumers one at a time is what
    made this take four training runs: the observation group was sanitised
    first, and the very next run died with
    ``ValueError: The rewards returned by the environment contain NaN values``
    instead. rsl_rl checks observations, rewards AND dones, so a NaN merely
    moves to whichever path is still unguarded.

    NaN maps to 0.0 rather than being propagated. For a position that is a
    meaningless coordinate, but the environment producing it is terminated in
    the same step by `robot_state_unstable`/`object_state_unstable`, and every
    distance built from it is clamped -- so the value is bounded garbage for one
    step, which is survivable, instead of a run-ending NaN.
    """
    return torch.nan_to_num(t, nan=0.0, posinf=_FINITE_BOUND, neginf=-_FINITE_BOUND)


def _ee_pose_w(env: ManagerBasedRLEnv, ee_frame_cfg: SceneEntityCfg):
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    # `.torch` is mandatory in Isaac Lab 3.0: `.data.*` returns a ProxyArray.
    return _f(ee_frame.data.target_pos_w.torch[..., 0, :]), _f(ee_frame.data.target_quat_w.torch[..., 0, :])


def _desired_pose_w(env: ManagerBasedRLEnv, command_name: str, robot_cfg: SceneEntityCfg):
    """Command (given in the robot root frame) expressed in world coordinates.

    Note what "root frame" means for this robot: HSRLab's HSR is a fixed-base
    articulation whose root is the virtual ``odom_root_link``, welded to the
    environment origin, with the base's motion carried by the odom_x/y/t joints
    below it. So the root frame is the ENVIRONMENT frame and does not rotate
    with the robot. That is exactly what a fixed-base reach task wants; a
    mobile-base task that needs goals relative to the moving chassis must
    express them against ``base_link`` instead.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_w, des_quat_w = combine_frame_transforms(
        _f(robot.data.root_pos_w.torch), _f(robot.data.root_quat_w.torch), command[:, :3], command[:, 3:7]
    )
    return des_pos_w, des_quat_w


def ee_position_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """L2 distance from the end effector to the commanded position, in metres.

    Used with a negative weight. Unbounded, so it dominates early when the arm
    is far away and provides a gradient everywhere in the workspace.
    """
    ee_pos_w, _ = _ee_pose_w(env, ee_frame_cfg)
    des_pos_w, _ = _desired_pose_w(env, command_name, robot_cfg)
    return torch.norm(des_pos_w - ee_pos_w, dim=1)


def ee_position_error_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Saturating position reward, ``1 - tanh(d / std)``, in [0, 1].

    Paired with :func:`ee_position_error` on purpose. The unbounded term gets
    the arm into the neighbourhood; this one has almost no gradient far away but
    a steep one within ``std`` of the goal, which is what actually buys the last
    few centimetres of accuracy. Using either alone gives a policy that is
    respectively imprecise or unable to make initial progress.
    """
    ee_pos_w, _ = _ee_pose_w(env, ee_frame_cfg)
    des_pos_w, _ = _desired_pose_w(env, command_name, robot_cfg)
    return 1.0 - torch.tanh(torch.norm(des_pos_w - ee_pos_w, dim=1) / std)


def ee_orientation_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Geodesic angle between commanded and actual end-effector orientation."""
    _, ee_quat_w = _ee_pose_w(env, ee_frame_cfg)
    _, des_quat_w = _desired_pose_w(env, command_name, robot_cfg)
    return quat_error_magnitude(ee_quat_w, des_quat_w)


class ee_position_success(ManagerTermBase):
    """Per-GOAL success, latched, logged as ``Metrics/success_rate``.

    "Sticky" within a goal, not within an episode. The command resamples several
    times per episode, and an earlier version latched until episode reset -- so
    the bonus could be earned at most once no matter how many goals were
    reached, and goals two and three carried no terminal incentive at all. The
    latch is therefore cleared whenever the command changes.

    The rate is a running mean over the last ``_WINDOW`` completed GOALS rather
    than the mean over whichever environments happen to reset on a given step:
    Isaac Lab staggers episode lengths, so that subset is small, and averaging
    over it makes the metric swing between 0.0 and 0.6 on consecutive iterations
    of a healthy run.
    """

    _WINDOW = 1024

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        dev = env.device
        self._succeeded = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        self._prev_command = torch.zeros((env.num_envs, 7), device=dev)
        self._has_prev = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        self._history = torch.zeros(self._WINDOW, dtype=torch.float32, device=dev)
        self._count = 0
        self._cursor = 0

    def _push(self, outcomes: torch.Tensor) -> None:
        n = int(outcomes.numel())
        if not n:
            return
        idx = (torch.arange(n, device=outcomes.device) + self._cursor) % self._WINDOW
        self._history[idx] = outcomes.float()
        self._cursor = int((self._cursor + n) % self._WINDOW)
        self._count = min(self._count + n, self._WINDOW)

    def _log(self) -> None:
        if self._count:
            self._env.extras.setdefault("log", {})["Metrics/success_rate"] = (
                self._history[: self._count].mean().item()
            )

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        # An episode ending also ends its current goal, so record that outcome.
        self._push(self._succeeded[env_ids])
        self._log()
        self._succeeded[env_ids] = False
        self._has_prev[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        threshold: float,
        command_name: str,
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
        robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        command = env.command_manager.get_command(command_name)

        # Detect a resample by watching the command itself. The command manager
        # exposes no "was resampled this step" flag, and comparing the tensor is
        # exact for a uniformly-sampled command.
        changed = self._has_prev & (command != self._prev_command).any(dim=1)
        if changed.any():
            self._push(self._succeeded[changed])
            self._log()
            self._succeeded[changed] = False
        self._prev_command = command.clone()
        self._has_prev |= True

        ee_pos_w, _ = _ee_pose_w(env, ee_frame_cfg)
        des_pos_w, _ = _desired_pose_w(env, command_name, robot_cfg)
        within = torch.norm(des_pos_w - ee_pos_w, dim=1) < threshold
        newly = within & ~self._succeeded
        self._succeeded |= within
        return newly.float()


def joint_pos_limit_margin(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalty for sitting against a joint limit, summed over the named joints.

    Worth carrying even though Isaac Lab has a similar stock term. The HSR's
    ``arm_flex_joint`` has range [-2.62, 0.0], so its *neutral* value 0.0 is a
    hard limit rather than an interior point. The predecessor project
    reproduced a concrete failure from that: an IK solve seeded exactly on the
    limit had every exploratory step clamped back onto the boundary and its
    orientation error grew over 2000 iterations. A policy that learns to press
    against that limit inherits the same degeneracy.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    pos = _f(asset.data.joint_pos.torch[:, ids])
    limits = asset.data.joint_pos_limits.torch[:, ids, :]
    below = (limits[..., 0] - pos).clamp(min=0.0)
    above = (pos - limits[..., 1]).clamp(min=0.0)
    return torch.sum(below + above, dim=1)


# ============================================================================
# Grasp / manipulation terms
# ============================================================================
# Staged, and separately logged, on purpose. The brief's own reasoning applies:
# a binary "did it grasp" metric hides which stage failed, and reach, closure
# and lift fail for completely different reasons.


_FINGER_BODY_IDX: dict[int, tuple[int, int]] = {}


def _pad_positions(env: ManagerBasedRLEnv, ee_frame_cfg: SceneEntityCfg):
    """World positions of the two distal finger LINKS.

    Read straight from the articulation's body state -- no FrameTransformer, no
    offset. That is deliberate. The URDF's ``*_finger_tip_frame``s are not where
    the finger pads are: in the closed pose the two frames cross past each other
    (world y 0.0447 and 0.1124) while the pads stay 1.3 cm apart (y 0.1016 and
    0.0604), so a criterion anchored to them measures a point ~3 cm outside the
    space between the fingers. Measured consequence: a scripted close on a 5 cm
    cube placed at the fingertip midpoint drove the gripper shut to a 0.004 m
    span without ever touching the cube, and a policy trained against that
    criterion reached 0.85 on approach while lifting never rose above 0.03.

    Expressing the correction as a FrameTransformer offset was tried and is
    itself error-prone -- the offset is applied in the target prim's frame, and
    getting that transform wrong produced an implausible 0.246 m "open pad
    span". Body positions need no transform at all: PhysX reports them, and the
    separation between the two distal links (measured: 0.180 m open, 0.029 m
    closed) is a direct, unambiguous measure of how far the gripper is shut.
    """
    robot = env.scene["robot"]
    key = id(robot)
    if key not in _FINGER_BODY_IDX:
        names = list(robot.data.body_names)
        _FINGER_BODY_IDX[key] = (names.index("hand_l_distal_link"),
                                 names.index("hand_r_distal_link"))
    li, ri = _FINGER_BODY_IDX[key]
    pos = _f(robot.data.body_pos_w.torch)
    return pos[:, li], pos[:, ri]


def _fingertip_midpoint(env: ManagerBasedRLEnv, ee_frame_cfg: SceneEntityCfg) -> torch.Tensor:
    """Midpoint between the finger PADS -- i.e. the centre of the grasp."""
    left, right = _pad_positions(env, ee_frame_cfg)
    return 0.5 * (left + right)


def object_ee_distance(
    env: ManagerBasedRLEnv,
    std: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    use_fingertips: bool = True,
) -> torch.Tensor:
    """Saturating reward, ``1 - tanh(d / std)``, for approaching the object.

    Measured to the FINGERTIP MIDPOINT by default, not the palm. The two differ
    by about 4 cm on this robot (measured), and it is the fingertips that have
    to arrive at the object -- shaping on the palm rewards a pose in which the
    object is already past the closing plane.

    ``std`` needs to match the distances that actually occur. Measured starting
    distances here are 0.20-0.48 m, at which ``std=0.10`` yields 0.036 down to
    0.0002 -- numerically zero, and no gradient at all where the policy starts.
    Use a coarse term (std ~0.3) to get the arm into the neighbourhood and a
    fine one (std ~0.08) to close the last few centimetres.
    """
    obj = env.scene[object_cfg.name]
    if use_fingertips:
        ref = _fingertip_midpoint(env, ee_frame_cfg)
    else:
        ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
        ref = _f(ee_frame.data.target_pos_w.torch[..., 0, :])
    return 1.0 - torch.tanh(torch.norm(_f(obj.data.root_pos_w.torch) - ref, dim=1) / std)


def object_ee_distance_l2(
    env: ManagerBasedRLEnv,
    max_distance: float = 2.0,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Fingertip-to-object distance in metres, CLAMPED. Use a negative weight.

    Unbounded in principle, and that is the point: unlike the tanh terms it has
    a usable gradient no matter how far away the arm is, which matters because
    an untrained policy drives this arm to roughly 1.1 m from the object, where
    a std=0.30 tanh evaluates to 0.001 and is flat.

    But it must be CLAMPED. Left truly unbounded, a single physics excursion --
    a contact that launches the light object, or a solver hiccup -- produces an
    enormous distance, and because the term is summed over every step of the
    episode the damage is not local. Observed at iteration 45 of a grasp run:
    one batch reported a mean episodic return of **-76,122,627** against a
    healthy ~20. PPO recovered, but a value function fitted against that is
    corrupted, and nothing in the reward should be able to do that.

    Beyond a couple of metres there is no useful gradient anyway -- the arm's
    entire reach is 0.63 m -- so the clamp costs nothing and bounds the blast
    radius. Non-finite values are mapped to the clamp for the same reason.
    """
    obj = env.scene[object_cfg.name]
    distance = torch.norm(_f(obj.data.root_pos_w.torch) - _fingertip_midpoint(env, ee_frame_cfg), dim=1)
    distance = torch.nan_to_num(distance, nan=max_distance, posinf=max_distance, neginf=max_distance)
    return distance.clamp(max=max_distance)


def object_between_fingers(
    env: ManagerBasedRLEnv,
    threshold: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """1.0 when the object sits between the two fingertips.

    Measured against the FINGERTIP frames rather than the palm. The HSR's palm
    is 8.3 cm behind its fingertips, so a palm-distance criterion would reward
    poses in which the object is nowhere near the closing plane. The frames are
    reconstructed by a FrameTransformer because fixed-joint merging leaves no
    rigid body at either fingertip.
    """
    obj = env.scene[object_cfg.name]
    midpoint = _fingertip_midpoint(env, ee_frame_cfg)
    return (torch.norm(_f(obj.data.root_pos_w.torch) - midpoint, dim=1) < threshold).float()


def object_grasped(
    env: ManagerBasedRLEnv,
    threshold: float,
    max_span: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """1.0 when the object is between the fingertips AND the fingers are closed.

    Both conditions, and the second one is the whole point. Rewarding proximity
    alone -- the object merely being between the fingertips -- gives a policy
    that parks an OPEN gripper around the object and collects the reward
    indefinitely, because nothing anywhere in the reward asks it to close.
    Observed exactly that: `stage_reached` climbed to 0.585 while `stage_lifted`
    sat at 0.007.

    ``max_span`` should sit between the object's width and the gripper's open
    span. Measured on this robot: 0.146 m open, 0.018 m closed, so for a 5 cm
    cube anything around 0.09 m separates "closed on it" from "hovering around
    it".
    """
    held = object_between_fingers(env, threshold, object_cfg, ee_frame_cfg)
    left, right = _pad_positions(env, ee_frame_cfg)
    closed = (torch.norm(left - right, dim=1) < max_span).float()
    return held * closed


def object_is_lifted(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """1.0 while the object is above ``minimal_height`` (world z, metres)."""
    obj = env.scene[object_cfg.name]
    return (_f(obj.data.root_pos_w.torch)[:, 2] > minimal_height).float()


def object_lift_height(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    max_height: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Graded lift reward: how far above ``minimal_height``, clipped to [0, 1].

    Paired with the binary term for the same reason the reach task pairs an
    unbounded and a saturating distance: the binary term says *whether* the
    goal was met and the graded one supplies a gradient toward meeting it.
    """
    obj = env.scene[object_cfg.name]
    height = _f(obj.data.root_pos_w.torch)[:, 2]
    return ((height - minimal_height) / (max_height - minimal_height)).clamp(0.0, 1.0)


class grasp_success(ManagerTermBase):
    """Latched grasp success, logged as ``Metrics/grasp_success_rate``.

    Success is object-lifted-while-held, not merely object-above-a-height: an
    object can be knocked upward, and a benchmark that counts that as a grasp
    is measuring the wrong thing. Also logs the STAGE rates
    (``Metrics/stage_reached``, ``Metrics/stage_lifted``) so a failure can be
    attributed rather than just counted.
    """

    _WINDOW = 1024

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        dev = env.device
        self._reached = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        self._lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
        self._history = torch.zeros((3, self._WINDOW), dtype=torch.float32, device=dev)
        self._count = 0
        self._cursor = 0

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        reached = self._reached[env_ids].float()
        lifted = self._lifted[env_ids].float()
        success = (self._reached[env_ids] & self._lifted[env_ids]).float()
        n = int(success.numel())
        if n:
            idx = (torch.arange(n, device=success.device) + self._cursor) % self._WINDOW
            self._history[0, idx] = reached
            self._history[1, idx] = lifted
            self._history[2, idx] = success
            self._cursor = int((self._cursor + n) % self._WINDOW)
            self._count = min(self._count + n, self._WINDOW)
        if self._count:
            log = self._env.extras.setdefault("log", {})
            log["Metrics/stage_reached"] = self._history[0, : self._count].mean().item()
            log["Metrics/stage_lifted"] = self._history[1, : self._count].mean().item()
            log["Metrics/grasp_success_rate"] = self._history[2, : self._count].mean().item()
        self._reached[env_ids] = False
        self._lifted[env_ids] = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        minimal_height: float,
        grasp_threshold: float,
        max_span: float,
        object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
        ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    ) -> torch.Tensor:
        # `reached` is proximity; `grasped` additionally requires closure.
        # Success is grasped-AND-lifted, so an object nudged upward by an open
        # gripper cannot be scored as a grasp.
        held = object_between_fingers(env, grasp_threshold, object_cfg, ee_frame_cfg).bool()
        grasped = object_grasped(env, grasp_threshold, max_span, object_cfg, ee_frame_cfg).bool()
        lifted = object_is_lifted(env, minimal_height, object_cfg).bool()
        self._reached |= held
        newly = (grasped & lifted) & ~self._lifted
        self._lifted |= grasped & lifted
        return newly.float()


def joint_vel_l2_bounded(
    env: ManagerBasedRLEnv,
    max_velocity: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``joint_vel_l2`` with the velocity clamped before it is squared.

    An unbounded quadratic penalty lets a single unstable environment dominate a
    whole training batch. Measured, at 512 envs: with roughly 0.4% of episodes
    diverging, this term reached -1.4e19 while every other term stayed in its
    normal range, and PPO's value loss ran to 2.2e32 and then `inf`. The critic
    was destroyed 13 iterations before anything NaN'd, and the policy decayed
    from there (grasped 1.98 -> 0.07).

    Terminating the offending environment does not help on its own: terminations
    are computed BEFORE rewards, so the diverging step's reward is already in the
    rollout buffer. The penalty itself has to be bounded.

    ``nan_to_num`` runs first so a non-finite velocity contributes the clamped
    maximum rather than poisoning the sum; `robot_state_unstable` resets that
    environment in the same step.
    """
    asset = env.scene[asset_cfg.name]
    vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    vel = torch.nan_to_num(vel, nan=max_velocity, posinf=max_velocity, neginf=-max_velocity)
    return torch.sum(vel.clamp(-max_velocity, max_velocity) ** 2, dim=1)


def object_lift_height_while_grasped(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    max_height: float,
    threshold: float,
    max_span: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Graded lift height, paid only while the object is actually held.

    Gated for the same reason `grasp_success` is: an object can be knocked
    upward, and paying for height however it is achieved rewards the wrong
    behaviour. It also makes the reward consistent with the metric, which has
    always required reached AND lifted.
    """
    return object_lift_height(env, minimal_height, max_height, object_cfg) * object_grasped(
        env, threshold, max_span, object_cfg, ee_frame_cfg
    )


def object_is_lifted_while_grasped(
    env: ManagerBasedRLEnv,
    minimal_height: float,
    threshold: float,
    max_span: float,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Binary lift, paid only while the object is actually held."""
    return object_is_lifted(env, minimal_height, object_cfg) * object_grasped(
        env, threshold, max_span, object_cfg, ee_frame_cfg
    )
