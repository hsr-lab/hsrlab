# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Physical-v1 task configurations.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

Each class is a canonical v0 configuration plus :func:`hsrlab.profiles.physical_v1.apply_physical_v1`
(full velocity tables: the vendor arm table with arm_lift at its real 0.2 m/s, torso_lift 0.1 m/s, and the
planar base's intended 2.0 / 2.0 / 3.0 caps). Rewards, terminations, scene and commands are the parent's,
untouched; actions too, except PickPlace's gripper term (see below):

==============================  ============================================  =====================================
Physical-v1 cfg                 parent (v0 canonical)                         v0 id it mirrors
==============================  ============================================  =====================================
HSRReachPhysicalV1EnvCfg        reach_env_cfg.HSRReachEnvCfg                  HSR-Reach-v0
..._PLAY                        reach_env_cfg.HSRReachEnvCfg_PLAY             HSR-Reach-Play-v0
HSRGraspPhysicalV1EnvCfg        grasp_env_cfg.HSRGraspSmoothLateDREnvCfg      HSR-Grasp-G5-DR-v0 (canonical Grasp, DR)
..._PLAY                        grasp_env_cfg.HSRGraspSmoothLateEnvCfg_PLAY   HSR-Grasp-G5-DR-Play-v0
HSRPickPlacePhysicalV1EnvCfg    pickplace_env_cfg.HSRPickPlaceFreeGraspEMA... HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0
..._PLAY                        ...FreeGraspEMAEnvCfg_PLAY                    HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0
==============================  ============================================  =====================================

PickPlace additionally restricts the ACTOR's observation group to deployable terms
(:data:`DEPLOYABLE_ACTOR_TERMS`) and makes the critic explicit (:data:`CRITIC_OBS_GROUPS`,
:data:`CRITIC_PRIVILEGED_TERMS`). Following the FullyDeployable split in ``pickplace_env_cfg``: the actor
may only read encoders, the (perception-stand-in) object estimate and the task spec; anything
privileged -- object-filtered contact force, stage flags, exact object orientation/velocity, and the
``*_after_grasp`` target terms (masked on the privileged ``secure_grasp`` latch) -- belongs to the critic.
On the canonical EMA parent the actor already satisfies this, so the restriction is a verified no-op
and the 29-D actor layout of the frozen EMA checkpoints is preserved; it is enforced (not assumed) so a
parent change cannot leak a privileged term into a Physical-v1 actor.

PickPlace's gripper action path is ALSO changed, deliberately (it is a new id; the v0 task is untouched):

* **Deployable release gate.** ``grasp_gate = "proprioceptive"``, exactly as
  ``pickplace_env_cfg._deployable_grasp_gate`` sets it for FullyDeployable, instead of the canonical
  ``"privileged"`` (``secure_grasp`` from object-filtered contact sensors + true object pose).
* **No post-release arm freeze** (``freeze_joint_names = None``). The canonical task holds the arm
  targets at the achieved pose once the hand opens; Physical-v1 lets the arm move after release so a
  release-and-retreat (``hsrlab.controllers.release_retreat``) or a policy can lift clear. This is a
  SEMANTIC CHANGE versus the canonical task: a policy trained on the canonical id relied on the freeze.

Remaining actor-path dependencies on simulator state, listed rather than hidden:

1. ``secure_grasp_proprioceptive`` (``hsrlab.mdp.pickplace.PickPlaceTracker``) is computed from the finger
   PAD positions and pad-midpoint height read from the simulated body poses (``_pad_positions``) -- the
   forward-kinematics quantities a real HSR gets from encoders, but evaluated on sim poses and with
   thresholds (``grasp_min_span``, ``grasp_max_span``, ``span_stall_eps``, ``lift_min``) calibrated on the
   HSR-B sim hand, not on hardware (hardware_facts §10.3: the real grip needs ~4 s to settle).
2. The tracker object that carries the latch also computes privileged flags (``secure_grasp``, contact
   forces); only the proprioceptive flag is read by the action term (``_grasp_flag``).
3. ``object_position`` / ``object_ee_offset`` / ``object_target_offset`` in the actor are simulator ground
   truth +/-5 mm -- the ABSTRACTED stand-in for a perception estimate, not a perception model.

All six Physical-v1 cfgs also restore the torso, head and planar-base joints at every reset
(:func:`restore_body_joints_on_reset`, N47), ordered before the joint-target re-sync. Measured on the v0
parents: after an episode that raised arm_lift to 0.56 m, the next episode starts with torso_lift at
0.28 m (half the previous lift; mimic 0.5) against arm_lift 0, the PickPlace re-sync locks 0.28 in as the
torso target, and a zero arm_lift command drifts to 0.14 m in 0.5 s (0.04 m still after 3 s). With the
event, both stay at 0.000. The v0 ids keep the leak (frozen).
"""

from __future__ import annotations

import copy

from isaaclab.utils.configclass import configclass

import hsrlab.mdp as mdp
from hsrlab.profiles.physical_v1 import apply_physical_v1
from hsrlab.tasks.manager_based.grasp.grasp_env_cfg import (
    HSRGraspSmoothLateDREnvCfg,
    HSRGraspSmoothLateEnvCfg_PLAY,
)
from hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg import (
    HSRPickPlaceFreeGraspEMAEnvCfg,
    HSRPickPlaceFreeGraspEMAEnvCfg_PLAY,
    _deployable_grasp_gate,
)
from hsrlab.tasks.manager_based.reach.reach_env_cfg import HSRReachEnvCfg, HSRReachEnvCfg_PLAY

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"

#: Actor terms a real HSR can produce (encoders, a perceived object position, the task spec), with the
#: exact function each must use. Order is the parent's, so the concatenated layout is unchanged.
DEPLOYABLE_ACTOR_TERMS: dict[str, object] = {
    "joint_pos": mdp.joint_pos_rel,
    "joint_vel": mdp.joint_vel_rel,
    "object_position": mdp.object_position_b,
    "object_ee_offset": mdp.object_ee_offset,
    "fingertip_span": mdp.fingertip_span,
    "target_position": mdp.target_position_b,
    "object_target_offset": mdp.object_target_offset,
    "actions": mdp.last_action,
}

#: Observation functions that read simulator ground truth with no hardware counterpart in the policy loop.
PRIVILEGED_OBS_FUNCS = (
    mdp.finger_object_forces,
    mdp.pickplace_stage_flags,
    mdp.target_position_b_after_grasp,      # masked on the privileged secure_grasp latch
    mdp.object_target_offset_after_grasp,   # idem
    mdp.root_quat_w,
    mdp.root_lin_vel_w,
    mdp.ee_pose_b,
)

#: The critic's input, explicitly: rsl_rl obs_groups["critic"] for every PickPlace agent this task reuses.
CRITIC_OBS_GROUPS = ("policy", "privileged")
ACTOR_OBS_GROUPS = ("policy",)
#: The privileged group's terms on the canonical parent (asserted, so a drift fails at build time).
CRITIC_PRIVILEGED_TERMS = ("ee_pose", "object_position", "object_orientation", "object_lin_vel",
                           "object_target_offset", "finger_forces", "stage_flags")


def _terms(group) -> dict:
    from isaaclab.managers import ObservationTermCfg

    return {k: v for k, v in vars(group).items() if not k.startswith("_") and isinstance(v, ObservationTermCfg)}


def restrict_actor_to_deployable(env_cfg) -> list[str]:
    """Remove every non-deployable term from the actor group; move it to the critic if absent there.

    Returns the names moved (empty on the canonical EMA parent). Raises if the result is not exactly
    :data:`DEPLOYABLE_ACTOR_TERMS` in order, or if the privileged group lost a canonical term.
    """
    pol, priv = env_cfg.observations.policy, env_cfg.observations.privileged
    moved = []
    for name, term in _terms(pol).items():
        if DEPLOYABLE_ACTOR_TERMS.get(name) is term.func and term.func not in PRIVILEGED_OBS_FUNCS:
            continue
        setattr(pol, name, None)
        if name not in _terms(priv):
            t = copy.deepcopy(term)
            t.noise = None
            setattr(priv, name, t)
        moved.append(name)
    got = tuple(_terms(pol))
    if got != tuple(DEPLOYABLE_ACTOR_TERMS):
        raise AssertionError(f"Physical-v1 actor terms {got} != deployable set {tuple(DEPLOYABLE_ACTOR_TERMS)}")
    missing = [t for t in CRITIC_PRIVILEGED_TERMS if t not in _terms(priv)]
    if missing:
        raise AssertionError(f"Physical-v1 critic (privileged group) lost canonical terms {missing}")
    for name, term in _terms(pol).items():
        if term.func in PRIVILEGED_OBS_FUNCS:
            raise AssertionError(f"privileged function in Physical-v1 actor term {name!r}")
    return moved


#: The gripper action fields Physical-v1 changes against the canonical EMA parent (and their values).
GRIPPER_ACTION_CHANGES = {"grasp_gate": "proprioceptive", "freeze_joint_names": None}


def deployable_release_path(env_cfg) -> None:
    """Deployable gate + no post-release arm freeze, on the parent's latched gripper term (in place)."""
    term = env_cfg.actions.gripper_action
    if not getattr(term, "permanent_after_grasp", False) or not term.freeze_joint_names:
        raise AssertionError("expected the canonical one-way latch with the post-release arm freeze; parent changed")
    _deployable_grasp_gate(env_cfg)          # grasp_gate = "proprioceptive", the FullyDeployable helper
    term.freeze_joint_names = None           # the arm may move after release (RETREAT)
    for k, v in GRIPPER_ACTION_CHANGES.items():
        assert getattr(term, k) == v, (k, getattr(term, k))


#: Joints outside every task's reset events that an episode moves and nothing restored (N47): the torso
#: (mimic-coupled to arm_lift at 0.5, so a reset that writes arm_lift = 0 but leaves the torso at half the
#: previous lift puts the two in conflict and the arm drives itself 0.09-0.14 m up in the next 0.5 s), the
#: head and the planar virtual base. Restored to their defaults at every reset.
BODY_RESET_JOINTS = ("torso_lift_joint", "head_pan_joint", "head_tilt_joint",
                     "odom_x_joint", "odom_y_joint", "odom_t_joint", "base_roll_joint")
BODY_RESET_EVENT = "reset_body"
TARGET_RESYNC_EVENT = "reset_joint_targets"


def restore_body_joints_on_reset(env_cfg) -> None:
    """Add the N47 reset event (in place), ordered BEFORE the joint-target re-sync when the task has one.

    ``reset_joints_by_scale`` with scale 1 writes each joint's default position and zero velocity. The
    re-sync (``reset_joint_targets_to_state``) must run after it, or it would lock the previous episode's
    torso position in as the torso target; the event manager runs terms in declaration order, so the
    re-sync is moved to the end. Tasks without a re-sync (Reach) never write these joints' targets, which
    therefore stay at the defaults the joints are reset to.
    """
    from isaaclab.managers import EventTermCfg, SceneEntityCfg

    ev = env_cfg.events
    if getattr(ev, BODY_RESET_EVENT, None) is not None:
        raise AssertionError(f"events.{BODY_RESET_EVENT} already present: applied twice or parent changed")
    term = EventTermCfg(
        func=mdp.reset_joints_by_scale, mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (0.0, 0.0),
                "asset_cfg": SceneEntityCfg("robot", joint_names=list(BODY_RESET_JOINTS))})
    d = ev.__dict__
    resync = d.pop(TARGET_RESYNC_EVENT, None)
    d[BODY_RESET_EVENT] = term
    if resync is not None:
        d[TARGET_RESYNC_EVENT] = resync


def _pickplace_physical(env_cfg) -> None:
    apply_physical_v1(env_cfg)
    restore_body_joints_on_reset(env_cfg)
    deployable_release_path(env_cfg)
    env_cfg.physical_v1_moved_to_critic = restrict_actor_to_deployable(env_cfg)


@configclass
class HSRReachPhysicalV1EnvCfg(HSRReachEnvCfg):
    """HSR-Reach-Physical-v1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        apply_physical_v1(self)
        restore_body_joints_on_reset(self)


@configclass
class HSRReachPhysicalV1EnvCfg_PLAY(HSRReachEnvCfg_PLAY):
    """HSR-Reach-Physical-Play-v1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        apply_physical_v1(self)
        restore_body_joints_on_reset(self)


@configclass
class HSRGraspPhysicalV1EnvCfg(HSRGraspSmoothLateDREnvCfg):
    """HSR-Grasp-Physical-v1: the DR-trained G5 config. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        apply_physical_v1(self)
        restore_body_joints_on_reset(self)


@configclass
class HSRGraspPhysicalV1EnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    """HSR-Grasp-Physical-Play-v1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        apply_physical_v1(self)
        restore_body_joints_on_reset(self)


@configclass
class HSRPickPlacePhysicalV1EnvCfg(HSRPickPlaceFreeGraspEMAEnvCfg):
    """HSR-PickPlace-Physical-v1: canonical EMA PickPlace + physical-v1, deployable actor and release gate,
    no post-release arm freeze.

    EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _pickplace_physical(self)


@configclass
class HSRPickPlacePhysicalV1EnvCfg_PLAY(HSRPickPlaceFreeGraspEMAEnvCfg_PLAY):
    """HSR-PickPlace-Physical-Play-v1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _pickplace_physical(self)


# ================================================================================================
# DEV02-RELACT (internal plan): bounded relative arm targets.
# ================================================================================================
def _relative_arm_action(env_cfg) -> None:
    """Replace ONLY ``actions.arm_action`` by the bounded relative term (same asset, same joints, in place)."""
    from .relative_action import BoundedRelativeJointPositionActionCfg

    old = env_cfg.actions.arm_action
    if type(old).__name__ != "EMAJointPositionToLimitsActionCfg":
        raise AssertionError(f"expected the Physical-v1 EMA arm term, got {type(old).__name__}; parent changed")
    env_cfg.actions.arm_action = BoundedRelativeJointPositionActionCfg(
        asset_name=old.asset_name, joint_names=list(old.joint_names))


@configclass
class HSRPickPlacePhysicalRelativeV1EnvCfg(HSRPickPlacePhysicalV1EnvCfg):
    """HSR-PickPlace-Physical-Relative-v1: HSR-PickPlace-Physical-v1 with ONLY the arm action replaced by
    bounded relative joint targets (DEV02-RELACT). EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _relative_arm_action(self)


@configclass
class HSRPickPlacePhysicalRelativeV1EnvCfg_PLAY(HSRPickPlacePhysicalV1EnvCfg_PLAY):
    """HSR-PickPlace-Physical-Relative-Play-v1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _relative_arm_action(self)


# ================================================================================================
# DEV02-V11 (internal plan): Physical-v1.1 = Physical-v1 + the torso-coupling control-path fix.
# Each class is its Physical-v1 class plus ONE zero-dimension action term (torso_coupling.TorsoLiftCouplingAction,
# appended after every other action term) and the profile label "physical-v1.1"; nothing else (enforced by
# tests/test_physical_v1_1.py). The Physical-v1 classes above are unchanged (the internal Physical-v1
# cfg fingerprint record).
# ================================================================================================
PROFILE_V1_1 = "physical-v1.1"


def _couple_torso(env_cfg) -> None:
    """Append the torso-coupling term to ``env_cfg.actions`` (in place, LAST) and label the profile."""
    from .torso_coupling import COUPLING_TERM, TorsoLiftCouplingActionCfg

    acts = env_cfg.actions
    if getattr(acts, "arm_action", None) is None:
        raise AssertionError("expected an arm_action term to couple the torso to; parent changed")
    if getattr(acts, COUPLING_TERM, None) is not None:
        raise AssertionError(f"actions.{COUPLING_TERM} already present: applied twice or parent changed")
    if getattr(env_cfg, "robot_profile", None) != "physical-v1":
        raise AssertionError(f"Physical-v1.1 extends a physical-v1 cfg, got robot_profile "
                             f"{getattr(env_cfg, 'robot_profile', None)!r}")
    acts.__dict__[COUPLING_TERM] = TorsoLiftCouplingActionCfg(asset_name=acts.arm_action.asset_name)
    env_cfg.robot_profile = PROFILE_V1_1


@configclass
class HSRReachPhysicalV1_1EnvCfg(HSRReachPhysicalV1EnvCfg):
    """HSR-Reach-Physical-v1.1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _couple_torso(self)


@configclass
class HSRReachPhysicalV1_1EnvCfg_PLAY(HSRReachPhysicalV1EnvCfg_PLAY):
    """HSR-Reach-Physical-Play-v1.1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _couple_torso(self)


@configclass
class HSRGraspPhysicalV1_1EnvCfg(HSRGraspPhysicalV1EnvCfg):
    """HSR-Grasp-Physical-v1.1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _couple_torso(self)


@configclass
class HSRGraspPhysicalV1_1EnvCfg_PLAY(HSRGraspPhysicalV1EnvCfg_PLAY):
    """HSR-Grasp-Physical-Play-v1.1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _couple_torso(self)


@configclass
class HSRPickPlacePhysicalV1_1EnvCfg(HSRPickPlacePhysicalV1EnvCfg):
    """HSR-PickPlace-Physical-v1.1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _couple_torso(self)


@configclass
class HSRPickPlacePhysicalV1_1EnvCfg_PLAY(HSRPickPlacePhysicalV1EnvCfg_PLAY):
    """HSR-PickPlace-Physical-Play-v1.1. EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        _couple_torso(self)


# ================================================================================================
# DEV02-LSC (internal plan): link-specific safety cost, Grasp only, training id only.
# Cfg B = HSRGraspPhysicalV1_1EnvCfg + the DEV02-SAFE contact instrumentation (safe_motion.add_diagnostic_sensors)
# + ONE reward term (link_cost.nonfinger_table_contact, weight -10); nothing else (tests/test_link_safety_cost.py).
# Evaluated on the unchanged HSR-Grasp-Physical-Play-v1.1. The classes above are unchanged.
# ================================================================================================
@configclass
class HSRGraspPhysicalLinkCostV1_1EnvCfg(HSRGraspPhysicalV1_1EnvCfg):
    """HSR-Grasp-Physical-LinkCost-v1.1 (DEV02-LSC arm B). EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    def __post_init__(self):
        super().__post_init__()
        from .link_cost import apply_link_cost

        apply_link_cost(self)
