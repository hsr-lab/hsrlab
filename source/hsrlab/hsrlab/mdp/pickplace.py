# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""PickPlace task state: one tracker, read by rewards, terminations, observations and evaluation.

The success criterion is defined ONCE, here. HSR-Grasp-v0 showed what happens
otherwise: its evaluator hardcoded 0.06/0.09 m while the reward optimised
0.07/0.105 m, and every published number was scored against a criterion the
policy was not trained for. A PickPlace reward, termination and evaluator that
each re-derived "placed" would drift the same way.

Stages, each latched per episode:

``secure_grasp``
    Both distal finger links are in contact with the object (filtered contact
    sensors, force above ``contact_force``), the object is between the pads,
    the gripper is closed, and the object is off the table -- all
    simultaneously for ``secure_steps`` consecutive control steps. Proximity
    alone is not a grasp: in HSR-Grasp-v0, an episode that met the proximity
    criterion never lifted the cube.
``transported``
    While securely held, the object's horizontal distance to the target fell
    below half its value at the start of the episode.
``placed``
    After transport, the object is within ``place_xy_tolerance`` of the target
    horizontally and resting at table height (``place_z_tolerance``), neither
    finger is in contact with it, and it is moving slower than ``rest_speed``,
    for ``stable_steps`` consecutive steps. That latches ``success``.

A lift that is later lost, which HSR-Grasp-v0 counts as success, does not count
here, and neither does pushing the object onto the target without a grasp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg

from .rewards import _FINGER_BODY_IDX, _f, _pad_positions

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@dataclass
class PickPlaceCriteria:
    """Thresholds of the PickPlace success detector. Documented in docs/pickplace_validation.md."""

    rest_z: float
    """Object centre height when resting on the table, metres (world z)."""
    grasp_threshold: float = 0.07
    grasp_max_span: float = 0.105
    grasp_min_span: float = 0.06
    """Pads must be at least this far apart for ``pp_grasped``: something is between them. Fingers stall on the
    5 cm cube at 0.085-0.087 m and close on nothing at 0.029-0.05 m. Without it, a closed empty hand held beside
    the cube collected ``grasped`` every step: the first PickPlace policies (1 bilateral contact in 9600 steps)."""
    contact_force: float = 0.5
    """Newtons, per finger, filtered to the object."""
    lift_min: float = 0.02
    """Object must be this far above resting height to count as lifted, metres."""
    secure_steps: int = 10
    place_xy_tolerance: float = 0.03
    place_z_tolerance: float = 0.01
    rest_speed: float = 0.05
    stable_steps: int = 30
    knock_distance: float = 0.03
    """Horizontal object displacement before any secure grasp that counts as a knock, metres."""
    span_stall_eps: float = 2.0e-4
    """Metres of finger-opening change per CONTROL STEP below which the grip counts as settled.

    Was a bare module constant (:data:`SPAN_STALL_EPS`) read directly by the detector. Moved here so
    a task that changes its control rate can convert it, because the threshold's meaning is tied to
    the rate: 0.2 mm per 60 Hz step is 12 mm/s, per 30 Hz step it is 6 mm/s (N23). The default is
    :data:`SPAN_STALL_EPS` exactly, so every existing task is bit-for-bit unchanged."""


SPAN_STALL_EPS = 2.0e-4
"""Metres per control step below which the finger opening counts as settled.

The DEFAULT for :attr:`PickPlaceCriteria.span_stall_eps`, which is what the detector reads. Kept as
a named constant because `sim2real/safety.py` and the hardware scripts quote it, and because every
published PickPlace number was measured at this value.

0.2 mm at 60 Hz is 12 mm/s. The gripper's own closing motion is an order above that, and the residual
on a settled grip is sensor-floor. Not tuned -- picked as "an order below the actuator's own speed"
and left, because a stall test that needs tuning is not a stall test."""


DEPLOYABLE_POSE_NOISE_M = 0.02
"""Perception error the deployable grasp detector assumes, metres.

Not chosen: it is the error the sim-to-real ladder measured as affordable for the POLICY (+-20 mm cost
0.032 success, t = -0.47 over 9 seeds, against 0.206 at +-40 mm), so a detector held to the same
standard is held to one the perception stack is already specified to meet."""


ENV_CONTACT_FORCE = 5.0
"""Newtons by which a finger's NET contact force must exceed its force on the object to count as pressing on
something else. The only other surface in reach is the tabletop. Unchanged value, named so the counter
``PickPlaceTracker.env_contact_steps`` and the reward term ``pp_pregrasp_env_contact`` cannot drift apart."""


def tracker(env: ManagerBasedRLEnv) -> PickPlaceTracker:
    """The environment's tracker, created on first use from ``env.cfg.pickplace_criteria``.

    Created lazily rather than by one particular manager: the observation
    manager calls every term once while sizing its groups, before the reward
    manager exists.
    """
    t = getattr(env, "_pickplace_tracker", None)
    if t is None:
        criteria = getattr(env.cfg, "pickplace_criteria", None)
        if criteria is None:
            raise RuntimeError("PickPlace terms need `pickplace_criteria` on the environment config.")
        t = env._pickplace_tracker = PickPlaceTracker(env, PickPlaceCriteria(**criteria))
    t.update()
    return t


class PickPlaceTracker:
    """Per-environment stage flags and counters. Updated at most once per control step."""

    def __init__(self, env: ManagerBasedRLEnv, criteria: PickPlaceCriteria, command_name: str = "place_target"):
        self.env = env
        self.c = criteria
        self.command_name = command_name
        n, dev = env.num_envs, env.device
        z = lambda dtype=torch.bool: torch.zeros(n, dtype=dtype, device=dev)  # noqa: E731
        self._last_step = -1
        self.need_init = torch.ones(n, dtype=torch.bool, device=dev)
        self.spawn_xy = torch.zeros(n, 2, device=dev)
        self.init_dxy = torch.zeros(n, device=dev)
        # instantaneous
        self.secure_now, self.lifted_now, self.bilateral, self.released_now = z(), z(), z(), z()
        self.in_target, self.near_target = z(), z()
        self.dxy, self.obj_z, self.speed = z(torch.float32), z(torch.float32), z(torch.float32)
        self.force_l, self.force_r = z(torch.float32), z(torch.float32)
        self.env_force_l, self.env_force_r = z(torch.float32), z(torch.float32)
        """Per finger: net contact force MINUS the force filtered to the object, newtons.

        The quantity ``env_contact_steps`` counts (above ``ENV_CONTACT_FORCE``), stored so a reward term can
        read it without a second sensor read. Positive means the finger is pressing on something that is not
        the object -- on this scene, the tabletop."""
        # counters and latches
        self.hold_ctr, self.place_ctr = z(torch.int32), z(torch.int32)
        self.reached, self.secure_grasp, self.transported, self.released_in_target, self.success = z(), z(), z(), z(), z()
        self.success_new = z()
        self.knocked = z()
        self.drops = z(torch.int32)
        self.peak_z = z(torch.float32)
        self.success_step = torch.full((n,), -1, dtype=torch.int32, device=dev)
        self.env_contact_steps = z(torch.int32)
        # The deployable detector's own flags, kept beside the privileged ones so the two can be
        # compared per episode rather than only through a success rate.
        self.secure_now_deployable = z()
        self.secure_grasp_deployable = z()
        self.secure_contact_only = z()
        self.secure_perception_only = z()
        self.hold_ctr_c = z(torch.int32)
        self.hold_ctr_p = z(torch.int32)
        # Proprioceptive detector: gripper span and the hand's own height, both from joint encoders.
        self.secure_grasp_proprioceptive = z()
        self.hold_ctr_prop = z(torch.int32)
        self.was_holding = z()
        self.grip_close_z = z(torch.float32)
        self.prev_span = z(torch.float32)
        self.span_unset = torch.ones(n, dtype=torch.bool, device=dev)
        self.hold_ctr_dep = z(torch.int32)
        self.peak_env_force = z(torch.float32)
        """Largest single-finger force against something that is NOT the object, this episode, newtons.

        The step COUNTER above answers "for how long", which is what gates a hardware trial by
        duration; this answers "how hard", which is what decides whether the gripper survives it. The
        distinction mattered: a force figure had been quoted from the counter, which only records
        crossings of the 5 N `ENV_CONTACT_FORCE` threshold and cannot support a magnitude at all.

        Read with N4 in mind -- `net_forces_w` is an impulse over a 1/120 s substep, so penetration
        recovery produces kilonewton spikes on the SCRIPTED reference too. The peak is an upper bound
        on what the hand experienced, not an estimate of a steady load; `sustained_env_force` below is
        the one to quote."""
        self.env_force_sum = z(torch.float32)
        """Sum of the larger per-step env force over steps above threshold, for a loaded-step mean.

        Divided by `env_contact_steps` this gives the mean force WHILE loaded, which is far less
        spike-sensitive than the peak and is the honest number for a static-load question."""
        self._prev_secure_lifted = z()
        # snapshot of each env's last finished episode, for evaluation
        self.last_episode: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ update
    def update(self) -> None:
        step = int(getattr(self.env, "common_step_counter", 0))
        if step == self._last_step:
            return
        self._last_step = step
        env, c = self.env, self.c
        obj = env.scene["object"]
        origins = env.scene.env_origins
        obj_pos = _f(obj.data.root_pos_w.torch)
        obj_vel = _f(obj.data.root_lin_vel_w.torch)
        target_w = env.command_manager.get_term(self.command_name).target_pos_w
        left, right = _pad_positions(env, None)
        mid = 0.5 * (left + right)
        span = torch.norm(left - right, dim=1)
        fl = self._object_force(env.scene["finger_contact_l"])
        fr = self._object_force(env.scene["finger_contact_r"])

        obj_xy = obj_pos[:, :2] - origins[:, :2]
        dxy = torch.norm(obj_pos[:, :2] - target_w[:, :2], dim=1)
        init = self.need_init
        if init.any():
            self.spawn_xy[init] = obj_xy[init]
            self.init_dxy[init] = dxy[init]
            self.need_init[init] = False

        self.force_l, self.force_r = fl, fr
        self.bilateral = (fl > c.contact_force) & (fr > c.contact_force)
        between = torch.norm(obj_pos - mid, dim=1) < c.grasp_threshold
        closed = span < c.grasp_max_span
        self.reached |= between
        self.secure_now = self.bilateral & between & closed
        self.obj_z = obj_pos[:, 2]
        self.lifted_now = self.obj_z > c.rest_z + c.lift_min
        held_up = self.secure_now & self.lifted_now
        self.hold_ctr = torch.where(held_up, self.hold_ctr + 1, torch.zeros_like(self.hold_ctr))
        self.secure_grasp |= self.hold_ctr >= c.secure_steps

        # ---- the same judgement, from signals a real HSR actually produces -------------------
        # `secure_now` above is PRIVILEGED three times over: per-finger force FILTERED TO THE OBJECT
        # (hardware reports a wrist wrench and a gripper current, not a per-contact attribution), the
        # true object-to-pad distance, and the true object height. The release gate reads it
        # (`LatchedOpenBinaryJointPositionAction.permanent_after_grasp`), so the deployed policy would
        # depend on a detector no robot can build, and `docs/pickplace_validation.md` already records
        # that a hardware detector firing earlier or later changes the meaning of the same action.
        #
        # This is the deployable counterpart, built only from fields `sim2real.interface.HSRObservation`
        # declares:
        #
        #   force filtered to the object  ->  SPAN STALL. `gripper_position` is exact on hardware, and
        #       the separation is already measured: the fingers stall at 0.085-0.087 m on the 5 cm cube
        #       and close to 0.029-0.05 m on nothing, so a closed command resting above
        #       `grasp_min_span` means something cube-sized is between the pads. This is the signal
        #       `grasp_min_span` was introduced for; here it carries the whole contact judgement
        #       instead of supplementing a force reading.
        #   true object pose             ->  the SAME quantity at the perception error the ladder
        #       validated as affordable (+-20 mm, -0.032 success, t = -0.47, n = 9). Deterministic per
        #       step from the object's own position so the detector cannot be made to look good by
        #       resampling, and applied to BOTH the proximity and the height test.
        #
        # Scoring stays privileged on purpose: `success` must remain ground truth, or a weaker detector
        # would flatter itself. Only the policy-facing GATE becomes deployable.
        # A STALL, not merely a span in range. `grasp_min_span < span < grasp_max_span` is also true
        # while the gripper is still travelling through that band mid-approach, and the proprioceptive
        # detector below anchors its reference height the first time this becomes true -- so a span
        # that is merely in range anchors it at the wrong moment and the genuine lift then fails to
        # clear it. Measured: the in-range version scored 0.6333 against the privileged 0.8933.
        #
        # Stalled means the opening has stopped changing: a gripper closing on nothing keeps moving
        # until the fingers meet at 0.029-0.05 m, and one closed on the cube settles at 0.085-0.087 m
        # and holds there. On hardware this is the same test, from the same encoder.
        span_still = (span - self.prev_span).abs() < c.span_stall_eps
        holding = (span > c.grasp_min_span) & closed & span_still & ~self.span_unset
        self.prev_span = span.clone()
        self.span_unset = torch.zeros_like(self.span_unset)
        jitter = DEPLOYABLE_POSE_NOISE_M * torch.sign(torch.sin(obj_pos * 977.0 + 0.5))
        obj_seen = obj_pos + jitter
        seen_between = torch.norm(obj_seen - mid, dim=1) < c.grasp_threshold
        seen_lifted = obj_seen[:, 2] > c.rest_z + c.lift_min
        self.secure_now_deployable = holding & seen_between
        # Attribution: the substitution replaces TWO privileged signals at once, so a drop in agreement
        # has to be assigned before anything is changed. These isolate each half -- deployable contact
        # with the true pose, and privileged contact with the perceived pose.
        #
        # LATCHED, with the same `secure_steps` hold as every other detector here. A first attempt made
        # them instantaneous, which produced 0.0000 for both against 0.5667 for the stricter
        # conjunction -- impossible, and the giveaway that the per-episode snapshot captures the value
        # at episode END, by which time the gripper has released. A flag compared against a latched one
        # has to be latched itself.
        c_only = holding & between & self.lifted_now
        p_only = self.bilateral & seen_between & closed & seen_lifted
        self.hold_ctr_c = torch.where(c_only, self.hold_ctr_c + 1, torch.zeros_like(self.hold_ctr_c))
        self.hold_ctr_p = torch.where(p_only, self.hold_ctr_p + 1, torch.zeros_like(self.hold_ctr_p))
        self.secure_contact_only |= self.hold_ctr_c >= c.secure_steps
        self.secure_perception_only |= self.hold_ctr_p >= c.secure_steps

        # ---- PROPRIOCEPTIVE: no perception at all --------------------------------------------
        # The attribution above is unambiguous. Replacing object-filtered contact force with the span
        # stall costs nothing (0.9000 against 0.8933); replacing the true object pose with a +-20 mm
        # estimate costs 0.36. So the fix is not a looser threshold on a perceived pose -- it is to
        # stop needing the object's pose.
        #
        # A real HSR knows where its own HAND is, exactly, from joint encoders. If the gripper stalls
        # on something cube-sized and the hand then RISES by the lift clearance, the thing is held:
        # an object resting on the table does not travel upward with the hand. So this detector uses
        # the pad midpoint height -- forward kinematics, no camera -- against the height at which the
        # grip first closed, and reads nothing about the object whatsoever.
        #
        # The one thing it cannot distinguish is a grip that closed on the table edge and then lifted
        # off it, which `holding` (span above `grasp_min_span`) already argues against: a hand closed
        # on nothing settles at 0.029-0.05 m, well below the bound.
        newly_holding = holding & ~self.was_holding
        self.grip_close_z = torch.where(newly_holding, mid[:, 2], self.grip_close_z)
        self.was_holding = holding
        hand_lifted = holding & (mid[:, 2] > self.grip_close_z + c.lift_min)
        self.hold_ctr_prop = torch.where(hand_lifted, self.hold_ctr_prop + 1,
                                         torch.zeros_like(self.hold_ctr_prop))
        self.secure_grasp_proprioceptive |= self.hold_ctr_prop >= c.secure_steps
        held_up_dep = self.secure_now_deployable & seen_lifted
        self.hold_ctr_dep = torch.where(held_up_dep, self.hold_ctr_dep + 1, torch.zeros_like(self.hold_ctr_dep))
        self.secure_grasp_deployable |= self.hold_ctr_dep >= c.secure_steps

        self.dxy = dxy
        self.transported |= self.secure_grasp & self.secure_now & (dxy < 0.5 * self.init_dxy)
        self.near_target = dxy < 0.05
        self.in_target = (dxy < c.place_xy_tolerance) & ((self.obj_z - c.rest_z).abs() < c.place_z_tolerance)
        self.released_now = (fl < c.contact_force) & (fr < c.contact_force)
        self.speed = torch.norm(obj_vel, dim=1)
        placed_now = self.transported & self.in_target & self.released_now
        self.released_in_target |= placed_now
        settled = placed_now & (self.speed < c.rest_speed)
        self.place_ctr = torch.where(settled, self.place_ctr + 1, torch.zeros_like(self.place_ctr))
        done = self.place_ctr >= c.stable_steps
        self.success_new = done & ~self.success
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            self.success_step = torch.where(self.success_new, ep_len.int(), self.success_step)
        self.success |= done

        # diagnostics
        self.drops += (self._prev_secure_lifted & ~self.secure_now & (self.obj_z > c.rest_z + 0.01) & ~self.near_target).int()
        self._prev_secure_lifted = held_up
        self.peak_z = torch.maximum(self.peak_z, self.obj_z)
        moved = torch.norm(obj_xy - self.spawn_xy, dim=1) > c.knock_distance
        self.knocked |= moved & ~self.secure_grasp & ~self.bilateral
        net_l = self._net_force(env.scene["finger_contact_l"])
        net_r = self._net_force(env.scene["finger_contact_r"])
        self.env_force_l, self.env_force_r = net_l - fl, net_r - fr
        worse = torch.maximum(self.env_force_l, self.env_force_r)
        loaded = worse > ENV_CONTACT_FORCE
        self.env_contact_steps += loaded.int()
        self.peak_env_force = torch.maximum(self.peak_env_force, worse.clamp(min=0.0))
        self.env_force_sum += torch.where(loaded, worse, torch.zeros_like(worse))

    @staticmethod
    def _object_force(sensor) -> torch.Tensor:
        fm = sensor.data.force_matrix_w
        fm = _f(fm.torch if hasattr(fm, "torch") else fm)
        return torch.norm(fm.reshape(fm.shape[0], -1, 3), dim=-1).sum(dim=1)

    @staticmethod
    def _net_force(sensor) -> torch.Tensor:
        nf = sensor.data.net_forces_w
        nf = _f(nf.torch if hasattr(nf, "torch") else nf)
        return torch.norm(nf.reshape(nf.shape[0], -1, 3), dim=-1).sum(dim=1)

    # ------------------------------------------------------------------ reset
    def reset(self, env_ids) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.env.num_envs, device=self.env.device)
        env_ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long)
        n = self.env.num_envs
        if not self.last_episode:
            self.last_episode = {
                k: torch.zeros(n, dtype=v.dtype, device=self.env.device)
                for k, v in self._summary_fields().items()
            }
        for k, v in self._summary_fields().items():
            self.last_episode[k][env_ids] = v[env_ids]
        for name in ("reached", "secure_grasp", "transported", "released_in_target", "success", "success_new",
                     "knocked", "_prev_secure_lifted", "secure_now", "lifted_now", "bilateral", "released_now",
                     "secure_now_deployable", "secure_grasp_deployable",
                     "secure_contact_only", "secure_perception_only",
                     "secure_grasp_proprioceptive", "was_holding",
                     "in_target", "near_target"):
            getattr(self, name)[env_ids] = False
        for name in ("hold_ctr", "place_ctr", "drops", "env_contact_steps", "hold_ctr_dep",
                     "hold_ctr_c", "hold_ctr_p", "hold_ctr_prop"):
            getattr(self, name)[env_ids] = 0
        self.peak_z[env_ids] = 0.0
        self.peak_env_force[env_ids] = 0.0
        self.grip_close_z[env_ids] = 0.0
        self.prev_span[env_ids] = 0.0
        self.span_unset[env_ids] = True
        self.env_force_sum[env_ids] = 0.0
        self.success_step[env_ids] = -1
        self.need_init[env_ids] = True
        # Release curriculum (hsrlab.mdp.release_curriculum): an episode starting from a recorded placed-and-gripped
        # state has already been picked up securely and carried by the scripted controller that recorded it.
        start = getattr(self.env, "_release_start", None)
        if start is not None:
            sel = env_ids[start[env_ids]]
            if len(sel):
                self.reached[sel] = True
                self.secure_grasp[sel] = True
                self.transported[sel] = True

    def _summary_fields(self) -> dict[str, torch.Tensor]:
        return {
            "reached": self.reached, "secure_grasp": self.secure_grasp, "transported": self.transported,
            "released_in_target": self.released_in_target, "success": self.success,
            "final_xy_error": self.dxy, "final_z": self.obj_z, "peak_z": self.peak_z, "drops": self.drops,
            "knocked": self.knocked, "success_step": self.success_step, "env_contact_steps": self.env_contact_steps,
            "init_dxy": self.init_dxy,
            "peak_env_force": self.peak_env_force, "env_force_sum": self.env_force_sum,
            "secure_grasp_deployable": self.secure_grasp_deployable,
            "secure_contact_only": self.secure_contact_only,
            "secure_grasp_proprioceptive": self.secure_grasp_proprioceptive,
            "secure_perception_only": self.secure_perception_only,
        }


# ---------------------------------------------------------------------------
# Reward terms
# ---------------------------------------------------------------------------


class pickplace_progress(ManagerTermBase):
    """Owns the tracker; pays the one-off success bonus and logs stage rates.

    Must be configured on every PickPlace task: it creates the tracker, resets
    it with the episode, and writes ``Metrics/pickplace_*`` rates.
    """

    _WINDOW = 1024
    _STAGES = ("reached", "secure_grasp", "transported", "released_in_target", "success")

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._history = torch.zeros((len(self._STAGES), self._WINDOW), device=env.device)
        self._press = torch.zeros(self._WINDOW, device=env.device)
        self._count = self._cursor = 0

    def reset(self, env_ids=None):
        t = tracker(self._env)
        ids = torch.arange(self._env.num_envs, device=self._env.device) if env_ids is None else \
            torch.as_tensor(env_ids, device=self._env.device, dtype=torch.long)
        # Only episodes that actually ran: the initial reset has nothing to log. Episodes that started from a
        # release-curriculum state are excluded, so the logged rates stay comparable to the full task.
        started = ids[self._env.episode_length_buf[ids] > 0]
        ended_curriculum = getattr(self._env, "_release_start_ended", None)
        if ended_curriculum is not None:
            started = started[~ended_curriculum[started]]
        n = len(started)
        if n:
            idx = (torch.arange(n, device=self._env.device) + self._cursor) % self._WINDOW
            for k, name in enumerate(self._STAGES):
                self._history[k, idx] = getattr(t, name)[started].float()
            self._cursor = (self._cursor + n) % self._WINDOW
            self._count = min(self._count + n, self._WINDOW)
            log = self._env.extras.setdefault("log", {})
            for k, name in enumerate(self._STAGES):
                log[f"Metrics/pickplace_{name}"] = self._history[k, : self._count].mean().item()
            # Fraction of each episode's steps on which a finger was loaded against something that is
            # NOT the object -- the tabletop, in both scenes.
            #
            # Logged here, and as a metric rather than inferred from a reward, for a specific reason.
            # `pregrasp_env_contact` sits at weight 0.0 in every baseline, and a term at weight 0 logs
            # an identically-zero `Episode_Reward`, so this quantity has never been recoverable from a
            # training log. It could only be measured on finished checkpoints, which is how N20 found
            # that MobilePickPlace's two non-grasping seeds hold a fingertip against the table for
            # ~91 % of every episode while the one that grasps does so for ~6 %. That left two
            # readings of a penalised arm indistinguishable -- the penalty prevented the basin, or the
            # basin had not formed yet at that point in training -- and this separates them.
            #
            # It must be read BEFORE `t.reset(ids)` below, which zeroes the counter. `mobile_progress`
            # cannot do it: it is declared after this term, so by the time its reset runs the counter
            # is already clear. Logging it here also puts it on the FIXED-BASE tasks, which is where
            # the pre-grasp knock work lives (N21).
            elapsed = self._env.episode_length_buf[started].clamp(min=1).float()
            self._press[idx] = t.env_contact_steps[started].float() / elapsed
            log["Metrics/pickplace_pregrasp_env_contact_fraction"] = \
                self._press[: self._count].mean().item()
        t.reset(ids)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return tracker(env).success_new.float()


def _not_done(t) -> torch.Tensor:
    """False once the object has been released inside the placement tolerance: the manipulation is over.

    Without this, holding rewards stay on the table after a correct placement, and the policy picks the
    object back up: a rollout of the best seed at iteration 1499 re-grasped on 1699 of 1500 steps after
    releasing, shaking the object at 0.6-0.9 m/s, so the 0.5 s stability window never completed
    (evaluated success 0.00 with released-in-target 0.42).
    """
    return ~t.released_in_target


def pp_grasped(env: ManagerBasedRLEnv) -> torch.Tensor:
    """The object is held: both fingers in filtered contact WITH THE OBJECT, pads around it, span in range.

    HSR-Grasp-v0's purely geometric test (pad midpoint near the object, span below a bound) was exploited
    twice by the first PickPlace trainings, each time found by a diagnostic rollout of the trained policy:

    1. a closed EMPTY gripper held beside the cube (span 0.033-0.05 m): fixed by ``grasp_min_span``;
    2. the fingers jammed into the TABLE either side of the cube, span ~0.10 m, ~1000 N on the table and
       0 N on the cube, on 7288 of 7379 rewarded steps.

    Object contact is the only evidence neither can fake. Grasp's own reward is unchanged (frozen baseline).
    """
    t = tracker(env)
    left, right = _pad_positions(env, None)
    span = torch.norm(left - right, dim=1)
    return (t.secure_now & (span > t.c.grasp_min_span) & _not_done(t)).float()


def pp_secure_hold(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Bilateral finger contact on the object, pads around it, gripper closed."""
    t = tracker(env)
    return (t.secure_now & _not_done(t)).float()


def pp_lift_to_clearance(env: ManagerBasedRLEnv, clearance: float) -> torch.Tensor:
    """While held and away from the target: height above rest, SATURATING at ``clearance``.

    Saturating, not monotone. HSR-Grasp-v0 rewards height up to its 0.68 m
    threshold and its policies still carry the cube to 1.13-1.18 m; here there
    is nothing to gain above ``clearance``, and ``pp_overshoot`` charges for it.
    Switched off within 5 cm of the target, where the task needs the object to
    come DOWN.
    """
    t = tracker(env)
    h = ((t.obj_z - t.c.rest_z) / clearance).clamp(0.0, 1.0)
    return h * (t.secure_now & ~t.near_target & _not_done(t)).float()


def pp_transport(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """While held and either lifted or already near the target: ``1 - tanh(dxy / std)``.

    Requiring lift away from the target means sliding the object along the table
    earns nothing; exempting the neighbourhood of the target means lowering the
    object onto it does not forfeit the term. Both also require the latched
    ``secure_grasp`` stage (lifted and held), the success detector's own
    prerequisite: targets are only 7-10 cm from the object, and trained policies
    slid the object 2-5 cm into the 5 cm neighbourhood to collect this term and
    ``pp_place_descend`` without ever lifting (lift reward 0.002/s at iteration 900).
    """
    t = tracker(env)
    gate = t.secure_grasp & t.secure_now & (t.lifted_now | t.near_target) & _not_done(t)
    return (1.0 - torch.tanh(t.dxy / std)) * gate.float()


def pp_place_descend(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """While held within 5 cm of the target, after the secure-grasp stage: ``1 - tanh(|z - rest| / std)``.

    Used at two scales (coarse and fine). See ``pp_transport`` for why the latched stage is required."""
    t = tracker(env)
    gate = t.secure_grasp & t.secure_now & t.near_target & _not_done(t)
    return (1.0 - torch.tanh((t.obj_z - t.c.rest_z).abs() / std)) * gate.float()


def pp_place_descend_linear(env: ManagerBasedRLEnv, span: float) -> torch.Tensor:
    """While held within 5 cm of the target, after the secure-grasp stage: ``1 - clamp((z - rest) / span, 0, 1)``.

    A constant slope all the way down. Found necessary 2026-09-17: one-way-release policies carried the object to the
    target and held it 12-15 cm above it, even when started with it already placed (they lifted it back up). Resting on
    the target paid 43/s against 33/s there, but ``pp_place_descend`` (tanh, std 3 and 10 cm) is nearly flat above
    ~8 cm, so lowering from the hover earned under 2/s for the first 8 cm: no gradient to follow."""
    t = tracker(env)
    gate = t.secure_grasp & t.secure_now & t.near_target & _not_done(t)
    return (1.0 - ((t.obj_z - t.c.rest_z) / span).clamp(0.0, 1.0)) * gate.float()


def pp_placed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Per step: transported, inside the placement tolerance, and not touched by either finger.

    Weighted above the sum of the holding terms, so that once the object is on
    the target, letting go pays more than keeping hold.
    """
    t = tracker(env)
    return (t.transported & t.in_target & t.released_now).float()


def pp_release_on_target(env: ManagerBasedRLEnv, action_name: str = "gripper_action",
                        max_height: float | None = None, graded_span: float | None = None) -> torch.Tensor:
    """Per step: the gripper is COMMANDED open while a transported object sits inside the placement tolerance.

    Found necessary by training, not by the scripted controller: every seed of both critic arms carried the
    object to the target (transport 0.85-0.89 on two seeds) and never released, 0.00 at iteration ~800. The
    gripper action is binary on its sign and its mean sat far on the closed side (std 0.17-0.24), so PPO almost
    never sampled the several consecutive open commands a release takes, and ``pp_placed`` was never observed.
    This pays the command itself, the only part of a release a single sample can change. It is gated on the
    latched ``transported`` stage and the placement tolerance, so it cannot pay before a real pick and carry.

    ``max_height`` relaxes the vertical condition: with it, the command pays while the object is over the
    target and below ``rest + max_height``, so a policy may drop the object the last few centimetres instead
    of having to lower it to within 1 cm first. Compared as an arm (HSR-PickPlace-Drop-v0).

    ``graded_span`` pays the command before it opens: ``clamp((raw + span) / span, 0, 1)`` instead of
    ``raw > 0``, so 0 at ``raw <= -span``, rising to the full value exactly where the command opens. Found
    necessary by the sixth launch: the binary version still pays only after a sample crosses 0, and trained
    policies had moved the gripper mean ~13 std below it where releasing pays (P(sampled open) 5e-6 on the
    target, ``scripts/diagnose_pickplace_release.py``), so no sample ever crossed and the reward was never
    seen. Grading gives the mean a gradient toward open without one. The binary command is unchanged (the
    hand still opens only at ``raw > 0``), so this changes the reward, not the action interface.
    Compared as an arm (HSR-PickPlace-OpenGrad-v0).
    """
    t = tracker(env)
    raw = env.action_manager.get_term(action_name).raw_actions[:, 0]
    if graded_span is None:
        open_cmd = (raw > 0.0).float()
    else:
        open_cmd = ((raw + graded_span) / graded_span).clamp(0.0, 1.0)
    if max_height is None:
        zone = t.in_target
    else:
        # Release from up to `max_height` above the table: the object drops the last few centimetres.
        zone = (t.dxy < t.c.place_xy_tolerance) & (t.obj_z < t.c.rest_z + max_height)
    return (t.transported & zone).float() * open_cmd


def pp_overshoot(env: ManagerBasedRLEnv, height: float, band: float) -> torch.Tensor:
    """While held: how far the object is above ``rest + height``, in units of ``band``, clipped to [0, 1]."""
    t = tracker(env)
    return ((t.obj_z - (t.c.rest_z + height)) / band).clamp(0.0, 1.0) * t.secure_now.float()


# ---------------------------------------------------------------------------
# Approach terms: what the hand does BEFORE the grasp
# ---------------------------------------------------------------------------
#
# All four terms below are gated on ``~secure_grasp`` -- the LATCHED stage, so the gate closes once and never
# reopens. Three consequences, each of which the terms exist to respect:
#
# 1. They are exactly zero from the secure grasp onward, so the lift, the carry, the place-down and the
#    release are untaxed. In particular the hold-versus-release ordering the whole task rests on
#    (hsrlab.tuning.space, docs/pickplace_validation.md) is evaluated in a state where ``secure_grasp`` is
#    latched, so none of them enters either side of it: holding on the target still pays 52/s analytic
#    (49.2 measured) and releasing still pays 80/s (79.9 measured).
# 2. Pressing a fingertip into the tabletop is unavoidable DURING the grasp and the place-down -- the pads
#    must come to table level to get around a 5 cm cube, and the scripted reference bottoms out at the same
#    31.9 mm the policy does. Only the pre-grasp variety is charged.
# 3. They are penalties, never bonuses. A term that PAID for being slow or level near the cube would be
#    farmable by hovering beside it forever; the best a penalty can do is zero, which the policy also gets by
#    staying away -- and staying away forfeits the reaching and grasp terms. See ``pp_approach_speed``.
#
# All of them measure quantities the diagnosis of the trained policy
# (outputs/pickplace_behaviour/approach_and_table_contact.md) already measured, so their weights can be set
# against numbers rather than guesses. Defaults are 0.0 in every existing config; they are switched on only
# in HSRPickPlaceApproachEnvCfg.


def _pad_approach(env: ManagerBasedRLEnv):
    """``(distance, closing_rate, tilt)`` of the pad midpoint relative to the object.

    ``closing_rate`` is the component of the PAD MIDPOINT's world velocity pointing at the object,
    ``-((p - o) . v_p) / ||p - o||``, m/s. Analytic, from the PhysX body velocities: a finite difference would
    need per-term state and a reset hook and would lag the contact it is meant to prevent by a step.
    Negative while the hand retreats, which the callers clamp off.

    **The object's own velocity is deliberately excluded.** The first version used the true relative rate,
    ``-((p - o) . (v_p - v_o)) / ||p - o||``, and measured 3-20x too large on the trained checkpoint
    (a median -64 and a MEAN -428 reward per episode at weight -10, against a designed -21). The reason is
    that the pads stay 1.5-2.7 cm from the cube while ploughing it across the table, so almost all of that
    relative velocity was the CUBE's -- the term was charging the hand a second time for motion that
    ``pp_pregrasp_displacement`` already charges, and doing it with a heavy tail (the episodes where the cube
    is punted at several m/s). What this term is for is how fast the HAND arrives, which is what the
    diagnosis measured (-0.432 m/s for the policy, -0.030 m/s for the scripted reference).

    ``tilt`` is the height difference between the two distal links -- the diagnosis's own measure of how far
    the hand is off level (25.2 mm on knocking approaches, 12.5 mm on clean ones; 20 mm is about 11 degrees).
    """
    robot = env.scene["robot"]
    left, right = _pad_positions(env, None)  # also populates the body-index cache below
    li, ri = _FINGER_BODY_IDX[id(robot)]
    vel = _f(robot.data.body_lin_vel_w.torch)
    v_pad = 0.5 * (vel[:, li] + vel[:, ri])
    rel = 0.5 * (left + right) - _f(env.scene["object"].data.root_pos_w.torch)
    dist = torch.norm(rel, dim=1)
    rate = -(rel * v_pad).sum(dim=1) / dist.clamp(min=1.0e-3)
    return dist, rate, (left[:, 2] - right[:, 2]).abs()


def _approaching(t: PickPlaceTracker) -> torch.Tensor:
    """Before the grasp AND not yet touching the object: the phase the approach terms shape.

    The touch half of the gate is what keeps these terms about the ARRIVAL. Without it they keep charging
    through the 0.7 s the policy spends batting at the cube between its first contact and the secure grasp
    (a median of 5 separate contact bouts), which is the ploughing that ``pp_pregrasp_displacement`` is
    already the right instrument for, and which produced a 7x heavier charge with a heavy tail when measured.
    Touching cannot be used to switch a penalty off for profit: the best value either way is 0, which the
    policy also gets by staying away, and every fresh re-approach after a bounce is charged again.
    """
    return ~t.secure_grasp & (t.force_l <= t.c.contact_force) & (t.force_r <= t.c.contact_force)


class pp_pregrasp_displacement(ManagerTermBase):
    """Charges for MOVING the object before a grasp exists: metres of new peak displacement from its spawn.

    The quantity is the tracker's own: ``|| obj_xy - spawn_xy ||``, the same distance whose crossing of
    ``knock_distance`` latches ``knocked``. The term returns the per-step INCREASE of that distance's running
    maximum, divided by ``step_dt``, so that -- because Isaac Lab multiplies a reward by the step time -- the
    weight is *reward per metre of pre-grasp displacement* and one episode's total charge is exactly
    ``weight * (peak pre-grasp displacement)``. Measured medians: 11.8 cm for the trained policy, 4.2 cm even
    in its clean episodes, 1.0 cm for the scripted reference.

    Why the running maximum, and not the two obvious alternatives:

    - *Per step, on the displacement itself.* The displacement stays large after the knock (the cube does not
      come back), so an episode that knocks at 1.2 s and grasps at 3.3 s pays for the same 16 cm 126 times.
      That charges history, not actions, and it also pays a policy to shove the cube BACK toward its spawn
      instead of picking it up.
    - *Once, on the ``knocked`` transition.* One step of reward in a 1440-step episode, identical for a 3.1 cm
      nudge and a 32 cm launch, and invisible to the 0.17 s of actions that actually caused it.

    The running maximum is the middle: it telescopes to the same single, honest total as the one-off charge,
    but it is paid out on the steps that do the pushing, where credit assignment can find it. Charging only
    INCREASES also means the cube being carried back, or bouncing, is not charged twice.

    ``max_displacement`` caps the running maximum, so the total charge is bounded (a cube swept off the table
    reaches metres; the episode is already terminating on ``object_dropped`` and PPO does not need a
    four-figure outlier in its value targets). 0.30 m is the trained policy's measured p90.

    OFF once ``secure_grasp`` latches: the carry is not a knock.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._peak = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._peak[env_ids] = 0.0

    def __call__(self, env: ManagerBasedRLEnv, max_displacement: float = 0.30) -> torch.Tensor:
        t = tracker(env)
        obj_xy = _f(env.scene["object"].data.root_pos_w.torch)[:, :2] - env.scene.env_origins[:, :2]
        d = torch.norm(obj_xy - t.spawn_xy, dim=1).clamp(max=max_displacement)
        gate = ~t.secure_grasp
        peak = torch.maximum(self._peak, d)
        step = (peak - self._peak) * gate.float()
        self._peak = torch.where(gate, peak, self._peak)
        return step / env.step_dt


def pp_pregrasp_env_contact(env: ManagerBasedRLEnv, min_force: float = ENV_CONTACT_FORCE) -> torch.Tensor:
    """Per step before the grasp: a finger is pressing on something that is NOT the object (i.e. the table).

    The test is the tracker's own ``env_contact_steps`` criterion -- net finger force minus the force filtered
    to the object, above ``min_force`` -- which nothing in the reward set has ever read. Binary, not
    proportional to the force, deliberately: ``net_forces_w`` is an impulse divided by a 1/120 s substep, so
    single-step penetration recovery produces 0.5-2.9 kN spikes on the SCRIPTED reference as readily as on the
    policy. The measured force is not a discriminator between good and bad behaviour; whether the finger is
    loaded at all, before the grasp, is.

    Gated on ``~secure_grasp`` so the place-down and the release are untaxed: reaching the tabletop is
    intrinsic to this cube/gripper/table geometry (the scripted reference's distal links bottom out at 31.9 mm,
    the policy's at 30.3 mm) and is charged by nothing here. What it charges is the pre-grasp variety: 75 % of
    the state policy's episodes, and -- the case a knock penalty alone would miss -- the hand-camera policy's
    approach, which comes down to 3-9 cm above the table within the first second and slides in horizontally,
    pressing a fingertip into the table before it ever touches the cube in half its episodes.

    **Sensing limitation, and it is not small.** Contact reporting exists on ``hand_l_distal_link`` and
    ``hand_r_distal_link`` only (``HSRPickPlaceEnvCfg.__post_init__``'s ``contact_report_bodies``). The palm,
    the wrist and the proximal finger links carry no sensor, so a hand that pushes the cube or leans on the
    table with any of them is invisible to this term -- and that is observed: in 4 of the camera policy's 14
    knocks the cube crossed the 3 cm threshold with no finger-to-object contact logged at all. This term is
    therefore a lower bound on non-object contact, and ``pp_pregrasp_displacement`` is what covers the rest.
    """
    t = tracker(env)
    pressing = (t.env_force_l > min_force) | (t.env_force_r > min_force)
    return (pressing & ~t.secure_grasp).float()


def pp_approach_speed(env: ManagerBasedRLEnv, near: float = 0.10, speed_ref: float = 0.10,
                      max_rate: float = 0.5) -> torch.Tensor:
    """Charges for closing the last ``near`` metres onto the object FAST: the descent analogue of ``pp_place_descend``.

    Value: ``proximity * (clamp(closing_rate, 0, max_rate) / speed_ref) ** 2``, where ``proximity`` ramps
    linearly from 0 at ``near`` to 1 at the object's centre and ``closing_rate`` is the component of the pad
    midpoint's own velocity pointing at the object (see :func:`_pad_approach`). Gated by :func:`_approaching`
    -- before the grasp AND before the fingers touch the cube -- so the place-down descent, which
    ``pp_place_descend`` and ``pp_place_descend_linear`` pay for, is untouched.

    **Why squared, and why a penalty rather than a bonus.** Two things had to be true at once.

    *It must not be farmable by hovering.* ``1 - tanh(|z_dot| / sigma)`` while near the cube, the obvious
    analogue of ``pp_place_descend``, pays a positive rate for standing still 4 cm above the cube, for as long
    as the policy likes -- and PickPlace has already produced hovering policies twice from exactly that shape
    of term (over the target at 12-15 cm, docs/known_issues.md B3). This term is sign-definite: its value is
    >= 0 and it is configured with a negative weight, so the best attainable contribution is 0. That 0 is also
    what the policy gets by staying away from the cube entirely, so nothing is bought by loitering; the only
    positive rates near the object remain the existing ``reaching_*`` terms (4/s at most) and the grasp terms
    (15/s), which are what pull the hand in.

    *It must actually prefer a slow approach.* Anything linear in the closing rate is path-integrable: the
    charge for crossing ``near`` would be ``weight * near / 2`` no matter how fast the crossing was, and the
    term would be a constant toll rather than a gradient. The square breaks that. Crossing a fixed distance L
    in time T costs at least ``L^2 / T``, so the charge falls as the approach slows: integrating over a
    constant-speed crossing gives ``v * near / (2 * speed_ref^2)``, LINEAR in the arrival speed. Measured
    arrival speeds (0.432 m/s for the policy, 0.030 m/s for the scripted reference) therefore differ by the
    same 14x factor in what they pay.

    ``max_rate`` bounds the per-step value at ``(max_rate / speed_ref) ** 2`` = 25, i.e. -125 per second at
    the proposed weight of -5. 0.5 m/s is above the measured median arrival speed (0.432) and below its p10
    (0.62), so the gradient the term exists to provide is intact everywhere the policy actually operates and only the
    tail is flattened. A single depenetration spike must not dominate an episode's return.
    """
    dist, rate, _ = _pad_approach(env)
    proximity = ((near - dist) / near).clamp(0.0, 1.0)
    speed = rate.clamp(0.0, max_rate) / speed_ref
    return proximity * speed.square() * _approaching(tracker(env)).float()


def pp_approach_tilt(env: ManagerBasedRLEnv, near: float = 0.10, band: float = 0.03, speed_ref: float = 0.10,
                     max_rate: float = 0.5) -> torch.Tensor:
    """Charges ``pp_approach_speed`` again, in proportion to how far OFF LEVEL the hand is while it arrives.

    Hand tilt is the most robust discriminator the diagnosis found between a knocking approach and a clean one
    -- 25.2 mm of height difference between the two distal links against 12.5 mm (about 14 degrees against 7),
    and unlike the lateral offset it separates the two populations in the stochastic rollout as well
    (23.6 vs 10.2 mm). It is also the cheapest thing in this file to express: both distal-link world positions
    are already read every step by ``_pad_positions``, so no frame, no quaternion and no new sensor is needed.
    ``band`` = 0.03 m (about 17 degrees) is where the tilt factor saturates.

    Value: ``clamp(tilt / band, 0, 1)`` times ``pp_approach_speed``'s own value. It is an INTERACTION term,
    and that is the whole design: it says "arriving fast is bad; arriving fast and tilted is worse", which is
    the measured mechanism -- the hand is 14 degrees off level, so the leading fingertip reaches the cube's
    top edge first and flicks it out from under the gripper at 0.43 m/s. Two approaches at the same speed are
    separated by their tilt; two at the same tilt are separated by their speed.

    **Two simpler forms were tried against the measurements first, and both failed.** Reward per second while
    near the object punishes a SLOW approach hardest, because a slow approach spends longer near it: the
    scripted reference takes 3.3 s to cross the last 10 cm against the policy's 0.23 s, so it would pay more
    than the behaviour the term is meant to discourage, and it would fight ``pp_approach_speed`` directly.
    Reward per metre of approach (the value above with the rate to the first power) was built and MEASURED,
    and fails for a subtler reason: ``dist`` is to the object's CENTRE, and the trained policy first touches
    the cube with its pad midpoint 5.6 cm above that centre against the scripted reference's 2.2 cm, so the
    policy traverses only 0.043 m of the ball before the gate closes where the reference traverses 0.078 m.
    A path integral therefore charges the reference MORE: measured -4.22 per episode against the policy's
    median -2.99. Multiplying by the squared rate removes the path-length dependence, because the charge is
    then dominated by the arrival speed rather than by how much of the ball was crossed.

    Gated by :func:`_approaching`, i.e. before the grasp and before contact: the carry and the place-down need
    whatever tilt the 5-DOF arm's kinematics force on them (``PICK_REGION`` documents the ``asin(dy / 0.2)``
    cost of lateral reach), and this term must not bill for it.
    """
    dist, rate, tilt = _pad_approach(env)
    proximity = ((near - dist) / near).clamp(0.0, 1.0)
    speed = rate.clamp(0.0, max_rate) / speed_ref
    return (tilt / band).clamp(0.0, 1.0) * proximity * speed.square() * _approaching(tracker(env)).float()


# ---------------------------------------------------------------------------
# Terminations and observations
# ---------------------------------------------------------------------------


def pp_success(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Terminate once success has latched: the object has been at rest on the target for ``stable_steps``."""
    return tracker(env).success


def target_position_b(env: ManagerBasedRLEnv, command_name: str = "place_target") -> torch.Tensor:
    """POLICY-VISIBLE: the placement target in the robot root frame. It is the task specification."""
    return env.command_manager.get_command(command_name)


def object_target_offset(env: ManagerBasedRLEnv, command_name: str = "place_target",
                         object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """POLICY-VISIBLE: target minus object position, world axes. From the same perception estimate as the object."""
    obj = env.scene[object_cfg.name]
    return env.command_manager.get_term(command_name).target_pos_w - obj.data.root_pos_w.torch


def target_position_b_after_grasp(env: ManagerBasedRLEnv, command_name: str = "place_target") -> torch.Tensor:
    """POLICY-VISIBLE: the placement target, zeroed until the grasp is latched.

    WHY, measured over nine matched seeds (N21). A policy that cannot see the target knocks the object
    before grasping it far less often: knock 0.863 -> 0.692, paired difference -0.1711 +- 0.1262,
    ``t = -4.07`` on df 8, lower on 8 of 9 seeds -- the first intervention in this project to move that
    behaviour after six that failed, and with no detectable cost in grasping (secure grasp +0.0744,
    ``t = 2.15``, not significant). The mechanism: the approach is aggressive because the policy
    pre-positions for the transport, and it can only do that if it observes where the object must go.

    But a fully target-free policy cannot place at all (success 0.01), so hiding the target outright is
    a diagnosis, not a fix. This stages it instead: the target is withheld while it can only distort
    the approach, and supplied once the object is in hand and the information is actually needed.

    Zero rather than a held-out sentinel because this is trained from scratch with the masking in
    place, so the zero is simply part of the input distribution the policy learns on -- not an
    out-of-distribution value injected at evaluation time, which is what made gate G7 fail.

    Gated on the LATCHED ``secure_grasp`` rather than the instantaneous ``secure_now`` so the
    observation cannot flicker on and off while the grip settles.
    """
    cmd = env.command_manager.get_command(command_name)
    return cmd * tracker(env).secure_grasp.unsqueeze(1).float()


def object_target_offset_after_grasp(env: ManagerBasedRLEnv, command_name: str = "place_target",
                                     object_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """POLICY-VISIBLE: target minus object position, zeroed until the grasp is latched.

    The companion to :func:`target_position_b_after_grasp`; masked on the same latch so the two terms
    can never disagree about whether the target is known.
    """
    obj = env.scene[object_cfg.name]
    off = env.command_manager.get_term(command_name).target_pos_w - obj.data.root_pos_w.torch
    return off * tracker(env).secure_grasp.unsqueeze(1).float()


def finger_object_forces(env: ManagerBasedRLEnv) -> torch.Tensor:
    """PRIVILEGED: contact force magnitude on each distal link from the object, N. Shape (N, 2)."""
    t = tracker(env)
    return torch.stack([t.force_l, t.force_r], dim=1).clamp(max=50.0)


def pickplace_stage_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    """PRIVILEGED: secure_now, secure_grasp, transported, in_target, released_now as 0/1. Shape (N, 5)."""
    t = tracker(env)
    return torch.stack([t.secure_now, t.secure_grasp, t.transported, t.in_target, t.released_now], dim=1).float()
