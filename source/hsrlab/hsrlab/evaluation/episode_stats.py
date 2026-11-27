# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Per-episode metric collection for HSRLab evaluation.

One row per completed episode, not a running average. The aggregate hides
exactly what a benchmark needs to expose: a 60% success rate made of "reliable
in half the workspace" and one made of "unreliable everywhere" are different
results and must not look identical in a table.

Collectors are per-task because the tasks measure genuinely different things --
Reach has a pose command and no object, Grasp has an object and no command --
but they share the episode bookkeeping, which is where the subtle bug lives
(see :meth:`EpisodeCollector.record`).
"""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass, field

import torch


class EpisodeCollector:
    """Base: episode boundaries, action magnitude, and the flush ordering.

    Subclasses implement :meth:`_measure` (per-step quantities) and
    :meth:`_finish_episode` (the row to emit).
    """

    def __init__(self, num_envs: int, target_episodes: int, step_dt: float, **kwargs) -> None:
        self.num_envs = num_envs
        self.target_episodes = target_episodes
        self.step_dt = step_dt
        self.episodes: list[dict] = []
        self._steps = [0] * num_envs
        self._action_sq = [0.0] * num_envs
        self._init_state()

    # -- subclass hooks ----------------------------------------------------
    def _init_state(self) -> None:
        """Allocate per-environment accumulators."""

    def _measure(self, env) -> None:
        """Read this step's quantities into the accumulators."""
        raise NotImplementedError

    def _finish_episode(self, i: int, n_steps: int) -> dict:
        """Build the row for environment ``i``'s just-completed episode."""
        raise NotImplementedError

    def _reset_env(self, i: int) -> None:
        """Clear environment ``i``'s accumulators."""

    # -- driver ------------------------------------------------------------
    @property
    def done(self) -> bool:
        return len(self.episodes) >= self.target_episodes

    def record(self, env, dones: torch.Tensor) -> None:
        """Update accumulators for one environment step.

        Finished episodes are flushed BEFORE the current step is accumulated,
        and that ordering is the point. ``env.step()`` resets terminated
        environments internally, so by the time this runs the reset has already
        happened -- goals resampled, objects respawned, arm untouched. Recording
        at that moment measures the new episode's state against the old one's
        pose. On HSR-Reach-v0 it produced a mean "final error" of ~0.35 m,
        identical for every checkpoint good or bad, because it was measuring the
        width of the goal distribution rather than anything about the policy.
        """
        act_mag = torch.linalg.norm(env.action_manager.action.detach(), dim=1).cpu()

        for i in dones.detach().cpu().nonzero(as_tuple=False).flatten().tolist():
            if self.done:
                break
            if self._steps[i] == 0:
                continue
            row = self._finish_episode(i, self._steps[i])
            row["episode"] = len(self.episodes)
            row["env"] = i
            row["steps"] = self._steps[i]
            row["duration_s"] = round(self._steps[i] * self.step_dt, 4)
            row["mean_sq_action"] = round(self._action_sq[i] / self._steps[i], 5)
            self.episodes.append(row)
            self._steps[i] = 0
            self._action_sq[i] = 0.0
            self._reset_env(i)

        self._measure(env)
        for i in range(self.num_envs):
            self._steps[i] += 1
            self._action_sq[i] += float(act_mag[i]) ** 2


class ReachEpisodeCollector(EpisodeCollector):
    """Position error against the commanded end-effector pose."""

    def __init__(self, *args, success_threshold: float = 0.05, command_name: str = "ee_pose", **kw):
        self.success_threshold = success_threshold
        self.command_name = command_name
        super().__init__(*args, **kw)

    def _init_state(self) -> None:
        n = self.num_envs
        self._min_err = [float("inf")] * n
        self._final_err = [float("nan")] * n
        self._final_ori = [float("nan")] * n
        self._succeeded = [False] * n
        self._t_success = [-1] * n

    def _reset_env(self, i: int) -> None:
        self._min_err[i] = float("inf")
        self._succeeded[i] = False
        self._t_success[i] = -1

    def _measure(self, env) -> None:
        # Measured against the END EFFECTOR FRAME, exactly as the reward does.
        # NOT the command manager's own `position_error`, which measures to
        # `wrist_roll_link` -- fixed-joint merging leaves no rigid body at the
        # palm, and the two differ by the 14 cm hand_palm_joint offset.
        from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude

        robot = env.scene["robot"]
        ee = env.scene["ee_frame"]
        cmd = env.command_manager.get_command(self.command_name)
        des_pos_w, des_quat_w = combine_frame_transforms(
            robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, cmd[:, :3], cmd[:, 3:7]
        )
        pos = torch.norm(des_pos_w - ee.data.target_pos_w.torch[..., 0, :], dim=1).cpu()
        ori = quat_error_magnitude(ee.data.target_quat_w.torch[..., 0, :], des_quat_w).cpu()
        for i in range(self.num_envs):
            e = float(pos[i])
            self._final_err[i] = e
            self._final_ori[i] = float(ori[i])
            if e < self._min_err[i]:
                self._min_err[i] = e
            if e < self.success_threshold and not self._succeeded[i]:
                self._succeeded[i] = True
                self._t_success[i] = self._steps[i]

    def _finish_episode(self, i: int, n: int) -> dict:
        return {
            "success": int(self._succeeded[i]),
            "min_position_error_m": round(self._min_err[i], 5),
            "final_position_error_m": round(self._final_err[i], 5),
            "final_orientation_error_rad": round(self._final_ori[i], 5),
            "time_to_success_s": (round(self._t_success[i] * self.step_dt, 4)
                                  if self._t_success[i] > 0 else ""),
        }


class GraspEpisodeCollector(EpisodeCollector):
    """Staged grasp outcome: reached, grasped, lifted, and all three together."""

    def __init__(self, *args, grasp_threshold: float | None = None,
                 max_span: float | None = None, lift_height: float | None = None, **kw):
        # Defaults come from the TASK, not from this file. They used to be
        # literals here -- 0.06 / 0.09 / 0.68 -- and two of the three had drifted
        # away from what the trainer optimises.
        #
        # `GRASP_THRESHOLD` was raised to 0.07 and `GRASP_MAX_SPAN` to 0.105 when
        # internal file validate_grasp.py (not released) measured the separation at which the fingers
        # actually stall on a 5 cm cube (0.085-0.087 m). The reward terms were
        # updated; these were not. So evaluation scored a criterion STRICTER than
        # the one being trained against -- in particular a 0.09 m span bound sits
        # below the measured stall, the exact defect that fix existed to remove.
        #
        # This is the same class of divergence that `_measure` already guards
        # against for geometry by importing the reward's own `_pad_positions`.
        # Geometry was unified; the thresholds were left behind. Importing them
        # makes both impossible to drift again, and tests/test_reach_env.py
        # asserts the two agree.
        from hsrlab.tasks.manager_based.grasp.grasp_env_cfg import (
            GRASP_MAX_SPAN,
            GRASP_THRESHOLD,
            LIFT_HEIGHT,
        )

        self.grasp_threshold = GRASP_THRESHOLD if grasp_threshold is None else grasp_threshold
        self.max_span = GRASP_MAX_SPAN if max_span is None else max_span
        self.lift_height = LIFT_HEIGHT if lift_height is None else lift_height
        super().__init__(*args, **kw)

    def _init_state(self) -> None:
        n = self.num_envs
        self._reached = [False] * n
        self._grasped = [False] * n
        self._lifted = [False] * n
        self._min_dist = [float("inf")] * n
        self._max_height = [0.0] * n
        self._t_grasp = [-1] * n

    def _reset_env(self, i: int) -> None:
        self._reached[i] = False
        self._grasped[i] = False
        self._lifted[i] = False
        self._min_dist[i] = float("inf")
        self._max_height[i] = 0.0
        self._t_grasp[i] = -1

    def _measure(self, env) -> None:
        # Shares the REWARD's own geometry helper, deliberately. This used to
        # read FrameTransformer targets named "left_fingertip"/"right_fingertip",
        # which is wrong twice over: those targets no longer exist (so the
        # collector raised `'left_fingertip' is not in list` the first time it
        # was ever actually run), and the URDF fingertip frames they pointed at
        # sit ~3 cm outside the space between the fingers -- the criterion that
        # let a scripted close reach a 0.004 m span without touching a 5 cm cube.
        #
        # An evaluator measuring different geometry from the trainer reports a
        # number for a task the policy was not optimising. Importing the same
        # helper makes that impossible by construction.
        from hsrlab.mdp.rewards import _pad_positions

        obj = env.scene["object"].data.root_pos_w.torch
        left, right = _pad_positions(env, None)
        dist = torch.norm(obj - 0.5 * (left + right), dim=1).cpu()
        span = torch.norm(left - right, dim=1).cpu()
        height = obj[:, 2].cpu()
        for i in range(self.num_envs):
            d, s, h = float(dist[i]), float(span[i]), float(height[i])
            near = d < self.grasp_threshold
            closed = s < self.max_span
            if d < self._min_dist[i]:
                self._min_dist[i] = d
            if h > self._max_height[i]:
                self._max_height[i] = h
            self._reached[i] |= near
            if near and closed:
                if not self._grasped[i]:
                    self._t_grasp[i] = self._steps[i]
                self._grasped[i] = True
                # Lifted only counts WHILE held: an object knocked upward by an
                # open gripper is not a grasp.
                if h > self.lift_height:
                    self._lifted[i] = True

    def _finish_episode(self, i: int, n: int) -> dict:
        return {
            "success": int(self._grasped[i] and self._lifted[i]),
            "stage_reached": int(self._reached[i]),
            "stage_grasped": int(self._grasped[i]),
            "stage_lifted": int(self._lifted[i]),
            "min_fingertip_object_distance_m": round(self._min_dist[i], 5),
            "max_object_height_m": round(self._max_height[i], 5),
            "time_to_grasp_s": (round(self._t_grasp[i] * self.step_dt, 4)
                                if self._t_grasp[i] > 0 else ""),
        }


class PickPlaceEpisodeCollector(EpisodeCollector):
    """Reads the task's own tracker (hsrlab.mdp.pickplace) instead of re-deriving success.

    The tracker snapshots each environment's episode at reset, so by the time
    ``record`` sees ``dones`` the finished episode's values are waiting in
    ``last_episode``. Re-implementing the criterion here is exactly the drift
    that made HSR-Grasp-v0's evaluator stricter than its trainer.
    """

    def record(self, env, dones: torch.Tensor) -> None:
        self._env = env
        super().record(env, dones)

    def _measure(self, env) -> None:
        pass

    def _finish_episode(self, i: int, n: int) -> dict:
        tr = self._env._pickplace_tracker
        snap = tr.last_episode
        v = {k: t[i].item() for k, t in snap.items()}
        # `success` LATCHES: the object rested in tolerance for 0.5 s and the episode then ran on to its
        # 24 s timeout, during which the object can be displaced again -- measured, 24 of 93 successful
        # episodes of the best PickPlace arm end more than 3 cm from the target, one of them 1.6 m away
        # (internal note pickplace_validation, "Success latches; the object can still move afterwards").
        # `still_placed` re-applies the SAME placement test to the episode's final state, so a policy that
        # throws the object after being scored cannot hide behind the latch. It is deliberately a SECOND
        # number, not a redefinition of `success`: the latch is what the reward pays and what every
        # published figure was scored under. Thresholds come from the task's own criteria, never restated
        # here -- that divergence is what made HSR-Grasp-v0's evaluator stricter than its trainer.
        c = tr.c
        still = bool(v["success"]) and v["final_xy_error"] <= c.place_xy_tolerance and \
            abs(v["final_z"] - c.rest_z) <= c.place_z_tolerance
        return {
            "success": int(v["success"]),
            "still_placed": int(still),
            "stage_reached": int(v["reached"]),
            "stage_secure_grasp": int(v["secure_grasp"]),
            "stage_transported": int(v["transported"]),
            "stage_released_in_target": int(v["released_in_target"]),
            "initial_object_target_distance_m": round(v["init_dxy"], 5),
            "final_xy_error_m": round(v["final_xy_error"], 5),
            "final_object_z_m": round(v["final_z"], 5),
            "peak_object_height_m": round(v["peak_z"], 5),
            "drops": int(v["drops"]),
            "knocked": int(v["knocked"]),
            # Both detectors, every episode. The privileged one scores the task; this records whether
            # the deployable one would have agreed, which is the question a hardware trial turns on and
            # which a success rate cannot answer.
            "secure_grasp_deployable": int(v["secure_grasp_deployable"]),
            "detectors_agree": int(bool(v["secure_grasp"]) == bool(v["secure_grasp_deployable"])),
            # Which half of the substitution costs the agreement: deployable contact with the true
            # pose, versus privileged contact with the perceived pose. Instantaneous, not latched.
            "secure_contact_only": int(v["secure_contact_only"]),
            # Gripper span and the hand's own height, both from joint encoders. No camera.
            "secure_grasp_proprioceptive": int(v["secure_grasp_proprioceptive"]),
            "secure_perception_only": int(v["secure_perception_only"]),
            "finger_env_contact_steps": int(v["env_contact_steps"]),
            # How HARD the hand was loaded against something that is not the object, not just for how
            # long. The step count gates a hardware trial by duration; these decide whether the
            # gripper survives it, and a force figure had previously been quoted from the step count,
            # which only records crossings of a 5 N threshold. `mean` is the one to quote: PhysX
            # reports an impulse over a 1/120 s substep, so the peak catches penetration-recovery
            # spikes that the SCRIPTED reference produces too (N4).
            "finger_env_force_peak_N": round(v["peak_env_force"], 2),
            "finger_env_force_mean_while_loaded_N": (
                round(v["env_force_sum"] / v["env_contact_steps"], 2) if v["env_contact_steps"] > 0 else ""),
            "time_to_success_s": round(v["success_step"] * self.step_dt, 4) if v["success_step"] > 0 else "",
        }


class NavigationEpisodeCollector(EpisodeCollector):
    """Reads hsrlab.mdp.navigation's tracker snapshot, as PickPlace's collector does."""

    def record(self, env, dones: torch.Tensor) -> None:
        self._env = env
        super().record(env, dones)

    def _measure(self, env) -> None:
        pass

    def _finish_episode(self, i: int, n: int) -> dict:
        v = {k: t[i].item() for k, t in self._env._nav_tracker.last_episode.items()}
        return {
            "success": int(v["success"]),
            "stage_reached": int(v["reached"]),
            "stage_collided": int(v["collided"]),
            "final_position_error_m": round(v["final_dist"], 5),
            "final_yaw_error_rad": round(v["final_yaw_err"], 5),
            "start_distance_m": round(v["start_dist"], 4),
            "path_length_m": round(v["path_len"], 4),
            "min_obstacle_centre_distance_m": round(v["min_clearance"], 4),
            "time_to_success_s": round(v["success_step"] * self.step_dt, 4) if v["success_step"] > 0 else "",
        }


class MobilePickPlaceEpisodeCollector(PickPlaceEpisodeCollector):
    """PickPlace's stages plus the navigation stage from hsrlab.mdp.mobile."""

    def _finish_episode(self, i: int, n: int) -> dict:
        row = super()._finish_episode(i, n)
        snap = self._env._mobile_tracker.last_episode
        nav = {k: t[i].item() for k, t in snap.items()}
        row = {"success": row.pop("success"), "still_placed": row.pop("still_placed"),
               "stage_navigation": int(nav["navigation_success"]), **row}
        row["base_path_length_m"] = round(nav["base_path_length"], 4)

        # Where the grasp actually happened. `stage_navigation` latches only on
        # `obj_in_box & slow & ~secure_grasp`, so a policy that grasps while still moving, or from
        # outside the dexterous box, reads 0 there while still succeeding at the task -- and
        # MobilePickPlace V1 does exactly that (its only working seed: navigation 0.01, secure grasp
        # 0.67, while both seeds that settle correctly never grasp at all). Without these three
        # columns that has to be inferred from an anti-correlation; with them it is measured.
        if nav.get("grasp_seen"):
            row["grasp_base_speed_mps"] = round(nav["grasp_base_speed"], 4)
            row["grasp_object_in_box"] = int(nav["grasp_obj_in_box"])
        else:
            row["grasp_base_speed_mps"] = ""
            row["grasp_object_in_box"] = ""

        # Did the base ever reach a pose it could grasp from, and how close did it come to the pose
        # that would have ended the episode? The arm needs the object inside `box_x`; the termination
        # fires at `base_x > table_x[0] - base_radius`. Those two bound a band about 6 cm wide for an
        # object at the far end of its strip (internal note known_issues N18), so "the policy never got
        # close enough" and "the policy could not legally get closer" are different claims and only
        # these columns separate them.
        c = self._env.cfg.mobile
        box_near, box_far = c["dexterous_x"][0], c["dexterous_x"][1]
        legal_hi = c["table_x"][0] - c["base_radius"]
        closest = nav["min_obj_x_b"]
        deepest = nav["max_base_x"]
        row["closest_object_x_b_m"] = round(closest, 4)
        row["deepest_base_x_m"] = round(deepest, 4)
        # Positive: the base stopped this far short of the nearest pose the arm could have grasped
        # from. Zero means the object did enter reach along x at some point in the episode.
        row["reach_shortfall_m"] = round(max(0.0, closest - box_far), 4)
        # Positive: this much advance was still legally available when the base stopped. A policy
        # parked short of the window WITH headroom left chose to; one with ~0 here was blocked.
        row["legal_headroom_m"] = round(legal_hi - deepest, 4)
        row["object_within_reach_ever"] = int(box_near <= closest <= box_far)
        return row


def make_collector(task: str, **kwargs) -> EpisodeCollector:
    """Pick the collector for a task, failing loudly on an unknown one.

    Explicit rather than inferred from the scene's contents: a task added later
    should have to say what its success criterion is, not have one guessed.
    """
    if "Navigation" in task:
        kwargs.pop("success_threshold", None)
        return NavigationEpisodeCollector(**kwargs)
    if "MobilePickPlace" in task:
        kwargs.pop("success_threshold", None)
        return MobilePickPlaceEpisodeCollector(**kwargs)
    if "PickPlace" in task:
        kwargs.pop("success_threshold", None)
        return PickPlaceEpisodeCollector(**kwargs)
    if "Reach" in task:
        return ReachEpisodeCollector(**kwargs)
    if "Grasp" in task:
        kwargs.pop("success_threshold", None)
        return GraspEpisodeCollector(**kwargs)
    raise ValueError(
        f"No evaluation collector for task {task!r}. Add one in "
        "hsrlab.evaluation.episode_stats rather than letting evaluation guess."
    )


# ---------------------------------------------------------------------------
# Summarising
# ---------------------------------------------------------------------------


@dataclass
class EvalSummary:
    """Aggregate over completed episodes. Fields depend on the task."""

    num_episodes: int
    success_rate: float
    mean_duration_s: float
    median_duration_s: float
    mean_sq_action: float
    stages: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    percentiles: dict = field(default_factory=dict)
    still_placed_rate: float | None = None
    """PickPlace only: the share of ALL episodes whose object is still inside the placement tolerance at the
    episode's last step. A second headline number, not a replacement for ``success_rate``: ``success`` latches
    when the object has rested in tolerance for 0.5 s and the episode then runs on, so the two differ exactly
    by the successes whose object was displaced afterwards. None for tasks that have no placement."""

    def as_dict(self) -> dict:
        return asdict(self)

    def report(self) -> str:
        lines = ["=" * 66, f"{'metric':<42}{'value':>24}", "-" * 66,
                 f"{'episodes':<42}{self.num_episodes:>24d}",
                 f"{'success rate':<42}{self.success_rate:>24.4f}"]
        if self.still_placed_rate is not None:
            lines.append(f"{'still placed at episode end':<42}{self.still_placed_rate:>24.4f}")
        for name, value in self.stages.items():
            lines.append(f"{'  stage: ' + name:<42}{value:>24.4f}")
        for name, value in self.metrics.items():
            lines.append(f"{name:<42}{value:>24.4f}")
        for name, value in self.percentiles.items():
            lines.append(f"{'  ' + name:<42}{value:>24.4f}")
        lines.append(f"{'mean episode duration (s)':<42}{self.mean_duration_s:>24.4f}")
        lines.append(f"{'median episode duration (s)':<42}{self.median_duration_s:>24.4f}")
        lines.append(f"{'mean squared action magnitude':<42}{self.mean_sq_action:>24.4f}")
        lines.append("=" * 66)
        return "\n".join(lines)


def _percentiles(values: list[float], label: str) -> dict:
    s = sorted(values)
    out = {}
    for p in (25, 50, 75, 90):
        k = min(int(round(p / 100.0 * (len(s) - 1))), len(s) - 1)
        out[f"{label} p{p}"] = s[k]
    return out


def _mean_of(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return statistics.fmean(vals) if vals else None


def summarise(collector: EpisodeCollector) -> tuple[EvalSummary, list[dict]]:
    eps = collector.episodes
    if not eps:
        raise RuntimeError("No episodes completed; increase --episodes or check the task.")

    stages = {k[len("stage_"):]: statistics.fmean(e[k] for e in eps)
              for k in eps[0] if k.startswith("stage_")}

    metrics: dict[str, float] = {}
    percentiles: dict[str, float] = {}
    if "final_position_error_m" in eps[0]:
        finals = [e["final_position_error_m"] for e in eps]
        metrics["mean final position error (m)"] = statistics.fmean(finals)
        metrics["median final position error (m)"] = statistics.median(finals)
        metrics["mean best-in-episode error (m)"] = _mean_of(eps, "min_position_error_m")
        metrics["mean final orientation error (rad)"] = _mean_of(eps, "final_orientation_error_rad")
        percentiles = _percentiles(finals, "final position error (m)")
        tts = [float(e["time_to_success_s"]) for e in eps if e["time_to_success_s"] != ""]
        if tts:
            metrics["mean time to first success (s)"] = statistics.fmean(tts)
    if "min_fingertip_object_distance_m" in eps[0]:
        dists = [e["min_fingertip_object_distance_m"] for e in eps]
        metrics["mean closest fingertip-object dist (m)"] = statistics.fmean(dists)
        metrics["mean max object height (m)"] = _mean_of(eps, "max_object_height_m")
        percentiles = _percentiles(dists, "closest fingertip-object dist (m)")
        ttg = [float(e["time_to_grasp_s"]) for e in eps if e["time_to_grasp_s"] != ""]
        if ttg:
            metrics["mean time to grasp (s)"] = statistics.fmean(ttg)
    if "path_length_m" in eps[0]:
        metrics["collision rate"] = statistics.fmean(e["stage_collided"] for e in eps)
        metrics["mean final yaw error (rad)"] = _mean_of(eps, "final_yaw_error_rad")
        ok = [e for e in eps if e["success"]]
        metrics["mean path length / start distance, successes"] = (
            statistics.fmean(e["path_length_m"] / max(e["start_distance_m"], 1e-6) for e in ok) if ok else None)
    still_placed_rate = None
    if "still_placed" in eps[0]:
        still_placed_rate = statistics.fmean(e["still_placed"] for e in eps)
        won = [e for e in eps if e["success"]]
        if won:
            metrics["successes displaced after the latch"] = \
                statistics.fmean(1.0 - e["still_placed"] for e in won)
            moved = [e["final_xy_error_m"] for e in won if not e["still_placed"]]
            if moved:
                metrics["max final error, displaced successes (m)"] = max(moved)
    if "final_xy_error_m" in eps[0]:
        errs = [e["final_xy_error_m"] for e in eps]
        ok = [e["final_xy_error_m"] for e in eps if e["success"]]
        metrics["mean final placement error, all episodes (m)"] = statistics.fmean(errs)
        metrics["mean final placement error, successes (m)"] = statistics.fmean(ok) if ok else None
        metrics["episodes with a drop"] = statistics.fmean(1.0 if e["drops"] else 0.0 for e in eps)
        metrics["episodes with a knock before grasp"] = statistics.fmean(e["knocked"] for e in eps)
        metrics["mean peak object height (m)"] = _mean_of(eps, "peak_object_height_m")
        tts = [float(e["time_to_success_s"]) for e in eps if e["time_to_success_s"] != ""]
        metrics["mean time to success (s)"] = statistics.fmean(tts) if tts else None
        percentiles = _percentiles(errs, "final placement error (m)")

    summary = EvalSummary(
        num_episodes=len(eps),
        success_rate=statistics.fmean(e["success"] for e in eps),
        mean_duration_s=statistics.fmean(e["duration_s"] for e in eps),
        median_duration_s=statistics.median(e["duration_s"] for e in eps),
        mean_sq_action=statistics.fmean(e["mean_sq_action"] for e in eps),
        stages=stages,
        metrics={k: v for k, v in metrics.items() if v is not None},
        percentiles=percentiles,
        still_placed_rate=still_placed_rate,
    )
    return summary, eps
