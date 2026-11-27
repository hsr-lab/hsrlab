# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-B Navigation base path, DRY-RUN by default (deployment increment 3).

**STATUS: SOFTWARE ONLY. Never run against the robot.** Maintainer review.

* :class:`HsrbBaseCommander` — policy action (or a body twist) → ``geometry_msgs/Twist`` on :data:`CMD_VEL_TOPIC`.
  1. The task's action semantics: ``clamp(a, -1, 1) * (BASE_MAX_LIN_VEL, BASE_MAX_LIN_VEL, BASE_MAX_ANG_VEL)`` =
     (0.3, 0.3, 0.6), body frame (``mdp/actions.py`` ``HSRBaseVelocityAction``; ``navigation_env_cfg.py``, frozen,
     d77d73d).
  2. Clamp LAST into ``safety.BASE_VELOCITY_LIMIT_TRIAL`` (0.2, 0.2, 0.3), with every clamp hit logged. Those values
     were MEASURED ON THE HSR-C (2026-10-09, ``safety.py``); they lie below the HSR-B base spec of 0.22 m/s
     (``HSR hardware user manual (members-only)`` §5.1, members-only).
  3. Blocking: runstop pressed/unknown (latched), bumper contact (latched), stale state. Safe stop = the zero Twist
     (:data:`safety.SAFE_STOP_BASE_VELOCITY`), the idiom every base script in this repository follows.
  4. JSONL log + sha256. ``execute`` needs the flag AND a pinned approval record; it is never exercised.

* Observation adapters, replicating the frozen ``mdp/navigation.py`` (d77d73d) policy terms:
  - :func:`goal_in_base_frame` → (dx_b, dy_b, sin err, cos err);
  - :func:`base_velocity_b` → (vx, vy, wz), body frame;
  - :func:`obstacles_in_base_frame` → the K obstacle CENTRES, nearest first. In sim these are ground truth; on
    hardware they are estimated from ``/scan`` (:func:`estimate_obstacle_centres`).

**Topic names and their status.** Sources: ``HSR ROS 2 documentation (members-only)``, topic tables (official
ROS 2 developer manual, summarised). VERIFIED ON THIS UNIT in the owner-approved read-only session of 2026-11-14
(design review, passive subscription / graph query only; evidence
internal study 2026-11-14-hsrb-readonly-verification):

| constant | topic | observed on this unit (2026-11-14) |
|---|---|---|
| :data:`CMD_VEL_TOPIC` | ``/omni_base_controller/cmd_vel`` | ``geometry_msgs/msg/Twist``; consumed by ``omni_base_controller`` |
| :data:`SCAN_TOPIC` | ``/scan`` | ``sensor_msgs/msg/LaserScan``, frame ``base_range_sensor_link``, 40.5 Hz, 963 beams over ±2.0988 rad |
| :data:`ODOM_TOPIC` | ``/omni_base_controller/wheel_odom`` | ``nav_msgs/msg/Odometry``, ``odom`` → ``base_footprint_wheel``, 50 Hz |
| :data:`LOCALIZATION_POSE_TOPIC` | ``/global_pose`` | ``geometry_msgs/msg/PoseStamped``, frame ``map``, 100 Hz (TF ``map`` → ``odom`` → ``base_footprint``) |

**Vendor base stack (observed, not modelled here).** ``omni_base_controller`` is chained in front of the vendor
``motion_command_limitter_controller`` (wheel velocity limit 20.8 rad/s, acceleration 41.7; base_roll 2.5 rad/s) and
has ``command_timeout`` = :data:`VENDOR_CMD_VEL_TIMEOUT_S`: if cmd_vel stops, the vendor controller stops the base. That is
a second, independent stop behind this adapter's zero-Twist blocking; it does not replace it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

try:
    from . import hsrb_jtc as JTC
    from . import safety
except ImportError:  # top-level import (tests outside the package; robot without Isaac Lab)
    import hsrb_jtc as JTC  # type: ignore[no-redef]
    import safety  # type: ignore[no-redef]

CMD_VEL_TOPIC = "/omni_base_controller/cmd_vel"
SCAN_TOPIC = "/scan"
ODOM_TOPIC = "/omni_base_controller/wheel_odom"
LOCALIZATION_POSE_TOPIC = "/global_pose"
"""Map-frame base pose (``geometry_msgs/msg/PoseStamped``, ``header.frame_id`` ``map``, ~100 Hz on this unit,
2026-11-14 read-only session; closes R15). ``/laser_2d_pose`` (PoseWithCovarianceStamped, ~1.35 Hz) also exists and
is not used. A run config may still override the topic; the default is the observed one."""
LOCALIZATION_POSE_TYPE = "geometry_msgs/msg/PoseStamped"
LOCALIZATION_POSE_FRAME = "map"

VENDOR_CMD_VEL_TIMEOUT_S = 0.5
"""``omni_base_controller`` ``command_timeout`` read with ``ros2 param dump`` on this unit (2026-11-14). Informational."""

OBSERVED_SCAN = {"frame_id": "base_range_sensor_link", "angle_min": -2.0987584590911865, "angle_max": 2.0987584590911865,
                 "angle_increment": 0.004363323096185923, "n_ranges": 963, "range_min": 0.019999999552965164, "range_max": 60.0}
"""``/scan`` parameters observed on this unit (2026-11-14). The adapter reads angle_min / angle_increment from EACH
message, so nothing is hard-coded from this; the tests use it to exercise the observed beam layout (the manual summary
says 721 beams)."""

TASK_MAX_LIN_VEL, TASK_MAX_ANG_VEL = 0.3, 0.6
"""``navigation_env_cfg.BASE_MAX_LIN_VEL`` / ``BASE_MAX_ANG_VEL`` (frozen). Above the trial clamp: a sim-to-real
difference (the trial envelope saturates commands the task allows), recorded in the preflight doc."""

K_OBSTACLES = 3
OBSTACLE_HALF_SIZE = 0.20
"""``navigation_env_cfg.OBSTACLE_NAMES`` (3) and ``OBSTACLE_SIZE`` (0.40 x 0.40 x 0.60 m cuboids, axis-aligned)."""

LASER_XY_IN_BASE = (0.1675, 0.0)
"""``base_range_sensor_joint`` origin xyz (0.1675, 0, 0.1844), rpy 0, parent ``base_link`` (HSR-B ``hsrb4s`` URDF, the
asset the task is built from). VERIFIED on this unit (2026-11-14): ``/tf_static`` ``base_link`` →
``base_range_sensor_link`` = (0.1675, 0, 0.1844), identity rotation."""

POSE_STALE_S = 0.5
"""Localization pose age limit (a map-frame pose updates far slower than joint_states). Not measured on this unit."""


# ---------------------------------------------------------------------------------------------------------------
# Observation adapters (frozen definitions, hardware inputs)
# ---------------------------------------------------------------------------------------------------------------


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def goal_in_base_frame(pose: Sequence[float], goal: Sequence[float]) -> list[float]:
    """``mdp.goal_in_base_frame``: pose / goal (x, y, yaw) in the same (map / env) frame -> [dx_b, dy_b, sin, cos]."""
    x, y, yaw = (float(v) for v in pose)
    gx, gy, gyaw = (float(v) for v in goal)
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = gx - x, gy - y
    err = _wrap(gyaw - yaw)
    out = [c * dx + s * dy, -s * dx + c * dy, math.sin(err), math.cos(err)]
    if not all(math.isfinite(v) for v in out):
        raise JTC.Refused("non-finite goal observation")
    return out


def base_velocity_b(odom_twist_body: Sequence[float]) -> list[float]:
    """``mdp.base_velocity_b`` = the base twist in the BODY frame. ``nav_msgs/Odometry`` carries its twist in the child
    (body) frame by convention, so it passes through. On this unit wheel_odom's child frame is ``base_footprint_wheel``
(the body), 2026-11-14."""
    v = [float(x) for x in odom_twist_body]
    if len(v) != 3 or not all(math.isfinite(x) for x in v):
        raise JTC.Refused("base velocity: need 3 finite values (vx, vy, wz)")
    return v


def scan_points_base(ranges: Sequence[float], angle_min: float, angle_increment: float, range_min: float,
                     range_max: float, max_range: float = 4.0) -> list[tuple[float, float, float]]:
    """Valid laser returns as (x_b, y_b, bearing) in base_link (planar; the laser is not rotated in the URDF)."""
    lx, ly = LASER_XY_IN_BASE
    out = []
    for i, r in enumerate(ranges):
        r = float(r)
        if not math.isfinite(r) or r < range_min or r > min(range_max, max_range):
            continue
        a = angle_min + i * angle_increment
        out.append((lx + r * math.cos(a), ly + r * math.sin(a), a))
    return out


def estimate_obstacle_centres(points: Sequence[tuple[float, float, float]], half_size: float = OBSTACLE_HALF_SIZE,
                              gap: float = 0.10, min_points: int = 3) -> list[tuple[float, float]]:
    """Segment consecutive returns at Euclidean gaps > ``gap`` and estimate each segment's cuboid centre.

    The estimate is the segment's centroid pushed ``half_size`` further along the laser ray through it: the visible
    face(s) of a cuboid lie between the laser and the centre. The error is about ≤ half_size × (1 − cos 45°) at an
    oblique view; the synthetic tests bound it.
    """
    segs, cur = [], []
    for p in points:
        if cur and math.hypot(p[0] - cur[-1][0], p[1] - cur[-1][1]) > gap:
            segs.append(cur)
            cur = []
        cur.append(p)
    if cur:
        segs.append(cur)
    lx, ly = LASER_XY_IN_BASE
    out = []
    for s in segs:
        if len(s) < min_points:
            continue
        cx, cy = sum(p[0] for p in s) / len(s), sum(p[1] for p in s) / len(s)
        d = math.hypot(cx - lx, cy - ly)
        out.append((cx + half_size * (cx - lx) / d, cy + half_size * (cy - ly) / d))
    return out


def obstacles_in_base_frame(centres_b: Sequence[tuple[float, float]], k: int = K_OBSTACLES) -> list[float]:
    """``mdp.obstacles_in_base_frame``: the k obstacle centres, nearest first, flattened (2k). Refuses with fewer
    than k (no invented obstacles); keeps the k nearest when more are seen (extra segments are walls / furniture)."""
    if len(centres_b) < k:
        raise JTC.Refused(f"{len(centres_b)} obstacle(s) detected, the policy observes exactly {k}; not padding")
    srt = sorted(centres_b, key=lambda c: math.hypot(c[0], c[1]))[:k]
    return [float(v) for c in srt for v in c]


# ---------------------------------------------------------------------------------------------------------------
# Base commander
# ---------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BaseRunConfig:
    task_id: str
    robot: str
    control_hz: float
    ros_domain_id: int
    rmw_implementation: str
    policy_sha256: str
    approval_record_sha256: str | None = None

    @staticmethod
    def from_dict(d: Mapping) -> BaseRunConfig:
        need = ("task_id", "robot", "control_hz", "ros_domain_id", "rmw_implementation", "policy_sha256")
        missing = [k for k in need if k not in d]
        if missing:
            raise JTC.Refused(f"base run config: missing {missing}")
        rc = BaseRunConfig(str(d["task_id"]), str(d["robot"]), float(d["control_hz"]), int(d["ros_domain_id"]),
                           str(d["rmw_implementation"]), str(d["policy_sha256"]).lower(), d.get("approval_record_sha256"))
        if rc.robot != "hsrb":
            raise JTC.Refused(f"base run config robot {rc.robot!r} != 'hsrb'")
        if not (1.0 <= rc.control_hz <= 60.0):
            raise JTC.Refused(f"base control_hz {rc.control_hz} outside [1, 60]")
        return rc


class BaseForeignCommandMonitor(JTC.ForeignCommandMonitor):
    """Every message on :data:`CMD_VEL_TOPIC` that this commander did not publish is foreign: the arm's rule
    (:class:`hsrb_jtc.ForeignCommandMonitor`), with a Twist signature ``(vx, vy, wz)`` rounded to 1e-9.

    Same limitation as the arm: a foreign message identical to one this commander published is not distinguishable
    from it. For the base the only likely such message is the zero twist, which is harmless."""

    @staticmethod
    def signature(msg) -> tuple:
        v = [float(x) for x in msg]
        if len(v) != 3:
            raise JTC.Refused("cmd_vel signature: need (vx, vy, wz)")
        return tuple(round(x, 9) for x in v)


class HsrbBaseCommander:
    """``step(action)`` -> the Twist that would be sent. ``publish`` exists only when execute was approved.

    Mirrors :class:`hsrb_jtc.HsrbArmCommander` for its safety checks (design review):
    * **robot identity**: :meth:`preflight` refuses unless the live ``/robot_description`` is an HSR-B
      (:func:`hsrb_jtc.check_robot_identity`), as the arm preflight does;
    * **foreign commands**: :meth:`preflight` listens for :data:`hsrb_jtc.FOREIGN_WINDOW_S` and refuses if anyone else
      published on :data:`CMD_VEL_TOPIC` in that window. Any foreign message after the preflight blocks every later
      step with the zero twist (logged). That is the same rule as the arm's ``foreign command on the arm topic during
      the run``.
    """

    def __init__(self, rc: BaseRunConfig, log: JTC.CommandLog, *, execute: bool = False,
                 approval_record_path: str | None = None, clock: Callable[[], float] = time.monotonic,
                 stale_s: float = safety.JOINT_STATES_STALE_S):
        if execute:
            JTC.verify_execute_approval(rc, approval_record_path)    # same rule as the arm (task id + policy sha)
        self.rc, self.log, self.execute, self.clock, self.stale_s = rc, log, execute, clock, stale_s
        self._publish = None
        self.runstop, self.bumper = JTC.RunstopMonitor(), JTC.BumperMonitor()
        self.foreign = BaseForeignCommandMonitor()
        self.state_t: float | None = None
        self.preflight_ok = False
        self.preflight_t: float | None = None
        self.log.write({"type": "meta", "module": "hsrlab.sim2real.hsrb_base", "execute": execute, "task_id": rc.task_id,
                        "topic": CMD_VEL_TOPIC, "trial_limits": safety.BASE_VELOCITY_LIMIT_TRIAL,
                        "task_scale": [TASK_MAX_LIN_VEL, TASK_MAX_LIN_VEL, TASK_MAX_ANG_VEL]})

    def attach_publisher(self, publish: Callable[[tuple], None]) -> None:
        if not self.execute:
            raise JTC.Refused("dry-run: no publisher may be attached")
        self._publish = publish

    def on_state(self, t: float) -> None:
        """Freshness of the base state (odometry / joint_states)."""
        self.state_t = t

    def preflight(self, environ: Mapping[str, str], urdf: str | None, window_start: float) -> list[str]:
        """All refusal reasons (empty = pass). Call after :data:`hsrb_jtc.FOREIGN_WINDOW_S` of listening, as for the arm."""
        reasons, _ = JTC.check_environment(environ, self.rc.ros_domain_id, self.rc.rmw_implementation)
        reasons += JTC.check_robot_identity(urdf)
        now = self.clock()
        if now - window_start < JTC.FOREIGN_WINDOW_S:
            reasons.append(f"foreign-command window {now - window_start:.2f} s < {JTC.FOREIGN_WINDOW_S} s")
        n_f = self.foreign.count_since(window_start)
        if n_f:
            reasons.append(f"{n_f} foreign message(s) on {CMD_VEL_TOPIC} in the window")
        for r in (self.runstop.blocking(), self.bumper.blocking(), safety.is_stale(now, self.state_t, self.stale_s)):
            if r:
                reasons.append(r)
        self.preflight_ok = not reasons
        self.preflight_t = now
        self.log.write({"type": "preflight", "t": now, "pass": self.preflight_ok, "refusals": reasons})
        return reasons

    def step(self, action: Sequence[float]) -> dict:
        now = self.clock()
        reasons = []
        a = [float(x) for x in action]
        if len(a) != 3 or not all(math.isfinite(x) for x in a):
            reasons.append("non-finite or wrong-width base action")
        if not self.preflight_ok:
            reasons.append("preflight not passed")
        for r in (self.runstop.blocking(), self.bumper.blocking(), safety.is_stale(now, self.state_t, self.stale_s)):
            if r:
                reasons.append(r)
        if self.preflight_t is not None and self.foreign.count_since(self.preflight_t):
            reasons.append("foreign command on the base topic during the run")
        if reasons:
            twist, kind, hits, req = tuple(safety.SAFE_STOP_BASE_VELOCITY), "safe_stop", [], None
        else:
            req = (max(-1.0, min(1.0, a[0])) * TASK_MAX_LIN_VEL, max(-1.0, min(1.0, a[1])) * TASK_MAX_LIN_VEL,
                   max(-1.0, min(1.0, a[2])) * TASK_MAX_ANG_VEL)
            twist = safety.clamp_base_velocity(*req)
            kind = "command"
            hits = [ax for ax, r_, t_ in zip(("vx", "vy", "wz"), req, twist) if abs(r_ - t_) > 1e-12]
        published = False
        if self.execute:
            if self._publish is None:
                raise JTC.Refused("execute without an attached publisher")
            self.foreign.mark_own(twist)
            self._publish(twist)
            published = True
        rec = {"type": "step", "t": now, "kind": kind, "reasons": reasons, "request": req, "twist": list(twist),
               "clamp_hits": hits, "published": published}
        self.log.write(rec)
        return rec


def wire_ros(cmd: HsrbBaseCommander, rclpy_mod, msgs, node_name: str = "hsrlab_hsrb_base"):
    """Subscriptions (runstop, bumpers, odometry, ``/robot_description``, and ``cmd_vel`` itself for the
    foreign-command monitor) and -- only if ``cmd.execute`` -- the cmd_vel publisher. Returns (node, pub, urdf_box);
    ``urdf_box["urdf"]`` holds the latest ``/robot_description`` for :meth:`HsrbBaseCommander.preflight`."""
    node = rclpy_mod.create_node(node_name)
    node.create_subscription(msgs.Bool, JTC.RUNSTOP_TOPIC, lambda m: cmd.runstop.on_runstop(bool(m.data)), 10)
    for topic in JTC.BUMPER_TOPICS:
        node.create_subscription(msgs.Bool, topic, lambda m, t=topic: cmd.bumper.on_bumper(t, bool(m.data)), 10)
    node.create_subscription(msgs.Odometry, ODOM_TOPIC, lambda m: cmd.on_state(cmd.clock()), 50)
    node.create_subscription(msgs.Twist, CMD_VEL_TOPIC,
                             lambda m: cmd.foreign.on_message((m.linear.x, m.linear.y, m.angular.z), cmd.clock()), 50)
    urdf_box = {"urdf": None}
    # A1 (design review): the vendor latches /robot_description (RELIABLE + TRANSIENT_LOCAL): a latched reader
    node.create_subscription(msgs.String, JTC.DESCRIPTION_TOPIC, lambda m: urdf_box.__setitem__("urdf", m.data),
                             getattr(msgs, "LATCHED_QOS", 1))
    pub = None
    if cmd.execute:
        pub = node.create_publisher(msgs.Twist, CMD_VEL_TOPIC, 10)

        def publish(tw):
            m = msgs.Twist()
            m.linear.x, m.linear.y, m.angular.z = (float(v) for v in tw)
            pub.publish(m)

        cmd.attach_publisher(publish)
    return node, pub, urdf_box
