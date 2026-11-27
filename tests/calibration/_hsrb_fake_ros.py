# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""A fake ``rclpy`` + message classes + a simulated HSR-B arm, for the commanded-session tests. Never touches a network.

Virtual time: :meth:`FakeROS.spin_once` advances the clock to the next due event (at most ``timeout``) and delivers:
- ``/joint_states`` at 100 Hz from :class:`plant.HardwarePlant` (arm, plus base wheel velocities);
- ``/runstop_button`` and both bumpers at 10 Hz;
- ``/robot_description`` once;
- ``/arm_trajectory_controller/controller_state`` at 50 Hz;
- scheduled test events.

A published ``JointTrajectory`` goes to the plant AND back to this node's own subscriptions on that topic, as DDS
delivers a node's own messages, so the commander's foreign-command monitor sees its own traffic.
"""

from __future__ import annotations

import importlib.util
import os
import types

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SESSION_DIR = os.path.join(REPO, "experiments", "real_sim", "2026-11-16-hsrb-reach-commanded")
ARM = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
WHEELS = ("base_l_drive_wheel_joint", "base_r_drive_wheel_joint", "base_roll_joint")


def load_plant():
    spec = importlib.util.spec_from_file_location("hsrlab_session_plant", os.path.join(SESSION_DIR, "plant.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def hsrb_urdf(limits):
    return "<robot name=\"hsrb\">" + "".join(
        f'<joint name="{j}" type="revolute"><limit lower="{lo}" upper="{hi}" velocity="1"/></joint>'
        for j, (lo, hi) in limits.items()) + "</robot>"


class Msgs:
    LATCHED_QOS = "LATCHED: RELIABLE + TRANSIENT_LOCAL, depth 1"
    """What the real runner passes for /robot_description (design review F1)."""

    class JointState(types.SimpleNamespace):
        pass

    class Bool(types.SimpleNamespace):
        pass

    class String(types.SimpleNamespace):
        pass

    class JointTrajectoryControllerState(types.SimpleNamespace):
        pass

    class Duration:
        def __init__(self, sec=0, nanosec=0):
            self.sec, self.nanosec = sec, nanosec

    class JointTrajectoryPoint:
        def __init__(self):
            self.positions = []
            self.time_from_start = None

    class JointTrajectory:
        def __init__(self):
            self.joint_names = []
            self.points = []


class FakePub:
    def __init__(self, ros, topic):
        self.ros, self.topic = ros, topic
        self.msgs: list = []

    def publish(self, m):
        self.ros.on_publish(self.topic, m)
        self.msgs.append(m)


class FakeNode:
    def __init__(self, ros, name):
        self.ros, self.name = ros, name
        self.subs: dict[str, list] = {}
        self.qos: dict[str, list] = {}
        self.pubs: list[FakePub] = []
        self.extra_publishers: list[str] = []          # tests inject a stray publisher here

    def create_subscription(self, typ, topic, cb, qos):
        self.subs.setdefault(topic, []).append(cb)
        self.qos.setdefault(topic, []).append(qos)

    def create_publisher(self, typ, topic, qos):
        p = FakePub(self.ros, topic)
        self.pubs.append(p)
        return p

    def get_name(self):
        return self.name

    def get_namespace(self):
        return "/"

    def get_publisher_names_and_types_by_node(self, name, ns):
        return [(p.topic, ["x"]) for p in self.pubs] + [("/parameter_events", ["rcl_interfaces/msg/ParameterEvent"])] \
            + [(t, ["x"]) for t in self.extra_publishers]


class FakeROS:
    """``rclpy_mod`` for ``JTC.wire_ros`` / ``LiveTrial``; also the clock and ``spin_once``."""

    def __init__(self, q0, limits, *, plant_kw=None, t0=100.0, freeze_arm=False):
        P = load_plant()
        self.plant = P.HardwarePlant(q0, **(plant_kw or {}))
        self.t = float(t0)
        self.t_plant0 = float(t0)
        self.node: FakeNode | None = None
        self.urdf = hsrb_urdf(limits)
        self.runstop = False
        self.bumper = {"/base_f_bumper_sensor": False, "/base_b_bumper_sensor": False}
        self.js_on = True
        self.freeze_arm = freeze_arm
        self.base_vel = {w: 0.0 for w in WHEELS}
        self.arm_offset = [0.0] * 5                 # tests push the measured pose
        self.events: list[tuple[float, callable]] = []
        self.next = {"js": self.t, "slow": self.t, "cs": self.t}
        self.desc_sent = False
        self.published: list[dict] = []

    # rclpy surface
    def create_node(self, name):
        self.node = FakeNode(self, name)
        return self.node

    def clock(self):
        return self.t

    def at(self, t_rel, fn):
        """Schedule ``fn()`` at ``t0 + t_rel``."""
        self.events.append((self.t_plant0 + t_rel, fn))
        self.events.sort(key=lambda e: e[0])

    def _deliver(self, topic, msg, latched_only=False):
        if not self.node:
            return
        for cb, qos in zip(self.node.subs.get(topic, []), self.node.qos.get(topic, [])):
            if latched_only and qos != Msgs.LATCHED_QOS:
                continue                       # a VOLATILE reader never receives a message latched before it existed
            cb(msg)

    def measured(self):
        return [q + o for q, o in zip(self.plant.q, self.arm_offset)]

    def spin_once(self, timeout):
        due = [self.t + max(timeout, 1e-4), self.next["js"], self.next["slow"], self.next["cs"]]
        if self.events:
            due.append(self.events[0][0])
        t_new = max(self.t, min(due))
        if not self.freeze_arm:
            self.plant.advance(t_new - self.t_plant0)
        self.t = t_new
        while self.events and self.events[0][0] <= self.t + 1e-12:
            _, fn = self.events.pop(0)
            fn()
        if not self.desc_sent:
            # the vendor's /whole_body/robot_state_publisher: RELIABLE + TRANSIENT_LOCAL, published once (latched)
            self._deliver("/robot_description", Msgs.String(data=self.urdf), latched_only=True)
            self.desc_sent = True
        if self.t >= self.next["js"] - 1e-12:
            if self.js_on:
                names = list(ARM) + list(WHEELS)
                pos = self.measured() + [0.0] * 3
                vel = [0.0] * 5 + [self.base_vel[w] for w in WHEELS]
                self._deliver("/joint_states", Msgs.JointState(name=names, position=pos, velocity=vel, effort=[]))
            self.next["js"] = round(self.next["js"] + 0.01, 9)
        if self.t >= self.next["slow"] - 1e-12:
            self._deliver("/runstop_button", Msgs.Bool(data=self.runstop))
            for k, v in self.bumper.items():
                self._deliver(k, Msgs.Bool(data=v))
            self.next["slow"] = round(self.next["slow"] + 0.1, 9)
        if self.t >= self.next["cs"] - 1e-12:
            self._deliver("/arm_trajectory_controller/controller_state", Msgs.JointTrajectoryControllerState())
            self.next["cs"] = round(self.next["cs"] + 0.02, 9)

    def on_publish(self, topic, m):
        if topic == "/arm_trajectory_controller/joint_trajectory":
            p = m.points[0]
            tfs = p.time_from_start.sec + p.time_from_start.nanosec * 1e-9
            self.plant.publish(self.t - self.t_plant0, list(p.positions), tfs)
            self.published.append({"t": self.t, "positions": list(p.positions), "tfs": tfs,
                                   "joint_names": list(m.joint_names)})
        self._deliver(topic, m)                      # loopback, as DDS delivers a node's own messages

    def foreign_trajectory(self, positions):
        """A JointTrajectory from someone else (another node)."""
        m = Msgs.JointTrajectory()
        m.joint_names = list(ARM)
        pt = Msgs.JointTrajectoryPoint()
        pt.positions = list(positions)
        pt.time_from_start = Msgs.Duration(sec=1, nanosec=0)
        m.points.append(pt)
        self._deliver("/arm_trajectory_controller/joint_trajectory", m)


# ---------------------------------------------------------------------------------------------------------------
# A fake rclpy + message packages for the m-scripts (m23), with a fake clock patched into the script's ``time``.
# ---------------------------------------------------------------------------------------------------------------


class FakeTime:
    def __init__(self, t0=1000.0):
        self.t = float(t0)

    def monotonic(self):
        return self.t

    def time(self):
        return self.t + 1.7e9

    def strftime(self, fmt, *a):
        import time as _t
        return _t.strftime(fmt, *a)

    def sleep(self, dt):
        self.t += dt


class MScriptROS:
    """Drives one m-script ``run()``: joint_states at 100 Hz from :class:`plant.HardwarePlant`, runstop and bumpers at
    10 Hz, ``/robot_description`` latched. ``events`` = [(t_rel, fn)] fired by ``spin_once``."""

    def __init__(self, q0, limits):
        P = load_plant()
        self.plant = P.HardwarePlant(q0)
        self.clock = FakeTime()
        self.t0 = self.clock.t
        self.urdf = hsrb_urdf(limits)
        self.runstop = False
        self.bumper = {"/base_f_bumper_sensor": False, "/base_b_bumper_sensor": False}
        self.js_on = True
        self.events: list = []
        self.subs: dict = {}
        self.pubs: list = []
        self.published: list = []
        self.next_js = self.t0
        self.next_slow = self.t0
        self.desc_sent = False

    def at(self, t_rel, fn):
        self.events.append((self.t0 + t_rel, fn))
        self.events.sort(key=lambda e: e[0])

    # --- the fake packages -------------------------------------------------------------------------------------
    def modules(self):
        ros = self

        class Node:
            def create_subscription(self, typ, topic, cb, qos):
                ros.subs.setdefault(topic, []).append(cb)

            def create_publisher(self, typ, topic, qos):
                p = FakePub(ros, topic)
                ros.pubs.append(p)
                return p

            def create_client(self, typ, name):
                return types.SimpleNamespace(wait_for_service=lambda timeout_sec=0: True,
                                             call_async=lambda req: types.SimpleNamespace(result=lambda: types.SimpleNamespace(
                                                 controller=[types.SimpleNamespace(name="arm_trajectory_controller",
                                                                                   state="active", type="jtc",
                                                                                   claimed_interfaces=[])])))

            def count_publishers(self, topic):
                return 3

            def get_topic_names_and_types(self):
                return [("/joint_states", ["sensor_msgs/msg/JointState"])]

            def destroy_node(self):
                pass

        node = Node()
        rclpy = types.ModuleType("rclpy")
        rclpy.init = lambda *a, **k: None
        rclpy.create_node = lambda name: node
        rclpy.spin_once = lambda n, timeout_sec=0.0: ros.spin_once(timeout_sec)
        rclpy.spin_until_future_complete = lambda n, fut, timeout_sec=0.0: None
        rclpy.ok = lambda: True
        rclpy.shutdown = lambda: None
        qos = types.ModuleType("rclpy.qos")
        qos.QoSProfile = lambda **k: k
        qos.DurabilityPolicy = types.SimpleNamespace(TRANSIENT_LOCAL=1)
        qos.ReliabilityPolicy = types.SimpleNamespace(RELIABLE=1)
        rclpy.qos = qos

        def pkg(name, **attrs):
            m = types.ModuleType(name)
            for k, v in attrs.items():
                setattr(m, k, v)
            return m

        mods = {"rclpy": rclpy, "rclpy.qos": qos,
                "builtin_interfaces": pkg("builtin_interfaces"),
                "builtin_interfaces.msg": pkg("builtin_interfaces.msg", Duration=Msgs.Duration),
                "sensor_msgs": pkg("sensor_msgs"), "sensor_msgs.msg": pkg("sensor_msgs.msg", JointState=Msgs.JointState),
                "std_msgs": pkg("std_msgs"), "std_msgs.msg": pkg("std_msgs.msg", Bool=Msgs.Bool, String=Msgs.String),
                "trajectory_msgs": pkg("trajectory_msgs"),
                "trajectory_msgs.msg": pkg("trajectory_msgs.msg", JointTrajectory=Msgs.JointTrajectory,
                                           JointTrajectoryPoint=Msgs.JointTrajectoryPoint),
                "diagnostic_msgs": pkg("diagnostic_msgs"),
                "diagnostic_msgs.msg": pkg("diagnostic_msgs.msg", DiagnosticStatus=types.SimpleNamespace),
                "controller_manager_msgs": pkg("controller_manager_msgs"),
                "controller_manager_msgs.srv": pkg("controller_manager_msgs.srv", ListControllers=types.SimpleNamespace(
                    Request=lambda: None)),
                "control_msgs": pkg("control_msgs"),
                "control_msgs.msg": pkg("control_msgs.msg", JointTrajectoryControllerState=types.SimpleNamespace)}
        return mods

    # --- simulation --------------------------------------------------------------------------------------------
    def _deliver(self, topic, msg):
        for cb in self.subs.get(topic, []):
            cb(msg)

    def spin_once(self, timeout):
        t_new = min(self.clock.t + max(timeout, 1e-4), self.next_js, self.next_slow,
                    self.events[0][0] if self.events else float("inf"))
        t_new = max(t_new, self.clock.t)
        self.plant.advance(t_new - self.t0)
        self.clock.t = t_new
        while self.events and self.events[0][0] <= self.clock.t + 1e-12:
            _, fn = self.events.pop(0)
            fn()
        if not self.desc_sent and "/robot_description" in self.subs:
            self._deliver("/robot_description", Msgs.String(data=self.urdf))
            self.desc_sent = True
        if self.clock.t >= self.next_js - 1e-12:
            if self.js_on:
                stamp = types.SimpleNamespace(sec=int(self.clock.t), nanosec=0)
                self._deliver("/joint_states", Msgs.JointState(
                    name=list(ARM), position=list(self.plant.q), velocity=[0.0] * 5, effort=[0.0] * 5,
                    header=types.SimpleNamespace(stamp=stamp)))
            self.next_js = round(self.next_js + 0.01, 9)
        if self.clock.t >= self.next_slow - 1e-12:
            self._deliver("/runstop_button", Msgs.Bool(data=self.runstop))
            for k, v in self.bumper.items():
                self._deliver(k, Msgs.Bool(data=v))
            self.next_slow = round(self.next_slow + 0.1, 9)

    def on_publish(self, topic, m):
        if topic == "/arm_trajectory_controller/joint_trajectory":
            idx = {n: i for i, n in enumerate(m.joint_names)}          # the script's joint order, mapped by name
            pts = [(p.time_from_start.sec + p.time_from_start.nanosec * 1e-9,
                    [float(p.positions[idx[j]]) for j in ARM]) for p in m.points]
            for i in range(5):
                self.plant.msgs[i].append((self.clock.t - self.t0, [(tfs, q[i], None) for tfs, q in pts]))
            self.published.append({"t": self.clock.t, "n_points": len(pts), "tfs0": pts[0][0],
                                   "positions": pts[-1][1]})
        self._deliver(topic, m)
