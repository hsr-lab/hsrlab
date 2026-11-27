# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-B arm command adapter over ``/arm_trajectory_controller/joint_trajectory`` (deployment increment 1).

**STATUS: SOFTWARE ONLY. Never run against the robot.** Increment 1 of the HSR-B deployment software
(Maintainer review; audit design review). Tested only with fake topics and a fake ``rclpy``.
Running it on the HSR-B -- even in dry-run, which subscribes to the robot's topics -- requires the robot owner's approval
(internal note hsrb_deployment_preflight).

Why a new module. :mod:`hsrlab.sim2real.hardware_bridge` targets the HSR-C and a forward position controller that
does not exist. Every HSR-B command path that has worked on the robot is the vendor ``arm_trajectory_controller``
(joint_trajectory_controller 2.52.1, position-only, open loop, 100 Hz), driven by single-point
``JointTrajectory`` messages (``scripts/hardware/m17_arm_joint_response.py`` .. ``m20``, ``m21_tick_logger.py``).
``hardware_bridge.py`` is NOT changed.

What a command goes through, in this order (:meth:`HsrbArmCommander.step`):

1. **refusal of non-finite requests** (NaN / inf): the step becomes a safe stop;
2. **blocking conditions** -> safe stop = ONE single-point message holding the LAST MEASURED position
   (``time_from_start`` :data:`SAFE_STOP_TFS_S`, as m17's abort hold). The conditions are:
   - preflight not passed;
   - runstop pressed, or unknown, latched once seen pressed;
   - joint_states stale (:func:`hsrlab.sim2real.safety.is_stale`);
   - a foreign command seen on the arm topic;
3. **per-step rate limit** relative to the previous commanded target: |Δq| ≤ f · v_op · dt with
   f = (N − 1) / N, N = 100 / control_hz. The JTC restarts from its current reference at the pickup tick, so a
   streamed target reaches ≈ N/(N−1) × the command speed (E3 RESULTS, c473702: 1.25 × at 20 Hz; 2.86 × at 60 Hz).
   f is that inverse;
4. **emulated-reference guard (T1)**: the validated JTC 2.52.1 emulator (:mod:`hsrlab.calibration.arm.jtc`,
   ≤ 5.2e-5 mm against the real HSR-B controller at every tick, a7da00a) predicts the per-tick reference for the
   candidate message at :data:`T1_PHASES_S` tick phases. If any predicted |v| exceeds :data:`T1_RATIO` × v_op, the step
   is scaled toward the previous target until it passes;
5. **clamp LAST** into :data:`hsrlab.sim2real.safety.HSRB_COMMAND_LIMITS` (arm_roll narrowed to the intersection with the
   vendor manual range, decision R9); every clamp hit is logged (``clamp_hits``).

The base is held: no base command exists in this module.

**Dry-run is the default.** With ``execute=False`` no publisher is created and every would-be message is written to
a JSONL log (closed with a sha256 sidecar). ``execute=True`` requires BOTH the explicit flag and an approval record
whose sha256 is pinned in the run config (:func:`verify_execute_approval`). Increment 1 never exercises it.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

try:
    from . import safety
except ImportError:  # imported as a top-level module (tests outside the package; the robot has no Isaac Lab)
    import safety  # type: ignore[no-redef]

# ---------------------------------------------------------------------------------------------------------------
# Constants (each with its committed source)
# ---------------------------------------------------------------------------------------------------------------

ARM_JOINTS: tuple[str, ...] = safety.ARM_CHAIN_JOINTS
"""Command order = the order of every HSR-B calibration script and of the JTC's own ``joints`` list
(``hsrb_bringup/config/controllers.yaml`` sha256 00ed80de…, read 2026-11-12, recorded in
internal study 2026-11-12-arm-lift-reference-logging, 63462a6)."""

TRAJ_TOPIC = "/arm_trajectory_controller/joint_trajectory"
STATE_TOPIC = "/joint_states"
RUNSTOP_TOPIC = "/runstop_button"
DESCRIPTION_TOPIC = "/robot_description"
BUMPER_TOPICS = ("/base_f_bumper_sensor", "/base_b_bumper_sensor")
"""``std_msgs/Bool`` front / rear base bumpers (increment 2). Source: the vendor ROS 2 developer manual, summarised in
``HSR ROS 2 documentation (members-only)`` (topic table; members-only). Bumper contact stops
all joints but leaves the servos ON (``HSR hardware user manual (members-only)`` §8), so the adapter
must not resume on its own. NOT yet verified to publish on this unit (preflight R7)."""
"""Topics as used by m17 (420e5db) on the HSR-B. ``/runstop_button`` is ``std_msgs/Bool``, true = pressed
(`the lab hardware record`, e51d629)."""

CONTROLLER_RATE_HZ = 100.0
"""controller_manager ``update_rate`` 100 on the HSR-B (read 2026-11-12; 0 missing ticks over 6000 at 100.0 Hz,
internal study 2026-11-12-arm-lift-reference-logging, a7da00a)."""

EXPECTED_ROS_DOMAIN_ID = 1
"""HSR-B ROS 2 domain: ``ROS_DOMAIN_ID=01`` from the vendor ``/etc/opt/tmc/robot/ros2_setup.sh``
(internal file run_on_robot.sh (not released):61-64``, 3ae82a2)."""

ACCEPTED_RMW = ("rmw_cyclonedds_cpp",)
"""The HSR-B stack uses CycloneDDS (``CYCLONEDDS_URI=/etc/opt/tmc/robot/cyclonedds_profile.xml``, m17 420e5db).
Whether ``RMW_IMPLEMENTATION`` is set explicitly in the robot container has NOT been recorded; an unset value is
reported (``rmw_unverified``), a different value refuses."""

FOREIGN_WINDOW_S = 3.0
"""Silence required on the arm command topic before any command (m17 pre-flight, 3ae82a2: vendor nodes hold idle
publishers, so a publisher count of 0 is impossible on the HSR-B; a MESSAGE in the window refuses)."""

SAFE_STOP_TFS_S = 0.3
"""Hold duration of the safe-stop point (m17 ``hold_here``, 420e5db)."""

T1_RATIO = 1.001
"""Per-tick reference speed bound / v_op: the frozen E3F-7 / T1 threshold (E3 PLAN §6, 1bfb086)."""

T1_PHASES_S: tuple[float, ...] = tuple(k * 0.001 for k in range(10))
"""Controller tick phases (s) swept by the emulated-reference guard. A uniform publish-to-pickup latency is a phase
shift; the measured latency is 0-12.4 ms and NOT constant (a7da00a), so the guard is a prediction, not a bound."""

GUARD_WINDOW_S = 0.5
"""History window of the emulated-reference guard (see :meth:`HsrbArmCommander._predicted_ratio`)."""

MIN_CONTROL_HZ, MAX_CONTROL_HZ = 1.0, 50.0
"""Accepted command rates. Above 50 Hz a message can be superseded before any tick picks it up (N < 2)."""


# ---------------------------------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------------------------------


class Refused(RuntimeError):
    """A check refused. Nothing may be published after this is raised."""


# ---------------------------------------------------------------------------------------------------------------
# Environment and robot identity
# ---------------------------------------------------------------------------------------------------------------


def parse_urdf_limits(urdf: str) -> dict[str, tuple[float, float]]:
    """Joint position limits from a URDF string (the same parser as m17's ``parse_limits``)."""
    out: dict[str, tuple[float, float]] = {}
    for m in re.finditer(r'<joint[^>]*name="([^"]+)"[^>]*>(.*?)</joint>', urdf, re.S):
        name, body = m.group(1), m.group(2)
        lim = re.search(r'<limit[^>]*lower="([-0-9.eE]+)"[^>]*upper="([-0-9.eE]+)"', body)
        if lim:
            out[name] = (float(lim.group(1)), float(lim.group(2)))
            continue
        lim = re.search(r'<limit[^>]*upper="([-0-9.eE]+)"[^>]*lower="([-0-9.eE]+)"', body)
        if lim:
            out[name] = (float(lim.group(2)), float(lim.group(1)))
    return out


def check_robot_identity(urdf: str | None, tol: float = 1e-6) -> list[str]:
    """Refusal reasons unless the live ``/robot_description`` is an HSR-B.

    Identity by the arm limits, which separate the two robots unambiguously: HSR-C narrows ``arm_roll`` to
    [-1.92, 3.67] and ``wrist_flex`` to [-1.75, 1.22] (``safety.HSR_C_JOINT_LIMITS``). Every arm-chain joint must
    equal :data:`safety.HSRB_JOINT_LIMITS` to ``tol``.
    """
    if not urdf:
        return ["robot identity: no /robot_description received"]
    lim = parse_urdf_limits(urdf)
    out = []
    for j, (lo, hi) in safety.HSRB_JOINT_LIMITS.items():
        if j not in lim:
            out.append(f"robot identity: {j} has no limit in /robot_description")
        elif abs(lim[j][0] - lo) > tol or abs(lim[j][1] - hi) > tol:
            hsrc = safety.HSR_C_JOINT_LIMITS.get(j)
            tag = " (these are HSR-C's limits)" if hsrc and abs(lim[j][0] - hsrc[0]) <= tol and abs(lim[j][1] - hsrc[1]) <= tol else ""
            out.append(f"robot identity: {j} limits {lim[j]} != HSR-B {(lo, hi)}{tag}")
    return out


def check_environment(environ: Mapping[str, str], ros_domain_id: int = EXPECTED_ROS_DOMAIN_ID,
                      rmw_implementation: str = ACCEPTED_RMW[0]) -> tuple[list[str], list[str]]:
    """(refusals, notes) for the ROS environment; nothing is contacted.

    R8 (increment 3): the expected domain and RMW come from the RUN CONFIG; the domain is chosen per installation
    (``HSR ROS 2 documentation (members-only)`` §3.4) and the vendor setup sets RMW explicitly (§3.5, §6), so
    an unset ``RMW_IMPLEMENTATION`` now refuses as well."""
    refuse, notes = [], []
    if rmw_implementation not in ACCEPTED_RMW:
        refuse.append(f"run config rmw_implementation {rmw_implementation!r} not in {ACCEPTED_RMW}")
    dom = environ.get("ROS_DOMAIN_ID")
    try:
        if dom is None or int(dom) != int(ros_domain_id):
            refuse.append(f"ROS_DOMAIN_ID={dom!r}, the run config expects {ros_domain_id} (source the vendor ros2_setup.sh)")
    except ValueError:
        refuse.append(f"ROS_DOMAIN_ID={dom!r} is not an integer")
    if not environ.get("CYCLONEDDS_URI", "").strip():
        refuse.append("CYCLONEDDS_URI is not set (DDS discovery fails silently without it)")
    rmw = environ.get("RMW_IMPLEMENTATION")
    if rmw != rmw_implementation:
        refuse.append(f"RMW_IMPLEMENTATION={rmw!r}, the run config expects {rmw_implementation!r}")
    return refuse, notes


# ---------------------------------------------------------------------------------------------------------------
# Run config, checkpoint identity, execute approval
# ---------------------------------------------------------------------------------------------------------------


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class RunConfig:
    """A pinned deployment run. Every field is required; there are no defaults to fall back on."""

    task_id: str
    robot: str
    policy_path: str
    policy_sha256: str
    compatibility_report_path: str
    compatibility_report_sha256: str
    joint_order: tuple[str, ...]
    action_dim: int
    control_hz: float
    ros_domain_id: int
    rmw_implementation: str
    approval_record_sha256: str | None = None

    @staticmethod
    def load(path: str) -> RunConfig:
        d = json.load(open(path))
        need = ("task_id", "robot", "policy_path", "policy_sha256", "compatibility_report_path",
                "compatibility_report_sha256", "joint_order", "action_dim", "control_hz", "ros_domain_id",
                "rmw_implementation")
        missing = [k for k in need if k not in d]
        if missing:
            raise Refused(f"run config {path}: missing {missing}")
        base = os.path.dirname(os.path.abspath(path))

        def rel(p):
            return p if os.path.isabs(p) else os.path.join(base, p)

        return RunConfig(task_id=d["task_id"], robot=d["robot"], policy_path=rel(d["policy_path"]),
                         policy_sha256=d["policy_sha256"].lower(), compatibility_report_path=rel(d["compatibility_report_path"]),
                         compatibility_report_sha256=d["compatibility_report_sha256"].lower(),
                         joint_order=tuple(d["joint_order"]), action_dim=int(d["action_dim"]),
                         control_hz=float(d["control_hz"]), ros_domain_id=int(d["ros_domain_id"]),
                         rmw_implementation=str(d["rmw_implementation"]),
                         approval_record_sha256=(d.get("approval_record_sha256") or None))


def verify_run_config(rc: RunConfig) -> None:
    """Refuse unless the policy file and its compatibility report are exactly the pinned ones and match this adapter.

    The compatibility report is the saved output of ``scripts/check_policy_compatibility.py`` (363b754) for the
    checkpoint against its evaluation task. That tool needs Isaac Lab, so it cannot run on the robot; its report is
    produced offline and PINNED here by sha256. It must contain a ``RESULT CLASS`` line and must not be INCOMPATIBLE.
    """
    if rc.robot != "hsrb":
        raise Refused(f"run config robot {rc.robot!r} != 'hsrb'")
    if tuple(rc.joint_order) != ARM_JOINTS:
        raise Refused(f"run config joint_order {rc.joint_order} != {ARM_JOINTS}")
    if rc.action_dim != len(ARM_JOINTS):
        raise Refused(f"run config action_dim {rc.action_dim} != {len(ARM_JOINTS)} (increment 1: arm chain only)")
    if not (MIN_CONTROL_HZ <= rc.control_hz <= MAX_CONTROL_HZ):
        raise Refused(f"control_hz {rc.control_hz} outside [{MIN_CONTROL_HZ}, {MAX_CONTROL_HZ}]")
    for label, p, want in (("policy", rc.policy_path, rc.policy_sha256),
                           ("compatibility report", rc.compatibility_report_path, rc.compatibility_report_sha256)):
        if not re.fullmatch(r"[0-9a-f]{64}", want or ""):
            raise Refused(f"{label}: pinned sha256 {want!r} is not a sha256")
        if not os.path.isfile(p):
            raise Refused(f"{label}: {p} does not exist")
        got = file_sha256(p)
        if got != want:
            raise Refused(f"{label}: sha256 {got} != pinned {want}")
    text = open(rc.compatibility_report_path, encoding="utf-8", errors="replace").read()
    if "RESULT CLASS" not in text:
        raise Refused("compatibility report has no RESULT CLASS line (not a check_policy_compatibility.py output)")
    if "INCOMPATIBLE" in text:
        raise Refused("compatibility report says INCOMPATIBLE")
    if rc.task_id not in text:
        raise Refused(f"compatibility report does not name the task {rc.task_id!r}")


def load_policy_verified(rc: RunConfig, loader: Callable[[str], object] | None = None):
    """Verify the run config, THEN load the policy (TorchScript by default). Nothing is loaded on any refusal."""
    verify_run_config(rc)
    if loader is None:
        import torch  # noqa: PLC0415 - only on the deployment machine

        def loader(p):
            return torch.jit.load(p, map_location="cpu")
    return loader(rc.policy_path)


def verify_execute_approval(rc: RunConfig, approval_record_path: str | None) -> None:
    """``execute=True`` gate: an existing approval record whose sha256 is pinned in the run config and that names the
    task id and the policy sha256. Anything else refuses."""
    if not approval_record_path:
        raise Refused("execute requested without an approval record")
    if not rc.approval_record_sha256:
        raise Refused("execute requested but the run config pins no approval_record_sha256")
    if not os.path.isfile(approval_record_path):
        raise Refused(f"approval record {approval_record_path} does not exist")
    got = file_sha256(approval_record_path)
    if got != rc.approval_record_sha256.lower():
        raise Refused(f"approval record sha256 {got} != pinned {rc.approval_record_sha256}")
    text = open(approval_record_path, encoding="utf-8", errors="replace").read()
    for needle in (rc.task_id, rc.policy_sha256):
        if needle not in text:
            raise Refused(f"approval record does not name {needle!r}")


# ---------------------------------------------------------------------------------------------------------------
# Monitors (fed by the ROS glue or by tests)
# ---------------------------------------------------------------------------------------------------------------


class RunstopMonitor:
    """Blocks unless runstop is known and released. Latched: once seen pressed it blocks until a new run."""

    def __init__(self):
        self.value: bool | None = None
        self.latched = False

    def on_runstop(self, pressed: bool) -> None:
        self.value = bool(pressed)
        if self.value:
            self.latched = True

    def blocking(self) -> str | None:
        if self.value is None:
            return "runstop state unknown (no /runstop_button message)"
        if self.value:
            return "runstop pressed"
        if self.latched:
            return "runstop was pressed during this run (latched)"
        return None


class BumperMonitor:
    """Blocks on any front/rear bumper contact; latched for the rest of the run. An absent topic does not block
    (publication on this unit is unverified, R7); only a True reading does."""

    def __init__(self):
        self.latched: str | None = None

    def on_bumper(self, which: str, contact: bool) -> None:
        if contact and self.latched is None:
            self.latched = which

    def blocking(self) -> str | None:
        return None if self.latched is None else f"bumper contact ({self.latched}) during this run (latched)"


class ForeignCommandMonitor:
    """Every message on the arm command topic that this adapter did not publish is foreign (m17's rule)."""

    def __init__(self):
        self.own: set[tuple] = set()
        self.foreign: list[float] = []

    @staticmethod
    def signature(msg: Mapping) -> tuple:
        pts = msg["points"]
        return (tuple(msg["joint_names"]), len(pts), tuple(round(float(x), 9) for x in pts[-1]["positions"]),
                round(float(pts[-1]["time_from_start"]), 9))

    def mark_own(self, msg: Mapping) -> None:
        self.own.add(self.signature(msg))

    def on_message(self, msg: Mapping, t: float) -> None:
        if self.signature(msg) not in self.own:
            self.foreign.append(t)

    def count_since(self, t0: float) -> int:
        return sum(1 for t in self.foreign if t >= t0)


class StateMonitor:
    """Last measured arm position and its receive time (monotonic)."""

    def __init__(self):
        self.q: tuple[float, ...] | None = None
        self.t: float | None = None

    def on_joint_states(self, names: Sequence[str], positions: Sequence[float], t: float) -> None:
        idx = {n: i for i, n in enumerate(names)}
        if not all(j in idx and idx[j] < len(positions) for j in ARM_JOINTS):
            return
        q = tuple(float(positions[idx[j]]) for j in ARM_JOINTS)
        if all(math.isfinite(x) for x in q):
            self.q, self.t = q, t


# ---------------------------------------------------------------------------------------------------------------
# Logging (dry-run)
# ---------------------------------------------------------------------------------------------------------------


class CommandLog:
    """JSONL log of every step (would-be messages included); :meth:`close` writes ``<path>.sha256``."""

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._fh = open(path, "w")

    def write(self, rec: Mapping) -> None:
        self._fh.write(json.dumps(rec, sort_keys=True) + "\n")
        self._fh.flush()

    def close(self) -> str:
        self._fh.close()
        sha = file_sha256(self.path)
        with open(self.path + ".sha256", "w") as fh:
            fh.write(f"{sha}  {os.path.basename(self.path)}\n")
        return sha


# ---------------------------------------------------------------------------------------------------------------
# The commander
# ---------------------------------------------------------------------------------------------------------------


_JTC = None


def _jtc():
    """The validated JTC 2.52.1 emulator, ``source/hsrlab/hsrlab/calibration/arm/jtc.py`` (sha256 2d7c6ecc…), loaded by
    path so that neither the ``hsrlab`` package (Isaac Lab) nor an install is needed on the robot."""
    global _JTC
    if _JTC is None:
        import importlib.util  # noqa: PLC0415

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "calibration", "arm", "jtc.py")
        spec = importlib.util.spec_from_file_location("hsrlab_jtc_emulator", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _JTC = mod
    return _JTC


def make_message(q: Sequence[float], tfs: float) -> dict:
    return {"joint_names": list(ARM_JOINTS), "points": [{"positions": [float(x) for x in q], "time_from_start": float(tfs)}]}


@dataclass
class StepResult:
    kind: str                       # "command" | "safe_stop" | "none"
    message: dict | None
    reasons: list[str] = field(default_factory=list)
    published: bool = False
    clamp_hits: list[str] = field(default_factory=list)


class HsrbArmCommander:
    """The safety core. ``publish`` is called only when ``execute`` was approved; it is never created otherwise."""

    def __init__(self, rc: RunConfig, log: CommandLog, *, execute: bool = False, approval_record_path: str | None = None,
                 publish: Callable[[dict], None] | None = None, clock: Callable[[], float] = time.monotonic):
        verify_run_config(rc)
        if execute:
            verify_execute_approval(rc, approval_record_path)
        elif publish is not None:
            raise Refused("a publisher was supplied in dry-run; dry-run must not hold one")
        self.rc, self.log, self.execute, self._publish, self.clock = rc, log, execute, publish, clock
        self.dt = 1.0 / rc.control_hz
        n = CONTROLLER_RATE_HZ / rc.control_hz
        self.step_fraction = (n - 1.0) / n
        self.runstop, self.foreign, self.state = RunstopMonitor(), ForeignCommandMonitor(), StateMonitor()
        self.bumper = BumperMonitor()
        self.preflight_ok = False
        self.preflight_t: float | None = None
        self.target: tuple[float, ...] | None = None
        self._history: list[tuple[float, tuple[float, ...]]] = []   # (t_pub, target) of everything sent
        self._t0: float | None = None
        self._q_init: tuple[float, ...] | None = None
        self.log.write({"type": "meta", "module": "hsrlab.sim2real.hsrb_jtc", "execute": execute, "task_id": rc.task_id,
                        "policy_sha256": rc.policy_sha256, "control_hz": rc.control_hz, "step_fraction": self.step_fraction,
                        "limits": safety.HSRB_COMMAND_LIMITS, "speeds": safety.HSRB_OPERATIONAL_SPEEDS,
                        "ros_domain_id": rc.ros_domain_id, "rmw_implementation": rc.rmw_implementation})

    # -- preflight ------------------------------------------------------------------------------------------------
    def preflight(self, environ: Mapping[str, str], urdf: str | None, window_start: float) -> list[str]:
        """All refusal reasons (empty = pass). Call after :data:`FOREIGN_WINDOW_S` of listening."""
        now = self.clock()
        reasons, notes = check_environment(environ, self.rc.ros_domain_id, self.rc.rmw_implementation)
        reasons += check_robot_identity(urdf)
        if self.state.q is not None:
            for j, x in zip(ARM_JOINTS, self.state.q):
                lo, hi = safety.HSRB_COMMAND_LIMITS[j]
                if not (lo <= x <= hi):
                    reasons.append(f"start pose {j} {x:+.4f} outside the command limits [{lo}, {hi}] (R9): the first "
                                   "clamp would jump the target")
        if now - window_start < FOREIGN_WINDOW_S:
            reasons.append(f"foreign-command window {now - window_start:.2f} s < {FOREIGN_WINDOW_S} s")
        n_f = self.foreign.count_since(window_start)
        if n_f:
            reasons.append(f"{n_f} foreign message(s) on {TRAJ_TOPIC} in the window")
        for r in (self.runstop.blocking(), self.bumper.blocking(), safety.is_stale(now, self.state.t)):
            if r:
                reasons.append(r)
        self.preflight_ok = not reasons
        self.preflight_t = now
        if self.preflight_ok:
            self.target = self.state.q
            self._q_init = self.state.q
            self._t0 = now
        self.log.write({"type": "preflight", "t": now, "pass": self.preflight_ok, "refusals": reasons, "notes": notes})
        return reasons

    # -- blocking ---------------------------------------------------------------------------------------------------
    def blocking(self, now: float) -> list[str]:
        out = []
        if not self.preflight_ok:
            out.append("preflight not passed")
        for r in (self.runstop.blocking(), self.bumper.blocking(), safety.is_stale(now, self.state.t)):
            if r:
                out.append(r)
        if self.preflight_t is not None and self.foreign.count_since(self.preflight_t):
            out.append("foreign command on the arm topic during the run")
        return out

    # -- emulated reference guard -------------------------------------------------------------------------------
    def _predicted_ratio(self, candidate: tuple[float, ...], now: float) -> float:
        """Max over joints and tick phases of the emulated per-tick |reference velocity| / v_op, at ticks >= now.

        Emulated over the last :data:`GUARD_WINDOW_S` of sent targets, starting from the last target before that
        window (or the preflight position) at rest. That start error decays by (N-1)/N per streamed message, so
        after a 0.5 s window it is below 1e-4 of a step at 20 Hz.
        """
        J = _jtc()
        older = [q for t, q in self._history if now - t > GUARD_WINDOW_S]
        q0 = older[-1] if older else self._q_init
        hist = [(t - self._t0, q) for t, q in self._history if now - t <= GUARD_WINDOW_S] + [(now - self._t0, candidate)]
        t_start = hist[0][0] - 2.0 / CONTROLLER_RATE_HZ
        tc = now - self._t0
        t_end = tc + self.dt + 0.05
        worst = 0.0
        for i, j in enumerate(ARM_JOINTS):
            v_op = safety.HSRB_OPERATIONAL_SPEEDS[j]
            msgs = [(tp, [(self.dt, q[i], None)]) for tp, q in hist]
            for ph in T1_PHASES_S:
                ticks = J.ideal_ticks(t_end, t_start=t_start, phase=ph)
                _, vs = J.reference(msgs, q0[i], ticks)
                worst = max(worst, max((abs(v) for t, v in zip(ticks, vs) if t >= tc - 1e-9), default=0.0) / v_op)
        return worst

    # -- one control step -----------------------------------------------------------------------------------------
    def step(self, request: Sequence[float]) -> StepResult:
        now = self.clock()
        req = tuple(float(x) for x in request)
        reasons = []
        if len(req) != len(ARM_JOINTS):
            reasons.append(f"request has {len(req)} values for {len(ARM_JOINTS)} joints")
        elif not all(math.isfinite(x) for x in req):
            reasons.append("non-finite request")
        reasons += self.blocking(now)
        if reasons:
            return self._safe_stop(now, reasons)
        prev = self.target
        # 3. rate limit
        lim = [self.step_fraction * safety.HSRB_OPERATIONAL_SPEEDS[j] * self.dt for j in ARM_JOINTS]
        cand = tuple(p + max(-L, min(L, r - p)) for p, r, L in zip(prev, req, lim))
        # 5 before 4 would hide an excursion; clamp is LAST, so the guard checks the clamped candidate each time
        def clamp(q):
            return safety.clamp_arm_positions(q, ARM_JOINTS, safety.HSRB_COMMAND_LIMITS)

        cand_c = clamp(cand)
        # 4. emulated reference guard: scale the step toward prev until the prediction passes
        ratio = self._predicted_ratio(cand_c, now)
        scale = 1.0
        if ratio > T1_RATIO:
            lo, hi = 0.0, 1.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                trial = clamp(tuple(p + mid * (c - p) for p, c in zip(prev, cand)))
                if self._predicted_ratio(trial, now) <= T1_RATIO:
                    lo = mid
                else:
                    hi = mid
            scale = lo
            cand_c = clamp(tuple(p + scale * (c - p) for p, c in zip(prev, cand)))
            ratio = self._predicted_ratio(cand_c, now)
        pre_clamp = tuple(p + scale * (c - p) for p, c in zip(prev, cand))
        msg = make_message(cand_c, self.dt)
        res = StepResult("command", msg)
        hits = [j for j, a_, b_ in zip(ARM_JOINTS, pre_clamp, cand_c) if abs(a_ - b_) > 1e-12]
        res.clamp_hits = hits
        self._emit(now, msg, res, {"request": req, "rate_limited": cand != req, "clamp_hits": hits, "t1_ratio_pred": ratio, "t1_scale": scale})
        self.target = cand_c
        self._history.append((now, cand_c))
        return res

    def _safe_stop(self, now: float, reasons: list[str]) -> StepResult:
        """Hold the last MEASURED position -- only if that measurement is fresh. A stale measurement is not held (it
        could command a move back to an old pose); nothing is sent, and the JTC keeps holding its last target,
        which is at most one rate-limited step from where the arm was commanded."""
        q = self.state.q
        if q is None or safety.is_stale(now, self.state.t):
            why = "no measured position" if q is None else "measured position is stale"
            res = StepResult("none", None, reasons + [f"{why}: nothing sent (JTC holds its last target)"])
            self.log.write({"type": "step", "t": now, "kind": res.kind, "reasons": res.reasons, "published": False})
            return res
        msg = make_message(q, SAFE_STOP_TFS_S)
        res = StepResult("safe_stop", msg, reasons)
        self._emit(now, msg, res, {})
        self.target = q
        if self._t0 is not None:
            self._history.append((now, q))
        return res

    def attach_publisher(self, publish: Callable[[dict], None]) -> None:
        if not self.execute:
            raise Refused("dry-run: no publisher may be attached")
        self._publish = publish

    def _emit(self, now: float, msg: dict, res: StepResult, extra: Mapping) -> None:
        self.foreign.mark_own(msg)
        if self.execute:
            if self._publish is None:
                raise Refused("execute without an attached publisher")
            self._publish(msg)
            res.published = True
        self.log.write({"type": "step", "t": now, "kind": res.kind, "reasons": res.reasons, "message": msg,
                        "published": res.published, **extra})


# ---------------------------------------------------------------------------------------------------------------
# ROS glue (the only rclpy code). Tests pass a fake ``rclpy``; it is never instantiated in increment 1.
# ---------------------------------------------------------------------------------------------------------------


def wire_ros(cmd: HsrbArmCommander, rclpy_mod, msgs, node_name: str = "hsrlab_hsrb_jtc"):
    """Create the node, the four subscriptions and -- ONLY if ``cmd.execute`` -- the arm publisher.

    ``msgs`` provides ``JointState``, ``Bool``, ``String``, ``JointTrajectory``, ``JointTrajectoryPoint`` and
    ``Duration`` classes. Returns ``(node, publisher_or_None, state)`` where ``state`` holds the URDF.
    """
    node = rclpy_mod.create_node(node_name)
    st = {"urdf": None}

    def on_js(m):
        cmd.state.on_joint_states(list(m.name), list(m.position), cmd.clock())

    def on_traj(m):
        d = {"joint_names": list(m.joint_names),
             "points": [{"positions": list(p.positions),
                         "time_from_start": p.time_from_start.sec + p.time_from_start.nanosec * 1e-9} for p in m.points]}
        if d["points"]:
            cmd.foreign.on_message(d, cmd.clock())

    node.create_subscription(msgs.JointState, STATE_TOPIC, on_js, 100)
    node.create_subscription(msgs.Bool, RUNSTOP_TOPIC, lambda m: cmd.runstop.on_runstop(bool(m.data)), 10)
    node.create_subscription(msgs.String, DESCRIPTION_TOPIC, lambda m: st.__setitem__("urdf", m.data), 1)
    node.create_subscription(msgs.JointTrajectory, TRAJ_TOPIC, on_traj, 50)
    for topic in BUMPER_TOPICS:
        node.create_subscription(msgs.Bool, topic, lambda m, t=topic: cmd.bumper.on_bumper(t, bool(m.data)), 10)
    pub = None
    if cmd.execute:
        pub = node.create_publisher(msgs.JointTrajectory, TRAJ_TOPIC, 10)

        def publish(d):
            tr = msgs.JointTrajectory()
            tr.joint_names = list(d["joint_names"])
            for p in d["points"]:
                pt = msgs.JointTrajectoryPoint()
                pt.positions = list(p["positions"])
                ns = int(round(p["time_from_start"] * 1e9))
                pt.time_from_start = msgs.Duration(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
                tr.points.append(pt)
            pub.publish(tr)

        cmd.attach_publisher(publish)
    return node, pub, st
