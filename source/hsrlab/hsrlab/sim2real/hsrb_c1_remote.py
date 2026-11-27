# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Mode B (split) of the commanded scripted-Reach session: the controller runs on the workstation and the robot side
keeps ROS, the commander and every session rule (design review). Stdlib only: the robot side imports no torch.

**Why.** C1 and ``BIncFSTActionPath`` need torch. Whether the robot's diag container has torch is unknown until the
Monday step-0 check. Mode A (everything in the container) is used if it does; mode B otherwise.

**Lockstep, robot-clocked.** On every 60 Hz step the ROBOT side sends ``{"type": "step", "seq", "t", "q"}``, then
waits at most :data:`REQUEST_STALE_S` for exactly that ``seq``'s reply ``{"seq", "t_echo", "q_cmd", "send",
"t_client"}``. Each of these ends the trial through the robot-side :class:`hsrb_c1_session.TrialGuard`:
- a missing reply (timeout);
- a late reply;
- a reply with another ``seq`` (out of order or duplicate);
- a wrong ``t_echo``;
- a malformed reply, or a closed connection.

So it ends in the commander's hold. The workstation never publishes anything and has no ROS.

**Transport.** One TCP connection on the loopback interface only.
- The robot side binds 127.0.0.1 (:func:`listen_local` refuses any other address).
- The workstation reaches it through an ssh local forward (``ssh -L <port>:127.0.0.1:<port> <robot ssh alias>``) and
  connects to its own 127.0.0.1.
- No robot address appears in any file.

**Latency.** Every step's round trip (send → reply on the robot clock) is recorded. It adds to the real command
latency, so the session PLAN counts it in the R2 analysis.
"""

from __future__ import annotations

import json
import select
import socket
import time
from collections.abc import Callable, Mapping, Sequence

try:
    from .hsrb_c1_session import SessionAbort
except ImportError:  # top-level import
    from hsrb_c1_session import SessionAbort  # type: ignore[no-redef]

REQUEST_STALE_S = 0.012
"""Pre-registered (session PLAN §5): a reply later than 12 ms after the request ends the trial. A 60 Hz step is
16.7 ms, so a late reply is caught before the next step. Step (a) measures the round trip live (dry-run) and mode B
proceeds only if its p99 ≤ 8 ms."""
HANDSHAKE_S = 30.0
LATENCY_GO_MIN_N = 300
LATENCY_GO_P99_S = 0.008
"""P4: mode-B go rule, from a dedicated dry run: "p99 ≤ 8 ms" shown at 95 % confidence over ≥ 300 round trips."""


def allowed_exceedances(n: int, p: float = 0.01, alpha: float = 0.05) -> int:
    """The largest k with P(Bin(n, p) ≤ k) ≤ alpha: at most k round trips above 8 ms still show p99 ≤ 8 ms at
    95 % confidence (design review, the reviewer's note: n = 300 → 0, n = 720 → 2). −1 if none can."""
    from math import comb  # noqa: PLC0415

    c, k = 0.0, -1
    while k + 1 <= n:
        c += comb(n, k + 1) * p ** (k + 1) * (1 - p) ** (n - k - 1)
        if c > alpha:
            break
        k += 1
    return k


def latency_go(latencies) -> dict:
    """P4 go rule: n ≥ LATENCY_GO_MIN_N and the number of round trips above LATENCY_GO_P99_S ≤ allowed_exceedances(n).
    (Replaces the p99 point estimate of 1883c74.)"""
    s = sorted(float(x) for x in latencies)
    n = len(s)
    over = sum(1 for x in s if x > LATENCY_GO_P99_S)
    k = allowed_exceedances(n) if n else -1
    return {"n": n, "over_8ms": over, "allowed_over": k, "min_n": LATENCY_GO_MIN_N, "p99_limit_s": LATENCY_GO_P99_S,
            "max_s": s[-1] if s else None,
            "pass": bool(n >= LATENCY_GO_MIN_N and over <= k)}

SEND_EVERY = 3
"""``hsrb_reach.SEND_EVERY``: the robot side decides WHICH steps send (seq % 3 == 0) and refuses a client that
disagrees (design review); the runner passes the value from ``hsrb_reach``."""
LOOPBACK = "127.0.0.1"


def listen_local(port: int, host: str = LOOPBACK) -> socket.socket:
    """A listening socket on the loopback interface ONLY."""
    if host != LOOPBACK:
        raise SessionAbort(f"mode B listens on {LOOPBACK} only (got {host!r}); use an ssh local forward")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, int(port)))
    s.listen(1)
    return s


def connect_local(port: int, host: str = LOOPBACK, timeout: float = 10.0) -> socket.socket:
    if host != LOOPBACK:
        raise SessionAbort(f"mode B connects to {LOOPBACK} only (got {host!r}); use an ssh local forward")
    s = socket.create_connection((host, int(port)), timeout=timeout)
    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return s


class LineChannel:
    """Newline-delimited JSON over a connected socket, with a deadline on reads."""

    def __init__(self, sock: socket.socket):
        self.sock = sock
        self.buf = b""
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass                                  # socketpair (tests) is not TCP

    def send(self, obj: Mapping, timeout: float | None = None) -> None:
        """Send one message. With ``timeout`` (the robot side always passes one), a peer that does not drain the
        connection ends in SessionAbort instead of blocking the control loop (design review)."""
        data = (json.dumps(obj, sort_keys=True) + "\n").encode()
        if timeout is None:
            self.sock.sendall(data)
            return
        prev = self.sock.gettimeout()
        self.sock.settimeout(timeout)
        try:
            self.sock.sendall(data)
        except (socket.timeout, TimeoutError):
            raise SessionAbort(f"controller send timed out after {timeout * 1e3:.0f} ms") from None
        except OSError as exc:
            raise SessionAbort(f"controller send failed: {exc}") from None
        finally:
            try:
                self.sock.settimeout(prev)
            except OSError:
                pass

    def recv(self, timeout: float, clock: Callable[[], float] = time.monotonic) -> dict | None:
        """The next message, or None at the deadline. Raises SessionAbort on a closed or malformed stream."""
        deadline = clock() + timeout
        while b"\n" not in self.buf:
            left = deadline - clock()
            if left <= 0:
                return None
            r, _, _ = select.select([self.sock], [], [], left)
            if not r:
                return None
            chunk = self.sock.recv(65536)
            if not chunk:
                raise SessionAbort("controller connection closed")
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        try:
            msg = json.loads(line)
        except ValueError as exc:
            raise SessionAbort(f"malformed controller message: {exc}") from None
        if not isinstance(msg, dict):
            raise SessionAbort("malformed controller message: not an object")
        return msg


class RemoteController:
    """ROBOT side of mode B: a ``compute(q)`` callable for :class:`hsrb_c1_session.Episode`."""

    def __init__(self, channel: LineChannel, *, stale_s: float = REQUEST_STALE_S,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[dict], None] | None = None,
                 send_every: int = SEND_EVERY):
        self.ch, self.stale_s, self.clock = channel, float(stale_s), clock
        self.send_every = int(send_every)
        self._log = log or (lambda rec: None)
        self.seq = 0
        self.latencies: list[float] = []

    def start(self, trial: str, q0: Sequence[float], goal: Sequence[float], identity: Mapping[str, str]) -> None:
        """Handshake: the client must answer ``ready`` for this trial with the SAME identity (manifest + session
        sha256)."""
        self.ch.send(timeout=self.stale_s * 10, obj={"type": "start", "trial": trial, "q0": [float(x) for x in q0], "goal": [float(x) for x in goal],
                      "identity": dict(identity)})
        msg = self.ch.recv(HANDSHAKE_S, self.clock)
        if msg is None:
            raise SessionAbort("controller client did not answer the handshake")
        if msg.get("type") != "ready" or msg.get("trial") != trial:
            raise SessionAbort(f"controller client refused the trial: {msg}")
        if msg.get("identity") != dict(identity):
            raise SessionAbort(f"controller identity {msg.get('identity')} != robot side {dict(identity)}")
        self._log({"type": "remote_ready", "t": self.clock(), "trial": trial})

    def __call__(self, q_meas: Sequence[float] | None) -> dict:
        if q_meas is None:
            raise SessionAbort("no measured state to send to the controller")
        self.seq += 1
        t = self.clock()
        self.ch.send({"type": "step", "seq": self.seq, "t": t, "q": [float(x) for x in q_meas]}, timeout=self.stale_s)
        msg = self.ch.recv(self.stale_s, self.clock)
        t_rx = self.clock()
        if msg is None:
            raise SessionAbort(f"controller request {self.seq} missing: no reply within {self.stale_s * 1e3:.0f} ms")
        if msg.get("seq") != self.seq:
            raise SessionAbort(f"controller reply out of order: seq {msg.get('seq')} != expected {self.seq}")
        if msg.get("t_echo") != t:
            raise SessionAbort(f"controller reply {self.seq}: t_echo {msg.get('t_echo')} != {t}")
        if t_rx - t > self.stale_s:
            raise SessionAbort(f"controller reply {self.seq} late: {1e3 * (t_rx - t):.1f} ms > {self.stale_s * 1e3:.0f} ms")
        q_cmd, send = msg.get("q_cmd"), msg.get("send")
        if not isinstance(q_cmd, list) or len(q_cmd) != 5 or not isinstance(send, bool):
            raise SessionAbort(f"controller reply {self.seq} malformed")
        expected = self.seq % self.send_every == 0       # BIncFSTActionPath: send iff steps % SEND_EVERY == 0
        if send != expected:
            raise SessionAbort(f"controller reply {self.seq}: send {send} != the robot-side cadence {expected} "
                               f"(every {self.send_every}th step)")
        send = expected
        self.latencies.append(t_rx - t)
        self._log({"type": "remote_step", "seq": self.seq, "t": t, "latency_s": t_rx - t, "t_client": msg.get("t_client"),
                   "t_client_rx": msg.get("t_client_rx"), "send": send})
        return {"q_cmd": [float(x) for x in q_cmd], "send": send}

    def end(self) -> None:
        try:
            self.ch.send({"type": "end", "seq": self.seq}, timeout=self.stale_s)
        except (OSError, SessionAbort):
            pass


def serve_controller(channel: LineChannel, make_compute: Callable[[dict], Callable[[Sequence[float]], dict]],
                     identity: Mapping[str, str], clock: Callable[[], float] = time.monotonic,
                     idle_timeout: float = 600.0) -> int:
    """WORKSTATION side of mode B: answer one trial's handshake and steps; return the number of steps served.

    ``make_compute(start_msg)`` builds the controller (C1 + BIncFST path from ``q0`` / ``goal``); it raises to refuse.
    The client sends nothing but replies, and refuses a trial whose identity differs from its own."""
    msg = channel.recv(idle_timeout, clock)
    if msg is None or msg.get("type") != "start":
        raise SessionAbort(f"expected a start message, got {msg}")
    if msg.get("identity") != dict(identity):
        channel.send({"type": "refused", "trial": msg.get("trial"), "why": "identity differs",
                      "identity": dict(identity)})
        raise SessionAbort(f"robot identity {msg.get('identity')} != client {dict(identity)}")
    compute = make_compute(msg)
    channel.send({"type": "ready", "trial": msg["trial"], "identity": dict(identity)})
    n = 0
    while True:
        m = channel.recv(idle_timeout, clock)
        if m is None or m.get("type") == "end":
            return n
        if m.get("type") != "step":
            raise SessionAbort(f"unexpected message {m}")
        t_rx = clock()                   # P4: the client's receive time (its own clock), with its reply time
        r = compute(m["q"])
        if r is None:
            raise SessionAbort("controller exhausted")
        channel.send({"seq": m["seq"], "t_echo": m["t"], "q_cmd": [float(x) for x in r["q_cmd"]],
                      "send": bool(r["send"]), "t_client_rx": t_rx, "t_client": clock()})
        n += 1
