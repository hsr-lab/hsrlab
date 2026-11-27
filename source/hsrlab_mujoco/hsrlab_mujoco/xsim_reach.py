# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo cross-simulation Reach environment for the learned CR s44 policy (Study X, PLAN.md §3.1). Isaac-free.

Per 60 Hz step, exactly as the mode-B robot path with the MuJoCo plant in place of the robot:

1. sample the MuJoCo arm state q (5 arm joints) and qd (``qvel``; velocity mode ``physics`` = Isaac's
   ``joint_vel_rel`` physics velocity);
2. ``rec = S44Chain.step(q, qd, base_pose)``: the UNMODIFIED chain of the R2 bundle (``s44_chain.py`` (internal calibration record)
   ``5d188c6``, imported from a read-only checkout whose sha256 is pinned here), built per episode as G8 builds it
   (``goal_base``, ``goal_root``, ``velocity="given"``, geometry v2);
3. ``rec["q_cmd"]`` / ``rec["send"]`` go to Study B's command side, unchanged in substance (the deployment adapter =
   ``l3_bridge.EnvAdapter`` dry-run commander, ``BatchedJTC`` at 100 Hz, arrival latency 0.5 ms, time_from_start 0.05 s,
   per-joint servo delay on the reference) - the side Study B's G1 validated against Isaac's ticks;
4. 80 MuJoCo substeps (1/4800 s) on the JTC reference, velocity ceiling clamp, torso = 0.5 x lift target.

Isaac parity of the goal frame (PLAN X-B1): ``goal_base`` = the manifest goal in base_link, ``goal_root`` = the
manifest root-frame goal, ``base_pose`` = the manifest's injected odom pose, held (the MuJoCo base is welded there).
Traces are written in Study B's run-directory format (``harness.write_run``), so Isaac's frozen row rules apply.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys

import numpy as np

from hsrlab_mujoco import ROOT

S44_CHAIN_REL = "experiments/real_sim/2026-11-24-hsrb-reach-s44/s44_chain.py"
S44_CHAIN_SHA256 = "4e04b47e0bd9e591323a640e27dadb490ca4b09f353c5e73f9deb6093e0fd25c"
S44_CLIENT_REL = "scripts/hardware/hsrb_r2_s44_client.py"
S44_CLIENT_SHA256 = "6859295aac1e171284e09f599135732a1847673cdfefd44df833f509d4610ed5"
EXPORT_SHA256 = "3a6fec615a678b9e27549248eeff72f843681c92ffe03712e8fee332a16914fe"
GEOMETRY_SHA256 = "24fb03c7e363ac971b0e25b52243c17a1b305fcacb4f669d340ef5e609d954a1"
B_DIR = os.path.join(ROOT, "experiments", "real_sim", "2026-11-20-mujoco-reach-compare")
ARM = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
STEPS = 720                      # 12 s at 60 Hz (study 5's episode length; checked against the G5 traces by X6)


class Refused(RuntimeError):
    pass


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_chain(r2_root: str):
    """``s44_chain`` from the read-only R2 checkout (both R2 files sha256-pinned; the chain re-checks its own pins)."""
    for rel, want in ((S44_CHAIN_REL, S44_CHAIN_SHA256), (S44_CLIENT_REL, S44_CLIENT_SHA256)):
        p = os.path.join(r2_root, rel)
        if not os.path.isfile(p) or sha256_file(p) != want:
            raise Refused(f"{rel} at {r2_root} is not the pinned sha256 {want[:12]}")
    if "s44_chain" in sys.modules:
        C = sys.modules["s44_chain"]
        if os.path.realpath(C.__file__) != os.path.realpath(os.path.join(r2_root, S44_CHAIN_REL)):
            raise Refused("a different s44_chain is already imported")
        return C
    # Study B's modules first: its L3 bridge refuses an hsrb_jtc / safety resolved outside this checkout's sim2real.
    # The chain then shares those module objects; each shared file must be byte-identical to the chain's own pin.
    study_b().modules()
    d = os.path.dirname(os.path.join(r2_root, S44_CHAIN_REL))
    if d not in sys.path:
        sys.path.append(d)
    import s44_chain as C  # noqa: PLC0415

    if C.isaac_present():
        raise Refused("Isaac Lab is importable in this interpreter: the xsim env runs only without it")
    C.verify_sources(r2_root)
    shared_module_pins(C)
    return C


def shared_module_pins(C) -> dict:
    """Every module the chain imports by name that was resolved from THIS checkout must have the chain's pinned bytes."""
    out = {}
    for rel, want in C.PINNED_SOURCES.items():
        name = os.path.splitext(os.path.basename(rel))[0]
        m = sys.modules.get(name)
        f = getattr(m, "__file__", None) if m is not None else None
        if f and os.path.basename(f) == os.path.basename(rel):
            got = sha256_file(f)
            if got != want:
                raise Refused(f"shared module {name} at {f} is not the chain's pinned {rel} ({want[:12]})")
            out[name] = {"file": f, "sha256": got}
    return out


def study_b():
    """Study B's harness (command side, run-directory writer, goal frame), byte-pinned by its own common.REUSED_SOURCES."""
    if B_DIR not in sys.path:
        sys.path.insert(0, B_DIR)
    import harness as H  # noqa: PLC0415

    return H


def manifest_frames(ep: dict):
    """(goal_base, goal_root, base_pose) for a manifest episode (PLAN X-B1)."""
    H = study_b()
    jp = ep["joint_pos"]
    base = [float(jp.get(j, 0.0)) for j in ("odom_x_joint", "odom_y_joint", "odom_t_joint")]
    return [float(x) for x in H.goal_in_arm_frame(ep)], [float(x) for x in ep["goal_pos_base"]], base


def isaac_goal_base(ik, episode: int) -> list:
    """goal_base from the Isaac reference's recorded posture solve (``ik_solves.npz`` ``p_des`` at the episode's first
    solve), as the hardware client used it (maintainer ruling X5, 2026-11-25). Isaac's p_des is float32-derived;
    the manifest-derived goal (``manifest_frames``) differs from it by ~1.5e-7 m, which X5 found in posture_hint."""
    rows = np.flatnonzero(np.asarray(ik["episode"]) == int(episode))
    if not len(rows):
        raise Refused(f"no recorded posture solve for episode {episode}")
    return [float(x) for x in np.asarray(ik["p_des"])[int(rows[0])]]


class CommandSide:
    """Study B's ``CommandPath`` without its BIncFST path (the chain owns BIncFST): adapter + 20 Hz send + JTC."""

    def __init__(self, q0, mods):
        import torch  # noqa: PLC0415

        H = study_b()
        R, SR, L3, JB = mods
        self.torch, self.H, self.L3 = torch, H, L3
        self.JTC, self.safety = L3.load_modules()
        self.rc = L3.run_config(self.JTC)
        self.JTC.verify_run_config(self.rc)
        self.adapter = L3.EnvAdapter(self.JTC, self.safety, self.rc, list(q0), 0.0, None)
        self.jtc = JB.BatchedJTC(1, 5, "cpu", max_points=1, capacity=8, rate=float(H.K.JTC_HZ), phase=0.0)
        q = torch.tensor([list(q0)], dtype=torch.float32)
        self.jtc.reset(None, q)
        self.last_goal = q.clone()
        self.q0 = np.asarray(q0, float)
        self.tick_t: list[float] = []
        self.tick_ref: list[np.ndarray] = []
        self.sends = 0

    def command(self, k: int, q_cmd, send: bool, q_meas) -> None:
        if not send:
            return
        H = self.H
        t = k * H.CONTROL_DT
        _, sent = self.adapter.step(t, list(q_meas), [float(x) for x in q_cmd])
        goal = self.last_goal if sent is None else self.torch.tensor([sent], dtype=self.torch.float32)
        self.jtc.submit(None, t + H.LATENCY_S, [H.TFS_S], goal[:, None, :])
        self.last_goal = goal
        self.sends += 1

    run_ticks = lambda self, t: self.H.CommandPath.run_ticks(self, t)  # noqa: E731
    ref_at = lambda self, t: self.H.CommandPath.ref_at(self, t)  # noqa: E731

    @property
    def ref_q(self) -> np.ndarray:
        return np.array(self.jtc.ref_q.to(self.torch.float32)[0].tolist())

    def adapter_summary(self) -> dict:
        return self.L3.summarise_episode(self.adapter.records, self.adapter.refusals)


def run_episode(plant, ep: dict, policy, geometry_npz: str, r2_root: str, *, velocity: str = "physics",
                steps: int = STEPS, record_inputs: bool = False, goal_base=None, velocity_fn=None) -> dict:
    """One manifest episode of CR s44 on the MuJoCo plant. Returns Study B-format traces, ticks, adapter, and (if
    ``record_inputs``) the exact per-step chain inputs and records (X2)."""
    import mujoco  # noqa: PLC0415

    from hsrlab_mujoco import plant as P  # noqa: PLC0415

    if velocity not in ("physics", "pair"):
        raise Refused(f"velocity {velocity!r}: 'physics' (Isaac parity) or 'pair' (E2, with velocity_fn)")
    if (velocity == "pair") != (velocity_fn is not None):
        raise Refused("velocity='pair' needs velocity_fn(k, t, hist_t, hist_q) -> (q_in, qd); 'physics' takes none")
    C = load_chain(r2_root)
    H = study_b()
    mods = H.modules()
    model, idx = P.load_model(plant)
    d = mujoco.MjData(model)
    jp = ep["joint_pos"]
    for j in ARM:
        d.qpos[idx[j]["qadr"]] = float(jp[j])
    d.qpos[idx["torso_lift_joint"]["qadr"]] = 0.5 * float(jp["arm_lift_joint"])
    d.qvel[:] = 0.0
    for j in ARM + ("torso_lift_joint",):
        d.ctrl[idx[j]["aid"]] = d.qpos[idx[j]["qadr"]]
    mujoco.mj_forward(model, d)
    if plant.drives["arm_lift_joint"].gravity_ff:
        d.qfrc_applied[idx["arm_lift_joint"]["dof"]] = float(d.qfrc_bias[idx["arm_lift_joint"]["dof"]])
    palm = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand_palm_link")
    q_ad = [idx[j]["qadr"] for j in ARM]
    v_ad = [idx[j]["dof"] for j in ARM]
    a_ids = [idx[j]["aid"] for j in ARM]
    a_t = idx["torso_lift_joint"]["aid"]
    q0 = np.array([d.qpos[i] for i in q_ad])
    gb_manifest, goal_root, base_pose = manifest_frames(ep)
    goal_base = gb_manifest if goal_base is None else [float(x) for x in goal_base]   # X5 ruling: isaac_goal_base()
    chain = C.S44Chain(policy, q0.tolist(), goal_base, goal_root=goal_root, geometry_npz=geometry_npz,
                       velocity="given")
    cs = CommandSide(q0, mods)
    dt = model.opt.timestep
    sub = int(round(H.CONTROL_DT / dt))
    half = sub // 2
    delays = np.array([plant.drives[j].delay for j in ARM])
    T = {f: [] for f in ("q", "qd", "cmd", "ee", "tau", "a", "q_cmd", "ref", "q_t", "inc_pre", "inc_post", "scale",
                         "phase", "goal")}
    inputs, recs = [], []
    ee_goal = np.asarray(goal_base, np.float64)
    pair = velocity == "pair"
    hist_t, hist_q, dists = ([0.0], [q0.copy()], []) if pair else (None, None, None)
    for k in range(steps):
        t0 = k * H.CONTROL_DT
        q_meas = [float(d.qpos[i]) for i in q_ad]
        if pair:                                  # E2: the deployed pair builder on the emulated /joint_states stream
            q_in, qd_meas = velocity_fn(k, t0, hist_t, hist_q)
            q_in, qd_meas = [float(x) for x in q_in], [float(x) for x in qd_meas]
        else:
            q_in = q_meas
            qd_meas = [0.0] * 5 if k == 0 else [float(d.qvel[i]) for i in v_ad]   # 0 at the reset, as Isaac injects
        prev = np.asarray(chain.term.q_cmd[0].tolist(), float)
        rec = chain.step(q_in, qd_meas, base_pose)
        if pair:
            dists.append(float(rec["dist"]))
        if record_inputs:
            inputs.append((q_in, qd_meas, list(base_pose)))
            recs.append(rec)
        cs.command(k, rec["q_cmd"], rec["send"], q_meas)
        smp = {f: [] for f in ("q", "qd", "cmd", "ee", "tau")}
        for s in range(sub):
            tau_t = t0 + s * dt
            cs.run_ticks(tau_t)
            if s == half:
                ref_rec = cs.ref_q
            tgt = np.array([cs.ref_at(tau_t - delays[i])[i] for i in range(5)])
            for i, aid in enumerate(a_ids):
                d.ctrl[aid] = tgt[i]
            d.ctrl[a_t] = 0.5 * tgt[0]
            mujoco.mj_step(model, d)
            P.clamp_velocity(d, idx, plant)
            if pair:
                hist_t.append(t0 + (s + 1) * dt)
                hist_q.append(np.array([d.qpos[i] for i in q_ad]))
            if s + 1 in (half, sub):
                smp["q"].append([d.qpos[i] for i in q_ad])
                smp["qd"].append([d.qvel[i] for i in v_ad])
                smp["cmd"].append(tgt.tolist())
                smp["ee"].append(d.xpos[palm].tolist())
                smp["tau"].append([d.actuator_force[i] for i in a_ids])
        if not np.all(np.isfinite(smp["q"])):
            raise FloatingPointError(f"episode {ep['index']}: non-finite state at step {k}")
        for f, v in smp.items():
            T[f].append(v)
        qc = np.asarray(rec["q_cmd"], float)
        T["a"].append(np.asarray(rec["applied"], float))
        T["q_cmd"].append(qc)
        T["ref"].append(ref_rec)
        T["q_t"].append(np.asarray(rec["q_star"], float))
        T["inc_pre"].append(np.zeros(5))
        T["inc_post"].append(qc - prev)
        T["scale"].append(float(rec["scale"]))
        T["phase"].append(float(rec["latched"]))
        T["goal"].append(ee_goal)
    cs.run_ticks(steps * H.CONTROL_DT - 1e-6)
    tr = {f: np.asarray(v, dtype=np.float32) for f, v in T.items()}
    n = steps
    tr.update({"Jv": np.full((n, 3, 5), np.nan, np.float32), "c_cmd": np.full(n, np.nan, np.float32),
               "c_meas": np.full(n, np.nan, np.float32), "contact": np.full((n, 8), np.nan, np.float32),
               "paused": np.zeros(n, np.float32), "q0": q0.astype(np.float64), "cmd0": q0.astype(np.float64)})
    ticks = np.asarray(cs.tick_ref[:H.EP_TICKS], np.float64)
    jtc = {c: int(getattr(cs.jtc, c).sum()) for c in ("pickups", "preemptions", "dropped")}
    out = {"traces": tr, "ticks": ticks, "adapter": cs.adapter_summary(), "guard_clips": 0, "jtc": jtc,
           "sends": cs.sends, "chain": chain.describe()}
    if record_inputs:
        out["inputs"], out["records"] = inputs, recs
    if pair:
        out["chain_dist"] = np.asarray(dists, np.float64)      # the chain's own palm-goal distance (the real metric)
    return out


def load_policy(r2_root: str, path: str):
    C = load_chain(r2_root)
    return C.load_policy(path, EXPORT_SHA256)


def check_geometry(path: str) -> str:
    if sha256_file(path) != GEOMETRY_SHA256:
        raise Refused(f"geometry {path} is not v2 ({GEOMETRY_SHA256[:12]})")
    return path


__all__ = ["CommandSide", "Refused", "check_geometry", "load_chain", "load_policy", "manifest_frames", "run_episode"]
