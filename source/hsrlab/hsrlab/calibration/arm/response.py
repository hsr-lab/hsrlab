# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Arm joint response to a moving position command: trial loading, metrics, model fits, verdict.

Pre-registration: internal study 2026-11-10-arm-lift-response. Pure numpy; no Isaac.

A *trace* is a dict with numpy arrays ``t`` (s, 0 = first command publish), ``q`` (position), ``qd`` (reported
velocity, may be NaN) and the ideal command knots ``knots`` [(t, q)], ``T_ramp`` (end of the commanded motion),
``kind`` (ramp / reversal / step), ``v`` (nominal speed), ``hold`` (s). Real traces come from
:func:`load_m17_trial` (m17 JSON-lines); sim traces from the replay script, in the same dict layout.
"""

from __future__ import annotations

import gzip
import json
import math
from typing import Callable

import numpy as np

HORIZONS = (0.25, 0.5, 1.0, 2.0)
SIM_TAU = 0.45
F_SIM_REPORTED = {0.25: 0.23, 0.5: 0.40, 1.0: 0.60, 2.0: 0.78}   # Reach audit (internal commit 01f6caa)
SETTLE_BAND = 0.001
ONSET_MIN = 3e-4


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def interp_knots(knots, t):
    kt = np.array([k[0] for k in knots], float)
    kq = np.array([k[1] for k in knots], float)
    return np.interp(np.asarray(t, float), kt, kq)


def first_order_ramp_fraction(tau: float, H: float, delay: float = 0.0) -> float:
    """Fraction of v*H reached at H by a first-order lag (time constant tau, pure delay) under a ramp from 0."""
    h = H - delay
    if h <= 0:
        return 0.0
    if tau <= 0:
        return h / H
    return (h - tau * (1.0 - math.exp(-h / tau))) / H


def _open(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def load_m17_trial(path, joint: str = "arm_lift_joint") -> dict:
    """Read an m17 raw JSON-lines file into a trace (t relative to the first trial command publish)."""
    meta, js, cs, cmd, events = None, [], [], [], []
    with _open(path) as fh:
        for line in fh:
            r = json.loads(line)
            ty = r.get("type")
            if ty == "meta":
                meta = r
            elif ty == "js":
                js.append(r)
            elif ty == "cs":
                cs.append(r)
            elif ty == "cmd":
                cmd.append(r)
            elif ty == "event":
                events.append(r)
    if meta is None or "t0_mono" not in meta:
        raise ValueError(f"{path}: no trial start (t0_mono) — not a completed m17 trial")
    t0 = meta["t0_mono"]
    p = meta["profile_params"]
    js = [r for r in js if joint in r]
    js.sort(key=lambda r: r["t_mono"])
    t = np.array([r["t_mono"] - t0 for r in js])
    t_hdr = np.array([r["t_hdr"] - js[0]["t_hdr"] for r in js]) + t[0]
    q = np.array([r[joint][0] for r in js], float)
    qd = np.array([np.nan if r[joint][1] is None else r[joint][1] for r in js], float)
    eff = np.array([np.nan if r[joint][2] is None else r[joint][2] for r in js], float)
    ret = meta.get("return", {})
    trace = {
        "id": meta["trial"], "profile": meta["profile"], "mode": meta["mode"], "direction": meta["direction"],
        "kind": p["kind"],
        "v": (meta["plan"]["v_max_commanded"] if p["kind"] == "msgs" else p.get("v", p.get("delta", 0) / p["T"])),
        "T_ramp": meta["ideal_knots"][-1][0],
        "knots": [tuple(k) for k in meta["ideal_knots"]], "hold": float(meta.get("hold_s", 3.0)),
        "t": t, "t_hdr": t_hdr, "q": q, "qd": qd, "effort": eff,
        "t_return": ret.get("t_rel"), "outcome": meta.get("outcome"), "meta": meta,
    }
    # controller_state reference (what JTC wrote) for the same joint
    ref_t, ref_q = [], []
    for r in cs:
        names = r.get("joint_names", [])
        if joint not in names:
            continue
        i = names.index(joint)
        src = r.get("reference") or r.get("desired")
        if src and len(src["p"]) > i:
            ref_t.append(r["t_mono"] - t0)
            ref_q.append(src["p"][i])
    trace["ref_t"], trace["ref_q"] = np.array(ref_t), np.array(ref_q, float)
    trace["cmd_t"] = np.array([c["t_mono"] - t0 for c in cmd if c["label"].startswith("trial")])
    return trace


# ------------------------------------------------------------------------------------------------
# metrics
# ------------------------------------------------------------------------------------------------

def _crossing(t, y, level, t_from=0.0):
    """First time y crosses `level` (y rising toward it) after t_from, linearly interpolated."""
    m = t >= t_from
    tt, yy = t[m], y[m]
    idx = np.nonzero(yy >= level)[0]
    if len(idx) == 0:
        return float("nan")
    i = idx[0]
    if i == 0:
        return float(tt[0])
    return float(tt[i - 1] + (level - yy[i - 1]) * (tt[i] - tt[i - 1]) / (yy[i] - yy[i - 1]))


def finite_diff_velocity(t, q, half_window: int = 2):
    """Central difference over +-half_window samples (header timestamps advised)."""
    n = len(q)
    v = np.full(n, np.nan)
    k = half_window
    for i in range(k, n - k):
        dt = t[i + k] - t[i - k]
        if dt > 0:
            v[i] = (q[i + k] - q[i - k]) / dt
    return v


def trial_metrics(tr: dict, settle_band: float = SETTLE_BAND, onset_min: float = ONSET_MIN) -> dict:
    t, q = tr["t"], tr["q"]
    knots = tr["knots"]
    q_start_cmd = knots[0][1]
    pre = t < 0
    q_start = float(np.mean(q[pre])) if pre.any() else float(q[0])
    sigma = float(np.std(q[pre])) if pre.sum() > 3 else 0.0
    T = tr["T_ramp"]
    end_window = T + tr["hold"]
    if tr.get("t_return") is not None:
        end_window = min(end_window, tr["t_return"])
    w = (t >= 0) & (t <= end_window)
    final_target = knots[-1][1]
    peak_target = max(knots, key=lambda k: abs(k[1] - q_start_cmd))[1]
    s = 1.0 if peak_target >= q_start_cmd else -1.0
    delta = abs(peak_target - q_start_cmd)
    x = s * (q - q_start)                      # signed displacement toward the (first) target
    out = {"id": tr["id"], "profile": tr["profile"], "mode": tr["mode"], "direction": tr["direction"],
           "kind": tr["kind"], "v_nominal": tr["v"], "delta": delta, "q_start": q_start,
           "prehold_sigma": sigma, "n_samples": int(w.sum())}
    if len(t) > 2:
        dts = np.diff(t[w]) if w.sum() > 2 else np.diff(t)
        out["sample_dt_median"] = float(np.median(dts))
        out["sample_dt_max"] = float(np.max(dts))
    thr = max(3 * sigma, onset_min)
    idx = np.nonzero((t >= 0) & (np.abs(q - q_start) > thr))[0]
    out["onset_latency"] = float(t[idx[0]]) if len(idx) else float("nan")
    # ramp fraction f(H)
    fr = {}
    if tr["kind"] in ("ramp", "reversal"):
        T_first = T if tr["kind"] == "ramp" else knots[1][0]
        for H in HORIZONS:
            if H <= T_first + 1e-9:
                fr[str(H)] = float(np.interp(H, t, x) / (tr["v"] * H))
    out["ramp_fraction"] = fr
    # velocity
    qd = tr.get("qd")
    vh = finite_diff_velocity(tr.get("t_hdr", t), q)
    out["peak_velocity_reported"] = float(np.nanmax(np.abs(qd[w]))) if qd is not None and np.isfinite(qd[w]).any() else float("nan")
    out["peak_velocity_fd"] = float(np.nanmax(np.abs(vh[w]))) if np.isfinite(vh[w]).any() else float("nan")
    out["peak_velocity_ratio"] = out["peak_velocity_fd"] / tr["v"] if tr["v"] else float("nan")
    # crossing times (toward the first target)
    ideal_x = s * (interp_knots(knots, t) - q_start_cmd)
    for lvl, name in ((0.1, "t10"), (0.5, "t50"), (0.9, "t90")):
        tm = _crossing(t, x, lvl * delta, 0.0)
        ti = _crossing(t, ideal_x, lvl * delta - 1e-12, 0.0)
        out[name] = tm
        out[name + "_ideal"] = ti
        out[name + "_lag"] = tm - ti
    out["rise_time_10_90"] = out["t90"] - out["t10"]
    # settling to final target, after ramp end
    err = q - final_target
    ws = (t >= T) & (t <= end_window)
    outside = np.nonzero(ws & (np.abs(err) > settle_band))[0]
    if ws.any():
        out["settling_time"] = float(t[outside[-1]] - T) if len(outside) else 0.0
        if len(outside) and t[outside[-1]] >= end_window - 0.02:
            out["settling_time"] = float("nan")  # never settled in the window
    # supplementary (not pre-registered): settling to the joint's own final value (mean of the last 0.5 s)
    fin = (t >= end_window - 0.5) & (t <= end_window)
    if ws.any() and fin.any():
        own = float(np.mean(q[fin]))
        o2 = np.nonzero(ws & (np.abs(q - own) > settle_band))[0]
        out["settling_time_own_final"] = float(t[o2[-1]] - T) if len(o2) else 0.0
    last = (t >= end_window - 1.0) & (t <= end_window)
    out["steady_state_error"] = float(np.mean(err[last])) if last.any() else float("nan")
    sf = 1.0 if final_target >= q_start_cmd else -1.0
    if tr["kind"] == "reversal":
        xp = s * (q - q_start)
        out["peak_excursion_fraction"] = float(np.max(xp[w]) / delta)
        out["peak_excursion_time_lag"] = float(t[w][np.argmax(xp[w])] - knots[1][0])
        out["overshoot_pct"] = float(max(0.0, np.max(-(xp[w & (t > knots[1][0])]))) / delta * 100) if (w & (t > knots[1][0])).any() else float("nan")
    else:
        out["overshoot_pct"] = (float(max(0.0, np.max(sf * (q[w] - final_target))) / delta * 100) if delta > 0
                                else float("nan"))   # a no-motion hold has no overshoot
    # command-measured lead over the second half of the (first) ramp
    T_first = T if tr["kind"] != "reversal" else knots[1][0]
    wl = (t >= 0.5 * T_first) & (t <= T_first)
    # relative to each start: a static offset (e.g. the sim's gravity sag) is not lead
    lead = s * ((interp_knots(knots, t[wl]) - q_start_cmd) - (q[wl] - q_start))
    out["lead_mean"] = float(np.mean(lead)) if wl.any() else float("nan")
    out["lead_max"] = float(np.max(lead)) if wl.any() else float("nan")
    out["track_rmse_vs_ideal"] = float(np.sqrt(np.mean((q[w] - interp_knots(knots, t[w]) + (q_start - q_start_cmd)) ** 2)))
    # JTC reference vs ideal (transport / interpolation)
    if len(tr.get("ref_t", [])) > 3:
        rx = s * (tr["ref_q"] - q_start_cmd)
        r50 = _crossing(tr["ref_t"], rx, 0.5 * delta, 0.0)
        out["ref_t50_lag"] = r50 - out["t50_ideal"]
        out["servo_t50_lag"] = out["t50"] - r50
    return out


# ------------------------------------------------------------------------------------------------
# models
# ------------------------------------------------------------------------------------------------

def simulate_model(t, knots, q_init, model: Callable[[float, float, float], float], delay: float, dt: float = 0.001):
    """Integrate dx/dt = model(u(t - delay), x, dt-local) on a fine grid; sample at t."""
    tg = np.arange(min(t[0], 0.0), t[-1] + dt, dt)
    u = interp_knots(knots, tg - delay)
    u[tg - delay < knots[0][0]] = knots[0][1]
    x = np.empty_like(tg)
    x[0] = q_init
    for i in range(1, len(tg)):
        x[i] = x[i - 1] + dt * model(u[i - 1], x[i - 1])
    return np.interp(t, tg, x)


def first_order(tau):
    return lambda u, x: (u - x) / tau


def rate_limited_p(kp, vsat):
    return lambda u, x: max(-vsat, min(vsat, kp * (u - x)))


def _fit_window(tr):
    t = tr["t"]
    end = tr["T_ramp"] + tr["hold"]
    if tr.get("t_return") is not None:
        end = min(end, tr["t_return"])
    return (t >= -0.2) & (t <= end)


def _simulate_grid(t, knots, q_init, delay, kind, p1, p2=None, dt=0.002):
    """Vectorised over a parameter grid: first_order (p1 = tau) or rate_limited_p (p1 = kp, p2 = vsat)."""
    tg = np.arange(min(t[0], 0.0), t[-1] + dt, dt)
    u = interp_knots(knots, tg - delay)
    x = np.full(len(p1), float(q_init))
    out = np.empty((len(tg), len(p1)))
    out[0] = x
    for i in range(1, len(tg)):
        e = u[i - 1] - x
        if kind == "first_order":
            x = x + dt * e / p1
        else:
            x = x + dt * np.clip(p1 * e, -p2, p2)
        out[i] = x
    idx = np.searchsorted(tg, t).clip(1, len(tg) - 1)
    w = (t - tg[idx - 1]) / dt
    return out[idx - 1] * (1 - w[:, None]) + out[idx] * w[:, None]


def fit_models(traces, delays=None, taus=None, kps=None, vsats=None) -> dict:
    """Grid-fit (shared parameters over the given traces): first-order+delay and rate-limited P+delay.

    Returns parameters and normalised RMSE (RMSE / delta) per trace. Use calibration traces only.
    """
    delays = np.arange(0.0, 0.201, 0.005) if delays is None else np.asarray(delays, float)
    taus = np.geomspace(0.005, 1.0, 40) if taus is None else np.asarray(taus, float)
    kps = np.geomspace(2.0, 200.0, 30) if kps is None else np.asarray(kps, float)
    vsats = (np.array([0.10, 0.12, 0.13, 0.14, 0.145, 0.15, 0.155, 0.16, 0.18, 0.20, 0.25, 1.0])
             if vsats is None else np.asarray(vsats, float))
    KP, VS = np.meshgrid(kps, vsats, indexing="ij")
    KP, VS = KP.ravel(), VS.ravel()
    prepared = []
    for tr in traces:
        w = _fit_window(tr)
        q0 = float(np.mean(tr["q"][tr["t"] < 0])) if (tr["t"] < 0).any() else float(tr["q"][0])
        off = q0 - tr["knots"][0][1]
        prepared.append((tr["t"][w], [(a, b + off) for a, b in tr["knots"]], q0, tr["q"][w]))
    fo = np.zeros((len(delays), len(taus), len(traces)))
    rp = np.zeros((len(delays), len(KP), len(traces)))
    for di, d in enumerate(delays):
        for k, (t, kn, q0, y) in enumerate(prepared):
            fo[di, :, k] = np.sqrt(np.mean((_simulate_grid(t, kn, q0, d, "first_order", taus) - y[:, None]) ** 2, axis=0))
            rp[di, :, k] = np.sqrt(np.mean((_simulate_grid(t, kn, q0, d, "rp", KP, VS) - y[:, None]) ** 2, axis=0))
    i, j = np.unravel_index(np.argmin(fo.mean(axis=2)), fo.shape[:2])
    m, n = np.unravel_index(np.argmin(rp.mean(axis=2)), rp.shape[:2])
    deltas = [max(abs(kq - tr["knots"][0][1]) for _, kq in tr["knots"]) for tr in traces]
    return {
        "first_order_delay": {"tau": float(taus[j]), "delay": float(delays[i]), "rmse_mean": float(fo[i, j].mean()),
                              "nrmse": [float(e / dd) for e, dd in zip(fo[i, j], deltas)]},
        "rate_limited_p_delay": {"kp": float(KP[n]), "vsat": float(VS[n]), "delay": float(delays[m]),
                                 "rmse_mean": float(rp[m, n].mean()),
                                 "nrmse": [float(e / dd) for e, dd in zip(rp[m, n], deltas)]},
        "grid": {"delays": [float(x) for x in delays], "taus": [float(x) for x in taus],
                 "kps": [float(x) for x in kps], "vsats": [float(x) for x in vsats]},
        "traces": [tr["id"] for tr in traces],
    }


# ------------------------------------------------------------------------------------------------
# verdict and comparison
# ------------------------------------------------------------------------------------------------

def tau_verdict(calib_metrics: list, fits: dict, asymmetry: float | None = None, clamp_evident: bool = False) -> dict:
    """PLAN.md §VERDICT RULES on calibration trials (mode T)."""
    med = {}
    for H in HORIZONS:
        vals = [m["ramp_fraction"][str(H)] for m in calib_metrics if str(H) in m.get("ramp_fraction", {})]
        if vals:
            med[str(H)] = float(np.median(vals))
    consistent = bool(med) and all(abs(med[h] - F_SIM_REPORTED[float(h)]) <= 0.07 for h in med)
    faster = med.get("0.5", -1) >= 0.60
    slower = "1.0" in med and med["1.0"] <= 0.45
    fo_bad = max(fits["first_order_delay"]["nrmse"]) > 0.10
    nfo = fo_bad or clamp_evident or (asymmetry is not None and asymmetry > 0.20)
    if consistent:
        label, hyp = "CONSISTENT WITH 0.45 S LAG", "SUPPORTED"
    elif faster:
        label, hyp = "SUBSTANTIALLY FASTER", "NOT SUPPORTED"
    elif slower:
        label, hyp = "SUBSTANTIALLY SLOWER", "NOT SUPPORTED"
    else:
        tau = fits["first_order_delay"]["tau"]
        label = "INTERMEDIATE"
        hyp = "PARTIALLY SUPPORTED" if 0.225 <= tau <= 0.9 else "NOT SUPPORTED"
    if nfo:
        hyp = "NOT FIRST ORDER" if not consistent else hyp
    return {"median_ramp_fraction": med, "f_sim": F_SIM_REPORTED, "label": label,
            "not_first_order": nfo, "first_order_nrmse_max": max(fits["first_order_delay"]["nrmse"]),
            "asymmetry": asymmetry, "clamp_evident": clamp_evident, "hypothesis": hyp}


def compare_traces(real: dict, sim: dict, **metric_kw) -> dict:
    """Real vs sim on the real sample times over ramp + hold. Positions relative to each start."""
    w = _fit_window(real) & (real["t"] >= 0)
    t = real["t"][w]
    qr = real["q"][w] - float(np.mean(real["q"][real["t"] < 0]))
    qs0 = float(np.interp(0.0, sim["t"], sim["q"]))
    qs = np.interp(t, sim["t"], sim["q"]) - qs0
    vr = finite_diff_velocity(real.get("t_hdr", real["t"]), real["q"])[w]
    vs_full = sim.get("qd")
    vs = np.interp(t, sim["t"], vs_full) if vs_full is not None else finite_diff_velocity(t, qs)
    ok = np.isfinite(vr) & np.isfinite(vs)
    vs_fd = finite_diff_velocity(t, qs + qs0)        # same estimator as the real velocity
    ok2 = np.isfinite(vr) & np.isfinite(vs_fd)
    mr, ms = trial_metrics(real, **metric_kw), trial_metrics(sim, **metric_kw)
    out = {"id": real["id"], "traj_rmse": float(np.sqrt(np.mean((qr - qs) ** 2))),
           "vel_rmse": float(np.sqrt(np.mean((vr[ok] - vs[ok]) ** 2))) if ok.any() else float("nan"),
           "vel_rmse_fd": float(np.sqrt(np.mean((vr[ok2] - vs_fd[ok2]) ** 2))) if ok2.any() else float("nan"),
           "peak_velocity_ratio_sim_over_real": ms["peak_velocity_fd"] / mr["peak_velocity_fd"]
           if mr["peak_velocity_fd"] else float("nan")}
    for k in ("t50", "t90", "settling_time", "settling_time_own_final", "steady_state_error", "lead_mean", "onset_latency", "overshoot_pct"):
        out[k + "_real"] = mr.get(k)
        out[k + "_sim"] = ms.get(k)
        a, b = mr.get(k), ms.get(k)
        out[k + "_err"] = (b - a) if (a is not None and b is not None) else None
    out["ramp_fraction_real"], out["ramp_fraction_sim"] = mr["ramp_fraction"], ms["ramp_fraction"]
    return out
