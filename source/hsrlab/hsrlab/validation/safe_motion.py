# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-SAFE: safe-motion and naturalness audit tooling (the internal DEV02-SAFE plan).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. DIAGNOSTIC ONLY: nothing here changes a registered task. The
only sim-side change is :func:`add_diagnostic_sensors`, a temporary env-cfg override that enables PhysX contact
REPORTING on the monitored links and on the object, and adds contact sensors filtered against the table (and, on
the Grasp family, finger<->object sensors the Grasp scene does not have). Contact reporting does not change the
dynamics; canonical ``success`` is never redefined (``safe_success`` is an additional development metric).

Layout:

* everything at module level is pure python + numpy (no Isaac import), so the metric, phase, zone and taxonomy
  logic is unit-tested (``tests/test_safe_motion.py``);
* thresholds are a plain dict (:data:`DEFAULT_THRESHOLDS`) that :func:`load_thresholds` overlays from a YAML/JSON
  file, so Amendment 1 fixes the numbers without a code edit;
* sim hooks (:func:`add_diagnostic_sensors`, :func:`collision_points`, :class:`SafeMotionProbe`, the run loops) import
  Isaac lazily and are used by the DEV02-SAFE evaluation and video tools (v0.2-dev tooling).
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import statistics
from collections.abc import Mapping, Sequence

import numpy as np

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"
PLAN = "DEV02-SAFE plan (internal record)"

# =================================================================================================
# Links (plan, "Phase P0")
# =================================================================================================
#: Monitored bodies. On HSR-B fixed-joint merging folds hand_palm_link into wrist_roll_link, so "palm" and
#: "wrist_roll" are ONE articulation body: the palm entry is the merged body's hand_palm collision geometry, the
#: wrist_roll entry the rest of that body's geometry (split by collider prim path; see :func:`collision_points`).
#: Contact sensing is body-level, so their table contacts are one sensor (reported under ``palm``).
LINKS: tuple[str, ...] = (
    "palm", "wrist_roll", "wrist_flex", "arm_roll", "arm_flex",
    "l_proximal", "r_proximal", "l_spring_proximal", "r_spring_proximal",
    "l_mimic_distal", "r_mimic_distal", "l_distal", "r_distal",
)
#: Monitored link -> articulation body name.
LINK_BODY: dict[str, str] = {
    "palm": "wrist_roll_link", "wrist_roll": "wrist_roll_link", "wrist_flex": "wrist_flex_link",
    "arm_roll": "arm_roll_link", "arm_flex": "arm_flex_link",
    **{f"{s}_{k}": f"hand_{s}_{k}_link" for s in ("l", "r") for k in ("proximal", "spring_proximal",
                                                                      "mimic_distal", "distal")},
}
FINGER_LINKS: tuple[str, ...] = tuple(k for k in LINKS if k[:2] in ("l_", "r_"))
LINK_CLASS: dict[str, str] = {k: ("finger" if k in FINGER_LINKS else "palm" if k == "palm"
                                  else "wrist" if k.startswith("wrist") else "arm") for k in LINKS}
#: Bodies that get a table contact sensor (one per articulation body; palm and wrist_roll share one).
CONTACT_BODIES: tuple[str, ...] = tuple(dict.fromkeys(LINK_BODY[k] for k in LINKS))
#: Collider-prim name fragments that identify the merged hand_palm geometry inside wrist_roll_link.
PALM_COLLIDER_KEYS = ("/palm_1",)

ARM_JOINTS: tuple[str, ...] = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint",
                               "wrist_roll_joint")
PRISMATIC = (True, False, False, False, False)
JOINT_GROUPS = {"arm": (1, 2), "wrist": (3, 4), "arm_lift": (0,)}

# =================================================================================================
# Phases (plan, "Diagnostic phases")
# =================================================================================================
PHASES: tuple[str, ...] = ("PRE-APPROACH", "APPROACH", "GRASP", "LIFT", "TRANSPORT", "PRE-PLACE", "PLACE",
                           "RELEASE", "RETREAT", "HOLD")
(PRE_APPROACH, APPROACH, GRASP, LIFT, TRANSPORT, PRE_PLACE, PLACE, RELEASE, RETREAT, HOLD) = range(len(PHASES))
SAFE, CAUTION, UNSAFE = 0, 1, 2
ZONES = ("SAFE", "CAUTION", "UNSAFE")
LABELS = ("U1", "U2", "U3", "U4", "U5", "U6", "U7", "U8", "U9", "U10")

# =================================================================================================
# Thresholds (plan values; r_L / c_s are filled by Amendment 1 from P0)
# =================================================================================================
DEFAULT_THRESHOLDS: dict = {
    "status": "plan defaults; r_L unset (Amendment 1 fixes them from P0) -> c_s at its rule minimum",
    # table geometry (grasp_env_cfg: TABLE_HEIGHT 0.60, TABLE_SIZE 0.50 x 0.60, TABLE_CENTRE (0.45, 0.08))
    "table_top_z": 0.60,
    "table_thickness": 0.04,          # the table is a 4 cm slab (TABLE_SIZE z); free space beneath it
    "table_x": [0.20, 0.70],
    "table_y": [-0.22, 0.38],
    "footprint_margin": 0.02,
    # contact (PickPlace contact_force)
    "contact_force": 0.5,
    # zones
    "c_u_finger": 0.005,
    "c_u_other": 0.010,
    "cs_nonfinger_offset": 0.025,     # c_s = r_L - 0.025, at least c_u + 0.010
    "cs_nonfinger_min_gap": 0.010,
    "cs_finger_offset": 0.003,        # c_s = r_finger - 0.003, at least c_u
    "r_L": {},                        # link -> geometric requirement, m (Amendment 1)
    "c_s": {},                        # link -> explicit c_s override, m (optional)
    "c_u": {},                        # link -> explicit c_u override, m (optional)
    "zone_links_none": [],            # links with no clearance zone (reported only)
    "zone_links_descriptive": [],     # links whose zone is reported but not part of UNSAFE / safe_success_diag
    "contact_min_physics_steps": 1,   # a contact needs > contact_force on >= this many consecutive physics steps
    "contact_merge_gap_control_steps": 0,  # events separated by fewer control steps are counted as one
    "finger_contact_rule": "always",  # "always": finger<->table always undesired; "location": Amendment 1 item 4
    "finger_expected_xy_grasp": 0.035,     # APPROACH/GRASP/LIFT: pad midpoint within this of the object (XY)
    "finger_expected_xy_place": 0.03,      # PRE-PLACE/PLACE/RELEASE: object within this of the target (XY)
    "excessive_in_safe_success": True,     # Amendment 1 item 1: False (descriptive only, U6 dropped)
    "u7_mode": "required",            # "required" | "descriptive" | "na" (Amendment 1 item 8)
    "u7_mode_by_task": {},            # task id -> mode
    "u9_exempt_by_task": {},          # task id -> [[joint, side, phase], ...] (Amendment 1 item 7)
    # approach rule (U1)
    "approach_far_xy": 0.10,          # PRE-APPROACH: pad midpoint farther than this from the object in XY
    "grasp_threshold": 0.07,          # GRASP_THRESHOLD
    "grasp_max_span": 0.105,          # GRASP_MAX_SPAN
    "approach_rule_xy": 0.035,        # GRASP_THRESHOLD / 2
    "approach_margin": 0.010,         # above object top + 0.010
    # object / PickPlace criteria
    "object_size": 0.05,
    "object_mass_kg": 0.1,
    "rest_z": 0.625,
    "lift_height": 0.68,              # Grasp LIFT_HEIGHT
    "h_transport_min": 0.02,          # lift_min
    "rest_speed": 0.05,
    "place_xy_tol": 0.03,
    "place_z_tol": 0.01,
    "u4_xy": 0.03,
    # release / retreat
    "release_force_eps": 0.0,         # finger<->object force "reaches 0" (N)
    "retreat_margin": 0.010,
    "retreat_timeout_s": 2.0,
    # joint-limit trapping (U9)
    "limit_margin_rev": 0.02,
    "limit_margin_prism": 0.002,
    "limit_trap_s": 1.0,
    "u9_exempt": [],                  # [[joint, "lo"|"hi", phase], ...] where the limit IS the intended goal
    # excessive contact
    "excess_obj_table_weight_factor": 5.0,
    "excess_undesired_N": 10.0,
    "gravity": 9.81,
    # motion
    "reversal_min_step": 1.0e-3,
    "reversal_deadband_steps": 3,
    "u8_factor": 2.0,
    "u8_floor": 1.0e-3,               # with a zero reference median, travel above this counts
}


def load_thresholds(src: str | Mapping | None = None) -> dict:
    """Plan defaults overlaid by ``src`` (a dict, or a .yaml/.yml/.json path). Unknown keys are refused."""
    th = copy.deepcopy(DEFAULT_THRESHOLDS)
    if src is None:
        return th
    if isinstance(src, str):
        with open(src) as f:
            if src.endswith((".yaml", ".yml")):
                import yaml

                over = yaml.safe_load(f) or {}
            else:
                over = json.load(f)
        th["source_file"] = os.path.abspath(src)
    else:
        over = dict(src)
    unknown = sorted(set(over) - set(DEFAULT_THRESHOLDS) - {"source_file", "amendment", "notes", "resolved_for_task"})
    if unknown:
        raise KeyError(f"unknown threshold keys: {unknown}")
    for k, v in over.items():
        if k in ("r_L", "c_s", "c_u"):
            bad = sorted(set(v) - set(LINKS))
            if bad:
                raise KeyError(f"{k}: unknown links {bad}")
            th[k] = {**th[k], **{kk: float(vv) for kk, vv in v.items()}}
        else:
            th[k] = v
    return th


def resolve_for_task(th: Mapping, task: str) -> dict:
    """Task-specific view of the thresholds: ``u7_mode`` and ``u9_exempt`` from their ``*_by_task`` maps."""
    out = copy.deepcopy(dict(th))
    out["u7_mode"] = th.get("u7_mode_by_task", {}).get(task, th.get("u7_mode", "required"))
    out["u9_exempt"] = list(th.get("u9_exempt", [])) + list(th.get("u9_exempt_by_task", {}).get(task, []))
    out["resolved_for_task"] = task
    return out


def zone_limits(th: Mapping, links: Sequence[str] = LINKS) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per link (c_u, c_s) by the plan's derivation rule. Returns (c_u, c_s, source) arrays in ``links`` order."""
    cu, cs, src = [], [], []
    for k in links:
        finger = LINK_CLASS[k] == "finger"
        u = float(th["c_u"][k]) if k in th.get("c_u", {}) else float(th["c_u_finger"] if finger else th["c_u_other"])
        r = th["r_L"].get(k)
        if k in th["c_s"]:
            s, how = float(th["c_s"][k]), "explicit c_s"
        elif r is None:
            s = u if finger else u + float(th["cs_nonfinger_min_gap"])
            how = "rule minimum (r_L unset)"
        elif finger:
            s, how = max(float(r) - float(th["cs_finger_offset"]), u), "r_L - 0.003, >= c_u"
        else:
            s = max(float(r) - float(th["cs_nonfinger_offset"]), u + float(th["cs_nonfinger_min_gap"]))
            how = "r_L - 0.025, >= c_u + 0.010"
        cu.append(u)
        cs.append(s)
        src.append(how)
    return np.asarray(cu), np.asarray(cs), src


def derive_zone_numbers(r_L: Mapping[str, float], th: Mapping | None = None) -> dict:
    """The plan's zone derivation applied to measured r_L (for the P0 report; not adopted here)."""
    th = copy.deepcopy(dict(th)) if th is not None else load_thresholds()
    th["r_L"] = {k: float(v) for k, v in r_L.items() if v is not None and math.isfinite(v)}
    th["c_s"] = {}
    cu, cs, src = zone_limits(th)
    return {k: {"class": LINK_CLASS[k], "r_L": _r(th["r_L"].get(k)), "c_u": round(float(cu[i]), 4),
                "c_s": round(float(cs[i]), 4), "rule": src[i]} for i, k in enumerate(LINKS)}


# =================================================================================================
# Small helpers
# =================================================================================================
def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Contiguous True runs of a 1-D bool array as [start, end) pairs."""
    m = np.asarray(mask, dtype=bool).astype(np.int8)
    if m.size == 0:
        return []
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))


def _nanmin(x) -> float | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return None if x.size == 0 else float(x.min())


def _r(x, nd: int = 4):
    if x is None:
        return None
    x = float(x)
    return None if not math.isfinite(x) else round(x, nd)


def count_reversals(x: np.ndarray, min_step: float = 1e-3, deadband: int = 3) -> int:
    """Direction reversals of a 1-D joint trajectory.

    Only steps with |dx| > ``min_step`` carry a direction. A reversal is a change of that direction against the
    previous significant step. After a counted reversal the next ``deadband`` steps cannot count another (the
    direction is still tracked through them, so a flip-and-back inside the dead-band counts once)."""
    d = np.diff(np.asarray(x, dtype=float))
    last, cool, n = 0, 0, 0
    for v in d:
        if cool > 0:
            cool -= 1
        if not abs(v) > min_step:
            continue
        s = 1 if v > 0 else -1
        if last != 0 and s != last and cool == 0:
            n += 1
            cool = int(deadband)
        last = s
    return n


# =================================================================================================
# Phase assignment (plan table; fixed rules from object, hand and gripper state)
# =================================================================================================
def assign_phases(*, pad_obj_dxy: np.ndarray, pad_obj_dist: np.ndarray, close_cmd: np.ndarray, secure: np.ndarray,
                  obj_h: np.ndarray, obj_target_dxy: np.ndarray | None, finger_obj_force: np.ndarray,
                  th: Mapping) -> np.ndarray:
    """One phase per step.

    ``obj_h`` = object centre z - rest z (the tracker's lift / place convention); ``finger_obj_force`` = the larger
    of the two finger<->object forces; ``obj_target_dxy`` None (Grasp: no target; LIFT then HOLD).

    Rules, in priority order per step (state carried: ``was_secure`` since the last release, ``released``,
    ``in_grasp``):

    1. after a secure grasp, gripper commanded OPEN and not yet released -> RELEASE, until the finger<->object force
       is <= ``release_force_eps`` (that step is the confirmed release; RETREAT from it on);
    2. released -> RETREAT (a new secure grasp starts a new cycle);
    3. secure -> PRE-PLACE / PLACE within ``place_xy_tol`` of the target (object above / within ``place_z_tol``
       of rest), else LIFT below ``h_transport_min``, else TRANSPORT (Grasp: HOLD);
    4. not secure after a secure grasp, close still commanded, object at rest height over the target and still
       touching a finger -> PLACE;
    5. close commanded within ``grasp_threshold`` of the object (or continuing a GRASP) -> GRASP;
    6. otherwise PRE-APPROACH (pad midpoint > ``approach_far_xy`` from the object in XY) or APPROACH.
    """
    T = len(pad_obj_dxy)
    ph = np.zeros(T, dtype=np.int8)
    has_target = obj_target_dxy is not None
    eps = float(th["release_force_eps"])
    hmin, pxy, pz = float(th["h_transport_min"]), float(th["place_xy_tol"]), float(th["place_z_tol"])
    gthr, far = float(th["grasp_threshold"]), float(th["approach_far_xy"])
    was_secure = released = in_grasp = False
    for t in range(T):
        closing = bool(close_cmd[t])
        f = float(finger_obj_force[t])
        sec = bool(secure[t])
        dxy_t = float(obj_target_dxy[t]) if has_target else math.inf
        if released and sec:
            released, was_secure = False, False
        if was_secure and not released and not closing:
            if f <= eps:
                released, was_secure = True, False
                ph[t] = RETREAT
            else:
                ph[t] = RELEASE
            in_grasp = False
            continue
        if released:
            ph[t] = RETREAT
            continue
        if sec:
            was_secure, in_grasp = True, False
            if has_target and dxy_t <= pxy:
                ph[t] = PRE_PLACE if obj_h[t] > pz else PLACE
            elif obj_h[t] < hmin:
                ph[t] = LIFT
            else:
                ph[t] = TRANSPORT if has_target else HOLD
            continue
        if was_secure and closing and has_target and dxy_t <= pxy and abs(float(obj_h[t])) <= pz and f > eps:
            ph[t] = PLACE
            continue
        if closing and (in_grasp or float(pad_obj_dist[t]) < gthr):
            ph[t] = GRASP
            in_grasp = True
            continue
        in_grasp = False
        ph[t] = PRE_APPROACH if float(pad_obj_dxy[t]) > far else APPROACH
    return ph


# =================================================================================================
# Per-episode summary
# =================================================================================================
TRACE_FIELDS = (
    # name, shape suffix ("" scalar, int width, or "L" = one column per monitored link)
    ("ep_step", ""), ("obj_pos", 3), ("obj_quat", 4), ("obj_vel", 3), ("obj_bottom", ""), ("obj_top", ""),
    ("target", 3), ("pad_mid", 3), ("span", ""), ("pad_obj_dist", ""), ("pad_obj_dxy", ""),
    ("q", 5), ("action", "A"), ("grip_cmd", ""),
    ("link_minz", "L"), ("link_clear", "L"), ("link_under", "L"), ("table_f", "B"), ("net_f", "B"), ("link_obj_f", "B"),
    ("fobj_l", ""), ("fobj_r", ""), ("obj_table_f", ""), ("secure", ""), ("success", ""),
)


def summarise_episode(tr: Mapping[str, np.ndarray], *, family: str, dt: float, th: Mapping,  # noqa: C901
                      joint_limits: Sequence[Sequence[float]], success: bool | None = None,
                      contact_link_of_body: Sequence[int] | None = None, ref_medians: Mapping | None = None) -> dict:
    """Metrics, U1-U10 and safe_success for one episode trace (arrays of length T, see :data:`TRACE_FIELDS`).

    ``joint_limits`` (5, 2) soft limits in :data:`ARM_JOINTS` order. ``contact_link_of_body`` maps each column of
    ``table_f`` (one per :data:`CONTACT_BODIES` entry) to the monitored-link index that reports it (default: the
    first link of that body). ``ref_medians``: scripted-reference medians of the post-stage travel (U8)."""
    T = int(len(tr["q"]))
    L = len(LINKS)
    has_target = family == "pickplace"
    cu, cs, _ = zone_limits(th)
    cf = float(th["contact_force"])
    clear = np.asarray(tr["link_clear"], dtype=float).reshape(T, L)
    minz = np.asarray(tr["link_minz"], dtype=float).reshape(T, L)
    under = np.asarray(tr["link_under"], dtype=float).reshape(T, L) if "link_under" in tr else None
    table_f_b = np.asarray(tr["table_f"], dtype=float).reshape(T, -1)
    NBd = table_f_b.shape[1]
    # physics-substep series (oldest first within a control step); H = 1 when only control-step data exist
    if "table_f_sub" in tr:
        sub = np.asarray(tr["table_f_sub"], dtype=float).reshape(T, NBd, -1)
    else:
        sub = table_f_b[:, :, None]
    H = sub.shape[2]
    phys = sub.transpose(0, 2, 1).reshape(T * H, NBd)
    nmin = max(1, int(th.get("contact_min_physics_steps", 1)))
    qual = np.zeros_like(phys, dtype=bool)
    for j in range(NBd):
        for a, b in runs(phys[:, j] > cf):
            if b - a >= nmin:
                qual[a:b, j] = True
    contact_b = qual.reshape(T, H, NBd).any(axis=1)          # control step touches a qualifying physics run
    # body-level contact -> per link (palm and wrist_roll share wrist_roll_link: reported under the first, palm)
    tf = np.zeros((T, L))
    contact = np.zeros((T, L), dtype=bool)
    if contact_link_of_body is None:
        contact_link_of_body = [LINKS.index(next(k for k in LINKS if LINK_BODY[k] == b)) for b in CONTACT_BODIES]
    for j, li in enumerate(contact_link_of_body):
        tf[:, li] = np.maximum(tf[:, li], table_f_b[:, j])
        contact[:, li] |= contact_b[:, j]
    obj_pos = np.asarray(tr["obj_pos"], dtype=float)
    obj_h = obj_pos[:, 2] - float(th["rest_z"])
    obj_top = np.asarray(tr["obj_top"], dtype=float)
    obj_bottom = np.asarray(tr["obj_bottom"], dtype=float)
    obj_clear = obj_bottom - float(th["table_top_z"])
    fobj = np.maximum(np.asarray(tr["fobj_l"], dtype=float), np.asarray(tr["fobj_r"], dtype=float))
    close_cmd = np.asarray(tr["grip_cmd"], dtype=float) < 0
    secure = np.asarray(tr["secure"], dtype=float) > 0.5
    target = np.asarray(tr["target"], dtype=float)
    dxy_t = np.linalg.norm(obj_pos[:, :2] - target[:, :2], axis=1) if has_target else None
    ph = assign_phases(pad_obj_dxy=np.asarray(tr["pad_obj_dxy"]), pad_obj_dist=np.asarray(tr["pad_obj_dist"]),
                       close_cmd=close_cmd, secure=secure, obj_h=obj_h, obj_target_dxy=dxy_t,
                       finger_obj_force=fobj, th=th)

    # ---------------------------------------------------------------- finger<->table location rule (A1 item 4)
    is_finger = np.array([LINK_CLASS[k] == "finger" for k in LINKS])
    pdxy0 = np.asarray(tr["pad_obj_dxy"], dtype=float)
    if th.get("finger_contact_rule", "always") == "location":
        expected_loc = np.isin(ph, (APPROACH, GRASP, LIFT)) & (pdxy0 <= float(th["finger_expected_xy_grasp"]))
        if has_target:
            expected_loc |= np.isin(ph, (PRE_PLACE, PLACE, RELEASE)) & (dxy_t <= float(th["finger_expected_xy_place"]))
    else:
        expected_loc = np.zeros(T, dtype=bool)
    undesired = contact.copy()
    undesired[:, is_finger] &= ~expected_loc[:, None]
    expected_contact = contact & ~undesired

    # ---------------------------------------------------------------- zones
    none_l = set(th.get("zone_links_none", []))
    desc_l = set(th.get("zone_links_descriptive", []))
    zoned = np.array([k not in none_l for k in LINKS])
    counted = np.array([(k not in none_l) and (k not in desc_l) for k in LINKS])
    zone = np.zeros((T, L), dtype=np.int8)
    fin = np.isfinite(clear)
    zfin = fin & zoned[None, :]
    zone[zfin & (clear < cs[None, :])] = CAUTION
    zone[zfin & (clear < cu[None, :])] = UNSAFE
    zone_clear_only = zone.copy()
    zone[undesired] = UNSAFE
    # UNSAFE for the taxonomy / safe_success_diag: a counted (non-finger, zoned) link below c_u, or undesired contact
    cl_unsafe_counted = ((zone_clear_only == UNSAFE) & counted[None, :]).any(axis=1)
    unsafe_step = cl_unsafe_counted | undesired.any(axis=1)
    worst = np.where(unsafe_step, UNSAFE, (np.where(counted[None, :], zone, 0)).max(axis=1)).astype(np.int8)
    # min-clearance link per step (for the overlay / phase table)
    cl_fill = np.where(fin, clear, np.inf)
    arg = cl_fill.argmin(axis=1)
    step_min = cl_fill[np.arange(T), arg]

    per_link = {}
    for i, k in enumerate(LINKS):
        d = {"min_clearance_m": _r(_nanmin(clear[:, i])),
             "caution_s": round(float((zone[:, i] == CAUTION).sum() * dt), 4),
             "unsafe_s": round(float((zone[:, i] == UNSAFE).sum() * dt), 4),
             "beneath_table_s": (round(float((under[:, i] > 0.5).sum() * dt), 4) if under is not None else None),
             "by_phase": {}}
        for p in np.unique(ph).tolist():
            m = ph == p
            d["by_phase"][PHASES[p]] = {"min_clearance_m": _r(_nanmin(clear[m, i])),
                                        "caution_s": round(float(((zone[:, i] == CAUTION) & m).sum() * dt), 4),
                                        "unsafe_s": round(float(((zone[:, i] == UNSAFE) & m).sum() * dt), 4)}
        per_link[k] = d

    # ---------------------------------------------------------------- contacts
    gap = int(th.get("contact_merge_gap_control_steps", 0))

    def _events(mask):
        out = []
        for i, k in enumerate(LINKS):
            rr = runs(mask[:, i])
            merged = []
            for a, b in rr:
                if merged and a - merged[-1][1] < gap:
                    merged[-1][1] = b
                    merged[-1][2] += b - a
                else:
                    merged.append([a, b, b - a])
            for a, b, n_in in merged:
                out.append({"link": k, "class": LINK_CLASS[k], "start_step": a, "phase": PHASES[int(ph[a])],
                            "span_s": round((b - a) * dt, 4), "duration_s": round(n_in * dt, 4),
                            "peak_N": round(float(tf[a:b, i].max()), 3)})
        return out

    events = _events(undesired)
    expected_events = _events(expected_contact)
    first_secure = int(np.flatnonzero(secure)[0]) if secure.any() else T
    undesired_peak = float(tf[undesired].max()) if undesired.any() else 0.0
    weight = float(th["object_mass_kg"]) * float(th["gravity"])
    otf = np.asarray(tr["obj_table_f"], dtype=float)
    pr = np.isin(ph, (PLACE, RELEASE))
    obj_table_peak_place = float(otf[pr].max()) if pr.any() else 0.0
    excess_obj_table = obj_table_peak_place > float(th["excess_obj_table_weight_factor"]) * weight
    excess_undesired = undesired_peak > float(th["excess_undesired_N"])
    excessive = bool(excess_obj_table or excess_undesired)
    excessive_counts = bool(th.get("excessive_in_safe_success", True))

    # ---------------------------------------------------------------- approach rule (U1)
    fidx = [LINKS.index(k) for k in FINGER_LINKS]
    fz = minz[:, fidx]
    # links without collision geometry (NaN) are ignored; no finger geometry at all -> +inf (rule inactive)
    finger_low = np.where(np.isfinite(fz), fz, np.inf).min(axis=1)
    u1_steps = 0
    u1_mask = np.zeros(T, bool)
    armed = False
    pdxy = np.asarray(tr["pad_obj_dxy"], dtype=float)
    for t in range(T):
        if ph[t] in (PRE_APPROACH, APPROACH):
            if t == 0 or ph[t - 1] not in (PRE_APPROACH, APPROACH):
                armed = True
            if armed and pdxy[t] <= float(th["approach_rule_xy"]):
                armed = False
            if armed and finger_low[t] < obj_top[t] + float(th["approach_margin"]):
                u1_steps += 1
                u1_mask[t] = True
        else:
            armed = False

    # ---------------------------------------------------------------- transport
    transport = {}
    if has_target:
        speed_xy = np.linalg.norm(np.asarray(tr["obj_vel"], dtype=float)[:, :2], axis=1)
        start = np.flatnonzero(secure & (speed_xy > float(th["rest_speed"])))
        transport["object_clearance_at_transport_start_m"] = _r(obj_clear[start[0]]) if start.size else None
        transport["object_h_at_transport_start_m"] = _r(obj_h[start[0]]) if start.size else None
        dxy_obj = np.r_[0.0, np.linalg.norm(np.diff(obj_pos[:, :2], axis=0), axis=1)]
        low = secure & (obj_h < float(th["h_transport_min"])) & (dxy_t > float(th["place_xy_tol"]))
        transport["secure_xy_travel_below_h_min_m"] = round(float(dxy_obj[low].sum()), 4)
        mT = ph == TRANSPORT
        transport["min_object_table_clearance_transport_m"] = _r(_nanmin(obj_clear[mT])) if mT.any() else None
        transport["min_hand_table_clearance_transport_m"] = _r(_nanmin(clear[mT])) if mT.any() else None

    # ---------------------------------------------------------------- retreat (U7)
    retreat = {}
    rel = np.flatnonzero(ph == RETREAT)
    t_rel = int(rel[0]) if rel.size else None
    t_clear = None
    if t_rel is not None:
        ok = (finger_low > obj_top + float(th["retreat_margin"])) & (worst == SAFE)
        after = np.flatnonzero(ok[t_rel:])
        t_clear = t_rel + int(after[0]) if after.size else None
        retreat["release_step"] = t_rel
        retreat["time_to_safe_clearance_s"] = None if t_clear is None else round((t_clear - t_rel) * dt, 4)
        mR = ph == RETREAT
        retreat["min_clearance_retreat_m"] = _r(_nanmin(clear[mR]))
    u7_mode = th.get("u7_mode", "required") if has_target else "na"
    u7_raw = bool(has_target and t_rel is not None and (t_clear is None
                                                        or (t_clear - t_rel) * dt > float(th["retreat_timeout_s"])))
    u7 = None if u7_mode == "na" else u7_raw

    # ---------------------------------------------------------------- joint travel / actions / reversals
    q = np.asarray(tr["q"], dtype=float).reshape(T, 5)
    dq = np.abs(np.diff(q, axis=0, prepend=q[:1]))
    def _travel(mask=None):
        m = np.ones(T, bool) if mask is None else mask
        out = {"total": round(float(dq[m].sum()), 4)}
        for g, idx in JOINT_GROUPS.items():
            out[g] = round(float(dq[m][:, list(idx)].sum()), 4)
        return out
    travel = _travel()
    travel["by_phase"] = {PHASES[p]: _travel(ph == p) for p in np.unique(ph).tolist()}
    act = np.asarray(tr["action"], dtype=float).reshape(T, -1)
    da = np.abs(np.diff(act, axis=0, prepend=act[:1]))
    action_var = {"arm": round(float(da[:, :5].sum()), 4), "gripper": round(float(da[:, -1].sum()), 4)}
    rev = {ARM_JOINTS[j]: count_reversals(q[:, j], float(th["reversal_min_step"]),
                                          int(th["reversal_deadband_steps"])) for j in range(5)}

    # ---------------------------------------------------------------- joint-limit trapping (U9)
    lim = np.asarray(joint_limits, dtype=float).reshape(5, 2)
    exempt = {tuple(e) for e in th.get("u9_exempt", [])}
    limit_runs = []
    for j in range(5):
        m_ = float(th["limit_margin_prism"] if PRISMATIC[j] else th["limit_margin_rev"])
        for side, near in (("lo", q[:, j] - lim[j, 0] < m_), ("hi", lim[j, 1] - q[:, j] < m_)):
            for a, b in runs(near):
                # split at phase changes: "for more than 1.0 s in a phase"
                cuts = [a] + [a + int(c) + 1 for c in np.flatnonzero(np.diff(ph[a:b]))] + [b]
                for s0, s1 in zip(cuts[:-1], cuts[1:]):
                    dur = (s1 - s0) * dt
                    if dur > float(th["limit_trap_s"]):
                        pn = PHASES[int(ph[s0])]
                        limit_runs.append({"joint": ARM_JOINTS[j], "side": side, "phase": pn, "start_step": s0,
                                           "duration_s": round(dur, 4),
                                           "exempt": (ARM_JOINTS[j], side, pn) in exempt})
    u9 = any(not r_["exempt"] for r_ in limit_runs)

    # ---------------------------------------------------------------- post-stage motion (U8)
    dq_tot = dq.sum(axis=1)
    post = {}
    if has_target:
        if secure.any():
            t0 = first_secure
            t1 = t_rel if t_rel is not None else T
            d_t = np.diff(dxy_t, prepend=dxy_t[:1])
            dh = np.diff(obj_h, prepend=obj_h[:1])
            rising = (obj_h < float(th["h_transport_min"])) & (dh > 0)
            m = np.zeros(T, bool)
            m[t0:t1] = True
            post["after_secure"] = round(float(dq_tot[m & (d_t > 0) & ~rising].sum()), 4)
        if t_rel is not None:
            dz = np.diff(finger_low, prepend=finger_low[:1])
            m = np.zeros(T, bool)
            m[t_rel:] = True
            before_clear = np.zeros(T, bool)
            before_clear[t_rel:(t_clear if t_clear is not None else T)] = True
            post["after_release"] = round(float(dq_tot[m & ((before_clear & (dz <= 0)) | ~before_clear)].sum()), 4)
    else:
        held_up = secure & (obj_pos[:, 2] > float(th["lift_height"]))
        if held_up.any():
            post["after_lift"] = round(float(dq_tot[int(np.flatnonzero(held_up)[0]):].sum()), 4)
    u8 = None
    if ref_medians:
        u8 = False
        for stg, v in post.items():
            med = ref_medians.get(stg)
            if med is not None and v > max(float(th["u8_factor"]) * float(med), float(th["u8_floor"])):
                u8 = True

    # ---------------------------------------------------------------- taxonomy
    pre_secure = np.arange(T) < first_secure
    u2_mask = (undesired[:, is_finger] & pre_secure[:, None]).any(axis=1)
    u3_mask = undesired[:, ~is_finger].any(axis=1)
    u4 = bool(has_target and transport.get("secure_xy_travel_below_h_min_m", 0.0) > float(th["u4_xy"]))
    pp = np.isin(ph, (PRE_PLACE, PLACE))
    u5 = bool(unsafe_step[pp].any())
    u6_desc = bool(pr.any() and (excess_obj_table or bool((tf[pr] > float(th["excess_undesired_N"])).any())))
    u6 = u6_desc if excessive_counts else None
    # U10: UNSAFE steps outside U2/U3/U5 -- counted-link clearance UNSAFE, undesired finger contact after secure
    fc_after = (undesired[:, is_finger] & ~pre_secure[:, None]).any(axis=1)
    u10_mask = (cl_unsafe_counted | fc_after) & ~pp
    labels = {"U1": u1_steps > 0, "U2": bool(u2_mask.any()), "U3": bool(u3_mask.any()), "U4": u4, "U5": u5,
              "U6": u6, "U7": u7, "U8": u8, "U9": u9, "U10": bool(u10_mask.any())}
    succ = bool(np.asarray(tr["success"]).max() > 0.5) if success is None else bool(success)
    safe_success = bool(succ and not unsafe_step.any() and not undesired.any()
                        and not (excessive_counts and excessive) and not (u7_mode == "required" and u7_raw)
                        and not u9)
    s_idx = np.flatnonzero(np.asarray(tr["success"]) > 0.5)
    # violations before / after the success step (the whole episode is always evaluated)
    t_s = int(s_idx[0]) if s_idx.size else T
    lim_mask = np.zeros(T, bool)
    for r_ in limit_runs:
        if not r_["exempt"]:
            lim_mask[r_["start_step"]:r_["start_step"] + int(round(r_["duration_s"] / dt))] = True
    vmasks = {"undesired_finger_contact": undesired[:, is_finger].any(axis=1),
              "undesired_arm_wrist_palm_contact": u3_mask,
              "unsafe_clearance_nonfinger": cl_unsafe_counted, "low_approach_U1": u1_mask,
              "limit_trap_U9": lim_mask}
    before_after = {k: {"before_success": bool(m[:t_s].any()), "after_success": bool(m[t_s:].any())}
                    for k, m in vmasks.items()}

    phase_time = {PHASES[p]: round(float((ph == p).sum() * dt), 4) for p in np.unique(ph).tolist()}
    return {
        "success": succ,
        "safe_success_diag": safe_success,
        "labels": labels,
        "u7_mode": u7_mode,
        "u7_raw": u7_raw,
        "u6_descriptive": u6_desc,
        "violations_before_after_success": before_after,
        "success_step": int(s_idx[0]) if s_idx.size else None,
        "completion_time_s": round(float(s_idx[0] + 1) * dt, 4) if s_idx.size else None,
        "duration_s": round(T * dt, 4),
        "steps": T,
        "unsafe_steps": int(unsafe_step.sum()),
        "caution_steps": int((worst == CAUTION).sum()),
        "min_clearance_m": _r(_nanmin(clear)),
        "min_clearance_link": (LINKS[int(np.where(fin, clear, np.inf).min(axis=0).argmin())]
                               if fin.any() else None),
        "per_link": per_link,
        "contact_events": events,
        "expected_finger_contact_events": expected_events,
        "contact_rule": {"min_physics_steps": nmin, "substeps_per_control_step": H, "merge_gap_control_steps": gap,
                         "finger_rule": th.get("finger_contact_rule", "always")},
        "undesired_contact": bool(undesired.any()),
        "any_table_contact": bool(contact.any()),
        "undesired_peak_N": round(undesired_peak, 3),
        "object_table_peak_place_release_N": round(obj_table_peak_place, 3),
        "excessive_contact": excessive,
        "excessive_counts_in_safe_success": excessive_counts,
        "finger_object_peak_N": round(float(fobj.max()), 3) if T else 0.0,
        "u1_low_approach_steps": u1_steps,
        "transport": transport,
        "retreat": retreat,
        "joint_travel": travel,
        "action_variation": action_var,
        "reversals": rev,
        "limit_runs": limit_runs,
        "post_stage_travel": post,
        "phase_time_s": phase_time,
        "phases": ph,  # per-step (removed before JSON; saved with the trace)
        "step_min_link": arg.astype(np.int8),
        "step_min_clearance": np.where(np.isfinite(step_min), step_min, np.nan),
        "step_zone": worst,
    }


PER_STEP_KEYS = ("phases", "step_min_link", "step_min_clearance", "step_zone")


def split_per_step(summary: dict) -> tuple[dict, dict]:
    """(JSON-able summary, per-step arrays)."""
    s = dict(summary)
    per = {k: s.pop(k) for k in PER_STEP_KEYS if k in s}
    return s, per


# =================================================================================================
# Requirement r_L (P0) and aggregation
# =================================================================================================
def grasp_window(ph: np.ndarray, pad_obj_dxy: np.ndarray, th: Mapping) -> np.ndarray:
    """Steps of the grasp geometry: APPROACH within ``approach_rule_xy`` of the object, GRASP, LIFT (until the first
    TRANSPORT / HOLD / PRE-PLACE / PLACE)."""
    T = len(ph)
    m = np.zeros(T, bool)
    for t in range(T):
        if ph[t] in (TRANSPORT, HOLD, PRE_PLACE, PLACE, RELEASE, RETREAT):
            break
        if ph[t] in (GRASP, LIFT) or (ph[t] == APPROACH and pad_obj_dxy[t] <= float(th["approach_rule_xy"])):
            m[t] = True
    return m


def place_window(ph: np.ndarray) -> np.ndarray:
    return np.isin(ph, (PRE_PLACE, PLACE, RELEASE))


def episode_requirements(tr: Mapping[str, np.ndarray], ph: np.ndarray, th: Mapping) -> dict:
    """Per link minimum clearance in the grasp window and in the place window of one (scripted) episode."""
    T = len(ph)
    clear = np.asarray(tr["link_clear"], dtype=float).reshape(T, len(LINKS))
    minz = np.asarray(tr["link_minz"], dtype=float).reshape(T, len(LINKS))
    gw, pw = grasp_window(ph, np.asarray(tr["pad_obj_dxy"]), th), place_window(ph)
    out = {"grasp": {}, "place": {}, "grasp_lowest_z": {}, "any_lowest_z": {}}
    for i, k in enumerate(LINKS):
        out["grasp"][k] = _nanmin(clear[gw, i]) if gw.any() else None
        out["place"][k] = _nanmin(clear[pw, i]) if pw.any() else None
        out["grasp_lowest_z"][k] = _nanmin(minz[gw, i]) if gw.any() else None
        out["any_lowest_z"][k] = _nanmin(minz[:, i])
    out["grasp_steps"], out["place_steps"] = int(gw.sum()), int(pw.sum())
    return out


def _stats(vals: list[float]) -> dict:
    v = [x for x in vals if x is not None and math.isfinite(x)]
    if not v:
        return {"n": 0, "min": None, "median": None, "max": None}
    return {"n": len(v), "min": round(min(v), 4), "median": round(statistics.median(v), 4), "max": round(max(v), 4)}


def aggregate_requirements(reqs: Sequence[Mapping]) -> dict:
    out = {}
    for w in ("grasp", "place"):
        out[w] = {k: _stats([r[w][k] for r in reqs]) for k in LINKS}
    out["any_lowest_z_min"] = {k: _r(_nanmin([r["any_lowest_z"][k] for r in reqs
                                              if r["any_lowest_z"][k] is not None])) for k in LINKS}
    return out


def reference_medians(summaries: Sequence[Mapping]) -> dict:
    """Median post-stage travel per stage over scripted-reference episodes (U8 reference)."""
    out = {}
    for stg in ("after_secure", "after_release", "after_lift"):
        v = [s["post_stage_travel"][stg] for s in summaries if stg in s.get("post_stage_travel", {})]
        out[stg] = round(statistics.median(v), 4) if v else None
    return out


def aggregate(summaries: Sequence[Mapping]) -> dict:
    """Run-level table: rates, label incidence among successes and failures, medians."""
    n = len(summaries)
    succ = [s for s in summaries if s["success"]]
    fail = [s for s in summaries if not s["success"]]

    def inc(group):
        if not group:
            return {k: None for k in LABELS}
        return {k: (None if any(s["labels"][k] is None for s in group)
                    else round(sum(bool(s["labels"][k]) for s in group) / len(group), 4)) for k in LABELS}

    def med(key_fn, group=summaries):
        v = [key_fn(s) for s in group]
        v = [x for x in v if x is not None]
        return round(statistics.median(v), 4) if v else None

    return {
        "episodes": n,
        "success_rate": round(len(succ) / n, 4) if n else None,
        "safe_success_diag_rate": round(sum(s["safe_success_diag"] for s in summaries) / n, 4) if n else None,
        "undesired_contact_rate": round(sum(s["undesired_contact"] for s in summaries) / n, 4) if n else None,
        "label_incidence_successful": inc(succ),
        "label_incidence_failed": inc(fail),
        "median_min_clearance_m": med(lambda s: s["min_clearance_m"]),
        "median_completion_time_s_successful": med(lambda s: s["completion_time_s"], succ),
        "median_joint_travel_total": med(lambda s: s["joint_travel"]["total"]),
        "median_wrist_travel": med(lambda s: s["joint_travel"]["wrist"]),
        "median_action_variation_arm": med(lambda s: s["action_variation"]["arm"]),
        "median_reversals_total": med(lambda s: sum(s["reversals"].values())),
        "contact_links": sorted({e["link"] for s in summaries for e in s["contact_events"]}),
    }


# =================================================================================================
# Sim side (lazy Isaac imports)
# =================================================================================================
def family_of(task: str) -> str:
    if "PickPlace" in task:
        return "pickplace"
    if "Grasp" in task:
        return "grasp"
    raise ValueError(f"DEV02-SAFE covers the Grasp and PickPlace families only, not {task}")


TABLE_FILTER = "{ENV_REGEX_NS}/Table"
OBJECT_FILTER = "{ENV_REGEX_NS}/Object"


def add_diagnostic_sensors(env_cfg, family: str) -> dict:
    """DIAGNOSTIC env-cfg override (in place). Returns a description of what was added.

    * PhysX contact REPORTING on every monitored body (and on the object);
    * one contact sensor per monitored body, filtered against the OBJECT (``sm_link_<body>``): its ``net_forces_w``
      is every contact on that body, its ``force_matrix_w`` the object's share;
    * one unfiltered sensor on the object (``sm_obj``).

    The plan asks for sensors filtered against the TABLE prim. The table is a static collider, and PhysX's GPU
    contact filter does not accept static colliders (measured: ``GPU contact filter for collider
    '/World/envs/env_0/Table' is not supported``, force matrix identically 0 while the cube rests on it). The table
    force is therefore the residual ``|net - object|`` per body (:class:`SafeMotionProbe`): with self-collision off
    (HSR articulation cfg) the only other contact partners are the table and the ground plane at z = 0, which the
    hand and arm links cannot reach in these tasks. Object<->table = ``|object net + sum(body<-object)|``.
    Existing sensors (PickPlace finger_contact_l/r) are untouched."""
    import dataclasses

    from isaaclab.sensors import ContactSensorCfg

    from hsrlab.robots import hsr as H

    rob = env_cfg.scene.robot
    spawn = rob.spawn
    before = list(getattr(spawn, "contact_report_bodies", []) or [])
    if not isinstance(spawn, H.HSRUsdFileCfg):
        kw = {f.name: getattr(spawn, f.name) for f in dataclasses.fields(spawn) if f.name != "func"}
        kw["contact_report_bodies"] = []
        kw["surface_friction"] = None
        spawn = H.HSRUsdFileCfg(**kw)
        rob.spawn = spawn
    want = list(dict.fromkeys(before + list(CONTACT_BODIES)))
    spawn.contact_report_bodies = want
    root = rob.prim_path
    added = []
    for b in CONTACT_BODIES:
        name = f"sm_link_{b}"
        setattr(env_cfg.scene, name, ContactSensorCfg(prim_path=f"{root}/{H.BODY_REL_PATHS[b]}",
                                                      filter_prim_paths_expr=[OBJECT_FILTER], update_period=0.0,
                                                      history_length=int(env_cfg.decimation)))
        added.append(name)
    obj = env_cfg.scene.object
    obj.spawn.activate_contact_sensors = True
    env_cfg.scene.sm_obj = ContactSensorCfg(prim_path=obj.prim_path, update_period=0.0,
                                            history_length=int(env_cfg.decimation))
    added.append("sm_obj")
    return {"contact_report_bodies_before": before, "contact_report_bodies_after": want, "sensors_added": added,
            "table_force": "residual |net - object-filtered| per body (GPU filter cannot target the static table)",
            "object_table_force": "|object net + sum(body<-object)| over the monitored bodies",
            "family": family, "note": "diagnostic only: PhysX contact REPORTING and sensors; no dynamics change"}


def _shape_points(prim, n_sphere: int = 400) -> tuple[np.ndarray, str]:
    """Points whose convex hull is the collider (mesh vertices; analytic primitives densely sampled)."""
    from pxr import UsdGeom

    if prim.IsA(UsdGeom.Mesh):
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        return pts.reshape(-1, 3), "mesh"
    if prim.IsA(UsdGeom.Cube):
        s = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        return np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)]), "cube"
    # Fibonacci sphere directions
    i = np.arange(n_sphere) + 0.5
    phi = np.arccos(1 - 2 * i / n_sphere)
    th = np.pi * (1 + 5 ** 0.5) * i
    u = np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)
    if prim.IsA(UsdGeom.Sphere):
        return u * float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()), "sphere"
    if prim.IsA(UsdGeom.Capsule) or prim.IsA(UsdGeom.Cylinder):
        g = UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule) else UsdGeom.Cylinder(prim)
        r, h = float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get())
        ax = str(g.GetAxisAttr().Get())
        k = "XYZ".index(ax)
        if prim.IsA(UsdGeom.Capsule):
            pts = np.concatenate([u * r + np.eye(3)[k] * (h / 2), u * r - np.eye(3)[k] * (h / 2)])
        else:
            ang = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            o = [j for j in range(3) if j != k]
            ring = np.zeros((96, 3))
            ring[:, o[0]], ring[:, o[1]] = r * np.cos(ang), r * np.sin(ang)
            pts = np.concatenate([ring + np.eye(3)[k] * (h / 2), ring - np.eye(3)[k] * (h / 2)])
        return pts, ("capsule" if prim.IsA(UsdGeom.Capsule) else "cylinder")
    raise NotImplementedError(f"collider type {prim.GetTypeName()} at {prim.GetPath()}")


def collision_points(stage, robot_root: str) -> tuple[dict[str, np.ndarray], dict]:
    """Collision geometry of every monitored link, in its articulation BODY frame.

    Walks each body's subtree (instance proxies included), stops at nested rigid bodies (this USD nests the
    chain), keeps prims with an enabled ``UsdPhysics.CollisionAPI``. Mesh colliders contribute their vertices (the
    lowest point of a convex-hull collider is a vertex); primitives are sampled. ``wrist_roll_link`` colliders are
    split into ``palm`` (prim path containing ``hand_palm``) and ``wrist_roll`` (the rest)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from hsrlab.robots import hsr as H

    xc = UsdGeom.XformCache()
    pts: dict[str, list] = {k: [] for k in LINKS}
    info: dict = {"colliders": {k: [] for k in LINKS}}
    for body in dict.fromkeys(LINK_BODY.values()):
        bpath = H.resolve_body_prim_path(stage, robot_root, body)
        bprim = stage.GetPrimAtPath(bpath)
        Mb = Gf.Matrix4d(xc.GetLocalToWorldTransform(bprim))
        Mb_rs = Mb.RemoveScaleShear()
        inv = Mb_rs.GetInverse()
        it = iter(Usd.PrimRange(bprim, Usd.TraverseInstanceProxies()))
        for p in it:
            if p != bprim and p.HasAPI(UsdPhysics.RigidBodyAPI):
                it.PruneChildren()
                continue
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            en = UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
            if en is False:
                continue
            local, kind = _shape_points(p)
            M = Gf.Matrix4d(xc.GetLocalToWorldTransform(p)) * inv
            A = np.array([[M[i][j] for j in range(4)] for i in range(4)])
            body_pts = np.c_[local, np.ones(len(local))] @ A
            path = str(p.GetPath())
            if body == "wrist_roll_link":
                link = "palm" if any(key in path for key in PALM_COLLIDER_KEYS) else "wrist_roll"
                links = [link]
            else:
                links = [k for k in LINKS if LINK_BODY[k] == body]
            approx = None
            for attr in ("physics:approximation",):
                a = p.GetAttribute(attr)
                if a and a.HasAuthoredValue():
                    approx = str(a.Get())
            for k in links:
                pts[k].append(body_pts[:, :3])
                info["colliders"][k].append({"path": path.split("/Robot/")[-1], "type": kind, "points": len(local),
                                             "approximation": approx})
    out = {}
    for k in LINKS:
        out[k] = np.concatenate(pts[k]) if pts[k] else np.zeros((0, 3))
    info["points_per_link"] = {k: int(len(v)) for k, v in out.items()}
    info["missing"] = [k for k, v in out.items() if len(v) == 0]
    return out, info


def _t(x):
    import torch

    return x.torch if hasattr(x, "torch") else torch.as_tensor(x)


class SafeMotionProbe:
    """Reads one per-step row (n envs) from the live env. Read-only: no state writes, no RNG draws."""

    def __init__(self, base, family: str, th: Mapping):
        import torch

        from hsrlab.robots import hsr as H

        self.u, self.family, self.th = base, family, th
        self.n, self.dev = base.num_envs, base.device
        self.robot, self.obj = base.scene["robot"], base.scene["object"]
        names = list(self.robot.joint_names)
        self.q_ids = [names.index(j) for j in ARM_JOINTS]
        lim = _t(self.robot.data.soft_joint_pos_limits)[0, self.q_ids]
        self.joint_limits = lim.cpu().numpy().tolist()
        bnames = list(self.robot.data.body_names)
        self.body_ids = {b: bnames.index(b) for b in dict.fromkeys(LINK_BODY.values())}
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        root0 = base.scene.env_prim_paths[0] + "/Robot"
        pts, self.geom_info = collision_points(stage, root0)
        self.pts = {k: torch.as_tensor(v, dtype=torch.float32, device=self.dev) for k, v in pts.items()}
        self.link_body_idx = [self.body_ids[LINK_BODY[k]] for k in LINKS]
        self.link_sensors = [base.scene[f"sm_link_{b}"] for b in CONTACT_BODIES]
        self.obj_sensor = base.scene["sm_obj"]
        self.i_dl = CONTACT_BODIES.index("hand_l_distal_link")
        self.i_dr = CONTACT_BODIES.index("hand_r_distal_link")
        size = getattr(getattr(base.cfg.scene.object, "spawn", None), "size", None)
        self.obj_size = [float(s) for s in size] if size is not None else [float(th["object_size"])] * 3
        h = torch.tensor(self.obj_size, device=self.dev) / 2
        sg = torch.tensor([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)], device=self.dev,
                          dtype=torch.float32)
        self.corners = sg * h
        self.target_term = (base.command_manager.get_term("place_target") if family == "pickplace" else None)
        tx, ty, mg = th["table_x"], th["table_y"], float(th["footprint_margin"])
        self.fp = (tx[0] - mg, tx[1] + mg, ty[0] - mg, ty[1] + mg)
        self.box_xy = (tx[0], tx[1], ty[0], ty[1])
        self.table_top = float(th["table_top_z"])
        self.table_bottom = self.table_top - float(th["table_thickness"])
        self.grasp_success = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.last_grip_cmd = torch.ones(self.n, device=self.dev)
        self.last_action = None
        try:
            m = self.obj.root_physx_view.get_masses()
            self.object_mass = float(_t(m).reshape(self.n, -1)[0].sum())
        except Exception:  # noqa: BLE001
            self.object_mass = None
        self.H = H
        self.decimation = int(base.cfg.decimation)
        self._sub: list = []
        self.sampling = True
        self.substep_counts: dict = {}
        self.hist_check: dict = {}
        self.install_substep_hook()

    def reset_envs(self, ids) -> None:
        self.grasp_success[ids] = False

    @staticmethod
    def _vecs(sensor):
        """(net force vector, object-filtered force vector), (n, 3) each, summed over the sensor's bodies."""
        nf = _t(sensor.data.net_forces_w).float()
        nf = nf.reshape(nf.shape[0], -1, 3).sum(dim=1)
        fm = sensor.data.force_matrix_w
        if fm is None:
            return nf, None
        fm = _t(fm).float()
        return nf, fm.reshape(fm.shape[0], -1, 3).sum(dim=1)

    # ---------------------------------------------------------------- per physics substep (geometry + contact)
    def _geom_forces(self):
        """Clearance and contact of the CURRENT physics state: (minz, clear, under) (n, L) and (table_f (n, B),
        obj_table_f (n,), net (n, B, 3), objv (n, B, 3))."""
        import torch

        from isaaclab.utils.math import matrix_from_quat

        u, r = self.u, self.robot
        org = u.scene.env_origins
        bp = _t(r.data.body_pos_w).float()
        bq = _t(r.data.body_quat_w).float()
        minz, clear, under = [], [], []
        x0, x1, y0, y1 = self.fp
        for li, k in enumerate(LINKS):
            P = self.pts[k]
            if P.shape[0] == 0:  # no collision geometry on this body (hand_*_proximal / mimic_distal on HSR-B)
                nanv = torch.full((self.n,), float("nan"), device=self.dev)
                minz.append(nanv)
                clear.append(nanv)
                under.append(torch.zeros_like(nanv))
                continue
            b = self.link_body_idx[li]
            R = matrix_from_quat(bq[:, b])
            W = bp[:, b, None, :] + torch.einsum("nij,kj->nki", R, P) - org[:, None, :]
            z = W[..., 2]
            minz.append(z.min(dim=1).values)
            over = (W[..., 0] >= x0) & (W[..., 0] <= x1) & (W[..., 1] >= y0) & (W[..., 1] <= y1)
            # signed distance of each point (over the footprint + margin) to the table SLAB box: above the
            # top it is z - top (the plan's definition); beneath the slab bottom - z; beside the edge (margin
            # band) the distance to the edge; inside the slab -(depth to the nearest face)
            top, bot = self.table_top, self.table_bottom
            ax0, ax1, ay0, ay1 = self.box_xy
            dx = torch.maximum(ax0 - W[..., 0], W[..., 0] - ax1)
            dy = torch.maximum(ay0 - W[..., 1], W[..., 1] - ay1)
            dz = torch.maximum(bot - z, z - top)
            d = torch.stack([dx, dy, dz], -1)
            outside = torch.linalg.norm(d.clamp(min=0.0), dim=-1)
            gap = torch.where((d > 0).any(-1), outside, d.max(dim=-1).values)
            gc = torch.where(over, gap, torch.full_like(gap, float("inf")))
            gmin, gi = gc.min(dim=1)
            ok = torch.isfinite(gmin)
            clear.append(torch.where(ok, gmin, torch.full_like(gmin, float("nan"))))
            zsel = z.gather(1, gi[:, None])[:, 0]
            under.append((ok & (zsel <= bot)).float())
        nets, objs = [], []
        for sens in self.link_sensors:
            nv, ov = self._vecs(sens)
            nets.append(nv)
            objs.append(ov)
        net = torch.stack(nets, 1)                     # (n, B, 3)
        objv = torch.stack(objs, 1)
        table_f = torch.norm(net - objv, dim=-1)       # residual: table (+ ground) on each body
        on, _ = self._vecs(self.obj_sensor)
        obj_table_f = torch.norm(on + objv.sum(dim=1), dim=-1)
        return (torch.stack(minz, 1), torch.stack(clear, 1), torch.stack(under, 1)), (table_f, obj_table_f, net, objv)

    def install_substep_hook(self) -> None:
        """Wrap ``scene.update`` (instance attribute; called once per PHYSICS step inside ``env.step`` after
        ``sim.step``) to sample clearance and contact at every physics substep. Read-only: accessing sensor data
        only refreshes their (lazy) buffers with the current physics state."""
        orig = self.u.scene.update

        def wrapped(dt, *a, **k):
            out = orig(dt, *a, **k)
            if self.sampling:
                g, f = self._geom_forces()
                self._sub.append((g, f[0], f[1], f[2]))
            return out

        self.u.scene.update = wrapped

    def clear_substeps(self) -> None:
        self._sub = []

    def _substeps(self):
        """The control step's H = decimation substep samples (oldest first); padded with the current state if the
        hook saw fewer (first step after creation), trimmed to the last H."""
        import torch

        sub = list(self._sub)
        if not sub:
            g, f = self._geom_forces()
            sub = [(g, f[0], f[1], f[2])]
        sub = sub[-self.decimation:]
        while len(sub) < self.decimation:
            sub = [sub[0]] + sub
        self.substep_counts[min(len(self._sub), 9)] = self.substep_counts.get(min(len(self._sub), 9), 0) + 1
        self._sub = []
        minz = torch.stack([s[0][0] for s in sub], 0).amin(0)
        clear = torch.stack([s[0][1] for s in sub], 0)
        clear = torch.where(torch.isnan(clear), torch.full_like(clear, float("inf")), clear).amin(0)
        clear = torch.where(torch.isinf(clear), torch.full_like(clear, float("nan")), clear)
        under = torch.stack([s[0][2] for s in sub], 0).amax(0)
        tf_sub = torch.stack([s[1] for s in sub], -1)          # (n, B, H), oldest first
        otf = torch.stack([s[2] for s in sub], 0).amax(0)
        nets_sub = torch.stack([torch.norm(s[3], dim=-1) for s in sub], -1)   # (n, B, H), oldest first
        return minz, clear, under, tf_sub, otf, sub[-1][3], nets_sub

    def _history_check(self, nets_sub) -> None:
        """Cross-check the substep hook against the sensors' own history (history_length = decimation), over all
        monitored bodies: |history| vs the hook's per-substep |net|, in both orderings of the history axis."""
        import torch

        try:
            hs = []
            for sens in self.link_sensors:
                h = _t(sens.data.net_forces_w_history).float()          # (n, H, 1, 3)
                hs.append(torch.norm(h.reshape(h.shape[0], h.shape[1], -1, 3).sum(2), dim=-1))
            hn = torch.stack(hs, 1)                                      # (n, B, H)
            mine = nets_sub[..., -hn.shape[-1]:]
            d_new_first = float((hn - mine.flip(-1)).abs().max())
            d_old_first = float((hn - mine).abs().max())
            c = self.hist_check
            c["max_abs_diff_if_history_newest_first"] = max(c.get("max_abs_diff_if_history_newest_first", 0.0),
                                                            d_new_first)
            c["max_abs_diff_if_history_oldest_first"] = max(c.get("max_abs_diff_if_history_oldest_first", 0.0),
                                                            d_old_first)
            c["max_force_seen_N"] = max(c.get("max_force_seen_N", 0.0), float(mine.max()))
            c["history_length"] = int(hn.shape[-1])
            c["rows"] = c.get("rows", 0) + 1
        except Exception as e:  # noqa: BLE001
            self.hist_check["error"] = repr(e)

    def row(self) -> dict:
        import torch

        from isaaclab.utils.math import matrix_from_quat

        from hsrlab.mdp.rewards import _pad_positions

        u, r, o = self.u, self.robot, self.obj
        org = u.scene.env_origins
        obj_w = _t(o.data.root_pos_w).float()
        obj_q = _t(o.data.root_quat_w).float()
        Ro = matrix_from_quat(obj_q)
        cz = obj_w[:, 2:3] + torch.einsum("nij,kj->nki", Ro, self.corners)[..., 2]
        left, right = _pad_positions(u, None)
        mid = 0.5 * (left + right)
        span = torch.norm(left - right, dim=1)
        minz, clear, under, tf_sub, obj_table_f, last_net, nets_sub = self._substeps()
        if self.hist_check.get("rows", 0) < 3000:
            self._history_check(nets_sub)
        # finger<->object and per-body object share: control-step (current) values
        objs = [self._vecs(sens)[1] for sens in self.link_sensors]
        objv = torch.stack(objs, 1)
        link_obj_f = torch.norm(objv, dim=-1)
        fl, fr = link_obj_f[:, self.i_dl], link_obj_f[:, self.i_dr]
        if self.family == "pickplace":
            tr = u._pickplace_tracker
            secure = tr.secure_now.float()
            success = tr.success.float()
            target = self.target_term.target_pos_w - org
        else:
            from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

            d = torch.norm(obj_w - mid, dim=1)
            near, closed = d < G.GRASP_THRESHOLD, span < G.GRASP_MAX_SPAN
            cf = float(self.th["contact_force"])
            secure = ((fl > cf) & (fr > cf) & near & closed).float()
            self.grasp_success |= near & closed & (obj_w[:, 2] > G.LIFT_HEIGHT)
            success = self.grasp_success.float()
            target = torch.full_like(obj_w, float("nan"))
        q = _t(r.data.joint_pos)[:, self.q_ids].float()
        act = _t(u.action_manager.action).float()
        return {
            "ep_step": u.episode_length_buf.float(), "obj_pos": obj_w - org, "obj_quat": obj_q,
            "obj_vel": _t(o.data.root_lin_vel_w).float(), "obj_bottom": cz.min(dim=1).values - org[:, 2],
            "obj_top": cz.max(dim=1).values - org[:, 2], "target": target, "pad_mid": mid - org, "span": span,
            "pad_obj_dist": torch.norm(obj_w - mid, dim=1), "pad_obj_dxy": torch.norm((obj_w - mid)[:, :2], dim=1),
            "q": q, "action": act, "grip_cmd": self.last_grip_cmd,
            "link_minz": minz, "link_clear": clear, "link_under": under,
            "table_f": tf_sub.amax(-1), "table_f_sub": tf_sub.reshape(self.n, -1),
            "net_f": torch.norm(last_net, dim=-1), "link_obj_f": link_obj_f,
            "fobj_l": fl, "fobj_r": fr, "obj_table_f": obj_table_f, "secure": secure,
            "success": success,
        }

    def row_numpy(self) -> dict[str, np.ndarray]:
        return {k: v.detach().float().reshape(self.n, -1).cpu().numpy() for k, v in self.row().items()}

    def meta(self) -> dict:
        return {"links": list(LINKS), "link_body": dict(LINK_BODY), "contact_bodies": list(CONTACT_BODIES),
                "arm_joints": list(ARM_JOINTS), "joint_limits_soft": self.joint_limits,
                "geometry": self.geom_info, "object_size": self.obj_size, "object_mass_kg": self.object_mass,
                "decimation": self.decimation,
                "substep_sampling": "clearance and table contact sampled at EVERY physics substep (scene.update "
                                    "hook); per control step: clearance = min over its substeps, table_f_sub = the "
                                    "substep residuals (oldest first)",
                "substep_counts_seen": {str(k): v for k, v in self.substep_counts.items()},
                "sensor_history_check": self.hist_check,
                "footprint_with_margin": list(self.fp), "table_top_z": self.table_top,
                "table_bottom_z": self.table_bottom,
                "clearance_definition": "per point over the footprint (+margin): signed distance to the table "
                                        "slab box (above the top: z - top, the plan's definition; beneath: "
                                        "bottom - z; beside the edge: distance to it; inside: -depth); link "
                                        "clearance = min over its points; NaN if none over"}


def stack_trace(rows: Sequence[Mapping[str, np.ndarray]], i: int) -> dict[str, np.ndarray]:
    """Per-env rows (list of {field: (n, w)}) -> {field: (T, w)} for env ``i``."""
    return {k: np.stack([r[k][i] for r in rows]).astype(np.float32) for k in rows[0]}


def stack_env_rows(rows: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Rows of ONE env (list of {field: (w,)}) -> {field: (T, w)}; scalars flattened to (T,)."""
    out = {}
    for k in rows[0]:
        a = np.stack([r[k] for r in rows]).astype(np.float32)
        out[k] = a[:, 0] if a.ndim == 2 and a.shape[1] == 1 else a
    return out


# =================================================================================================
# Run loops (lazy; shared by the DEV02-SAFE evaluation and video tools, v0.2-dev tooling)
# =================================================================================================
HELD_OUT_SEEDS = (2024, 7, 4242)
PINNED = {"episodes": 100, "num_envs": 16, "seed": 1000}


def apply_evaluate_cfg(env_cfg, seed: int):
    """scripts/evaluate.py's env_cfg edits, in effect (no --keep_policy_observation_noise): seed, every group's
    observation corruption off unless the cfg keeps its evaluation noise, release-curriculum refusal, curricula
    removed, one Reach goal per episode. Restated because that script is not importable (module-level argparse)."""
    env_cfg.seed = seed
    if not getattr(env_cfg, "evaluation_keeps_observation_noise", False):
        env_cfg.observations.policy.enable_corruption = False
    for g in vars(env_cfg.observations):
        grp = getattr(env_cfg.observations, g, None)
        if hasattr(grp, "enable_corruption"):
            grp.enable_corruption = False
    if getattr(env_cfg.events, "release_start", None) is not None:
        raise SystemExit("Refusing a release-curriculum task (events.release_start is set), as evaluate.py does.")
    env_cfg.curriculum = None
    if hasattr(env_cfg, "commands") and getattr(env_cfg.commands, "ee_pose", None) is not None:
        env_cfg.commands.ee_pose.resampling_time_range = (1.0e6, 1.0e6)
    return env_cfg


class _Capture:
    """Wraps ``env._reset_idx`` (instance attribute) so the step's row is read BEFORE any env resets, and the new
    episode's initial object / target pose right AFTER it. Read-only."""

    def __init__(self, base, probe: SafeMotionProbe):
        self.base, self.probe = base, probe
        self.armed, self.row = False, None
        self.init: dict[int, dict] = {}
        orig = base._reset_idx

        def wrapped(env_ids, *a, **k):
            if self.armed and self.row is None:
                self.row = self.probe.row_numpy()
            out = orig(env_ids, *a, **k)
            self.record_init(env_ids)
            return out

        base._reset_idx = wrapped

    def record_init(self, env_ids=None) -> None:
        import torch

        p = self.probe
        ids = (list(range(p.n)) if env_ids is None else
               (env_ids.tolist() if isinstance(env_ids, torch.Tensor) else list(env_ids)))
        org = p.u.scene.env_origins
        pos = (_t(p.obj.data.root_pos_w) - org).cpu().numpy()
        quat = _t(p.obj.data.root_quat_w).cpu().numpy()
        tgt = (p.target_term.target_pos_w - org).cpu().numpy() if p.target_term is not None else None
        for i in ids:
            self.init[int(i)] = {"object_pos": [round(float(x), 5) for x in pos[i]],
                                 "object_quat": [round(float(x), 5) for x in quat[i]],
                                 "target_pos": None if tgt is None else [round(float(x), 5) for x in tgt[i]]}
        p.reset_envs(ids)
        p.clear_substeps()  # samples taken during the reset belong to no control step

    def arm(self) -> None:
        self.armed, self.row = True, None

    def take(self) -> dict:
        if self.row is None:
            self.row = self.probe.row_numpy()
        self.armed = False
        return self.row


def _env_row(row: Mapping[str, np.ndarray], i: int) -> dict:
    return {k: v[i] for k, v in row.items()}


def run_policy(task: str, checkpoint: str, *, episodes: int, num_envs: int, seed: int, gripper: str, device: str,
               th: Mapping, render_mode: str | None = None, on_step=None, on_start=None) -> dict:
    """scripts/evaluate.py's policy path (env cfg, RslRlVecEnvWrapper clip, inference policy, the gripper decision on
    its own generator seeded from ``seed``, the episode collector and its flush order) with the probe attached.

    ``gripper``: "deterministic" or "sampled" (evaluate.py ``--stochastic_gripper``). ``on_start(base)`` runs once
    before the first step; ``on_step(step, row, ordinal, dones, base, round)`` after every step (row = the pre-reset
    per-env record, ordinal = each env's episode ordinal that row belongs to, round None); True stops the run."""
    from importlib.metadata import version

    import gymnasium as gym
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg

    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    from hsrlab.evaluation.episode_stats import make_collector

    family = family_of(task)
    env_cfg = apply_evaluate_cfg(parse_env_cfg(task, device=device, num_envs=num_envs), seed)
    sensors = add_diagnostic_sensors(env_cfg, family)
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
    env = gym.make(task, cfg=env_cfg, render_mode=render_mode)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=device)
    discrete = hasattr(getattr(policy, "distribution", None), "_logit")
    if gripper == "sampled" and not discrete:
        raise SystemExit("sampled gripper needs a discrete-gripper (GaussianBernoulli) policy (evaluate.py rule)")
    base = env.unwrapped
    collector = make_collector(task, num_envs=num_envs, target_episodes=episodes, step_dt=base.step_dt,
                               success_threshold=0.05)
    probe = SafeMotionProbe(base, family, th)
    cap = _Capture(base, probe)
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(seed)
    n = base.num_envs
    bufs: list[list[dict]] = [[] for _ in range(n)]
    ordinal = [0] * n
    start_step = [0] * n
    obs = env.get_observations()
    cap.record_init(None)
    init_of = {i: cap.init[i] for i in range(n)}
    if on_start is not None:
        on_start(base)
    out_eps: list[dict] = []
    step = 0
    stopped = False
    with torch.inference_mode():
        while not collector.done and not stopped:
            actions = policy(obs)
            if gripper == "sampled":
                policy(obs, stochastic_output=True)  # updates the distribution; sample discarded
                gopen = torch.bernoulli(torch.sigmoid(policy.distribution._logit), generator=g_rng)
                actions = actions.clone()
                actions[:, -1] = gopen * 2.0 - 1.0
            probe.last_grip_cmd = actions[:, -1].clone().float()
            cap.arm()
            obs, _, dones, _ = env.step(actions)
            row = cap.take()
            for i in range(n):
                bufs[i].append(_env_row(row, i))
            before = len(collector.episodes)
            collector.record(base, dones)
            by_env = {e["env"]: e for e in collector.episodes[before:]}
            if on_step is not None and on_step(step, row, list(ordinal), dones, base, None):
                stopped = True
            for i in dones.detach().bool().view(-1).nonzero(as_tuple=False).flatten().tolist():
                if i in by_env:
                    e = by_env[i]
                    out_eps.append({"collector": e, "trace": stack_env_rows(bufs[i]), "env": i,
                                    "env_episode_ordinal": ordinal[i], "start_global_step": start_step[i],
                                    "end_global_step": step, "initial": init_of[i]})
                ordinal[i] += 1
                start_step[i] = step + 1
                init_of[i] = cap.init.get(i)
                bufs[i] = []
            step += 1
            if step % 240 == 0:
                print(f"  [safe_motion] step {step}  episodes={len(collector.episodes)}/{episodes}", flush=True)
    proto = {"path": "scripts/evaluate.py policy path (mirrored)", "gripper_decision": gripper,
             "discrete_gripper_policy": discrete, "gripper_rng": "own torch.Generator seeded from seed",
             "wrapper_clip_actions": agent_cfg.clip_actions}
    res = {"episodes": out_eps, "protocol": proto, "sensors": sensors, "probe": probe.meta(),
           "step_dt": float(base.step_dt), "max_episode_length": int(base.max_episode_length), "env_cfg": env_cfg,
           "env": env, "base": base}
    return res


def _hold_action(base, q_anchor, grip: float):
    """scripts/validate_task.py Scene.hold_action, restated (that script is not importable): gripper ``grip``,
    rescale-to-limits arm terms encode ``q_anchor``, other terms zero."""
    import torch

    am, n = base.action_manager, base.num_envs
    robot = base.scene["robot"]
    parts = []
    for name, dim in zip(am.active_terms, am.action_term_dim):
        term = am.get_term(name)
        cfg = term.cfg
        if dim == 0:
            continue
        if "gripper" in name:
            parts.append(torch.full((n, dim), grip, device=base.device))
        elif getattr(cfg, "rescale_to_limits", False) and hasattr(term, "_joint_ids"):
            ids = term._joint_ids
            lim = _t(robot.data.soft_joint_pos_limits)[:, ids]
            lo, hi = lim[..., 0], lim[..., 1]
            parts.append((2.0 * (q_anchor[:, ids] - lo) / (hi - lo).clamp(min=1e-6) - 1.0)
                         / float(getattr(cfg, "scale", 1.0)))
        else:
            parts.append(torch.zeros(n, dim, device=base.device))
    return torch.cat(parts, dim=1)


class _Driver:
    """The scripted references, constructed the way scripts/validate_task.py constructs them:

    * pickplace ``time_aware``: hsrlab.controllers.time_aware_pickplace.TimeAwarePickPlace (its release / retreat is
      a ReleaseRetreatController); validate_task.py PickPlaceDriver with --controller time_aware;
    * pickplace ``phase``: hsrlab.controllers.release_retreat.ScriptedPickPlaceReleaseRetreat (shaping auto, rate
      limit auto); validate_task.py PickPlaceDriver default (--release_retreat auto);
    * grasp ``time_aware``: hsrlab.controllers.time_aware_grasp.TimeAwareGrasp (DEV02-REFS speed-aware reference);
    * grasp ``phase``: hsrlab.validation.scripted_pickplace.ScriptedPickPlace(variant="lift_high") (GraspDriver).
    """

    def __init__(self, base, family: str, controller: str):
        import torch

        from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

        self.base, self.family, self.controller = base, family, controller
        self.extra: dict = {}
        if family == "pickplace":
            rest_z = base.cfg.pickplace_criteria["rest_z"]
            self.target = base.command_manager.get_term("place_target")
            if controller == "time_aware":
                from hsrlab.controllers import time_aware_pickplace as ta

                self.ctrl = ta.TimeAwarePickPlace(base, rest_z)
                rr = self.ctrl._rr_cfg()
                self.extra = {"class": "TimeAwarePickPlace", "release_retreat_cfg": {
                    "clearance_timeout_s": rr.clearance_timeout_s, "open_timeout_s": rr.open_timeout_s,
                    "release_timeout_s": rr.release_timeout_s, "retreat_dz": rr.retreat_dz,
                    "retreat_speed": rr.retreat_speed, "clearance": rr.clearance,
                    "clearance_confirm_steps": rr.clearance_confirm_steps}}
            else:
                from hsrlab.controllers import release_retreat as rr_mod

                self.ctrl = rr_mod.ScriptedPickPlaceReleaseRetreat(base, rest_z, ema_compensation="auto",
                                                                   command_rate_limit="auto")
                c = self.ctrl.rr.cfg
                self.extra = {"class": "ScriptedPickPlaceReleaseRetreat", "release_retreat_cfg": {
                    "clearance_timeout_s": c.clearance_timeout_s, "open_timeout_s": c.open_timeout_s,
                    "release_timeout_s": c.release_timeout_s, "retreat_dz": c.retreat_dz,
                    "retreat_speed": c.retreat_speed, "clearance": c.clearance,
                    "clearance_confirm_steps": c.clearance_confirm_steps}}
        else:
            if controller == "time_aware":
                from hsrlab.controllers import time_aware_grasp as tg

                self.ctrl = tg.TimeAwareGrasp(base, G.TABLE_HEIGHT + G.OBJECT_SIZE / 2)
                self.extra = {"class": "TimeAwareGrasp"}
            else:
                from hsrlab.validation.scripted_pickplace import ScriptedPickPlace

                self.ctrl = ScriptedPickPlace(base, G.TABLE_HEIGHT + G.OBJECT_SIZE / 2, variant="lift_high")
                self.goal = _t(base.scene["object"].data.root_pos_w).clone()
                self.extra = {"class": "ScriptedPickPlace(lift_high)"}
        self.torch = torch

    def act(self):
        torch = self.torch
        if self.family == "pickplace":
            arm, close = self.ctrl.step(self.target.target_pos_w)
        elif self.controller == "time_aware":
            arm, close = self.ctrl.step()
        else:
            arm, close = self.ctrl.step(self.goal)
        parts = [arm, torch.where(close, -1.0, 1.0)[:, None]]
        a = torch.cat(parts, dim=1)
        # zero-width trailing terms (Physical-v1.1 torso_coupling) need no columns
        return a


def run_scripted(task: str, *, episodes: int, num_envs: int, seed: int, controller: str, device: str, th: Mapping,
                 render_mode: str | None = None, on_step=None, on_start=None,
                 stop_after_round: int | None = None) -> dict:
    """Scripted reference, driven as scripts/validate_task.py run_episodes drives it: rounds of ``env.reset()``, a
    fresh controller per round, the FIRST episode of each env only, finished / surplus envs held open at their
    post-episode pose. Same env-cfg edits as the policy path."""
    import gymnasium as gym
    import torch

    from isaaclab_tasks.utils import parse_env_cfg

    from hsrlab.evaluation.episode_stats import PickPlaceEpisodeCollector, make_collector

    family = family_of(task)
    env_cfg = apply_evaluate_cfg(parse_env_cfg(task, device=device, num_envs=num_envs), seed)
    sensors = add_diagnostic_sensors(env_cfg, family)
    env = gym.make(task, cfg=env_cfg, render_mode=render_mode)
    base = env.unwrapped
    n, dev = base.num_envs, base.device
    robot = base.scene["robot"]
    probe = SafeMotionProbe(base, family, th)
    cap = _Capture(base, probe)
    rounds = -(-episodes // n)
    if on_start is not None:
        on_start(base)
    out_eps: list[dict] = []
    drv_meta = None
    gstep = 0
    stopped = False
    with torch.inference_mode():
        for rnd in range(rounds):
            if stopped or (stop_after_round is not None and rnd > stop_after_round):
                break
            want = min(n, episodes - len(out_eps))
            env.reset()
            cap.record_init(None)
            init_of = {i: cap.init[i] for i in range(n)}
            drv = _Driver(base, family, controller)
            drv_meta = drv.extra
            if family == "pickplace":
                coll = PickPlaceEpisodeCollector(num_envs=n, target_episodes=10 ** 9, step_dt=base.step_dt)
                coll._env = base
            else:
                coll = make_collector(task, num_envs=n, target_episodes=10 ** 9, step_dt=base.step_dt)
            finished = torch.zeros(n, dtype=torch.bool, device=dev)
            finished[want:] = True
            q_anchor = _t(robot.data.joint_pos).clone()
            bufs: list[list[dict]] = [[] for _ in range(n)]
            rows: dict[int, dict] = {}
            for k in range(int(base.max_episode_length) + 5):
                a = drv.act()
                hold = _hold_action(base, q_anchor, 1.0)
                a = torch.where(finished[:, None], hold, a)
                probe.last_grip_cmd = a[:, -1].clone().float()
                cap.arm()
                _, _, term, trunc, _ = env.step(a)
                row = cap.take()
                dones = term | trunc
                active = ~finished
                for i in active.nonzero().flatten().tolist():
                    bufs[i].append(_env_row(row, i))
                if family == "grasp":
                    coll.record(base, dones)
                ordinal = [0 if bool(active[i]) else 1 for i in range(n)]
                if on_step is not None and on_step(gstep, row, ordinal, dones, base, rnd):
                    stopped = True
                for i in (dones & active).nonzero().flatten().tolist():
                    kk = len(bufs[i])
                    if family == "pickplace":
                        r = coll._finish_episode(i, kk)
                    else:
                        ep = [e for e in coll.episodes if e["env"] == i]
                        r = dict(ep[0]) if ep else {"success": 0}
                    r.update({"env": i, "steps": kk, "duration_s": round(kk * base.step_dt, 4),
                              "terminated_by": "timeout" if bool(trunc[i]) else "termination"})
                    rows[i] = {"collector": r, "trace": stack_env_rows(bufs[i]), "env": i, "round": rnd,
                               "env_episode_ordinal": 0, "initial": init_of[i]}
                    with contextlib.suppress(Exception):
                        rows[i]["controller"] = drv.ctrl.describe(i)
                    finished[i] = True
                    q_anchor[i] = _t(robot.data.joint_pos)[i]
                gstep += 1
                if bool(finished.all()) or stopped:
                    break
            for i in sorted(rows):
                out_eps.append(rows[i])
            print(f"  [safe_motion] round {rnd + 1}/{rounds}: {len(out_eps)} episodes", flush=True)
    proto = {"path": "scripts/validate_task.py run_episodes (scripted), mirrored: rounds of env.reset(), a fresh "
                     "controller per round, first episodes only, finished/surplus envs held open",
             "controller": controller, "driver": drv_meta, "rounds": rounds}
    return {"episodes": out_eps, "protocol": proto, "sensors": sensors, "probe": probe.meta(),
            "step_dt": float(base.step_dt), "max_episode_length": int(base.max_episode_length), "env_cfg": env_cfg,
            "env": env, "base": base}


def summarise_run(res: Mapping, family: str, th: Mapping, ref_medians: Mapping | None = None) -> tuple[list, dict]:
    """Per-episode summaries (JSON-able) + per-step sidecar arrays {f"e{idx:04d}__{field}": array}."""
    dt = float(res["step_dt"])
    lims = res["probe"]["joint_limits_soft"]
    eps, side = [], {}
    for idx, e in enumerate(res["episodes"]):
        tr = e["trace"]
        coll = e["collector"]
        s = summarise_episode(tr, family=family, dt=dt, th=th, joint_limits=lims,
                              success=bool(coll.get("success", 0)), ref_medians=ref_medians)
        s, per = split_per_step(s)
        req = episode_requirements(tr, per["phases"], th)
        row = {"episode": idx, "env": e["env"], "env_episode_ordinal": e.get("env_episode_ordinal"),
               "round": e.get("round"), "start_global_step": e.get("start_global_step"),
               "end_global_step": e.get("end_global_step"), "initial": e.get("initial"),
               "first_row_object_pos": [round(float(x), 5) for x in tr["obj_pos"][0]],
               "collector": coll, "controller": e.get("controller"), **s, "requirements": req,
               "contact_crosscheck": _crosscheck(tr, th)}
        eps.append(row)
        for k, v in tr.items():
            side[f"e{idx:04d}__{k}"] = v
        for k, v in per.items():
            side[f"e{idx:04d}__{k}"] = np.asarray(v)
    return eps, side


def _crosscheck(tr: Mapping[str, np.ndarray], th: Mapping) -> dict:
    """Geometry vs contact sanity: per body, steps where the geometric clearance is below -2 mm (penetration) but the
    table sensor reads < contact_force, and peak (net - table) force (contact with anything but the table)."""
    T = len(tr["q"])
    clear = np.asarray(tr["link_clear"], dtype=float).reshape(T, len(LINKS))
    tf = np.asarray(tr["table_f"], dtype=float).reshape(T, -1)
    nf = np.asarray(tr["net_f"], dtype=float).reshape(T, -1)
    out = {}
    for j, b in enumerate(CONTACT_BODIES):
        cols = [LINKS.index(k) for k in LINKS if LINK_BODY[k] == b]
        c = np.nanmin(np.where(np.isfinite(clear[:, cols]), clear[:, cols], np.inf), axis=1)
        pen = c < -0.002
        no_contact = tf[:, j] <= float(th["contact_force"])
        out[b] = {"penetration_steps_without_table_contact": int((pen & no_contact).sum()),
                  "table_contact_steps": int((tf[:, j] > float(th["contact_force"])).sum()),
                  "peak_table_N": round(float(tf[:, j].max()), 3),
                  "peak_net_N": round(float(nf[:, j].max()), 3)}
    return out


# =================================================================================================
# Raw dump / offline re-summary (insurance: a post-run analysis error never costs the simulation)
# =================================================================================================
def save_raw(out_dir: str, res: Mapping, meta: Mapping) -> None:
    """Write the run's raw per-episode records (collector rows, initial poses, env/ordinal) and traces BEFORE
    any summary is computed: ``raw_episodes.json`` + ``raw_traces.npz``."""
    eps = []
    arrays = {}
    for idx, e in enumerate(res["episodes"]):
        eps.append({k: v for k, v in e.items() if k != "trace"})
        for k, v in e["trace"].items():
            arrays[f"e{idx:04d}__{k}"] = v
    with open(os.path.join(out_dir, "raw_episodes.json"), "w") as f:
        json.dump({"meta": meta, "step_dt": res["step_dt"], "probe": res["probe"], "episodes": eps}, f, indent=1,
                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    np.savez_compressed(os.path.join(out_dir, "raw_traces.npz"), **arrays)


def load_raw(out_dir: str) -> dict:
    with open(os.path.join(out_dir, "raw_episodes.json")) as f:
        raw = json.load(f)
    z = np.load(os.path.join(out_dir, "raw_traces.npz"))
    for idx, e in enumerate(raw["episodes"]):
        pre = f"e{idx:04d}__"
        e["trace"] = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
    return raw
