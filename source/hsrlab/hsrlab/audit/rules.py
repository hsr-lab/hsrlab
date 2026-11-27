# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Pure-python audit rules. No Isaac Lab, no torch, no numpy: every function here takes plain
numbers, lists and dicts so it can be unit-tested without a simulator (``tests/test_audit_rules.py``).

Each detector is named after the defect class it exists to catch:

* **N45** -- a prismatic joint's velocity limit that is a rad->deg conversion of a plausible m/s
  value (``0.2 m/s -> 11.459``), or simply faster than any HSR prismatic joint can move.
  :func:`prismatic_velocity_verdict`, :func:`deg_conversion_source`.
* **N42** -- an HSR-C variant whose actuator configs differ from its HSR-B parent's (a rebuild
  reinstated defaults). :func:`actuator_diffs`, :func:`nearest_hsrb_parent`.
* **N44** -- placeholder inertials: zero / near-zero mass, zero or non-PD inertia, tensors that
  violate the triangle inequality, known vendor placeholder values (0.015, 1e-3), identical
  isotropic tensors shared across links, and a radius of gyration larger than the body.
  :func:`inertial_findings`.
* **partial velocity table** -- a ``velocity_limit_sim`` dict that names some joints of its group
  and not others; Isaac Lab then writes 0.0 to the others (measured 2026-10-31).
  :func:`velocity_table_coverage`.
* **N32** -- an action path that never writes ``torso_lift_joint``. :func:`writes_torso`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence

RAD2DEG = 180.0 / math.pi

#: The fastest prismatic joint on the HSR (vendor URDF ``odom_x/y``-free): arm_lift 0.2 m/s,
#: torso 0.1 m/s. Anything above 2 m/s on a prismatic joint is not an HSR value.
PRISMATIC_MAX_PLAUSIBLE = 2.0

#: Vendor URDF velocity limits, the "intended source" when no provenance YAML is present.
#: ``hsrb4s.urdf`` (third_party/hsr_description), checked against the generated URDF 2026-10-31.
VENDOR_VELOCITY_LIMITS = {
    "arm_lift_joint": 0.2, "torso_lift_joint": 0.1,
    "arm_flex_joint": 1.2, "arm_roll_joint": 2.0, "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5,
    "head_pan_joint": 1.0, "head_tilt_joint": 1.0, "hand_motor_joint": 1.0,
}

#: The physical-v1 arm table (contract: the full table, always).
PHYSICAL_V1_ARM_TABLE = {"arm_lift_joint": 0.2, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
                         "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}
#: The v0 PickPlace "declared" table (N45: arm_lift 11.459).
BENCHMARK_V0_VELLIMIT_TABLE = {"arm_lift_joint": 11.459, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
                               "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}
N45_VALUE = 11.459

#: Isotropic tensor values the vendor URDFs ship as placeholders (HSR-B 0.015; HSR-C 1e-3).
KNOWN_PLACEHOLDER_INERTIAS = (0.015, 0.001)

#: Observation functions that read simulator ground truth no real HSR can produce.
PRIVILEGED_FUNCS = frozenset({
    "finger_object_forces", "pickplace_stage_flags", "nav_stage_flags", "mobile_stage_flags",
    "root_lin_vel_w", "root_ang_vel_w", "root_quat_w", "root_pos_w", "root_state_w",
    "ee_position_error_vec", "base_pose_e", "base_pose_env", "obstacle_positions_flat",
    "body_incoming_wrench", "contact_forces",
})
#: Actor-side observations that are simulator ground truth standing in for a perception stack
#: (noised in training). Not privileged in the critic-only sense, but not an encoder either.
PERCEPTION_STANDIN_FUNCS = frozenset({
    "object_position_b", "object_position_base", "object_ee_offset", "object_ee_offset_base",
    "object_target_offset", "object_target_offset_after_grasp", "obstacles_in_base_frame",
    "goal_in_base_frame", "base_velocity_b", "base_velocity_base",
})


# ---------------------------------------------------------------------------------------------
# N45: prismatic velocity units
# ---------------------------------------------------------------------------------------------
def deg_conversion_source(value: float, plausible_max: float = PRISMATIC_MAX_PLAUSIBLE) -> float | None:
    """If ``value`` is ``x * 180/pi`` for a round, plausible m/s ``x``, return ``x``; else None.

    ``11.459156 -> 0.2``, ``11.459 -> 0.2``, ``5.729578 -> 0.1``, ``114.59156 -> 2.0``.
    """
    if value is None or not math.isfinite(value) or value <= 0:
        return None
    x = value / RAD2DEG
    r = round(x, 2)
    if 0 < r <= plausible_max and abs(x - r) <= 5e-5 * max(1.0, x):
        return r
    return None


def prismatic_velocity_verdict(joint: str, value: float | None, source: float | None = None,
                               plausible_max: float = PRISMATIC_MAX_PLAUSIBLE) -> tuple[bool, str]:
    """``(ok, detail)`` for one prismatic joint's velocity limit (m/s).

    Fails when the value exceeds ``plausible_max``, is a rad->deg conversion of a plausible value,
    or differs from ``source`` (the intended value, if known) by the factor 180/pi.
    """
    if value is None:
        return False, f"{joint}: no velocity limit (unlimited)"
    if not math.isfinite(value) or value >= 1e30:
        return False, f"{joint}: velocity limit {value:g} m/s (effectively unlimited)"
    conv = deg_conversion_source(value, plausible_max)
    if source is not None and abs(value - source * RAD2DEG) <= 1e-3 * value and abs(value - source) > 1e-9:
        return False, (f"{joint} = {value:.6g} m/s = {source:g} x 180/pi -- the intended {source:g} m/s "
                       f"passed through a rad->deg conversion on a prismatic joint")
    if value > plausible_max:
        why = (f" = {conv:g} x 180/pi (rad->deg conversion applied to a prismatic joint)" if conv else "")
        return False, f"{joint} = {value:.6g} m/s{why}; > {plausible_max:g} m/s is not an HSR prismatic speed"
    if source is not None and abs(value - source) > max(1e-6, 1e-3 * source):
        return False, f"{joint} = {value:.6g} m/s, intended {source:g} m/s"
    return True, f"{joint} = {value:.6g} m/s" + (f" (intended {source:g})" if source is not None else "")


def effective_follower_bound(follower_limit: float, leader_limit: float, ratio: float) -> float:
    """Speed bound of a joint mimicking a leader at ``ratio``: min(own limit, ratio x leader's)."""
    return min(follower_limit, abs(ratio) * leader_limit)


# ---------------------------------------------------------------------------------------------
# velocity_limit_sim coverage (partial dict zeroes the others)
# ---------------------------------------------------------------------------------------------
def velocity_table_coverage(group_joints: Sequence[str], table) -> tuple[str, list[str], list[str]]:
    """Classify an actuator group's ``velocity_limit_sim``.

    Returns ``(kind, uncovered_joints, dead_keys)``: ``kind`` is ``"absent"`` (None: the asset's
    limits apply), ``"scalar"``, ``"complete"`` or ``"partial"``. Keys are regexes, as Isaac Lab
    resolves them (``re.fullmatch``). ``dead_keys`` match no joint of the group.
    """
    if table is None:
        return "absent", [], []
    if isinstance(table, (int, float)):
        return "scalar", [], []
    keys = list(table)
    covered = {j for j in group_joints for k in keys if re.fullmatch(k, j)}
    dead = [k for k in keys if not any(re.fullmatch(k, j) for j in group_joints)]
    uncovered = [j for j in group_joints if j not in covered]
    return ("partial" if uncovered else "complete"), uncovered, dead


def resolve_table(group_joints: Sequence[str], table) -> dict[str, float | None]:
    """Per-joint value of a scalar-or-regex-dict table (None where not covered)."""
    if table is None:
        return {j: None for j in group_joints}
    if isinstance(table, (int, float)):
        return {j: float(table) for j in group_joints}
    out: dict[str, float | None] = {}
    for j in group_joints:
        out[j] = next((float(v) for k, v in table.items() if re.fullmatch(k, j)), None)
    return out


# ---------------------------------------------------------------------------------------------
# N42: HSR-C variant actuators must equal the HSR-B parent's
# ---------------------------------------------------------------------------------------------
HSRB_PARENT_PREFIXES = ("HSRPickPlace", "HSRReach", "HSRGrasp", "HSRNavigation", "HSRMobile")


def is_hsrc_variant(cls_or_name) -> bool:
    name = cls_or_name if isinstance(cls_or_name, str) else cls_or_name.__name__
    return "HSRC" in name


def nearest_hsrb_parent(cls) -> type | None:
    """The nearest MRO ancestor that is an HSR-B task config (same rule as an internal data folder (test_hsrc_variants))."""
    for c in cls.__mro__[1:]:
        if c.__name__.startswith(HSRB_PARENT_PREFIXES) and "HSRC" not in c.__name__:
            return c
    return None


def actuator_diffs(child: Mapping[str, Mapping], parent: Mapping[str, Mapping]) -> list[str]:
    """Human-readable differences between two ``{group: actuator_cfg.to_dict()}`` maps."""
    out = []
    for g in sorted(set(child) ^ set(parent)):
        out.append(f"group `{g}` only in {'variant' if g in child else 'parent'}")
    for g in sorted(set(child) & set(parent)):
        a, b = child[g], parent[g]
        for k in sorted(set(a) | set(b)):
            if a.get(k) != b.get(k):
                out.append(f"`{g}`.{k}: parent {b.get(k)!r} -> variant {a.get(k)!r}")
    return out


# ---------------------------------------------------------------------------------------------
# N44: inertials
# ---------------------------------------------------------------------------------------------
def _sym3(t: Sequence[float]) -> list[list[float]]:
    if len(t) == 9:
        m = [list(t[0:3]), list(t[3:6]), list(t[6:9])]
    elif len(t) == 3 and not isinstance(t[0], (int, float)):
        m = [list(r) for r in t]
    elif len(t) == 3:
        m = [[t[0], 0.0, 0.0], [0.0, t[1], 0.0], [0.0, 0.0, t[2]]]
    elif len(t) == 6:  # ixx, ixy, ixz, iyy, iyz, izz
        m = [[t[0], t[1], t[2]], [t[1], t[3], t[4]], [t[2], t[4], t[5]]]
    else:
        raise ValueError(f"cannot read an inertia tensor from {len(t)} values")
    return [[0.5 * (m[i][j] + m[j][i]) for j in range(3)] for i in range(3)]


def eigvals_sym3(t: Sequence[float]) -> list[float]:
    """Eigenvalues (ascending) of a symmetric 3x3 tensor, closed form (no numpy)."""
    a = _sym3(t)
    p1 = a[0][1] ** 2 + a[0][2] ** 2 + a[1][2] ** 2
    if p1 == 0.0:
        return sorted([a[0][0], a[1][1], a[2][2]])
    q = (a[0][0] + a[1][1] + a[2][2]) / 3.0
    p2 = (a[0][0] - q) ** 2 + (a[1][1] - q) ** 2 + (a[2][2] - q) ** 2 + 2 * p1
    p = math.sqrt(p2 / 6.0)
    b = [[(a[i][j] - (q if i == j else 0.0)) / p for j in range(3)] for i in range(3)]
    det_b = (b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
             - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
             + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]))
    r = max(-1.0, min(1.0, det_b / 2.0))
    phi = math.acos(r) / 3.0
    e1 = q + 2 * p * math.cos(phi)
    e3 = q + 2 * p * math.cos(phi + 2 * math.pi / 3)
    e2 = 3 * q - e1 - e3
    return sorted([e1, e2, e3])


def _is_isotropic(t: Sequence[float], rel: float = 1e-6) -> float | None:
    a = _sym3(t)
    off = max(abs(a[0][1]), abs(a[0][2]), abs(a[1][2]))
    d = [a[0][0], a[1][1], a[2][2]]
    if off <= rel * max(abs(x) for x in d) and max(d) - min(d) <= rel * max(abs(x) for x in d):
        return d[0]
    return None


def inertial_findings(bodies: Iterable[Mapping], virtual: Iterable[str] = (),
                      known_estimates: Iterable[str] = (), near_zero_mass: float = 2e-3,
                      rg_limit_no_extent: float = 0.5, shared_min: int = 3) -> list[dict]:
    """Audit per-body mass properties.

    ``bodies``: dicts with ``name``, ``mass`` (kg), ``inertia`` (9 row-major, 6 upper, 3 diagonal,
    or 3x3, kg m^2 about the COM) and optionally ``extent`` ([dx, dy, dz] m of the body's OWN
    geometry). ``virtual``: bodies that are modelling artefacts (the planar-base links).
    ``known_estimates``: bodies whose tensors are documented engineering estimates
    (``urdf_patch._PLACEHOLDER_INERTIA_FIXES``): a set of names, or ``{name: (mass, ixx)}`` -- with
    the mapping form a body counts as the documented estimate only if its values match (the same
    link names exist on HSR-C, where they carry the vendor placeholder instead).

    Returns dicts ``{body, problem, cls, detail}`` with ``cls`` in report classes. Problems:
    ``zero_mass`` / ``non_pd_inertia`` (structural), ``near_zero_mass`` / ``triangle`` /
    ``vendor_placeholder`` / ``rg_exceeds_body`` (physical), ``shared_isotropic`` (gap, or
    physical if it also matches a vendor placeholder value), ``virtual_body`` (gap).
    """
    bodies = list(bodies)
    virtual = set(virtual)
    if isinstance(known_estimates, Mapping):
        known = set()
        for b in bodies:
            ref = known_estimates.get(b["name"])
            iso_b = _is_isotropic(b["inertia"]) if b.get("inertia") is not None else None
            if ref is not None and iso_b is not None and abs(float(b["mass"]) - ref[0]) <= 1e-6 + 1e-4 * ref[0] \
                    and abs(iso_b - ref[1]) <= 1e-12 + 1e-4 * ref[1]:
                known.add(b["name"])
    else:
        known = set(known_estimates)
    out: list[dict] = []
    iso_groups: dict[tuple, list[str]] = {}
    for b in bodies:
        name, m = b["name"], float(b["mass"])
        t = b["inertia"]
        if name in virtual:
            out.append(dict(body=name, problem="virtual_body", cls="gap",
                            detail=f"{name}: virtual planar-base link, m={m:g} kg (ABSTRACTED, not a robot part)"))
            continue
        if m <= 0.0 or not math.isfinite(m):
            out.append(dict(body=name, problem="zero_mass", cls="structural", detail=f"{name}: mass {m:g} kg"))
            continue
        ev = eigvals_sym3(t)
        if min(ev) <= 0.0:
            out.append(dict(body=name, problem="non_pd_inertia", cls="structural",
                            detail=f"{name}: principal inertias {[f'{e:.3g}' for e in ev]} (zero or not positive definite)"))
            continue
        if m < near_zero_mass:
            out.append(dict(body=name, problem="near_zero_mass", cls="physical",
                            detail=f"{name}: mass {m:g} kg (< {near_zero_mass:g} kg)"))
        if ev[2] > (ev[0] + ev[1]) * (1 + 1e-6):
            out.append(dict(body=name, problem="triangle", cls="physical",
                            detail=f"{name}: principal inertias {[f'{e:.3g}' for e in ev]} violate I3 <= I1 + I2 (no real mass distribution)"))
        iso = _is_isotropic(t)
        if iso is not None and any(abs(iso - p) <= 1e-9 + 1e-6 * p for p in KNOWN_PLACEHOLDER_INERTIAS):
            out.append(dict(body=name, problem="vendor_placeholder", cls="physical",
                            detail=f"{name}: isotropic {iso:g} kg m^2 at m={m:g} kg -- the vendor placeholder value"))
        rg = math.sqrt(ev[2] / m)
        ext = b.get("extent")
        if ext:
            size = math.sqrt(sum(float(e) ** 2 for e in ext))
            if size > 0 and rg > size:
                out.append(dict(body=name, problem="rg_exceeds_body", cls="physical",
                                detail=f"{name}: radius of gyration {rg:.3g} m > body diagonal {size:.3g} m (m={m:g} kg, Imax={ev[2]:.3g})"))
        elif rg > rg_limit_no_extent:
            out.append(dict(body=name, problem="rg_exceeds_body", cls="physical",
                            detail=f"{name}: radius of gyration {rg:.3g} m > {rg_limit_no_extent:g} m (m={m:g} kg, Imax={ev[2]:.3g}); no geometry extent available"))
        if iso is not None:
            iso_groups.setdefault((round(m, 9), round(iso, 12)), []).append(name)
    for (m, iso), names in sorted(iso_groups.items()):
        if len(names) < shared_min:
            continue
        estimates = [n for n in names if n in known]
        unknown = [n for n in names if n not in known]
        if any(abs(iso - p) <= 1e-9 + 1e-6 * p for p in KNOWN_PLACEHOLDER_INERTIAS):
            out.append(dict(body=",".join(names), problem="shared_isotropic", cls="physical",
                            detail=f"{len(names)} links share the vendor placeholder tensor {iso:g} kg m^2 at m={m:g} kg: "
                                   f"{', '.join(names)}"))
        elif unknown:
            out.append(dict(body=",".join(names), problem="shared_isotropic", cls="physical",
                            detail=f"{len(names)} links share one isotropic tensor {iso:g} kg m^2 at m={m:g} kg "
                                   f"(placeholder fill, not documented as an estimate): {', '.join(unknown)}"))
        else:
            out.append(dict(body=",".join(names), problem="shared_isotropic", cls="gap",
                            detail=f"{len(names)} links share isotropic {iso:g} kg m^2 at m={m:g} kg -- documented "
                                   f"engineering-estimate fill (urdf_patch), not vendor data: {', '.join(estimates)}"))
    return out


# ---------------------------------------------------------------------------------------------
# actions / observations
# ---------------------------------------------------------------------------------------------
def writes_torso(action_terms: Mapping[str, Mapping]) -> list[str]:
    """Names of action terms that write ``torso_lift_joint`` (N32). ``action_terms`` values are dicts
    with ``class_type`` (str) and ``joint_names`` (list or None); wrappers carry ``wrapped``."""
    out = []
    for name, t in action_terms.items():
        while isinstance(t, Mapping) and isinstance(t.get("wrapped"), Mapping):
            t = t["wrapped"]
        cls = str(t.get("class_type", ""))
        joints = t.get("joint_names") or []
        if "TorsoCoupled" in cls or any(re.fullmatch(j, "torso_lift_joint") for j in joints if isinstance(j, str)):
            out.append(name)
    return out


def classify_obs_term(func_name: str) -> str:
    """``privileged`` | ``perception_standin`` | ``proprioceptive``."""
    base = func_name.rsplit(":", 1)[-1].rsplit(".", 1)[-1]
    if base in PRIVILEGED_FUNCS:
        return "privileged"
    if base in PERCEPTION_STANDIN_FUNCS:
        return "perception_standin"
    return "proprioceptive"


# ---------------------------------------------------------------------------------------------
# profiles and verdicts
# ---------------------------------------------------------------------------------------------
def _close(a: Mapping[str, float], b: Mapping[str, float], tol: float = 1e-6) -> bool:
    return set(a) == set(b) and all(abs(float(a[k]) - float(b[k])) <= tol for k in a)


def arm_profile(table, asset_arm_lift: float | None = None) -> str:
    """Name the robot profile an arm ``velocity_limit_sim`` belongs to.

    ``None`` table -> the asset's limits apply; with the v0.1 asset that is arm_lift 11.459.
    """
    if table is None:
        if asset_arm_lift is None or (asset_arm_lift > PRISMATIC_MAX_PLAUSIBLE
                                      and deg_conversion_source(asset_arm_lift) is not None):
            return "benchmark-v0"
        return "custom"
    if isinstance(table, Mapping):
        t = {k: float(v) for k, v in table.items()}
        if _close(t, PHYSICAL_V1_ARM_TABLE):
            return "physical-v1"
        if _close(t, BENCHMARK_V0_VELLIMIT_TABLE, 1e-3):
            return "benchmark-v0"
    return "custom"


def describe_arm_table(table, asset_limits: Mapping[str, float] | None = None) -> str:
    """One line: the per-joint arm speed ceilings that PhysX will hold, with N45 annotated."""
    joints = list(PHYSICAL_V1_ARM_TABLE)
    vals = resolve_table(joints, table)
    parts = []
    for j in joints:
        v, src = vals.get(j), "cfg"
        if v is None and table is None and asset_limits and j in asset_limits:
            v, src = asset_limits[j], "asset"
        if v is None:
            parts.append(f"{j.replace('_joint', '')} {'0.0 (zeroed: partial table)' if table is not None else 'asset'}")
            continue
        note = ""
        if j in ("arm_lift_joint", "torso_lift_joint") and deg_conversion_source(v) is not None and v > PRISMATIC_MAX_PLAUSIBLE:
            note = f" (= {deg_conversion_source(v):g}x180/pi: effectively unlimited, N45)"
        parts.append(f"{j.replace('_joint', '')} {v:g}{note}")
    origin = "velocity_limit_sim=None -> asset limits" if table is None else "velocity_limit_sim table"
    return f"{origin}: " + ", ".join(parts)


RESULT_SAME = "same-profile evaluation"
RESULT_TRANSFER = "TRANSFER / PHYSICAL-FIDELITY EVALUATION — NOT A BASELINE"
RESULT_INCOMPATIBLE = "INCOMPATIBLE"


def classify_verdict(structural_ok: bool, dynamics_ok: bool) -> tuple[str, int]:
    """``(result class, exit code)``. Structure dominates: a structural mismatch is INCOMPATIBLE
    whatever the dynamics say, because the policy cannot even be run."""
    if not structural_ok:
        return RESULT_INCOMPATIBLE, 2
    if not dynamics_ok:
        return RESULT_TRANSFER, 0
    return RESULT_SAME, 0


# ---------------------------------------------------------------------------------------------
# the source URDF next to a generated asset: intended limits and fixed-joint merging
# ---------------------------------------------------------------------------------------------
def urdf_for_usd(usd_path: str) -> str | None:
    """``generated/<name>/<name>.usda`` -> ``generated/<name>.urdf`` (the URDF the asset was built from)."""
    import os

    d = os.path.dirname(os.path.abspath(str(usd_path)))
    cand = os.path.join(os.path.dirname(d), os.path.basename(d) + ".urdf")
    return cand if os.path.isfile(cand) else None


def parse_urdf(path: str) -> dict:
    """``{"joints": {name: {type, parent, child, velocity, effort, lower, upper, mimic}}, "links": {name: mass}}``."""
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    links = {}
    for ln in root.findall("link"):
        m = ln.find("inertial/mass")
        links[ln.get("name")] = float(m.get("value")) if m is not None else 0.0
    joints = {}
    for j in root.findall("joint"):
        lim, mim = j.find("limit"), j.find("mimic")
        f = (lambda k: float(lim.get(k)) if lim is not None and lim.get(k) is not None else None)
        joints[j.get("name")] = {
            "type": j.get("type"), "parent": j.find("parent").get("link"), "child": j.find("child").get("link"),
            "velocity": f("velocity"), "effort": f("effort"), "lower": f("lower"), "upper": f("upper"),
            "mimic": (dict(mim.attrib) if mim is not None else None),
        }
    return {"joints": joints, "links": links}


def merged_link_masses(urdf: dict) -> dict[str, float]:
    """Mass each link carries after fixed-joint merging (own + every fixed-joint descendant)."""
    kids: dict[str, list[str]] = {}
    for j in urdf["joints"].values():
        if j["type"] == "fixed":
            kids.setdefault(j["parent"], []).append(j["child"])

    def total(link):
        return urdf["links"].get(link, 0.0) + sum(total(c) for c in kids.get(link, []))

    return {ln: total(ln) for ln in urdf["links"]}
