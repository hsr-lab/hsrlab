# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Reusable, simulator-free logic behind ``scripts/validate_task.py``.

Everything here is pure Python (``math`` / ``statistics`` only) so it can be unit-tested on
synthetic data without Isaac Sim (``tests/test_task_checks.py``). The script measures; this
module judges. Each judge returns plain values and a status, never prints.

Statuses, in increasing severity: ``PASS``, ``INFO``, ``WARN``, ``FAIL``. Any ``FAIL`` makes
the overall verdict ``NOT READY`` and the script exit 1.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE -- simulation only, never hardware evidence.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Sequence

PASS, INFO, WARN, FAIL = "PASS", "INFO", "WARN", "FAIL"
_SEVERITY = {PASS: 0, INFO: 0, WARN: 1, FAIL: 2}

HARDWARE_CAVEAT = "NOT HARDWARE VALIDATED"


# =================================================================================================
# Report
# =================================================================================================


@dataclass
class Check:
    section: str
    status: str
    name: str
    detail: str = ""
    data: dict = field(default_factory=dict)


class Report:
    """Ordered sections of ``STATUS name: detail`` lines plus free-form tables."""

    def __init__(self, task: str, mode: str, meta: Mapping | None = None):
        self.task, self.mode = task, mode
        self.meta = dict(meta or {})
        self.checks: list[Check] = []
        self.blocks: dict[str, list[str]] = {}
        self._order: list[str] = []
        self.data: dict = {}

    def _touch(self, section: str) -> None:
        if section not in self._order:
            self._order.append(section)

    def add(self, section: str, status: str, name: str, detail: str = "", **data) -> Check:
        if status not in _SEVERITY:
            raise ValueError(f"unknown status {status!r}")
        self._touch(section)
        c = Check(section, status, name, detail, data)
        self.checks.append(c)
        return c

    def block(self, section: str, text: str) -> None:
        """Attach preformatted text (a table) to a section, printed after its check lines."""
        self._touch(section)
        self.blocks.setdefault(section, []).append(text)

    def counts(self) -> dict[str, int]:
        out = {PASS: 0, INFO: 0, WARN: 0, FAIL: 0}
        for c in self.checks:
            out[c.status] += 1
        return out

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if c.status == FAIL]

    @property
    def warned(self) -> list[Check]:
        return [c for c in self.checks if c.status == WARN]

    def verdict(self) -> str:
        return overall_verdict([c.status for c in self.checks], [c.name for c in self.failed])

    def render(self) -> str:
        bar = "=" * 78
        out = [bar, f"validate_task  task={self.task}  mode={self.mode}"]
        for k, v in self.meta.items():
            out.append(f"  {k}: {v}")
        out.append("  EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE (simulation only)")
        out.append(bar)
        for sec in self._order:
            out.append("")
            out.append(f"--- {sec} " + "-" * max(0, 73 - len(sec)))
            for c in self.checks:
                if c.section != sec:
                    continue
                line = f"{c.status:<4}  {c.name}"
                if c.detail:
                    line += f": {c.detail}"
                out.append(line)
            for b in self.blocks.get(sec, []):
                out.append(b)
        n = self.counts()
        out.append("")
        out.append(bar)
        out.append(f"checks: {n[PASS]} PASS, {n[INFO]} INFO, {n[WARN]} WARN, {n[FAIL]} FAIL")
        out.append(f"OVERALL: {self.verdict()}")
        out.append(bar)
        return "\n".join(out)

    def to_dict(self) -> dict:
        return {
            "task": self.task,
            "mode": self.mode,
            "meta": self.meta,
            "label": "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE",
            "verdict": self.verdict(),
            "counts": self.counts(),
            "checks": [asdict(c) for c in self.checks],
            "tables": self.blocks,
            "data": self.data,
        }


def overall_verdict(statuses: Iterable[str], failed_names: Sequence[str] = ()) -> str:
    """One line. Any FAIL -> ``NOT READY: <first failing checks>``; otherwise ready-for-development,
    always qualified with ``NOT HARDWARE VALIDATED`` (this tool never touches hardware)."""
    statuses = list(statuses)
    if any(s == FAIL for s in statuses):
        names = list(failed_names)
        shown = "; ".join(names[:3]) + (f" (+{len(names) - 3} more)" if len(names) > 3 else "")
        return f"NOT READY: {shown or 'a check failed'}"
    n_warn = sum(1 for s in statuses if s == WARN)
    tail = f" ({n_warn} warning{'s' if n_warn != 1 else ''})" if n_warn else ""
    return f"READY FOR DEVELOPMENT{tail} / {HARDWARE_CAVEAT}"


def format_table(header: Sequence[str], rows: Sequence[Sequence], indent: str = "      ") -> str:
    cells = [[str(h) for h in header]] + [[_fmt(v) for v in r] for r in rows]
    widths = [max(len(r[i]) for r in cells) for i in range(len(header))]
    lines = []
    for k, r in enumerate(cells):
        lines.append(indent + "  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
        if k == 0:
            lines.append(indent + "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            return f"{v:.3g}"
        return f"{v:.3f}"
    return str(v)


# =================================================================================================
# Observation deployability
# =================================================================================================

DEPLOYABLE, PERCEIVED, PRIVILEGED, UNKNOWN = "deployable", "perceived", "privileged", "unknown"

# Encoder / forward-kinematics / own-command signals a real HSR produces.
_PROPRIOCEPTIVE = {
    "joint_pos": "joint encoders",
    "joint_pos_rel": "joint encoders",
    "joint_pos_limit_normalized": "joint encoders",
    "joint_vel": "joint encoder velocity",
    "joint_vel_rel": "joint encoder velocity",
    "last_action": "the policy's own previous action",
    "fingertip_span": "gripper encoder + forward kinematics",
    "ee_pose_b": "forward kinematics",
    "ee_position_error_vec": "command minus forward kinematics",
    "base_pose_2d": "base odometry (ABSTRACTED planar base: drift not modelled)",
}
# The task specification itself (operator-given goal).
_COMMAND = {
    "generated_commands": "task command (operator-given goal)",
    "target_position_b": "placement target (operator-given task specification)",
    "pose_command": "task command",
}
# Object state that a real robot can only get from perception.
_PERCEPTION = {
    "object_position_b": "object position (needs a perception estimate on hardware)",
    "object_ee_offset": "object minus end-effector (object part needs perception)",
    "object_target_offset": "target minus object (object part needs perception)",
}
# Signals that exist only in simulation.
_PRIVILEGED = {
    "finger_object_forces": "per-finger contact force FILTERED TO THE OBJECT (no hardware counterpart)",
    "pickplace_stage_flags": "task-tracker latches computed from privileged contact + ground-truth pose",
    "target_position_b_after_grasp": "masked by the PRIVILEGED secure_grasp latch (contact filtered to object)",
    "object_target_offset_after_grasp": "masked by the PRIVILEGED secure_grasp latch (contact filtered to object)",
    "contact_forces": "contact sensor forces",
    "body_incoming_wrench": "joint reaction wrench from the physics engine",
}
_SENSOR = {
    "hand_depth_image": "hand depth camera (sensor model, not calibrated to hardware)",
    "image": "camera image",
}
_VELOCITY_FUNCS = {"root_lin_vel_w", "root_ang_vel_w", "root_lin_vel_b", "root_ang_vel_b", "body_lin_vel_w"}
_POSE_FUNCS = {"root_pos_w", "root_quat_w", "root_pose_w", "body_pose_w"}


@dataclass
class ObsTermInfo:
    name: str
    func: str
    asset: str | None = None
    noise: float | None = None  # half-width / std of the configured noise; None = no noise model
    corruption_enabled: bool = False  # whether the group applies noise in THIS config
    dim: int | None = None


def classify_obs_term(t: ObsTermInfo) -> tuple[str, str]:
    """(category, reason) for one observation term.

    ``perceived`` = object state that a deployable system must obtain from perception; it is
    accepted as deployable only when the config attaches a noise model to it (the assumption that
    a perception module of that accuracy exists). Without noise it is ground truth -> privileged.
    """
    f = t.func
    if f in _PRIVILEGED:
        return PRIVILEGED, _PRIVILEGED[f]
    if f in _VELOCITY_FUNCS and (t.asset or "robot") != "robot":
        return PRIVILEGED, f"ground-truth velocity of '{t.asset}' (not observable on hardware)"
    if f in _POSE_FUNCS and (t.asset or "robot") != "robot":
        if t.noise is None:
            return PRIVILEGED, f"ground-truth pose of '{t.asset}' without a noise model"
        return PERCEIVED, f"pose of '{t.asset}' with +/-{t.noise:g} noise (assumes perception)"
    if f in _PERCEPTION:
        if t.noise is None:
            return PRIVILEGED, _PERCEPTION[f].split(" (")[0] + ": ground truth without a noise model"
        return PERCEIVED, f"{_PERCEPTION[f]}; noise +/-{t.noise:g}" + (
            "" if t.corruption_enabled else " (noise configured but DISABLED in this config)")
    if f in _PROPRIOCEPTIVE:
        return DEPLOYABLE, _PROPRIOCEPTIVE[f]
    if f in _COMMAND:
        return DEPLOYABLE, _COMMAND[f]
    if f in _SENSOR:
        return DEPLOYABLE, _SENSOR[f]
    return UNKNOWN, f"function '{f}' is not in the classification table"


def actor_term_status(category: str, claims_deployable: bool) -> str:
    """Severity of a term found in the ACTOR group."""
    if category == PRIVILEGED:
        return FAIL if claims_deployable else WARN
    if category == UNKNOWN:
        return WARN
    return PASS


def claims_deployable_actor(task_id: str, cfg_flag: bool | None = None) -> bool:
    """A task claims a deployable actor when its config says so, else when it is a Physical id."""
    if cfg_flag is not None:
        return bool(cfg_flag)
    return "-Physical-" in task_id


# =================================================================================================
# Reset distribution
# =================================================================================================


def scaled_range(default: float, scale: tuple[float, float], lo: float | None = None,
                 hi: float | None = None) -> tuple[float, float]:
    """Range of ``default * U(scale)`` (``reset_joints_by_scale``), clipped to [lo, hi]."""
    a, b = sorted((default * scale[0], default * scale[1]))
    if lo is not None:
        a, b = max(a, lo), max(b, lo)
    if hi is not None:
        a, b = min(a, hi), min(b, hi)
    return a, b


def offset_range(default: float, offset: tuple[float, float]) -> tuple[float, float]:
    return default + offset[0], default + offset[1]


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def check_range(samples: Sequence[float], lo: float, hi: float, tol: float = 1e-3,
                edge_frac: float = 0.1, min_samples: int = 32) -> tuple[str, str, dict]:
    """Compare sampled reset values with a configured range.

    FAIL if any sample lies outside [lo - tol, hi + tol]. WARN if, with enough samples to expect
    it, either end of the documented range is never approached (no sample within ``edge_frac`` of
    the width from that end): the event is not producing the range it claims.
    """
    xs = [float(x) for x in samples if x is not None and not math.isnan(float(x))]
    stats = {"n": len(xs), "lo": lo, "hi": hi}
    if not xs:
        return WARN, "no samples", stats
    mn, mx = min(xs), max(xs)
    stats.update(min=mn, max=mx)
    rng = f"observed [{mn:.4f}, {mx:.4f}] vs configured [{lo:.4f}, {hi:.4f}]"
    if mn < lo - tol or mx > hi + tol:
        return FAIL, rng + " -- OUTSIDE the configured range", stats
    w = hi - lo
    if w <= tol:
        return PASS, rng + " (fixed value)", stats
    if len(xs) >= min_samples:
        miss = []
        if mn > lo + edge_frac * w:
            miss.append("low end")
        if mx < hi - edge_frac * w:
            miss.append("high end")
        if miss:
            return WARN, rng + f" -- {' and '.join(miss)} never reached in {len(xs)} resets", stats
    return PASS, rng, stats


# =================================================================================================
# Reset leakage
# =================================================================================================


def ks_2samp(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Two-sample Kolmogorov-Smirnov statistic D and its asymptotic p-value (no scipy)."""
    a, b = sorted(float(x) for x in a), sorted(float(x) for x in b)
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0.0, 1.0
    i = j = 0
    d = 0.0
    while i < n and j < m:
        x = min(a[i], b[j])
        while i < n and a[i] <= x:
            i += 1
        while j < m and b[j] <= x:
            j += 1
        d = max(d, abs(i / n - j / m))
    ne = n * m / (n + m)
    lam = (math.sqrt(ne) + 0.12 + 0.11 / math.sqrt(ne)) * d
    # Kolmogorov distribution tail, summed until it converges (Numerical Recipes `probks`). For a
    # small lambda the alternating series does not converge, and p is then 1 (no evidence).
    fac, total, prev = 2.0, 0.0, 0.0
    for k in range(1, 101):
        term = fac * math.exp(-2 * k * k * lam * lam)
        total += term
        if abs(term) <= 1e-3 * prev or abs(term) <= 1e-8 * total:
            return d, min(1.0, max(0.0, total))
        fac, prev = -fac, abs(term)
    return d, 1.0


def compare_reset_feature(fresh: Sequence[float], after: Sequence[float], tol: float,
                          alpha: float = 1e-3) -> tuple[str, str, dict]:
    """Is a post-episode reset feature drawn from the fresh-reset distribution?

    Degenerate features (fresh spread <= tol: velocities, targets-minus-state, a fixed gripper)
    must match the fresh value within ``tol`` in every sample -- a deterministic quantity that
    differs after a previous episode is leakage, full stop. Spread features are compared with a
    two-sample KS test at ``alpha`` (deliberately strict so sampling noise never FAILs); the
    median-shift / envelope rule only grades a KS rejection (INFO when both are within ``tol``), it
    never FAILs on its own. A caller judging several features at once passes the per-feature alpha
    from :func:`compare_reset_features` (Bonferroni), so the family stays at the strict level.
    """
    f = [float(x) for x in fresh]
    a = [float(x) for x in after]
    info = {"n_fresh": len(f), "n_after": len(a)}
    if not f or not a:
        return INFO, "not measured", info
    fmin, fmax = min(f), max(f)
    info.update(fresh_min=fmin, fresh_max=fmax, after_min=min(a), after_max=max(a))
    if fmax - fmin <= tol:
        ref = statistics.fmean(f)
        dev = max(abs(x - ref) for x in a)
        info["max_dev"] = dev
        if dev > tol:
            return FAIL, f"fresh = {ref:.4g} (deterministic) but after-episode deviates by {dev:.4g} > {tol:g}", info
        return PASS, f"deterministic {ref:.4g}, after-episode max deviation {dev:.2g}", info
    d, p = ks_2samp(f, a)
    shift = abs(statistics.median(a) - statistics.median(f))
    outside = max(0.0, fmin - min(a), max(a) - fmax)
    info.update(ks_d=d, p=p, median_shift=shift, outside_envelope=outside, alpha=alpha)
    if p < alpha:
        if shift <= tol and outside <= tol:
            return INFO, (f"statistically different (KS D={d:.2f}, p={p:.1e}) but median shift {shift:.2g} and "
                          f"envelope excess {outside:.2g} are within {tol:g}"), info
        return FAIL, (f"distribution differs after an episode (KS D={d:.2f}, p={p:.1e}; median shift {shift:.3g}, "
                      f"outside fresh envelope by {outside:.3g})"), info
    return PASS, f"KS D={d:.2f}, p={p:.2f}", info


def is_ks_compared(fresh: Sequence[float], after: Sequence[float], tol: float) -> bool:
    """Would :func:`compare_reset_feature` judge this feature with its KS test (non-degenerate fresh spread)?"""
    f = [float(x) for x in fresh]
    return bool(f) and bool(list(after)) and max(f) - min(f) > tol


def compare_reset_features(fresh: Mapping[str, Sequence[float]], after: Mapping[str, Sequence[float]],
                           tol_of, family_alpha: float = 1e-3) -> tuple[dict[str, tuple[str, str, dict]], float, int]:
    """:func:`compare_reset_feature` over every feature present in both, as ONE leakage judgement.

    The KS tests share a family-wise ``family_alpha`` (Bonferroni over the features that are KS-compared
    in this judgement): with ~8 spread features per run, a per-feature 1e-3 gave a ~0.4-0.5 % chance per
    run of a pure-sampling FAIL (DEV02-RLEAK, internal plan). Deterministic features
    keep their exact-match rule. Returns (feature -> (status, message, info), per-feature alpha, KS count).
    """
    feats = [k for k in after if k in fresh]
    n_ks = sum(is_ks_compared(fresh[k], after[k], tol_of(k)) for k in feats)
    alpha = family_alpha / max(1, n_ks)
    out = {k: compare_reset_feature(fresh[k], after[k], tol=tol_of(k), alpha=alpha) for k in feats}
    return out, alpha, n_ks


def compare_probe(fresh: Sequence[float], after: Sequence[float], tol: float) -> tuple[str, str, dict]:
    """Behaviour after a reset (e.g. arm drift while holding the reset pose) must stay inside the fresh
    envelope widened by ``tol``. An envelope rather than a KS test: these are small physical
    magnitudes where a statistically detectable but sub-tolerance shift is not leakage."""
    f = [float(x) for x in fresh]
    a = [float(x) for x in after]
    info = {"n_fresh": len(f), "n_after": len(a)}
    if not f or not a:
        return INFO, "not measured", info
    fmin, fmax, amin, amax = min(f), max(f), min(a), max(a)
    excess = max(0.0, fmin - amin, amax - fmax)
    info.update(fresh_min=fmin, fresh_max=fmax, after_min=amin, after_max=amax, excess=excess)
    rng = f"fresh [{fmin:.4g}, {fmax:.4g}], after-episode [{amin:.4g}, {amax:.4g}]"
    if excess > tol:
        return FAIL, rng + f" -- outside the fresh envelope by {excess:.3g} > {tol:g}", info
    return PASS, rng, info


# =================================================================================================
# Reward / success alignment
# =================================================================================================


def reward_alignment(returns: Sequence[float], success: Sequence[bool]) -> tuple[str, str, dict]:
    """Success episodes must earn more than failures. WARN when they do not."""
    s = [float(r) for r, ok in zip(returns, success) if ok]
    f = [float(r) for r, ok in zip(returns, success) if not ok]
    info = {"n_success": len(s), "n_failure": len(f),
            "mean_success": statistics.fmean(s) if s else None,
            "mean_failure": statistics.fmean(f) if f else None}
    if not s or not f:
        which = "no successes" if not s else "no failures"
        return INFO, f"{which} among {len(s) + len(f)} episodes -- separation not testable", info
    overlap = sum(1 for x in f if x >= min(s)) / len(f)
    info["overlap"] = overlap
    msg = f"mean return success {info['mean_success']:.2f} (n={len(s)}) vs failure {info['mean_failure']:.2f} (n={len(f)}); " \
          f"{overlap:.0%} of failures >= the lowest success"
    if info["mean_success"] <= info["mean_failure"]:
        return WARN, msg + " -- NOT separated", info
    return PASS, msg, info


def forbidden_state_payment(term_sums: Mapping[str, Mapping[str, float]], state_steps: Mapping[str, int],
                            reference: str, forbidden: Sequence[str], dt: float,
                            explanations: Mapping[str, str] | None = None) -> list[tuple[str, str, str, dict]]:
    """Does any reward pay for a state the success criterion forbids?

    ``term_sums[state][term]`` = summed weighted per-step reward (already x dt) over the steps spent
    in ``state``; ``state_steps[state]`` = the number of such steps. A forbidden state is flagged
    WARN when its total reward RATE (per second) is at least the rate earned in the ``reference``
    (the success state); INFO lists the positive terms paying there. Unobserved states are INFO.
    """
    out = []
    explanations = explanations or {}

    def rate(state: str) -> float | None:
        n = state_steps.get(state, 0)
        if n <= 0:
            return None
        return sum(term_sums.get(state, {}).values()) / (n * dt)

    ref = rate(reference)
    for st in forbidden:
        n = state_steps.get(st, 0)
        label = f"{st} ({explanations[st]})" if st in explanations else st
        if n <= 0:
            out.append((INFO, label, "state never observed in this run -- not measurable", {"steps": 0}))
            continue
        r = rate(st)
        payers = sorted(((k, v / (n * dt)) for k, v in term_sums.get(st, {}).items() if v > 0),
                        key=lambda kv: -kv[1])
        pay = ", ".join(f"{k} {v:+.2f}/s" for k, v in payers[:4]) or "none"
        info = {"steps": n, "rate_per_s": r, "reference_rate_per_s": ref, "paying_terms": dict(payers)}
        msg = f"{n} steps, reward {r:+.2f}/s vs {reference} {ref:+.2f}/s; positive terms: {pay}" if ref is not None \
            else f"{n} steps, reward {r:+.2f}/s ({reference} never observed); positive terms: {pay}"
        if ref is not None and r >= ref:
            out.append((WARN, label, msg + " -- pays at least as much as success", info))
        elif payers:
            out.append((INFO, label, msg, info))
        else:
            out.append((PASS, label, msg, info))
    return out


# =================================================================================================
# Stages, timing
# =================================================================================================


def stage_rates(rows: Sequence[Mapping], stages: Sequence[str]) -> list[tuple[str, int, int, float]]:
    """(stage, count, n, rate) where row[stage] is truthy when the stage was reached."""
    n = len(rows)
    out = []
    for s in stages:
        k = sum(1 for r in rows if r.get(s))
        out.append((s, k, n, k / n if n else float("nan")))
    return out


def first_failed_stage(row: Mapping, stages: Sequence[str]) -> str | None:
    for s in stages:
        if not row.get(s):
            return s
    return None


def failure_breakdown(rows: Sequence[Mapping], stages: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        s = first_failed_stage(r, stages)
        if s is not None:
            out[s] = out.get(s, 0) + 1
    return out


def summarize(xs: Iterable[float | None]) -> dict:
    v = sorted(float(x) for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x)))
    if not v:
        return {"n": 0, "mean": None, "median": None, "max": None}
    return {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v), "max": v[-1]}


def phase_budget_rows(rows: Sequence[Mapping], phases: Sequence[str], planned_key: str = "planned_s",
                      actual_key: str = "actual_s", timeout_key: str = "phase_timeouts") -> list[list]:
    """Planned vs actual time per controller phase (a time-aware controller's own log).

    One row per phase: ``[phase, n, planned median, actual median, median actual/planned, actual max,
    trials whose phase timed out]``. ``n`` counts trials that entered the phase (have an actual time);
    the planned median is over the same trials. Ratios skip phases planned at 0 s.
    """
    out = []
    for p in phases:
        entered = [r for r in rows if p in (r.get(actual_key) or {})]
        pl = [r[planned_key].get(p) for r in entered if p in (r.get(planned_key) or {})]
        ac = [r[actual_key][p] for r in entered]
        ratio = [r[actual_key][p] / r[planned_key][p] for r in entered
                 if (r.get(planned_key) or {}).get(p, 0) > 0]
        hits = sum(1 for r in rows if p in (r.get(timeout_key) or []))
        out.append([p, len(entered), summarize(pl)["median"], summarize(ac)["median"], summarize(ratio)["median"],
                    summarize(ac)["max"], hits])
    return out


# =================================================================================================
# Physical: velocities, joint limits
# =================================================================================================


def velocity_verdict(achieved_peak: float, commanded_peak: float | None, limit: float | None, tol: float = 0.05,
                     over_steps: int = 0, over_steps_in_contact: int = 0, profile_limit: bool = True,
                     contact_share: float = 0.95, limit_source: str = "", physx_peak: float | None = None,
                     physx_over_steps: int = 0, physx_over_steps_in_contact: int = 0) -> tuple[str, str, dict]:
    """COMMANDED vs ACHIEVED velocity against a joint's limit.

    ACHIEVED is the DISPLACEMENT speed ``achieved_velocity_fd`` = ``|q[t] - q[t-1]| / dt_control`` per control
    step (see :class:`FDVelocityAccumulator`); ``over_steps`` / ``over_steps_in_contact`` count control steps whose
    FD speed exceeds ``limit * (1 + tol)``. PhysX ``joint_vel`` (``reported_velocity_physx``: ``physx_peak`` and its
    over-limit counts) is a DIAGNOSTIC only: it spikes during high-force held-object-on-table contact while the
    joint does not move faster than its limit (the internal DEV02-CHAT plan, Outcome: M), so it
    never produces a WARN or FAIL here.

    * COMMANDED (the joint-target rate the controller sends) above ``limit * (1 + tol)`` -> FAIL: the
      controller asks the joint for a speed the profile forbids.
    * ACHIEVED (FD) above it with the command within the limit -> WARN "contact-induced displacement overspeed,
      not commanded" when at least ``contact_share`` of the FD over-limit steps had finger contact; FAIL otherwise.
    * Against a non-profile limit (``profile_limit=False``: the USD/PhysX value on a plant that sets
      none) a FAIL is reported as WARN: there is no profile to violate.
    * PhysX peak above the cap while the FD peak is within it -> ``info["diagnostic"]`` holds a
      "DIAGNOSTIC: PhysX joint_vel spike ..." line (the caller reports it as INFO); the status is unaffected.
    """
    info = {"achieved_velocity_fd_peak": achieved_peak, "commanded_peak": commanded_peak, "limit": limit,
            "limit_source": limit_source, "over_steps": over_steps, "over_steps_in_contact": over_steps_in_contact,
            "reported_velocity_physx_peak": physx_peak, "physx_over_steps": physx_over_steps,
            "physx_over_steps_in_contact": physx_over_steps_in_contact, "diagnostic": None}
    if limit is None or limit <= 0 or math.isinf(limit):
        return INFO, f"achieved (FD) peak {achieved_peak:.3f} (no finite limit)", info
    cap = limit * (1 + tol)
    src = f" [{limit_source}]" if limit_source else ""
    cmd = "n/a" if commanded_peak is None else f"{commanded_peak:.3f}"
    msg = (f"limit {limit:.3f}{src}; COMMANDED peak {cmd}, ACHIEVED (displacement FD) peak {achieved_peak:.3f} "
           f"({achieved_peak / limit:.0%})")
    if physx_peak is not None:
        msg += f"; PhysX joint_vel peak {physx_peak:.3f} ({physx_peak / limit:.0%}, diagnostic)"
    share = over_steps_in_contact / over_steps if over_steps else 1.0
    info["contact_share"] = share
    if commanded_peak is not None and commanded_peak > cap:
        st, why = FAIL, f" -- COMMANDED exceeds the limit by >{tol:.0%}"
    elif achieved_peak > cap:
        tail = f" ({over_steps} step(s) over, {share:.0%} with finger contact)"
        if over_steps and share >= contact_share:
            st, why = WARN, " -- contact-induced displacement overspeed, not commanded" + tail
        else:
            st, why = FAIL, " -- ACHIEVED displacement overspeed not explained by contact" + tail
    else:
        st, why = PASS, ""
    if st == FAIL and not profile_limit:
        st, why = WARN, why + " (no profile limit on this plant: reported, not failed)"
    if physx_peak is not None and physx_peak > cap and achieved_peak <= cap:
        pshare = physx_over_steps_in_contact / physx_over_steps if physx_over_steps else 0.0
        info["diagnostic"] = (f"DIAGNOSTIC: PhysX joint_vel spike ({physx_peak / limit:.2f}×limit, "
                              f"{physx_over_steps} steps, {pshare:.0%} in contact); displacement speed within limit")
    return st, msg + why, info


class FDVelocityAccumulator:
    """Per-env, per-joint ACHIEVED speed from displacement, alongside PhysX ``joint_vel`` (pure python).

    Each :meth:`update` is one control step: ``achieved_velocity_fd = |q[t] - q[t-1]| / dt`` with ``dt`` the
    env's control step (``step_dt``). FD is UNDEFINED -- no value, no statistics -- when there is no valid
    previous sample: the first recorded step (round start), any step that is not ``live`` and the step after
    it, and across a ``reset`` (done step / env reset). A non-live or reset step clears the stored sample, so
    a value is never computed against a stale position. PhysX ``joint_vel`` (``reported_velocity_physx``) is
    tracked on every live step, diagnostic only.

    ``limits`` per joint (``None`` / non-finite / <= 0 = no limit: never over); over = ``> limit * (1 + tol)``.
    Statistics are lists ``[env][joint]``.
    """

    def __init__(self, n_envs: int, limits: Sequence[float | None], dt: float, tol: float = 0.05):
        if not dt or dt <= 0:
            raise ValueError(f"control dt must be > 0, got {dt!r}")
        self.n, self.J, self.dt, self.tol = int(n_envs), len(limits), float(dt), float(tol)
        self.caps = [math.inf if (v is None or v <= 0 or math.isinf(v)) else float(v) * (1 + tol) for v in limits]
        z = lambda v=0: [[v] * self.J for _ in range(self.n)]  # noqa: E731
        self.prev: list[list[float] | None] = [None] * self.n
        self.fd_peak, self.fd_samples = z(0.0), z(0)
        self.fd_over, self.fd_over_contact, self.fd_run, self.fd_run_max = z(), z(), z(), z()
        self.px_peak, self.px_over, self.px_over_contact = z(0.0), z(), z()
        self.last_fd: list[list[float | None]] = z(None)
        self.last_over: list[list[bool]] = z(False)

    def update(self, q, qd, live, contact=None, reset=None) -> list[list[float | None]]:
        """One control step. ``q`` / ``qd``: [env][joint] positions and PhysX velocities after the step;
        ``live``: [env] the step is scored (the env is in a recorded episode and the step is not its done
        step); ``contact``: [env] finger contact this step; ``reset``: [env] the env reset on this step (its
        state is the next episode's). Returns the FD speed [env][joint], ``None`` where undefined."""
        out = []
        for i in range(self.n):
            lv = bool(live[i]) and not (reset is not None and bool(reset[i]))
            con = contact is not None and bool(contact[i])
            prev, qi = self.prev[i], [float(x) for x in q[i]]
            row, orow = [None] * self.J, [False] * self.J
            if lv:
                for k in range(self.J):
                    a = abs(float(qd[i][k]))
                    self.px_peak[i][k] = max(self.px_peak[i][k], a)
                    if a > self.caps[k]:
                        self.px_over[i][k] += 1
                        self.px_over_contact[i][k] += con
                    if prev is None:
                        continue
                    v = abs(qi[k] - prev[k]) / self.dt
                    row[k] = v
                    self.fd_samples[i][k] += 1
                    self.fd_peak[i][k] = max(self.fd_peak[i][k], v)
                    over = v > self.caps[k]
                    orow[k] = over
                    if over:
                        self.fd_over[i][k] += 1
                        self.fd_over_contact[i][k] += con
                        self.fd_run[i][k] += 1
                        self.fd_run_max[i][k] = max(self.fd_run_max[i][k], self.fd_run[i][k])
                    else:
                        self.fd_run[i][k] = 0
            else:
                self.fd_run[i] = [0] * self.J
            self.prev[i] = qi if lv else None
            self.last_fd[i], self.last_over[i] = row, orow
            out.append(row)
        return out



# =================================================================================================
# Physical: torso coupling (N32 regression check; DEV02-V11, internal plan)
# =================================================================================================

#: torso q / arm_lift q (the URDF mimic; ``hsrlab.robots.hsr.TORSO_LIFT_RATIO``, restated so this module stays
#: Isaac-free; tests/test_physical_v1_1.py asserts they agree).
TORSO_COUPLING_RATIO = 0.5
TORSO_COUPLING_SETTLE_S = 1.0       # the arm_lift target must have been constant for this long
TORSO_COUPLING_HOLD_TOL = 1e-5      # m: "constant" = target range over the settle window <= this
TORSO_COUPLING_PASS_M = 0.005       # m: DEV02-N32 H1 threshold


class TorsoCouplingAccumulator:
    """Per-env |torso q - ratio x arm_lift TARGET| on SETTLED control steps (pure python).

    A step is settled when the env's arm_lift joint-position target over the last ``settle_s`` (``K =
    round(settle_s / dt)`` previous control steps plus the current one, all live and in the same episode) spans
    <= ``hold_tol``. A non-live or reset step clears the window, exactly like :class:`FDVelocityAccumulator`'s
    previous sample, so a window never crosses an episode boundary. ``samples[env]`` holds the settled errors.
    """

    def __init__(self, n_envs: int, dt: float, ratio: float = TORSO_COUPLING_RATIO,
                 settle_s: float = TORSO_COUPLING_SETTLE_S, hold_tol: float = TORSO_COUPLING_HOLD_TOL):
        if not dt or dt <= 0:
            raise ValueError(f"control dt must be > 0, got {dt!r}")
        self.n, self.dt, self.ratio, self.hold_tol = int(n_envs), float(dt), float(ratio), float(hold_tol)
        self.K = max(1, int(round(float(settle_s) / self.dt)))
        self.win: list[list[float]] = [[] for _ in range(self.n)]
        self.samples: list[list[float]] = [[] for _ in range(self.n)]

    def update(self, lift_target, torso_q, live, reset=None) -> list[float | None]:
        """One control step: ``lift_target`` / ``torso_q`` [env] after the step; ``live`` / ``reset`` as in
        :meth:`FDVelocityAccumulator.update`. Returns the settled error per env, ``None`` where not settled."""
        out: list[float | None] = []
        for i in range(self.n):
            lv = bool(live[i]) and not (reset is not None and bool(reset[i]))
            if not lv:
                self.win[i] = []
                out.append(None)
                continue
            w = self.win[i]
            w.append(float(lift_target[i]))
            if len(w) > self.K + 1:
                del w[0]
            e = None
            if len(w) == self.K + 1 and max(w) - min(w) <= self.hold_tol:
                e = abs(float(torso_q[i]) - self.ratio * w[-1])
                self.samples[i].append(e)
            out.append(e)
        return out


def torso_coupling_verdict(errors: Iterable[float], threshold: float = TORSO_COUPLING_PASS_M) -> tuple[str, str, dict]:
    """PASS when the median settled |torso - 0.5 x arm_lift target| <= ``threshold``, WARN otherwise.

    INFO when there is no settled sample (nothing to judge). Physical-v1 is expected to WARN (N32, a documented
    defect; its tasks are unchanged) and Physical-v1.1 to PASS."""
    xs = sorted(float(x) for x in errors if x is not None and x == x)
    s = summarize(xs)
    info = {"n_settled": len(xs), "median_m": s["median"], "p95_m": (xs[min(len(xs) - 1, int(0.95 * len(xs)))]
                                                                     if xs else None),
            "max_m": s["max"], "threshold_m": threshold}
    if not xs:
        return INFO, "no settled step (arm_lift target never constant for 1 s): not judged", info
    msg = (f"median |torso - {TORSO_COUPLING_RATIO} x arm_lift target| over {len(xs)} settled steps "
           f"{1000 * s['median']:.1f} mm (p95 {1000 * info['p95_m']:.1f}, max {1000 * s['max']:.1f}); "
           f"threshold {1000 * threshold:.1f} mm")
    if s["median"] <= threshold:
        return PASS, msg, info
    return WARN, msg + " -- torso target not coupled to the lift (N32)", info

def near_limit(q: float, lo: float, hi: float, frac: float = 0.02) -> bool:
    w = hi - lo
    return w > 0 and (q - lo <= frac * w or hi - q <= frac * w)


def limit_utilisation_status(fraction: float, warn_at: float = 0.25) -> str:
    """INFO normally; WARN when a joint spends a large share of the run pinned near a limit."""
    return WARN if fraction >= warn_at else INFO


def mean(xs: Sequence[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


# =================================================================================================
# DEV02-GRIP Stage B: diagnostic gripper effort caps and grip diagnostics
# (the internal DEV02-GRIP plan, Amendment 1). DIAGNOSTIC ONLY: never a registered task, never a gate
# verdict on its own. Pure python, like everything else here.
# =================================================================================================

#: The only ids a diagnostic cap may be applied to (Amendment 1: "Base: Physical-v1.1 Play ids only").
DIAG_GRIP_TASKS = ("HSR-PickPlace-Physical-Play-v1.1", "HSR-Grasp-Physical-Play-v1.1")
#: level -> (hand_{l,r}_proximal_joint cap, hand_{l,r}_distal_joint cap), N·m. S: 20 N pad force (top of the
#: A1 headline) x 90 mm / 25 mm levers; P: 40 N (upper bound).
DIAG_GRIP_LEVELS = {"S": (1.8, 0.5), "P": (3.6, 1.0)}
DIAG_GRIP_GROUP = "gripper"
DIAG_GRIP_PROXIMAL = ("hand_l_proximal_joint", "hand_r_proximal_joint")
DIAG_GRIP_DISTAL = ("hand_l_distal_joint", "hand_r_distal_joint")
DIAG_GRIP_FINGER_JOINTS = DIAG_GRIP_PROXIMAL + DIAG_GRIP_DISTAL
DIAG_GRIP_PASSIVE = ("hand_l_spring_proximal_joint", "hand_r_spring_proximal_joint",
                     "hand_l_mimic_distal_joint", "hand_r_mimic_distal_joint")
#: Held-out seeds of the Stage B runs. Free caps (--diag_grip_caps) are the descriptive dev sweep only and are
#: refused on them.
DIAG_GRIP_HELD_OUT_SEEDS = (2024, 7, 4242)
#: |applied effort| >= this x cap counts as saturated.
DIAG_GRIP_SAT_FRAC = 0.98
#: Stage A force range, every estimate's union (Amendment 1, C1), N per finger.
DIAG_GRIP_C1_RANGE_N = (9.3, 41.3)


def parse_diag_grip_caps(text: str | None) -> tuple[float, float] | None:
    """``"PROX,DIST"`` (N·m) -> (prox, dist); None -> None. Both must be finite and > 0."""
    if text is None:
        return None
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) != 2:
        raise ValueError(f"--diag_grip_caps wants PROX,DIST (two numbers, N·m), got {text!r}")
    vals = tuple(float(p) for p in parts)
    if not all(math.isfinite(v) and v > 0 for v in vals):
        raise ValueError(f"--diag_grip_caps values must be finite and > 0, got {text!r}")
    return vals  # type: ignore[return-value]


def diag_grip_request(level: str, caps_text: str | None, task: str, seed: int | None = None) -> tuple[dict | None, str | None]:
    """Resolve the CLI request. Returns ``(spec, None)`` or ``(None, refusal)``; spec None = no override.

    ``spec = {"level": "S" | "P" | "custom", "caps": {"proximal": x, "distal": y}}``. Refused: an unknown level,
    S/P together with free caps (ambiguous), any override on an id outside :data:`DIAG_GRIP_TASKS`, free caps on a
    held-out seed (:data:`DIAG_GRIP_HELD_OUT_SEEDS`)."""
    level = level or "none"
    if level not in ("none", *DIAG_GRIP_LEVELS):
        return None, f"--diag_grip {level!r}: expected none, S or P"
    try:
        caps = parse_diag_grip_caps(caps_text)
    except ValueError as e:
        return None, str(e)
    if level == "none" and caps is None:
        return None, None
    if level != "none" and caps is not None:
        return None, f"--diag_grip {level} and --diag_grip_caps together are ambiguous: give one"
    if task not in DIAG_GRIP_TASKS:
        return None, (f"--diag_grip/--diag_grip_caps refused on {task}: diagnostic caps apply to "
                      f"{', '.join(DIAG_GRIP_TASKS)} only (DEV02-GRIP plan, Amendment 1)")
    if caps is not None and seed is not None and int(seed) in DIAG_GRIP_HELD_OUT_SEEDS:
        return None, (f"--diag_grip_caps refused on held-out seed {seed}: free caps are the descriptive dev sweep "
                      "(dev seeds only)")
    prox, dist = DIAG_GRIP_LEVELS[level] if caps is None else caps
    return {"level": level if caps is None else "custom", "caps": {"proximal": float(prox), "distal": float(dist)}}, None


def diag_grip_joint_caps(spec: Mapping) -> dict[str, float]:
    """The four finger-drive joints -> cap (N·m) for a resolved spec."""
    c = spec["caps"]
    out = {j: float(c["proximal"]) for j in DIAG_GRIP_PROXIMAL}
    out.update({j: float(c["distal"]) for j in DIAG_GRIP_DISTAL})
    return out


def _resolve_joint_value(current, joint: str) -> float:
    """Value of a scalar-or-{regex: value} actuator parameter for one joint (Isaac Lab's matching: fullmatch)."""
    import re

    if isinstance(current, (int, float)):
        return float(current)
    if isinstance(current, Mapping):
        hits = [float(v) for k, v in current.items() if re.fullmatch(k, joint)]
        if len(hits) != 1:
            raise ValueError(f"{joint}: {len(hits)} entries of {dict(current)!r} match (want exactly 1)")
        return hits[0]
    raise TypeError(f"unsupported effort_limit_sim {current!r} for {joint}")


def diag_grip_effort_table(current, joint_names: Sequence[str], joint_caps: Mapping[str, float]) -> dict[str, float]:
    """The group's new ``effort_limit_sim``: one exact-name entry per joint of the group (Isaac Lab leaves a joint
    no dict key matches at ZERO, so every joint gets its own entry). Joints in ``joint_caps`` get the cap; every
    other joint keeps the value ``current`` gives it (scalar or regex dict)."""
    missing = [j for j in joint_caps if j not in joint_names]
    if missing:
        raise ValueError(f"cap joints {missing} are not in the actuator group {list(joint_names)}")
    return {j: float(joint_caps[j]) if j in joint_caps else _resolve_joint_value(current, j) for j in joint_names}


def apply_diag_grip(env_cfg, spec: Mapping | None) -> dict | None:
    """Apply a resolved spec to ``env_cfg.scene.robot.actuators['gripper'].effort_limit_sim`` in place (before
    gym.make). None -> no-op, returns None. Only that one attribute of that one group changes."""
    if spec is None:
        return None
    act = env_cfg.scene.robot.actuators[DIAG_GRIP_GROUP]
    names = list(act.joint_names_expr)
    before = act.effort_limit_sim
    before_rec = dict(before) if isinstance(before, Mapping) else before
    if getattr(act, "effort_limit", None) is not None:
        raise ValueError(f"actuators['{DIAG_GRIP_GROUP}'].effort_limit is set ({act.effort_limit!r}); the override "
                         "only knows effort_limit_sim")
    table = diag_grip_effort_table(before, names, diag_grip_joint_caps(spec))
    act.effort_limit_sim = table
    return {"group": DIAG_GRIP_GROUP, "before": before_rec, "after": dict(table)}


def diag_grip_verify(expected: Mapping[str, float], in_effect: Mapping[str, Mapping[str, Sequence[float]]],
                     tol: float = 1e-4) -> tuple[str, str]:
    """PASS when every source (e.g. actuator object, articulation data, PhysX) gives every joint its expected cap in
    every env (within ``tol``), FAIL otherwise. ``in_effect[source][joint]`` = per-env values."""
    bad = []
    for src, per_joint in in_effect.items():
        for j, exp in expected.items():
            vals = list(per_joint.get(j, []))
            if not vals:
                bad.append(f"{src}:{j} missing")
            elif max(abs(float(v) - float(exp)) for v in vals) > tol:
                bad.append(f"{src}:{j} {min(vals):.4g}..{max(vals):.4g} != {exp:.4g}")
    msg = ", ".join(f"{j} {v:g}" for j, v in expected.items()) + " N·m checked in " + ", ".join(in_effect)
    return (FAIL, "MISMATCH " + "; ".join(bad)) if bad else (PASS, msg)


def percentile(xs: Sequence[float], q: float) -> float | None:
    """Nearest-rank-below percentile ``xs_sorted[min(n-1, int(q n))]`` (the torso-coupling p95 convention)."""
    v = sorted(float(x) for x in xs if x is not None and x == x)
    if not v:
        return None
    return v[min(len(v) - 1, int(q * len(v)))]


def spread(xs: Iterable[float | None]) -> dict:
    """n / median / p95 / max of the non-None, non-NaN values."""
    v = sorted(float(x) for x in xs if x is not None and x == x)
    if not v:
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {"n": len(v), "median": statistics.median(v), "p95": percentile(v, 0.95), "max": v[-1]}


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


class GripDiagAccumulator:
    """Per-env grip diagnostics over one round's first episodes, one control step at a time (pure python).

    Per step and env: ``live`` (counted at all), ``close`` (gripper close commanded this step), ``held`` (the hold
    predicate: PickPlace bilateral finger-object contact; Grasp the geometric hold), optional ``secure`` (the
    tracker's secure_now), optional ``force_l/force_r`` (finger-object N; None = not measurable), optional ``both``
    (held object + table contact), ``obj_palm`` (object position in the palm frame), ``passive_q`` (spring /
    mimic-distal joints), ``effort`` (|applied effort| per finger-drive joint) against ``caps``.

    * time to close: first close command -> first held (and first secure) step at or after it,
      ``(k_hit - k_close + 1) x dt``;
    * held-mean force per finger over held steps; force over ``both`` steps (mean and peak per finger);
    * saturation: fraction of held steps (and of close-commanded steps) with ``effort >= sat x cap`` per joint;
    * passive joint positions while held (per-trial median);
    * slip: max palm-frame object displacement from the first step of each contiguous held segment.
    """

    def __init__(self, n_envs: int, dt: float, finger_joints: Sequence[str], caps: Sequence[float],
                 passive_joints: Sequence[str], sat: float = DIAG_GRIP_SAT_FRAC):
        self.n, self.dt, self.sat = int(n_envs), float(dt), float(sat)
        self.fj, self.caps, self.pj = list(finger_joints), [float(c) for c in caps], list(passive_joints)
        J = len(self.fj)
        self.k = [0] * self.n
        self.k_close = [None] * self.n
        self.k_held = [None] * self.n
        self.k_secure = [None] * self.n
        self.held_steps = [0] * self.n
        self.close_steps = [0] * self.n
        self.f_sum = [[0.0, 0.0] for _ in range(self.n)]
        self.f_n = [0] * self.n
        self.both_steps = [0] * self.n
        self.both_sum = [[0.0, 0.0] for _ in range(self.n)]
        self.both_peak = [[0.0, 0.0] for _ in range(self.n)]
        self.sat_held = [[0] * J for _ in range(self.n)]
        self.sat_close = [[0] * J for _ in range(self.n)]
        self.eff_peak = [[0.0] * J for _ in range(self.n)]
        self.pq = [[[] for _ in self.pj] for _ in range(self.n)]
        self.ref = [None] * self.n
        self.slip_max = [None] * self.n
        self.segments = [0] * self.n

    def update(self, live, close, held, obj_palm, passive_q, effort, secure=None, force_l=None, force_r=None,
               both=None) -> None:
        for i in range(self.n):
            if not bool(live[i]):
                self.ref[i] = None
                continue
            k = self.k[i]
            self.k[i] += 1
            c, h = bool(close[i]), bool(held[i])
            if c:
                self.close_steps[i] += 1
                if self.k_close[i] is None:
                    self.k_close[i] = k
            if self.k_close[i] is not None:
                if h and self.k_held[i] is None:
                    self.k_held[i] = k
                if secure is not None and bool(secure[i]) and self.k_secure[i] is None:
                    self.k_secure[i] = k
            e = [abs(float(x)) for x in effort[i]]
            satv = [ej >= self.sat * cj for ej, cj in zip(e, self.caps)]
            self.eff_peak[i] = [max(a, b) for a, b in zip(self.eff_peak[i], e)]
            if c:
                for j, s in enumerate(satv):
                    self.sat_close[i][j] += int(s)
            if not h:
                self.ref[i] = None
                continue
            self.held_steps[i] += 1
            for j, s in enumerate(satv):
                self.sat_held[i][j] += int(s)
            for j, q in enumerate(passive_q[i]):
                self.pq[i][j].append(float(q))
            p = [float(x) for x in obj_palm[i]]
            if self.ref[i] is None:
                self.ref[i] = p
                self.segments[i] += 1
            d = _dist(p, self.ref[i])
            self.slip_max[i] = d if self.slip_max[i] is None else max(self.slip_max[i], d)
            if force_l is not None and force_r is not None:
                fl, fr = float(force_l[i]), float(force_r[i])
                self.f_sum[i][0] += fl
                self.f_sum[i][1] += fr
                self.f_n[i] += 1
                if both is not None and bool(both[i]):
                    self.both_steps[i] += 1
                    self.both_sum[i][0] += fl
                    self.both_sum[i][1] += fr
                    self.both_peak[i] = [max(self.both_peak[i][0], fl), max(self.both_peak[i][1], fr)]

    def _t(self, k_hit, k0):
        return None if (k_hit is None or k0 is None) else round((k_hit - k0 + 1) * self.dt, 4)

    def row(self, i: int, forces_measurable: bool = True) -> dict:
        """The per-trial record for env ``i`` (JSON-ready)."""
        hs = self.held_steps[i]
        r = lambda v, d=4: None if v is None else round(v, d)  # noqa: E731
        fm = forces_measurable and self.f_n[i] > 0
        both = forces_measurable and self.both_steps[i] > 0
        return {
            "held_steps": hs,
            "held_segments": self.segments[i],
            "close_cmd_steps": self.close_steps[i],
            "time_to_close_s": self._t(self.k_held[i], self.k_close[i]),
            "time_to_secure_s": self._t(self.k_secure[i], self.k_close[i]),
            "held_mean_force_N": ([r(self.f_sum[i][0] / self.f_n[i], 3), r(self.f_sum[i][1] / self.f_n[i], 3)]
                                  if fm else None),
            "both_steps": self.both_steps[i] if forces_measurable else None,
            "both_mean_force_N": ([r(self.both_sum[i][0] / self.both_steps[i], 3),
                                   r(self.both_sum[i][1] / self.both_steps[i], 3)] if both else None),
            "both_peak_force_N": [r(x, 3) for x in self.both_peak[i]] if both else None,
            "saturation_frac_held": ({j: r(s / hs) for j, s in zip(self.fj, self.sat_held[i])} if hs else None),
            "saturation_frac_close_cmd": ({j: r(s / self.close_steps[i]) for j, s in zip(self.fj, self.sat_close[i])}
                                          if self.close_steps[i] else None),
            "effort_peak_Nm": {j: r(v) for j, v in zip(self.fj, self.eff_peak[i])},
            "passive_q_median_held_rad": ({j: r(statistics.median(v)) for j, v in zip(self.pj, self.pq[i])}
                                          if hs else None),
            "slip_max_m": r(self.slip_max[i], 5),
        }


def finger_mean(pair: Sequence[float] | None) -> float | None:
    """Per-finger value of a trial: the mean of the left and right finger (None if either is missing)."""
    if not pair or any(v is None for v in pair):
        return None
    return (float(pair[0]) + float(pair[1])) / 2.0


def grip_diag_summary(diag_rows: Sequence[Mapping | None], forces_measurable: bool) -> dict:
    """Pool per-trial :meth:`GripDiagAccumulator.row` records into the report figures (median / p95 / max over
    trials). ``held_mean_force_per_finger`` = per trial (left + right) / 2 -- the C1 statistic's input."""
    d = [x for x in diag_rows if x]
    out: dict = {"trials": len(d), "forces_measurable": bool(forces_measurable)}
    held = [x for x in d if x["held_steps"]]
    out["trials_held"] = len(held)
    if forces_measurable:
        hm = [x["held_mean_force_N"] for x in d if x.get("held_mean_force_N")]
        out["held_mean_force_left_N"] = spread(p[0] for p in hm)
        out["held_mean_force_right_N"] = spread(p[1] for p in hm)
        out["held_mean_force_per_finger_N"] = spread(finger_mean(p) for p in hm)
        out["held_mean_force_pooled_fingers_N"] = spread([v for p in hm for v in p])
        bm = [x["both_mean_force_N"] for x in d if x.get("both_mean_force_N")]
        bp = [x["both_peak_force_N"] for x in d if x.get("both_peak_force_N")]
        out["both_trials"] = len(bm)
        out["both_mean_force_per_finger_N"] = spread(finger_mean(p) for p in bm)
        out["both_peak_force_max_finger_N"] = spread(max(p) for p in bp)
        lo, hi = DIAG_GRIP_C1_RANGE_N
        m = out["held_mean_force_per_finger_N"]["median"]
        out["c1_range_N"] = [lo, hi]
        out["median_per_finger_held_mean_in_c1_range"] = None if m is None else bool(lo <= m <= hi)
    joints = list(held[0]["saturation_frac_held"]) if held else []
    out["saturation_frac_held"] = {j: spread(x["saturation_frac_held"][j] for x in held) for j in joints}
    tot = {j: (sum(x["saturation_frac_held"][j] * x["held_steps"] for x in held), sum(x["held_steps"] for x in held))
           for j in joints}
    out["saturation_frac_held_pooled"] = {j: (None if n == 0 else round(s / n, 4)) for j, (s, n) in tot.items()}
    pj = list(held[0]["passive_q_median_held_rad"]) if held else []
    out["passive_q_median_held_rad"] = {j: spread(x["passive_q_median_held_rad"][j] for x in held) for j in pj}
    out["time_to_close_s"] = spread(x["time_to_close_s"] for x in d)
    out["time_to_secure_s"] = spread(x.get("time_to_secure_s") for x in d)
    out["slip_max_m"] = spread(x["slip_max_m"] for x in d)
    return out
