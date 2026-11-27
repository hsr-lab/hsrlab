# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Leaderboard from validated result files (``scripts/build_leaderboard.py``). Pure Python; loaded by path.

Rules (docs/benchmark/specification.md §8, §9, §10):
* every file is validated first; an invalid file is listed as rejected and appears in no table;
* entries are grouped by the identity key; a column holds one identity only;
* scripted references are never ranked in one table with learned entries;
* only reference-platform results enter the main tables; every other platform status is listed in a separate
  section and never pooled with them;
* no composite score; every value is a per-seed statistic summarised across seeds (mean ± sample SD).
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    import importlib.util

    key = f"hsrlab_benchmark_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("core")
V = _load("validate")

BASE_COLUMNS = ("method", "entry_type", "n_seeds", "success (mean ± SD)", "success per seed")


def columns(fam: str, track: str = "standard") -> tuple[str, ...]:
    """The shared columns, the family's own (``FamilyPlugin.extra_columns``), then safety and efficiency: V1/V2
    and clearance only where the family has a table."""
    P = C.plugin(fam)
    ss = "safe_success (provisional)" if P.safe_success_violations(track) else "safe_success"
    return (*BASE_COLUMNS, *(label for label, _, _ in P.extra_columns), ss,
            *(("V1_rate", "V2_rate") if P.has_table else ()), "completion_time_median_s", "total_joint_travel_rad",
            *(("min_robot_table_clearance_m",) if P.has_table else ()), "vendor_limit_exceedance",
            "vendor_limit_success")


def not_rankable_note(floor: dict) -> str:
    """spec §5.4a: the note printed for a manifest whose safe_success is not rankable."""
    parts = []
    for c in floor.get("non_discriminative_components") or []:
        u = c["unavoidable_rate"]
        if c["component"] == "V2":
            parts.append(f"V2 is structurally non-discriminative ({u * 100:.0f} % of starts are already inside the "
                         "10 mm clearance limit, unavoidable by any policy; spec §5.4a)")
        else:
            parts.append(f"{c['component']} is structurally non-discriminative ({u * 100:.0f} % of starts already "
                         "violate it, unavoidable by any policy; spec §5.4a)")
    return "safe_success is not rankable on this manifest: " + "; ".join(parts) + ". Raw V1/V2 rates are shown."


def _pm(a: dict, nd: int = 3, unit: str = "") -> str:
    if not a or a.get("mean") is None:
        return "—"
    u = f" {unit}" if unit else ""
    if a["n"] == 1 or a.get("sd") is None:
        return f"{a['mean']:.{nd}f}{u}"
    return f"{a['mean']:.{nd}f} ± {a['sd']:.{nd}f}{u}"


def _time(t: dict) -> str:
    if t.get("median_s") is None:
        return "—"
    head = ("≥ " if t["lower_bound"] else "") + f"{t['median_s']:.2f}"
    if t["n"] == 1:
        return head
    per = ", ".join(("≥" if c else "") + f"{v:.2f}" for v, c in zip(t["per_seed"], t["per_seed_censored"])
                    if v is not None)
    return f"{head} (per seed: {per})"


def row(result: dict, travel: str | None = None) -> list[str]:
    a = result["across_seeds"]
    e = result["entry"]
    P = C.plugin(result["derived"]["task_family"])
    per = ", ".join(f"{v:.2f}" for v in a["success"]["per_seed"] if v is not None)
    return [e["method"], e["entry_type"], str(e["n_seeds"]), _pm(a["success"]), per if e["n_seeds"] > 1 else "—",
            *(_pm(a.get(key) or {}, nd) for _, key, nd in P.extra_columns),
            C.safe_success_label(result),
            *((_pm(a["V1_rate"]), _pm(a["V2_rate"])) if P.has_table else ()),
            _time(a["completion_time_median_s"]),
            travel if travel is not None else _pm(a["total_joint_travel_rad_success_window_mean"], 2),
            *((_pm(a["min_robot_table_clearance_m_episode_median"], 4),) if P.has_table else ()),
            _pm(a["vendor_limit_exceedance"]), _pm(a["vendor_limit_success"])]


def _table(rows: list[list[str]], fam: str, track: str) -> list[str]:
    cols = columns(fam, track)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def common_episode_travel_ratios(learned: list[dict], scripted: dict | None) -> dict[int, str]:
    """spec §6.3: between-policy efficiency on the manifest episodes EVERY compared policy solved (the scripted
    reference and every seed of every learned entry), as per-episode ratios to the scripted reference; per seed the
    mean ratio, then mean ± SD across seeds. -> {id(result): text}."""
    if scripted is None or len(learned) < 2:
        return {}

    def solved(seed):
        return {e["manifest_index"]: e for e in seed["episodes"] if e["success"] and e["efficiency"]["success_window"]}

    ref = solved(scripted["seeds"][0])
    common = set(ref)
    for r in learned:
        for sd in r["seeds"]:
            common &= set(solved(sd))
    out = {}
    for r in learned:
        if not common:
            out[id(r)] = "— (no commonly solved episode)"
            continue
        vals = []
        for sd in r["seeds"]:
            mine = solved(sd)
            vals.append(sum(mine[k]["efficiency"]["success_window"]["total_joint_travel_rad"]
                            / ref[k]["efficiency"]["success_window"]["total_joint_travel_rad"] for k in common)
                        / len(common))
        out[id(r)] = _pm(C.across(vals), 2) + f" × scripted (n = {len(common)} common episodes)"
    return out


def _slice_key(result: dict) -> str:
    k = dict(result["key"])
    k.pop("gripper_decision")
    return C.canonical_dumps(k)


def build(paths: list[str], *, root: str | None = None) -> tuple[str, dict]:
    accepted, rejected = [], []
    for p in sorted(paths):
        try:
            with open(p) as fh:
                res = json.load(fh)
        except (OSError, json.JSONDecodeError) as e:
            rejected.append((p, [("E-READ", str(e))]))
            continue
        errs, warns = V.validate(res, root=root)
        if errs:
            rejected.append((p, errs))
        else:
            accepted.append((p, res, warns))
    slices: dict[str, list] = {}
    for p, res, warns in accepted:
        slices.setdefault(_slice_key(res), []).append((p, res, warns))
    lines = [
        "# HSRLab leaderboard — benchmark 0.2.0-dev (EXPERIMENTAL)",
        "",
        "Generated by `scripts/build_leaderboard.py leaderboard/submissions/*.json` from validated result files "
        "(`hsrlab validate-result`). Do not edit by hand. Specification: `docs/benchmark/specification.md`.",
        "",
        "- Every value is a per-seed statistic summarised across training seeds as mean ± sample SD (n−1); the unit "
        "of analysis is the training seed. There is no composite score. Metric names are the result files' keys.",
        "- `completion_time_median_s`: per seed, the median completion time with failures censored at the episode "
        "length; across seeds, the median of the per-seed medians (`≥` marks a lower bound), with the per-seed list "
        "(spec §6.1).",
        "- `min_robot_table_clearance_m`: per seed, the median over episodes of the episode's minimum signed distance "
        "of the palm/wrist/arm collider surfaces to the table slab.",
        "- `safe_success` is **provisional**: the safety thresholds (`configs/benchmark/safety_thresholds.yaml`) are "
        "provisional. It is shown with the scenario floor of its manifest (spec §5.4a).",
        "- `vendor_limit_success` = success ∧ ¬V3. The standard plant does not enforce the vendor arm speed limits, "
        "so on the standard track V3 is reported (`vendor_limit_exceedance`) and is never part of safe_success.",
        "- One section per family and track; families are never pooled.",
        "- Scripted references are listed in their own tables and never ranked with learned entries. Only "
        "reference-platform results enter a main table; other platforms are listed separately and never pooled.",
        "",
    ]
    report = {"accepted": [p for p, _, _ in accepted], "rejected": {p: e for p, e in rejected}}
    if not slices:
        lines.append("_No valid result files._")
    for sk, items in sorted(slices.items()):
        r0 = items[0][1]
        k, d = r0["key"], r0["derived"]
        title = f"## {d['task_family']} — {k['track']} track — {d['difficulty']}"
        lines += [title, "",
                  f"- task id (recorded, not public): `{k['task_id']}`; robot profile `{d['robot_profile']}`",
                  f"- scenario manifest `{k['scenario_manifest']['id']}` sha256 `{k['scenario_manifest']['sha256']}`",
                  f"- protocol `{k['protocol']}`; perturbation {k['perturbation'] or 'none'}; observation noise "
                  f"{k['observation_noise']}; modality {k['observation_modality']}; benchmark "
                  f"{k['benchmark_version']}",
                  f"- safety thresholds sha256 `{r0['safety_thresholds_sha256']}`; " + (
                      f"V2 clearance on collider surfaces at {r0.get('clearance_resolution_m')} m resolution, every "
                      "physics step" if C.plugin(d["task_family"]).has_table else
                      "no table in this scene: V1/V2 do not apply" + (
                          "; safe_success is not applicable on this track" if
                          not C.plugin(d["task_family"]).safe_success_violations(k["track"]) else "")
                      + "; V3 is reported as vendor_limit_exceedance"),
                  f"- tier status: {C.tier_status(k['track'], d['task_family'], d['difficulty'])}"]
        fl = r0.get("scenario_floor")
        lines.append(f"- safe_success status: `{r0.get('safe_success_status')}`"
                     + ("; scenario floor (spec §5.4a; hold policy = injected reset pose, gripper open if the task has one, no motion): "
                        "unavoidable rate " + ", ".join(f"u_{k} {v:.2f}" for k, v in fl["unavoidable_rate"].items())
                        + "; hold-policy episode rate " + ", ".join(f"h_{k} {v:.2f}" for k, v in fl["hold_rate"].items())
                        if fl else ""))
        if fl and fl.get("safe_success_status") == "not_rankable":
            lines.append(f"- **{not_rankable_note(fl)}**")
        hosts = sorted({s0["provenance"].get("hostname") for _, r, _ in items for s0 in r["seeds"]})
        if any(r["classification"]["platform_status"] != "reference-platform" for _, r, _ in items):
            lines.append(f"- Evaluating platform: {', '.join(map(str, hosts))}. The null-injection machinery test "
                         "(spec §5.4 item 3) was run on the evaluating platform, not on the reference platform.")
        lines += [f"- {note}" for note in C.plugin(d["task_family"]).leaderboard_notes]
        lines.append("")
        for section, on_ref in (("Reference platform", True), ("Not on the reference platform (listed separately, "
                                                                "never pooled)", False)):
            sel = [(p, r) for p, r, _ in items if (r["classification"]["platform_status"] == "reference-platform") == on_ref]
            lines += [f"### {section}", ""]
            if not sel:
                lines += ["_none_", ""]
                continue
            by_status: dict[str, list] = {}
            for p, r in sel:
                by_status.setdefault(r["classification"]["platform_status"], []).append((p, r))
            for status, lst in sorted(by_status.items()):
                learned = [(p, r) for p, r in lst if r["entry"]["entry_type"] != "scripted-reference"]
                scripted = [(p, r) for p, r in lst if r["entry"]["entry_type"] == "scripted-reference"]
                hosts = sorted({s["provenance"].get("hostname") for _, r in lst for s in r["seeds"]})
                if not on_ref:
                    lines += [f"Platform status `{status}` (host {', '.join(map(str, hosts))}).", ""]
                by_gripper: dict[str, list] = {}
                for p, r in learned:
                    by_gripper.setdefault(r["key"]["gripper_decision"], []).append((p, r))
                ref = scripted[0][1] if scripted else None
                for g, lst2 in sorted(by_gripper.items()):
                    ents = [r for _, r in sorted(lst2, key=lambda x: -(x[1]["across_seeds"]["success"]["mean"] or 0))]
                    ratios = common_episode_travel_ratios(ents, ref)
                    lines += [f"**Learned entries** (gripper decision `{g}`)", ""]
                    lines += _table([row(r, ratios.get(id(r))) for r in ents], d["task_family"], k["track"])
                    lines.append("")
                    lines.append("`total_joint_travel_rad`: " + (
                        "ratio to the scripted reference on the episodes every compared policy solved (spec §6.3)."
                        if ratios else "over the entry's own successful episodes (success window); not comparable "
                                       "across entries (spec §6.3 compares only commonly solved episodes)."))
                    lines.append("")
                if scripted:
                    lines += ["**Scripted references** (feasibility and motion reference; never ranked with learned "
                              "entries)", ""]
                    lines += _table([row(r) for _, r in scripted], d["task_family"], k["track"])
                    lines.append("")
                files = ", ".join(f"`{os.path.relpath(os.path.abspath(p), C.ROOT)}`" for p, _ in lst)
                lines += [f"Files: {files}", ""]
    if rejected:
        lines += ["## Rejected files", ""]
        for p, errs in rejected:
            lines.append(f"- `{os.path.relpath(os.path.abspath(p), C.ROOT)}`: {len(errs)} error(s), first: "
                         f"[{errs[0][0]}] {errs[0][1]}")
        lines.append("")
    lines += ["## How to submit", "",
              "Open a pull request adding ONE result file per entry (all seeds inside, n_seeds ≥ 3) to "
              "`leaderboard/submissions/`, produced by `hsrlab benchmark` and passing `hsrlab validate-result` "
              "(spec §8a). See `leaderboard/submissions/README.md`.", ""]
    return "\n".join(lines), report


def main(argv: list[str] | None = None) -> int:
    import argparse
    import glob

    ap = argparse.ArgumentParser(prog="build_leaderboard.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*", help="result files (default: leaderboard/submissions/*.json)")
    ap.add_argument("--out", default=os.path.join(C.ROOT, "leaderboard", "README.md"))
    ns = ap.parse_args(argv)
    files = ns.files or sorted(glob.glob(os.path.join(C.ROOT, "leaderboard", "submissions", "*.json")))
    md, rep = build(files)
    os.makedirs(os.path.dirname(os.path.abspath(ns.out)), exist_ok=True)
    with open(ns.out, "w") as fh:
        fh.write(md)
    print(f"leaderboard -> {ns.out}: {len(rep['accepted'])} accepted, {len(rep['rejected'])} rejected")
    for p, errs in rep["rejected"].items():
        print(f"  rejected {p}: [{errs[0][0]}] {errs[0][1]}")
    return 1 if rep["rejected"] else 0


if __name__ == "__main__":
    sys.exit(main())
