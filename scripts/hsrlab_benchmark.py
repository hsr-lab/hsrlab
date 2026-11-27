#!/usr/bin/env python3
# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Evaluate YOUR checkpoints against HSRLab's reference figures, and say what the comparison is worth.

    python3 scripts/hsrlab_benchmark.py --checkpoints my_ckpts.yaml --dry-run
    python3 scripts/hsrlab_benchmark.py --checkpoints my_ckpts.yaml
    python3 scripts/hsrlab_benchmark.py --checkpoints runs/            # <runs>/<Family>/**/*.pt
    python3 scripts/hsrlab_benchmark.py --report outputs/hsrlab_benchmark/<stamp>   # re-read, no Isaac

``my_ckpts.yaml`` maps a family to one checkpoint or a list (one per training seed)::

    Reach: logs/rsl_rl/hsr_reach/<run>/model_150.pt
    PickPlace: [ .../s42/model_2999.pt, .../s43/model_2999.pt, .../s44/model_2999.pt ]

Each checkpoint is evaluated by ``scripts/evaluate.py`` (through ``bin/hsrlab evaluate``) under the standard
protocol -- 100 episodes, 16 envs, seed 1000, sampled gripper for PickPlace/MobilePickPlace -- on the
family's eval id. Then four things are printed:

1. **Task / Reference / Yours** -- the reference is read from ``configs/frozen_baselines.yaml``.
2. **REFERENCE PLATFORM MATCH** -- each result's ``platform`` block against ``configs/reference_platform.yaml``.
3. **ROBOT PROFILE MATCH** -- the profile you were evaluated on (and, where the run recorded it, trained on)
   against the reference's ``benchmark-v0``.
4. **BENCHMARK CLASS** -- ``canonical`` (reference platform, standard protocol, clean tree, benchmark-v0),
   ``unverified platform`` (anything else on benchmark-v0; an internal record sec. 2.1 item 5),
   ``transfer`` (trained on one profile, evaluated on another), ``physical-profile`` (physical-v1:
   EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE).

A platform mismatch is reported, never explained away: HSRLab claims bit-reproducibility on the reference
machine only, and no equivalence across platforms.
"""

from __future__ import annotations

import argparse
import datetime
import glob
import importlib.util
import json
import os
import re
import shlex
import statistics
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CLI = os.path.join(ROOT, "source", "hsrlab", "hsrlab", "cli.py")
REFERENCE_PLATFORM = os.path.join(ROOT, "configs", "reference_platform.yaml")


def _registry():
    name = "hsrlab_public_registry"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "source", "hsrlab", "hsrlab", "profiles", "registry.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _registry()

NO_EQUIVALENCE = ("A platform mismatch makes a result UNVERIFIED -- not wrong, and not equivalent. HSRLab "
                  "claims bit-reproducibility on the reference machine only; across machines, results agree "
                  "statistically at best (internal note cross_machine_reproducibility).")


# --------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------

def load_checkpoints(spec: str) -> dict[str, list[str]]:
    """YAML ``{Family: path | [paths]}`` or a directory ``<dir>/<Family>/**/*.pt`` -> {Family: [paths]}."""
    out: dict[str, list[str]] = {}
    if os.path.isdir(spec):
        for entry in sorted(os.listdir(spec)):
            sub = os.path.join(spec, entry)
            if not os.path.isdir(sub):
                continue
            try:
                fam = R.resolve_family(entry)
            except KeyError:
                continue
            files = sorted(glob.glob(os.path.join(sub, "**", "*.pt"), recursive=True))
            if files:
                out[fam] = files
        if not out:
            raise SystemExit(f"no <Family>/**/*.pt under {spec} (families: {', '.join(R.FAMILIES)})")
        return out
    import yaml

    with open(spec) as fh:
        data = yaml.safe_load(fh) or {}
    base = os.path.dirname(os.path.abspath(spec))
    for k, v in data.items():
        fam = R.resolve_family(str(k))
        paths = v if isinstance(v, list) else [v]
        # Relative paths resolve against the working directory if they exist there, else the YAML's directory.
        out[fam] = [os.path.abspath(p) if os.path.isabs(p) or os.path.exists(p) else os.path.normpath(os.path.join(base, p))
                    for p in map(str, paths)]
    return out


def plan(checkpoints: dict[str, list[str]], fidelity: str, out_root: str, *, paper_protocol: bool = False,
         allow_dirty: bool = False) -> list[dict]:
    """One evaluation per checkpoint, via ``bin/hsrlab evaluate`` (pure; --dry-run prints it)."""
    jobs = []
    for fam in R.FAMILIES:
        for i, ck in enumerate(checkpoints.get(fam, [])):
            stem = re.sub(r"[^\w.-]+", "_", os.path.basename(os.path.dirname(ck)) or "ckpt")
            out_dir = os.path.join(out_root, fam, f"{i:02d}_{stem}")
            cmd = [sys.executable, CLI, "evaluate", "--task", fam, "--fidelity", fidelity, "--checkpoint", ck,
                   "--out_dir", out_dir]
            if paper_protocol:
                cmd += ["--protocol", "paper-v0.1"]
            if allow_dirty:
                cmd += ["--allow_dirty"]
            jobs.append({"family": fam, "checkpoint": ck, "out_dir": out_dir, "cmd": cmd})
    return jobs


# --------------------------------------------------------------------------------------------
# Judgement (pure; tests/test_cli.py)
# --------------------------------------------------------------------------------------------

def reference_platform(path: str = REFERENCE_PLATFORM) -> dict:
    import yaml

    with open(path) as fh:
        return yaml.safe_load(fh)["reference"]


def platform_checks(platform: dict | None, ref: dict) -> list[tuple[str, str, str, bool]]:
    """[(field, yours, reference, match)] -- every item compared, none skipped."""
    p = platform or {}
    sw = ref.get("software", {})
    gpus = [d.get("name", "") for d in (p.get("gpu") or {}).get("devices", [])]
    drivers = sorted({d.get("driver", "") for d in (p.get("gpu") or {}).get("devices", [])})
    ilc = ((p.get("isaaclab_git") or {}).get("commit") or "")
    rows = [
        ("hostname", p.get("hostname"), ref.get("name")),
        ("cpu_arch", p.get("cpu_arch"), ref.get("cpu", {}).get("arch")),
        ("gpu", ", ".join(gpus) or None, ref.get("gpu", {}).get("model")),
        ("gpu driver", ", ".join(drivers) or None, ref.get("gpu", {}).get("driver")),
        ("python", p.get("python"), sw.get("python")),
        ("isaac sim", p.get("isaacsim"), sw.get("isaac_sim")),
        ("isaac lab commit", ilc[:12] or None, str(sw.get("isaac_lab_commit", ""))[:12]),
        ("pytorch", p.get("torch"), sw.get("pytorch")),
        ("cuda", p.get("torch_cuda"), sw.get("cuda")),
        ("rsl_rl_lib", p.get("rsl_rl_lib"), sw.get("rsl_rl_lib")),
    ]
    out = []
    for name, yours, refv in rows:
        if name == "gpu":
            ok = bool(gpus) and all(str(refv) in g for g in gpus)
        elif name == "isaac sim":
            ok = yours is not None and str(yours).startswith(str(refv))
        else:
            ok = yours is not None and str(yours) == str(refv)
        out.append((name, str(yours), str(refv), ok))
    return out


def protocol_ok(result: dict, family: str) -> tuple[bool, list[str]]:
    why = []
    std = R.STANDARD_PROTOCOL
    got = (result.get("episodes_requested"), result.get("num_envs"), result.get("seed"))
    if got != (std["episodes"], std["num_envs"], std["seed"]):
        why.append(f"protocol {got[0]}/{got[1]}/{got[2]} is not 100/16/1000")
    want = "sampled" if family in R.SAMPLED_GRIPPER_FAMILIES else "deterministic"
    if result.get("gripper_decision") != want:
        why.append(f"gripper {result.get('gripper_decision')} (standard: {want})")
    git = (result.get("platform") or {}).get("hsrlab_git") or {}
    if result.get("allow_dirty") or git.get("dirty") is not False:
        why.append("dirty or unknown HSRLab tree (--allow_dirty)")
    return not why, why


def training_profile(checkpoint: str) -> str | None:
    """The robot profile the run that produced ``checkpoint`` recorded, if it recorded one."""
    env_yaml = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "params", "env.yaml")
    if not os.path.isfile(env_yaml):
        return None
    with open(env_yaml) as fh:
        m = re.search(r"^hsrlab_robot_profile:\s*(\S+)", fh.read(), re.M)
    return m.group(1) if m else None


def classify(*, eval_profile: str, train_profile: str | None, platform_match: bool, protocol_match: bool) -> str:
    if train_profile is not None and train_profile != eval_profile:
        return "transfer"
    if eval_profile != "benchmark-v0":
        return "physical-profile"
    if platform_match and protocol_match:
        return "canonical"
    return "unverified platform"


def _fmt(mean, sd, n):
    return f"{mean:.3f} ± {sd:.3f} (n={n})"


def report(jobs: list[dict], fidelity: str, ref_platform: dict) -> tuple[str, int]:
    """Render the four sections from each job's results.json. Returns (text, n_missing)."""
    fb = R.frozen_baselines()
    eval_profile = R.ROBOT_PROFILE[fidelity]
    lines = []
    by_fam: dict[str, list[dict]] = {}
    missing = 0
    for j in jobs:
        rp = os.path.join(j["out_dir"], "results.json")
        if not os.path.isfile(rp):
            missing += 1
            continue
        with open(rp) as fh:
            res = json.load(fh)
        by_fam.setdefault(j["family"], []).append({**j, "result": res})

    if fidelity != "benchmark":
        lines.append(f"*** {R.EXPERIMENTAL_LABEL} ***\n")
    lines.append(f"{'Task':<16} {'Eval id':<46} {'Reference':<24} {'Yours':<24} per seed")
    lines.append("-" * 120)
    for fam in R.FAMILIES:
        rows = by_fam.get(fam)
        if not rows:
            continue
        ref = R.reference_success(fam, fb)
        refs = _fmt(ref["mean"], ref["sd"], len(ref["per_seed"]))
        if fidelity != "benchmark":
            refs = f"none for {eval_profile}"
        vals = [float(r["result"]["summary"]["success_rate"]) for r in rows]
        yours = _fmt(statistics.mean(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0, len(vals)) if vals else "-"
        lines.append(f"{fam:<16} {rows[0]['result']['task']:<46} {refs:<24} {yours:<24} "
                     + " ".join(f"{v:.2f}" for v in vals))
    if missing:
        lines.append(f"\n{missing} evaluation(s) produced no results.json (failed or not run).")

    lines.append("\nREFERENCE PLATFORM MATCH  (configs/reference_platform.yaml: "
                 f"{ref_platform.get('name')})")
    classes = []
    for fam, rows in by_fam.items():
        for r in rows:
            checks = platform_checks(r["result"].get("platform"), ref_platform)
            pm = all(ok for *_, ok in checks)
            diffs = [f"{n}: {y} (ref {rv})" for n, y, rv, ok in checks if not ok]
            lines.append(f"  {fam:<16} {os.path.basename(r['checkpoint']):<20} "
                         + ("MATCH" if pm else "MISMATCH -- " + "; ".join(diffs)))
            pok, why = protocol_ok(r["result"], fam)
            tp = training_profile(r["checkpoint"])
            r.update(platform_match=pm, protocol_ok=pok, protocol_why=why, train_profile=tp)
            classes.append((fam, r, classify(eval_profile=eval_profile, train_profile=tp,
                                             platform_match=pm, protocol_match=pok)))
    lines.append("  " + NO_EQUIVALENCE)

    lines.append("\nROBOT PROFILE MATCH  (reference figures: benchmark-v0)")
    for fam, r, _ in classes:
        tp = r["train_profile"] or "not recorded by the run"
        status = "MATCH" if eval_profile == "benchmark-v0" and r["train_profile"] in (None, "benchmark-v0") else "MISMATCH"
        lines.append(f"  {fam:<16} {os.path.basename(r['checkpoint']):<20} evaluated on {eval_profile}; "
                     f"trained on {tp}; {status}")

    lines.append("\nBENCHMARK CLASS")
    for fam, r, cls in classes:
        extra = ""
        if cls == "unverified platform" and r["protocol_why"]:
            extra = " (" + "; ".join(r["protocol_why"]) + ")"
        if cls == "physical-profile":
            extra = f" -- {R.EXPERIMENTAL_LABEL}"
        if cls == "canonical":
            extra = (" -- reference platform, standard protocol, clean tree; a result of the canonical CLASS, "
                     "not one of the frozen baselines")
        lines.append(f"  {fam:<16} {os.path.basename(r['checkpoint']):<20} {cls}{extra}")
    return "\n".join(lines), missing


# --------------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--checkpoints", help="YAML {Family: path | [paths]} or a directory <dir>/<Family>/**/*.pt")
    src.add_argument("--report", metavar="OUT_ROOT", help="only re-read results under OUT_ROOT (plan.json); no Isaac")
    ap.add_argument("--fidelity", default="benchmark", choices=("benchmark", "physical"))
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--v01-protocol", action="store_true", help="also pass --protocol paper-v0.1, the frozen v0.1 protocol (benchmark only)")
    ap.add_argument("--allow_dirty", "--allow-dirty", dest="allow_dirty", action="store_true",
                    help="development run on a dirty tree; every result is then 'unverified'")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; start nothing")
    args = ap.parse_args(argv)
    ref = reference_platform()

    if args.report:
        with open(os.path.join(args.report, "plan.json")) as fh:
            saved = json.load(fh)
        text, missing = report(saved["jobs"], saved["fidelity"], ref)
        print(text)
        return 1 if missing else 0

    cks = load_checkpoints(args.checkpoints)
    out_root = args.out_root or os.path.join(
        ROOT, "outputs", "hsrlab_benchmark", datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
    jobs = plan(cks, args.fidelity, out_root, paper_protocol=args.v01_protocol, allow_dirty=args.allow_dirty)
    std = R.STANDARD_PROTOCOL
    print(f"HSRLab benchmark: {len(jobs)} evaluation(s), fidelity {args.fidelity} ({R.ROBOT_PROFILE[args.fidelity]}), "
          f"protocol {std['episodes']} episodes / {std['num_envs']} envs / seed {std['seed']}"
          + (" / paper-v0.1 enforced" if args.v01_protocol else ""))
    fb = R.frozen_baselines()
    for fam in R.FAMILIES:
        if fam in cks:
            ref_s = R.reference_success(fam, fb)
            print(f"  {fam:<16} {len(cks[fam])} checkpoint(s); reference {_fmt(ref_s['mean'], ref_s['sd'], len(ref_s['per_seed']))}"
                  f" [{ref_s['classification']}]")
    missing_files = [j["checkpoint"] for j in jobs if not os.path.isfile(j["checkpoint"])]
    print(f"  results -> {out_root}")
    print(f"  reference platform: {ref.get('name')} ({ref.get('gpu', {}).get('model')}, Isaac Sim "
          f"{ref.get('software', {}).get('isaac_sim')}); comparisons are reported per item, never assumed")
    if args.dry_run:
        for j in jobs:
            print("$ " + " ".join(shlex.quote(c) for c in j["cmd"]))
        for m in missing_files:
            print(f"warning: no file at {m}")
        return 0
    if missing_files:
        print("missing checkpoint file(s):\n  " + "\n  ".join(missing_files), file=sys.stderr)
        return 2
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "plan.json"), "w") as fh:
        json.dump({"fidelity": args.fidelity, "jobs": jobs}, fh, indent=2)
    for j in jobs:
        print("[hsrlab_benchmark] " + " ".join(shlex.quote(c) for c in j["cmd"]), flush=True)
        rc = subprocess.call(j["cmd"], cwd=ROOT)
        if rc != 0:
            print(f"[hsrlab_benchmark] evaluation failed (exit {rc}): {j['checkpoint']}", file=sys.stderr)
    text, missing = report(jobs, args.fidelity, ref)
    print("\n" + text)
    with open(os.path.join(out_root, "report.txt"), "w") as fh:
        fh.write(text + "\n")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
