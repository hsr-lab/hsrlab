# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""``hsrlab benchmark --task <Family> --track <t> --difficulty <d> (--checkpoint <pt> ... | --scripted)``.

Plain Python (loaded by path from ``cli.py``; selected by ``--task``, otherwise ``hsrlab benchmark`` is the
unchanged v0.1 mode). One ``scripts/bench/run_benchmark.py`` process per seed under ``./hsrlab.sh`` (a watchdog
kills and retries, at most 3 times, a process that prints nothing for ``--stall-s`` seconds: Isaac Sim startup
occasionally deadlocks), then the per-seed run records are combined into ONE result file per entry (spec §8a),
validated, and the summary table is printed. Every input check runs before any simulation, ``--dry-run`` included.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import threading
import time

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
RUNNER = os.path.join(C.ROOT, "scripts", "bench", "run_benchmark.py")
HSRLAB_SH = os.path.join(C.ROOT, "hsrlab.sh")
RUNS_DIR = os.path.join(C.ROOT, "outputs", "bench", "runs")

BASELINE_METHOD = "PPO (rsl_rl), v0.1 canonical checkpoints"
SCRIPTED_RULE = "deterministic controller; no checkpoint (n = 1)"

class BenchError(SystemExit):
    def __init__(self, msg: str, code: int = 2):
        print(f"hsrlab benchmark: {msg}", file=sys.stderr)
        super().__init__(code)


def seed_from_path(p: str) -> int | None:
    m = re.search(r"_s(\d+)(?:_|/|$)", p)
    return int(m.group(1)) if m else None


def expand_checkpoints(values: list[str]) -> list[tuple[str, int | None]]:
    """Repeatable ``--checkpoint``: a path, or a ``.yaml`` that is a ``{training_seed: path}`` mapping (the key
    sets the seed) or a list of paths. -> [(absolute path, training seed or None if not determinable)]."""
    out = []
    for v in values:
        if v.endswith((".yaml", ".yml")):
            import yaml

            with open(v) as fh:
                data = yaml.safe_load(fh)
            base = os.path.dirname(os.path.abspath(v))

            def absp(p):
                p = str(p)
                return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))

            if isinstance(data, dict):
                for k, p in data.items():
                    try:
                        seed = int(k)
                    except (TypeError, ValueError):
                        raise BenchError(f"{v}: key {k!r} is not an integer training seed") from None
                    out.append((absp(p), seed))
            else:
                out += [(absp(p), seed_from_path(absp(p))) for p in (data or [])]
        else:
            p = os.path.abspath(v)
            out.append((p, seed_from_path(p)))
    return out


def reference_host() -> str:
    import yaml

    with open(C.REFERENCE_PLATFORM_PATH) as fh:
        return yaml.safe_load(fh)["reference"]["name"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hsrlab benchmark", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--task", required=True, help="task family with a benchmark plug-in "
                                                   "(see `hsrlab list`: the Manifest runner column)")
    ap.add_argument("--track", default="standard", choices=C.TRACKS, help="benchmark track")
    ap.add_argument("--difficulty", default="medium", choices=C.TIERS, help="difficulty tier (scenario manifest)")
    ap.add_argument("--checkpoint", action="append",
                    help="one rsl_rl checkpoint per training seed (repeat), or a .yaml {training_seed: path} mapping")
    ap.add_argument("--scripted", action="store_true", help="run the track's scripted reference instead")
    ap.add_argument("--out", help="result file, one per entry (default: outputs/bench/<family>_<track>_<tier>_*.json)")
    ap.add_argument("--method", help="method name shown on the leaderboard")
    ap.add_argument("--entry-type", "--entry_type", dest="entry_type", choices=("baseline", "user-submission"),
                    help="default: baseline iff every checkpoint sha256 is a frozen v0.1 checkpoint")
    ap.add_argument("--selection-rule", "--selection_rule", dest="selection_rule",
                    help="how the checkpoints were selected (required for user submissions, spec §5.5)")
    ap.add_argument("--policy-type", "--policy_type", dest="policy_type", default="rsl_rl",
                    help="policy family recorded in the entry for user submissions (e.g. 'ppo-rsl_rl'); "
                         "baselines record ppo-rsl_rl")
    ap.add_argument("--stall-s", "--stall_s", dest="stall_s", type=float, default=600.0,
                    help="watchdog: kill and retry a run that prints nothing for this many seconds")
    ap.add_argument("--runs-dir", "--runs_dir", dest="runs_dir", default=RUNS_DIR,
                    help="where per-seed run records and logs go (never inside leaderboard/submissions)")
    ap.add_argument("--resume", action="store_true",
                    help="reuse per-seed run records already written, after verifying each one's checkpoint sha256")
    ap.add_argument("--dry-run", "--dry_run", dest="dry_run", action="store_true",
                    help="check every input and print the runs; start no simulation")
    return ap


def plan(ns, rest: list[str]) -> dict:
    """Every input check, before any simulation."""
    R = C.registry()
    try:
        fam = R.resolve_family(ns.task)
    except KeyError as e:
        raise BenchError(str(e.args[0])) from None
    if (ns.track, fam, ns.difficulty) not in C.implemented():
        raise BenchError(f"({ns.track}, {fam}, {ns.difficulty}) has no manifest runner yet (not implemented); "
                         f"implemented: {sorted(C.implemented())}", 3)
    if bool(ns.scripted) == bool(ns.checkpoint):
        raise BenchError("give --checkpoint <pt> (one per training seed, or a .yaml {seed: path}) or --scripted")
    stem = f"{fam.lower()}_{ns.track}_{ns.difficulty}_" + ("scripted" if ns.scripted else "entry")
    out = os.path.abspath(ns.out or os.path.join(C.ROOT, "outputs", "bench", stem + ".json"))
    name = os.path.basename(out)[:-5] if out.endswith(".json") else os.path.basename(out)
    work = os.path.join(os.path.abspath(ns.runs_dir), name + ".runs")
    if os.path.commonpath([work, os.path.join(C.ROOT, "leaderboard")]) == os.path.join(C.ROOT, "leaderboard"):
        raise BenchError("--runs-dir must be outside leaderboard/")
    cks = [] if ns.scripted else expand_checkpoints(ns.checkpoint)
    entry_type, shas = None, []
    if cks:
        missing = [p for p, _ in cks if not os.path.isfile(p)]
        if missing:
            raise BenchError("checkpoint file(s) not found: " + ", ".join(missing))
        unseeded = [p for p, s in cks if s is None]
        if unseeded:
            raise BenchError("training seed not determinable (no _s<N> in the path) for: " + ", ".join(unseeded)
                             + "; pass a .yaml {training_seed: path} mapping")
        seeds = [s for _, s in cks]
        if len(set(seeds)) != len(seeds):
            raise BenchError(f"duplicate training seeds {seeds}")
        if len(cks) < C.MIN_SEEDS_LEARNED:
            raise BenchError(f"{len(cks)} checkpoint(s): an entry has at least {C.MIN_SEEDS_LEARNED} training seeds "
                             "(spec §6.4, §8a)")
        shas = [C.sha256_file(p) for p, _ in cks]
        if len(set(shas)) != len(shas):
            raise BenchError("the same checkpoint file content appears twice")
        frozen = C.frozen_checkpoint_shas(fam)
        is_frozen = [x in frozen for x in shas]
        entry_type = ns.entry_type or ("baseline" if all(is_frozen) else "user-submission")
        if entry_type == "baseline" and not all(is_frozen):
            raise BenchError("--entry-type baseline needs every checkpoint to be a frozen v0.1 checkpoint")
        if entry_type == "user-submission" and any(is_frozen):
            raise BenchError("a frozen v0.1 checkpoint cannot be entered as a user submission")
        if entry_type == "user-submission" and not (ns.selection_rule or "").strip():
            raise BenchError("a user submission declares --selection-rule (spec §5.5)")
    runs = []
    for i, item in enumerate(cks or [None]):
        if item is None:
            run_out = os.path.join(work, "run_scripted.json")
            src = ["--scripted"]
        else:
            run_out = os.path.join(work, f"run_{i:02d}.json")
            src = ["--checkpoint", item[0], "--training_seed", str(item[1])]
        cmd = [HSRLAB_SH, "-p", RUNNER, "--family", fam, "--track", ns.track, "--difficulty", ns.difficulty,
               *src, "--out", run_out, "--headless", *rest]
        runs.append({"cmd": cmd, "out": run_out, "checkpoint": None if item is None else item[0],
                     "training_seed": None if item is None else item[1],
                     "sha256": None if item is None else shas[i]})
    return {"family": fam, "out": out, "work": work, "runs": runs, "entry_type": entry_type}


def run_with_watchdog(cmd: list[str], log_path: str, *, stall_s: float, retries: int = 3) -> int:
    for attempt in range(1, retries + 1):
        print(f"[hsrlab benchmark] attempt {attempt}: " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        with open(log_path, "a") as log:
            p = subprocess.Popen(cmd, cwd=C.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 start_new_session=True)
            last = [time.time()]
            traceback_seen = [False]

            def pump():
                for line in p.stdout:
                    last[0] = time.time()
                    log.write(line)
                    if "Traceback (most recent call last)" in line:
                        traceback_seen[0] = True
                    if line.startswith(("[bench]", "Refusing", "run_benchmark:", "manifest")) or "Error" in line:
                        print("    " + line.rstrip(), flush=True)

            t = threading.Thread(target=pump, daemon=True)
            t.start()
            stalled = False
            while p.poll() is None:
                time.sleep(2.0)
                if time.time() - last[0] > stall_s:
                    stalled = True
                    os.killpg(p.pid, signal.SIGKILL)
                    break
            p.wait()
            t.join(timeout=5)
        if stalled:
            print(f"[hsrlab benchmark] no output for {stall_s:.0f} s: killed (startup deadlock?); retrying",
                  flush=True)
            continue
        rc = p.returncode
        if traceback_seen[0] and rc == 0:
            rc = 1  # Isaac Sim's fast shutdown can discard the exit code; a traceback is a failure
        return rc
    return 1


def entry_meta(ns, p: dict, runs: list[dict]) -> dict:
    if runs[0]["policy"]["kind"] == "scripted":
        return {"entry_type": "scripted-reference", "method": ns.method or runs[0]["policy"]["controller"]["name"],
                "policy_type": "scripted", "checkpoint_selection_rule": SCRIPTED_RULE}
    if p["entry_type"] == "baseline":
        return {"entry_type": "baseline", "method": ns.method or BASELINE_METHOD, "policy_type": "ppo-rsl_rl",
                "checkpoint_selection_rule": ns.selection_rule or C.plugin(p["family"]).baseline_selection_rule}
    return {"entry_type": "user-submission", "method": ns.method or "user policy", "policy_type": ns.policy_type,
            "checkpoint_selection_rule": ns.selection_rule}


def caveats(fam: str, track: str, scripted: bool, statuses: list[str]) -> list[str]:
    out = C.plugin(fam).caveats(track)
    if any(s != "reference-platform" for s in statuses):
        out.append(f"not evaluated on the reference platform ({reference_host()}); no cross-check record exists "
                   "for this host, so the platform status is unverified-platform")
        out.append("the null-injection machinery test (spec §5.4 item 3) was run on the evaluating platform, not on "
                   "the reference platform")
    out.append("safety thresholds are provisional (configs/benchmark/safety_thresholds.yaml)")
    if scripted:
        out.append("scripted reference: a feasibility and motion reference, not optimal; never ranked with "
                   "learned entries")
    return out


def combine(ns, p: dict) -> dict:
    runs = []
    for r in p["runs"]:
        with open(r["out"]) as fh:
            runs.append(json.load(fh))
    meta = entry_meta(ns, p, runs)
    statuses = [C.platform_status(r["provenance"], track=ns.track, task_id=r["key"]["task_id"],
                                  manifest_sha=r["key"]["scenario_manifest"]["sha256"])["status"] for r in runs]
    return C.build_entry(runs, **meta, training_condition="nominal",
                         caveats=caveats(p["family"], ns.track, meta["entry_type"] == "scripted-reference",
                                         statuses))


def verify_resume(r: dict) -> str | None:
    """Why an existing run record cannot be reused for this run, or None."""
    try:
        with open(r["out"]) as fh:
            rec = json.load(fh)
    except (OSError, json.JSONDecodeError) as e:
        return f"unreadable ({e})"
    pol = rec.get("policy") or {}
    if r["checkpoint"] is None:
        return None if pol.get("kind") == "scripted" else "the record is not a scripted run"
    if pol.get("checkpoint_sha256") != r["sha256"]:
        return "its checkpoint_sha256 differs from the checkpoint given now"
    if rec.get("training_seed") != r["training_seed"]:
        return f"its training seed {rec.get('training_seed')} differs from {r['training_seed']}"
    return None


def main(argv: list[str]) -> int:
    ns, rest = build_parser().parse_known_args(argv)
    p = plan(ns, rest)
    if ns.dry_run:
        for r in p["runs"]:
            print("$ " + " ".join(shlex.quote(c) for c in r["cmd"]))
        print(f"# then: combine {len(p['runs'])} run record(s) -> {p['out']}"
              + (f" ({p['entry_type']})" if p["entry_type"] else "") + "; validate; print the table")
        return 0
    os.makedirs(p["work"], exist_ok=True)
    for r in p["runs"]:
        if ns.resume and os.path.isfile(r["out"]):
            why = verify_resume(r)
            if why:
                raise BenchError(f"--resume: {r['out']} cannot be reused: {why}")
            print(f"[hsrlab benchmark] resume: {os.path.basename(r['out'])} verified (checkpoint sha256)", flush=True)
            continue
        rc = run_with_watchdog(r["cmd"], r["out"][:-5] + ".log", stall_s=ns.stall_s)
        if rc != 0 or not os.path.isfile(r["out"]):
            print(f"[hsrlab benchmark] run failed (exit {rc}); log: {r['out'][:-5]}.log", file=sys.stderr)
            return 1
    result = combine(ns, p)
    os.makedirs(os.path.dirname(p["out"]), exist_ok=True)
    with open(p["out"], "w") as fh:
        json.dump(result, fh, indent=1)
    V = _load("validate")
    errs, warns = V.validate(result)
    print("\n" + C.standard_table(result, errs, warns))
    print(f"\nresult -> {os.path.relpath(p['out'], C.ROOT) if p['out'].startswith(C.ROOT) else p['out']}")
    for c, m in errs[:20]:
        print(f"  ERROR   [{c}] {m}")
    for c, m in warns:
        print(f"  WARNING [{c}] {m}")
    return 1 if errs else 0
