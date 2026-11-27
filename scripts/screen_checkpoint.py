# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Decide whether a checkpoint is safe to put on the robot.

    # the deployment gate: screen a finished evaluation
    python3 scripts/screen_checkpoint.py --eval outputs/pp_depstaged/ds_s42

    # the early abort: screen a training log while it is still running
    python3 scripts/screen_checkpoint.py --train <lab-store>/jobs/logs/dsaa_433_dsa_s42.out

    python3 scripts/screen_checkpoint.py --selftest

Why this exists. The approach fix raises the deployable configuration's success from 0.352 to 0.561
(paired +0.209, ``t = 2.88``, nine seeds) and lowers the fraction of episodes in which a finger is
loaded against the tabletop for over ten seconds from 12.9 % to 7.4 % -- on 8 of 9 seeds. The ninth,
seed 46, went the other way: 4 % to **48 %**. That single seed is why the loading reduction is not
statistically significant, and it is also a policy nobody should put on a robot.

So the fix is not "the configuration is safe"; it is "the configuration is usually safe and the
exceptions are detectable". Deployment ships ONE policy, so a screen applied in advance is sufficient,
and is a different thing from excluding a seed after seeing the result.

Two screens, because they answer different questions:

* ``--eval`` is the **gate**. It reads the per-episode CSV the pinned protocol already produces and
  measures the loading directly, on the distribution the policy will actually be judged on. Use this
  before deploying anything.
* ``--train`` is the **early abort**. ``Metrics/pickplace_pregrasp_env_contact_fraction`` separated the
  bad seed by 4.2x at iteration ~2080 of 3000, so a run can be stopped a third of the way from the end
  instead of trained out and then rejected. Measured correspondence across six seeds:

      train 0.008 0.015 0.016 0.033 0.073 | 0.308
      eval  0.03  0.00  0.00  0.07  0.01  | 0.48

  Monotone at the top end, which is the end that matters.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import statistics as st
import sys

CONTROL_HZ = 60.0

EVAL_LOAD_LIMIT = 0.15
"""Reject if more than this fraction of evaluation episodes load a finger against the table > 10 s.

Set from the measured split rather than chosen: the eight acceptable seeds ran 0.00-0.07 and the
rejected one 0.48, so 0.15 sits about 2x above the worst acceptable seed and 3x below the failure.
It is deliberately NOT tight -- a screen that also rejects good checkpoints costs real training runs,
and the gap here is wide enough that it does not have to be tight to work."""

EVAL_LOAD_SECONDS = 10.0
"""Duration above which a loaded finger is a hardware concern rather than contact.

Ten seconds is not a physical threshold; it is the one the risk was characterised at
(internal note sim_to_real_critical_path). The underlying distribution is bimodal -- episodes either
brush the table briefly or rest on it for most of their length -- so the exact cut matters little."""

TRAIN_PRESS_LIMIT = 0.10
"""Abort training if the press fraction exceeds this. 1.4x the worst good seed, 3x below the bad one."""


def screen_eval(path: str) -> tuple[bool, dict]:
    """The deployment gate. ``path`` is a run directory or a results.csv."""
    csvs = [path] if path.endswith(".csv") else sorted(glob.glob(os.path.join(path, "**", "results.csv"),
                                                                 recursive=True))
    rows: list[dict] = []
    for f in csvs:
        with open(f, newline="") as fh:
            rows += list(csv.DictReader(fh))
    if not rows:
        return False, {"error": f"no results.csv rows under {path}"}
    key = "finger_env_contact_steps"
    if key not in rows[0]:
        return False, {"error": f"{key} absent -- evaluation predates the instrument, re-run it"}
    steps = [float(r[key]) for r in rows]
    thresh = EVAL_LOAD_SECONDS * CONTROL_HZ
    frac = sum(1 for x in steps if x > thresh) / len(steps)
    T = lambda v: v.strip() in ("True", "1", "1.0")  # noqa: E731
    out = {
        "episodes": len(rows),
        "loaded_over_%.0fs_fraction" % EVAL_LOAD_SECONDS: round(frac, 4),
        "limit": EVAL_LOAD_LIMIT,
        "median_loaded_steps": st.median(steps),
        "max_loaded_seconds": round(max(steps) / CONTROL_HZ, 2),
    }
    if "success" in rows[0]:
        out["success_rate"] = round(st.mean([T(r["success"]) for r in rows]), 4)
    # Report the force too when present, flagged -- it is NOT a hardware newton figure (N4).
    if "finger_env_force_mean_while_loaded_N" in rows[0]:
        fv = []
        for r in rows:
            try:
                fv.append(float(r["finger_env_force_mean_while_loaded_N"]))
            except (ValueError, TypeError):
                pass
        if fv:
            out["sim_force_mean_while_loaded_N_NOT_HARDWARE"] = round(st.median(fv), 1)
    return frac <= EVAL_LOAD_LIMIT, out


_PRESS_RE = re.compile(r"pregrasp_env_contact_fraction:\s*([0-9.]+)")


def screen_train(path: str) -> tuple[bool, dict]:
    """The early abort. ``path`` is a training stdout log."""
    with open(path, errors="replace") as fh:
        vals = [float(m.group(1)) for m in (_PRESS_RE.search(line) for line in fh) if m]
    if not vals:
        return False, {"error": "no pregrasp_env_contact_fraction in the log -- "
                                "the run predates the metric (added 198283e), or is not a PickPlace task"}
    recent = vals[-50:]
    latest = st.median(recent)
    return latest <= TRAIN_PRESS_LIMIT, {
        "samples": len(vals),
        "median_of_last_50": round(latest, 4),
        "limit": TRAIN_PRESS_LIMIT,
        "peak": round(max(vals), 4),
    }


def _report(ok: bool, info: dict, what: str) -> int:
    print(f"\n{what}")
    for k, v in info.items():
        print(f"  {k:46s} {v}")
    if "error" in info:
        print("\n  INCONCLUSIVE -- the screen could not be applied. Do not read this as a pass.")
        return 2
    print("\n  " + ("PASS -- within the screen" if ok else
                    "REJECT -- do not deploy this checkpoint"))
    if not ok:
        print("  A checkpoint over the limit rests a finger on the table for a large share of\n"
              "  episodes. That is a damage risk on hardware, not a performance one, so it is a\n"
              "  reject rather than a caveat. Train another seed.")
    return 0 if ok else 1


def selftest() -> int:
    import tempfile
    ok = True
    with tempfile.TemporaryDirectory() as d:
        def write(name, loads, succ=1):
            os.makedirs(os.path.join(d, name), exist_ok=True)
            with open(os.path.join(d, name, "results.csv"), "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["success", "finger_env_contact_steps"])
                for x in loads:
                    w.writerow([succ, x])
        # 100 episodes, 7 of them loaded > 600 steps -> 0.07, a pass
        write("good", [10] * 93 + [900] * 7)
        # 48 of 100 loaded -> 0.48, the seed-46 signature, a reject
        write("bad", [10] * 52 + [900] * 48)
        for name, want in (("good", True), ("bad", False)):
            got, info = screen_eval(os.path.join(d, name))
            good = got is want
            ok &= good
            print(f"  {'PASS' if good else 'FAIL'}  eval screen {name:5s} -> {got} (want {want}), "
                  f"frac {info.get('loaded_over_10s_fraction')}")
        # training logs
        for name, vals, want in (("train_good", [0.01] * 60, True), ("train_bad", [0.31] * 60, False)):
            p = os.path.join(d, name + ".out")
            with open(p, "w") as fh:
                for v in vals:
                    fh.write(f"   Metrics/pickplace_pregrasp_env_contact_fraction: {v}\n")
            got, info = screen_train(p)
            good = got is want
            ok &= good
            print(f"  {'PASS' if good else 'FAIL'}  train screen {name:10s} -> {got} (want {want}), "
                  f"median {info.get('median_of_last_50')}")
        # a log without the metric must be INCONCLUSIVE, not a pass
        p = os.path.join(d, "old.out")
        open(p, "w").write("Learning iteration 10/3000\n")
        got, info = screen_train(p)
        good = (got is False) and ("error" in info)
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  missing metric -> inconclusive, not a silent pass")
        # an evaluation predating the force/steps column likewise
        os.makedirs(os.path.join(d, "old_eval"), exist_ok=True)
        with open(os.path.join(d, "old_eval", "results.csv"), "w", newline="") as fh:
            csv.writer(fh).writerows([["success"], [1]])
        got, info = screen_eval(os.path.join(d, "old_eval"))
        good = (got is False) and ("error" in info)
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  eval without the column -> inconclusive")
    print("\nSELFTEST " + ("PASSED" if ok else "FAILED"))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", help="Evaluation run directory, or a results.csv. The deployment gate.")
    ap.add_argument("--train", help="Training stdout log. The early abort.")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.eval and not a.train:
        ap.error("pass --eval, --train or --selftest")
    rc = 0
    if a.eval:
        rc |= _report(*screen_eval(a.eval), "DEPLOYMENT GATE (evaluation loading)")
    if a.train:
        rc |= _report(*screen_train(a.train), "EARLY ABORT (training press fraction)")
    return rc


if __name__ == "__main__":
    sys.exit(main())
