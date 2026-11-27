# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Manifest validity comparisons (docs/benchmark/specification.md §5.4 items 3 and 4). Pure Python.

    python3 source/hsrlab/hsrlab/benchmark/validity.py null     STREAM_RUN.json INJECTED_RUN.json
    python3 source/hsrlab/hsrlab/benchmark/validity.py recorder WITH_SAFETY.json WITHOUT_SAFETY.json

``null``: the stream run (``run_benchmark.py --stream --capture_out M``) and the run that injects ``M`` into the same
stream. Rows are compared field by field, as stored (bitwise for floats: the JSON round-trip of a float64 is
exact). Rows whose reset is *covered* -- every env's first episode (reset call 0) and, in a run without early
termination, every row -- must be identical; the others are reported.

``recorder``: the per-episode outcome flags -- ``success`` and the family plug-in's ``rate_fields``
(``FamilyPlugin.outcome_fields``) -- must be identical with and without the safety recorder.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys

#: fields that differ between the two runs by construction, not by behaviour
NULL_EXCLUDE = {"reset_readback_max_abs_err"}


def _rows(path):
    with open(path) as fh:
        rec = json.load(fh)
    return rec, {r["manifest_index"]: r for r in rec["episodes"]}


def compare_null(stream_path: str, inject_path: str) -> dict:
    s_rec, s = _rows(stream_path)
    i_rec, i = _rows(inject_path)
    early = any(r["terminated_by"] != "time_out" for r in s.values())
    out = {"indices": len(s), "early_termination_in_stream": early, "identical": [], "different": {},
           "covered": [], "covered_identical": True}
    for k in sorted(s):
        a, b = s[k], i.get(k)
        if b is None:
            out["different"][k] = ["missing in injected run"]
            continue
        diff = sorted(f for f in set(a) | set(b) if f not in NULL_EXCLUDE and a.get(f) != b.get(f))
        covered = a.get("reset_call") == 0 or not early
        if covered:
            out["covered"].append(k)
        if diff:
            out["different"][k] = diff
            if covered:
                out["covered_identical"] = False
        else:
            out["identical"].append(k)
    out["n_identical"] = len(out["identical"])
    out["n_covered"] = len(out["covered"])
    out["readback_inject"] = i_rec["validity"].get("readback_max_abs_err_by_component")
    out["verdict"] = "PASS" if out["covered_identical"] and out["n_covered"] > 0 else "FAIL"
    return out


def _core():
    key = "hsrlab_benchmark_core"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                        "core.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def compare_recorder(with_path: str, without_path: str) -> dict:
    ra, a = _rows(with_path)
    rb, b = _rows(without_path)
    fam = ra["derived"]["task_family"]
    if rb["derived"]["task_family"] != fam:
        raise ValueError("the two runs are of different families")
    flags = _core().plugin(fam).outcome_fields()
    keys = sorted(set(a) | set(b))
    missing = sorted({f for k in keys for r in (a.get(k), b.get(k)) if r is not None for f in flags if f not in r})
    diff = {k: {f: [a.get(k, {}).get(f), b.get(k, {}).get(f)] for f in flags
                if a.get(k, {}).get(f) != b.get(k, {}).get(f)} for k in keys}
    diff = {k: v for k, v in diff.items() if v}
    other = sorted({f for k in keys if k in a and k in b for f in set(a[k]) & set(b[k])
                    if a[k][f] != b[k][f] and f not in NULL_EXCLUDE})
    return {"indices": len(keys), "family": fam, "outcome_fields": list(flags), "outcome_fields_missing": missing,
            "outcome_differ": diff, "other_shared_fields_differing": other,
            "verdict": "PASS" if not diff and not missing and len(a) == len(b) else "FAIL"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3 or argv[0] not in ("null", "recorder"):
        print(__doc__)
        return 2
    res = compare_null(argv[1], argv[2]) if argv[0] == "null" else compare_recorder(argv[1], argv[2])
    print(json.dumps(res, indent=1))
    return 0 if res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
