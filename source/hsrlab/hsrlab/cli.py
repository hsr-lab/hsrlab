#!/usr/bin/env python3
# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""``bin/hsrlab``: the user-facing CLI. Thin wrappers over HSRLab's scripts; no training logic here.

    hsrlab list [--all]
    hsrlab audit    --robot benchmark|physical [--level basic|physical|strict]
    hsrlab validate --task <Family> --fidelity physical [--mode structural|scripted|physical]
    hsrlab compat   --task <Family> --checkpoint <path> [--fidelity physical]
    hsrlab train    --task <Family> --fidelity benchmark|physical|stress|calibrated [perturbations] [--seed N]
                    [--max_iterations N] [--num_envs N] [anything Isaac Lab's trainer accepts]
    hsrlab play     --task <Family> --checkpoint pretrained|<path> [--fidelity ...]
    hsrlab evaluate --task <Family> --checkpoint pretrained|<path> [--fidelity ...] [--protocol paper-v0.1]
    hsrlab benchmark --checkpoints <yaml|dir> [--dry-run]          (v0.1 protocol, scripts/hsrlab_benchmark.py)
    hsrlab benchmark --task PickPlace --track standard --difficulty medium
                     (--checkpoint <pt> [--checkpoint <pt> ...] | --checkpoint seeds.yaml | --scripted)
                     [--out result.json] [--dry-run]                (benchmark 0.2.0-dev manifest runner)
    hsrlab validate-result <result.json> [...] [--strict]

Every subcommand that would start Isaac Sim accepts ``--dry-run``: print the exact command(s) and the
label, run nothing.

Fidelity levels (``docs/fidelity_profiles.md``):
  benchmark  robot profile benchmark-v0 (v0.1 dynamics) -> the canonical ids, the existing scripts, unchanged
  physical   robot profile physical-v1 -> HSR-<Family>-Physical[-Play]-v1
  stress     physical-v1 + perturbation modules, applied to the env cfg at construction time
  calibrated robot profile hsrb-calibrated-arm-v1 (HSRLab v0.2.0) -> HSR-<Family>-CalArm[-Play]-v1
             (Reach / Grasp / PickPlace; docs/robot/calibrated_hsrb.md)

physical and stress runs print and record ``EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE``
(in params/env.yaml as ``hsrlab_label``, and in ``hsrlab_run.json`` next to the run's outputs); calibrated runs
print and record ``R.CALIBRATED_LABEL`` the same way.

How stress perturbations reach the env. Isaac Lab 3.0 forwards only ``physics=/renderer=/presets=``
to Hydra (``scripts/_launcher.py``), so they cannot be passed as overrides. Instead this file is
re-entered under the Isaac python (``hsrlab.sh -p cli.py _isaac ...``); it wraps ``gymnasium.make``
so that the env cfg handed to ``gym.make(<HSR id>, cfg=...)`` -- by Isaac Lab's own rsl_rl
train/play entry points or by ``scripts/evaluate.py``, all unmodified -- gets the perturbation
modules applied to THAT instance just before the env is built. No task id or class is added or
changed; the cfg recorded in params/env.yaml is the cfg that ran.

This file runs under plain python3 (everything except ``_isaac``) and imports nothing from the
``hsrlab`` package there: the registry and the perturbation validators are loaded by path.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
# Run as a script, sys.path[0] is this package directory, whose children (datasets/, assets/,
# evaluation/ ...) would shadow top-level packages of the same name. Drop it.
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == _HERE:
    sys.path.pop(0)

import argparse  # noqa: E402
import datetime  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import shlex  # noqa: E402
import subprocess  # noqa: E402

ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
HSRLAB_SH = os.path.join(ROOT, "hsrlab.sh")
SCRIPTS = os.path.join(ROOT, "scripts")

EXIT_NOT_AVAILABLE = 3
#: Separates `_isaac`'s own options from the forwarded ones. Not "--": isaaclab.sh's argparse rejects it.
ARGV_SEP = "::"


def _load(name: str, path: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("hsrlab_public_registry", os.path.join(_HERE, "profiles", "registry.py"))
#: benchmark 0.2.0-dev (pure halves, loaded by path like the registry)
BC = _load("hsrlab_benchmark_core", os.path.join(_HERE, "benchmark", "core.py"))
BCLI = _load("hsrlab_benchmark_cli_bench", os.path.join(_HERE, "benchmark", "cli_bench.py"))
P = _load("hsrlab_public_perturbations", os.path.join(_HERE, "profiles", "perturbations.py"))

LABEL = R.EXPERIMENTAL_LABEL


class CLIError(SystemExit):
    """A refusal with a message and an exit code (2 = usage, 3 = not available yet)."""

    def __init__(self, msg: str, code: int = 2):
        print(f"hsrlab: {msg}", file=sys.stderr)
        super().__init__(code)


# --------------------------------------------------------------------------------------------
# Plans: what would run. --dry-run prints them; tests assert on them.
# --------------------------------------------------------------------------------------------

def _plan(cmds: list[list[str]], *, label: str | None = None, notes: list[str] | None = None,
          record: dict | None = None) -> dict:
    return {"commands": cmds, "label": label, "notes": notes or [], "record": record}


def _print_plan(plan: dict) -> None:
    if plan["label"]:
        print(f"*** {plan['label']} ***")
    for n in plan["notes"]:
        print(f"note: {n}")
    for c in plan["commands"]:
        print("$ " + " ".join(shlex.quote(x) for x in c))


def _launcher():
    return _load("hsrlab_scripts_launcher", os.path.join(SCRIPTS, "_launcher.py"))


def _execute(plan: dict) -> int:
    if plan["label"]:
        _banner(plan["label"])
    for n in plan["notes"]:
        print(f"[hsrlab] note: {n}", flush=True)
    rc = 0
    for cmd in plan["commands"]:
        print("[hsrlab] " + " ".join(shlex.quote(x) for x in cmd), flush=True)
        # _call_and_verify: Isaac Sim's fast_shutdown discards exit codes; a traceback means failure.
        rc = _launcher()._call_and_verify(cmd)
        if rc != 0:
            break
    rec = plan.get("record")
    if rec and rec.get("path"):
        os.makedirs(os.path.dirname(rec["path"]), exist_ok=True)
        with open(rec["path"], "w") as fh:
            json.dump({**rec["data"], "exit_code": rc}, fh, indent=2)
        print(f"[hsrlab] recorded {rec['path']}")
    if plan["label"]:
        _banner(plan["label"])
    return rc


def _banner(label: str) -> None:
    line = "=" * (len(label) + 8)
    print(f"\n{line}\n    {label}\n{line}\n", flush=True)


def _script(name: str) -> str:
    path = os.path.join(SCRIPTS, name)
    if not os.path.isfile(path):
        raise CLIError(f"scripts/{name} is not available yet (built by another v0.2-dev workstream).",
                       EXIT_NOT_AVAILABLE)
    return path


def _family(name: str) -> str:
    try:
        return R.resolve_family(name)
    except KeyError as e:
        raise CLIError(str(e.args[0])) from None


def _ids(family: str, fidelity: str) -> tuple[str, str]:
    """(train id, play/eval id) for a family at a fidelity, or a refusal saying why there is none."""
    if fidelity == "benchmark":
        return R.benchmark_ids(family)
    if fidelity == "calibrated":
        cal = R.calibrated_ids(family)
        if cal is None:
            raise CLIError(f"{family} at fidelity 'calibrated': not provided -- the base is not calibrated. "
                           "Use --fidelity benchmark or physical.", EXIT_NOT_AVAILABLE)
        missing = [t for t in cal if t not in set(R.registered_ids())]
        if missing:
            raise CLIError(f"{', '.join(missing)} not registered (tasks/manager_based/calibrated/).", EXIT_NOT_AVAILABLE)
        return cal
    phys = R.physical_ids(family)
    if phys is None:
        raise CLIError(f"{family} at fidelity {fidelity!r}: {R.FAMILY_SPECS[family].physical_note}. "
                       "Use --fidelity benchmark.", EXIT_NOT_AVAILABLE)
    reg = set(R.registered_ids())
    missing = [t for t in phys if t not in reg]
    if missing:
        raise CLIError(f"{', '.join(missing)} not registered yet (the Physical-v1 task package "
                       "tasks/manager_based/physical/ is built by another v0.2-dev workstream).",
                       EXIT_NOT_AVAILABLE)
    return phys


# --------------------------------------------------------------------------------------------
# Perturbation flags
# --------------------------------------------------------------------------------------------

def _add_perturbation_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("stress perturbation modules (--fidelity stress only)")
    g.add_argument("--object-pose-noise", type=float, metavar="M",
                   help="uniform +-M metres on object-derived observations (e.g. 0.02)")
    g.add_argument("--action-delay-steps", metavar="N|MIN,MAX",
                   help="arm command delay in policy steps (60 Hz: 1 step = 16.7 ms); a range is per episode")
    g.add_argument("--mass-rand", metavar="LO,HI", help="object mass scale range, per reset (e.g. 0.75,1.25)")
    g.add_argument("--friction-rand", metavar="SLO,SHI[,DLO,DHI]",
                   help="object static (and optionally dynamic) friction range, at startup")
    g.add_argument("--gain-rand", metavar="LO,HI", help="arm-chain stiffness/damping scale range, per reset")


def perturbation_spec(ns: argparse.Namespace) -> dict:
    """CLI flags -> validated ``{module: params}`` (pure; refuses bad values before anything runs)."""
    spec: dict = {}
    try:
        if ns.object_pose_noise is not None:
            spec["object_pose_noise"] = {"magnitude_m": ns.object_pose_noise}
        if ns.action_delay_steps is not None:
            d = P.parse_delay(ns.action_delay_steps)
            spec["action_delay"] = {"steps": list(d) if isinstance(d, tuple) else d}
        if ns.mass_rand is not None:
            spec["mass_randomization"] = {"scale_range": list(P.parse_pair(ns.mass_rand, "mass_randomization"))}
        if ns.friction_rand is not None:
            parts = [p for p in ns.friction_rand.replace(":", ",").split(",") if p.strip()]
            if len(parts) not in (2, 4):
                raise P.PerturbationError(f"friction_randomization: expected SLO,SHI[,DLO,DHI], got {ns.friction_rand!r}")
            s = [float(parts[0]), float(parts[1])]
            spec["friction_randomization"] = {"static_range": s,
                                              "dynamic_range": [float(parts[2]), float(parts[3])] if len(parts) == 4 else None}
        if ns.gain_rand is not None:
            spec["actuator_gain_randomization"] = {"scale_range": list(P.parse_pair(ns.gain_rand, "actuator_gain_randomization"))}
        return P.validate_spec(spec)
    except (P.PerturbationError, ValueError) as e:
        raise CLIError(str(e)) from None


def _check_fidelity_spec(family: str, fidelity: str, spec: dict) -> None:
    if fidelity != "stress" and spec:
        raise CLIError(f"perturbation flags ({', '.join(spec)}) apply only to --fidelity stress; "
                       f"{fidelity} runs the profile unperturbed.")
    if fidelity == "stress" and not spec:
        raise CLIError("--fidelity stress needs at least one perturbation module "
                       "(--object-pose-noise, --action-delay-steps, --mass-rand, --friction-rand, --gain-rand); "
                       "without one it is --fidelity physical.")
    if family == "Reach" and any(k in spec for k in ("object_pose_noise", "mass_randomization", "friction_randomization")):
        raise CLIError("Reach has no object: only --action-delay-steps and --gain-rand apply.")


def _isaac_cmd(action: str, fidelity: str, spec: dict, argv: list[str]) -> list[str]:
    return [HSRLAB_SH, "-p", os.path.abspath(__file__), "_isaac", action, "--fidelity", fidelity,
            "--spec", json.dumps(spec, sort_keys=True), ARGV_SEP, *argv]


def _run_record(family, fidelity, task, action, spec, extra=None, profile=None) -> dict:
    return {"label": R.label(fidelity), "family": family, "fidelity": fidelity,
            "robot_profile": profile or R.ROBOT_PROFILE[fidelity],
            "task": task, "action": action, "perturbations": spec,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            **(extra or {})}


# --------------------------------------------------------------------------------------------
# Checkpoints
# --------------------------------------------------------------------------------------------

def resolve_pretrained(family: str) -> tuple[str | None, dict | None, str]:
    """(local path or None, metadata entry, message) for the family's canonical seed-42 checkpoint."""
    meta = R.pretrained_checkpoints()
    if meta is None:
        return None, None, ("no pretrained checkpoints are distributed with this release; "
                            "train one (bin/hsrlab train) and pass --checkpoint <path>")
    cands = [c for c in R.canonical_checkpoints(family, meta) if c["seed"] == 42]
    if not cands:
        return None, None, f"no seed-42 benchmark checkpoint is recorded for {family}"
    entry = cands[0]
    path = R.local_checkpoint(entry)
    if path is None:
        return None, entry, (
            f"{family} canonical checkpoint ({entry['class']}, seed 42, {entry['train_task']} @ iteration "
            f"{entry['iteration']}, sha256 {entry['sha256'][:12]}...) is not on this machine.\n"
            f"  expected at : {entry['local_path']}  (or $HSRLAB_CHECKPOINTS/<run dir>/<file>)\n"
            f"  lives on    : {entry['location']['machine']}:{entry['location']['path']}\n"
            f"  obtain      : {entry['obtain']}")
    if not R.verify_sha256(path, entry["sha256"]):
        return None, entry, f"{path} exists but its sha256 is not {entry['sha256']}; refusing to use it"
    return path, entry, f"using {path} (sha256 verified)"


def _checkpoint(family: str, fidelity: str, value: str, dry_run: bool) -> tuple[str, list[str]]:
    notes = []
    if value != "pretrained":
        if not dry_run and not os.path.isfile(value):
            raise CLIError(f"no checkpoint at {value}")
        return os.path.abspath(value) if os.path.isfile(value) else value, notes
    if fidelity != "benchmark":
        raise CLIError(f"there is no pretrained {R.ROBOT_PROFILE[fidelity]} checkpoint. A benchmark-v0 checkpoint "
                       f"run at fidelity {fidelity} is a TRANSFER evaluation: pass its path explicitly.",
                       EXIT_NOT_AVAILABLE)
    path, entry, msg = resolve_pretrained(family)
    if path is None:
        if dry_run and entry is not None:
            notes.append(msg.splitlines()[0])
            return os.path.join(ROOT, entry["local_path"]), notes
        raise CLIError(msg, EXIT_NOT_AVAILABLE)
    notes.append(msg)
    return path, notes


# --------------------------------------------------------------------------------------------
# Subcommands
# --------------------------------------------------------------------------------------------

def _print_tracks(with_ids: bool) -> None:
    rows = BC.track_rows()
    hdr = ["Family", "Track", "Robot profile", "Tiers (easy / medium / hard)", "Learning baseline", "Manifest runner"]
    if with_ids:
        hdr.insert(3, "Eval id")
    table = []
    for r in rows:
        row = [r["family"], r["track"], r["robot_profile"], " / ".join(r["tiers"][t] for t in BC.TIERS),
               r["learning_baseline"], ", ".join(r["runner"]) or "-"]
        if with_ids:
            row.insert(3, r["eval_id"] + ("" if r["registered"] else " [not registered]"))
        table.append(tuple(row))
    w = [max(len(str(x[i])) for x in [hdr, *table]) for i in range(len(hdr))]
    fmt = "  ".join(f"{{:<{n}}}" for n in w)
    print(fmt.format(*hdr))
    print(fmt.format(*("-" * n for n in w)))
    prev = None
    for row in table:
        if prev is not None and row[1] != prev:
            print()
        print(fmt.format(*row))
        prev = row[1]


def cmd_list(ns, rest) -> int:
    if rest:
        raise CLIError(f"unexpected arguments: {' '.join(rest)}")
    if ns.all:
        print("Public families x tracks, with the eval id each result is scored on:\n")
        _print_tracks(with_ids=True)
        groups = R.all_ids_by_family()
        total = sum(len(v) for v in groups.values())
        print(f"\nAll {total} registered HSR-* ids, by family (class from configs/frozen_baselines.yaml; "
              "'-' = no recorded result):")
        for fam, rows in groups.items():
            print(f"\n{fam} ({len(rows)})")
            w = max(len(t) for t, _ in rows) if rows else 0
            for tid, cls in rows:
                print(f"  {tid:<{w}}  {cls}")
        return 0
    print("HSRLab public tasks: families x tracks (docs/benchmark/specification.md sec. 1).")
    print("`hsrlab list --all` shows the eval ids and every registered id.\n")
    _print_tracks(with_ids=False)
    print("\nstress = physical + exactly one standard perturbation (POSE-NOISE, LATENCY, MASS, FRICTION, GAINS).")
    print("MobilePickPlace: experimental, abstract-base only; on no track and no leaderboard (`--all` lists its ids).")
    print(f"physical / stress runs are labelled: {LABEL}")
    print(f"calibrated = robot profile {R.ROBOT_PROFILE['calibrated']} (HSRLab v0.2.0) for "
          + ", ".join(f for f in R.FAMILIES if R.calibrated_ids(f)) + " (`--fidelity calibrated`; `--all` lists its ids; "
          "docs/robot/calibrated_hsrb.md)")
    print("v0.1 PPO baseline success (v0.1 protocol, stream of resets; NOT comparable with benchmark 0.2.0-dev manifest "
          "results): " + "; ".join(
              f"{r['family']} {r['reference']['mean']:.3f} ± {r['reference']['sd']:.3f}"
              for r in R.public_table() if r["fidelity"] == "benchmark" and r["family"] in BC.TRACK_FAMILIES["standard"]))
    return 0


def plan_audit(ns, rest) -> dict:
    script = _script("audit_robot.py")
    cmd = [HSRLAB_SH, "-p", script, "--robot", ns.robot]
    if ns.level:
        cmd += ["--level", ns.level]
    return _plan([cmd + rest])


def plan_validate(ns, rest) -> dict:
    fam = _family(ns.task)
    if ns.fidelity != "physical":
        raise CLIError("validate covers --fidelity physical only (the benchmark ids are frozen v0.1 tasks).")
    script = _script("validate_task.py")
    train, _ = _ids(fam, "physical")
    cmd = [HSRLAB_SH, "-p", script, "--task", train]
    if ns.mode:
        cmd += ["--mode", ns.mode]
    return _plan([cmd + rest], label=LABEL)


def plan_compat(ns, rest) -> dict:
    fam = _family(ns.task)
    script = _script("check_policy_compatibility.py")
    _, play = _ids(fam, ns.fidelity)
    ck, notes = _checkpoint(fam, "benchmark", ns.checkpoint, ns.dry_run)
    return _plan([[HSRLAB_SH, "-p", script, "--checkpoint", ck, "--task", play, *rest]], notes=notes)


def plan_train(ns, rest) -> dict:
    fam = _family(ns.task)
    spec = perturbation_spec(ns)
    _check_fidelity_spec(fam, ns.fidelity, spec)
    train, _ = _ids(fam, ns.fidelity)
    argv = ["--task", train]
    for flag in ("seed", "max_iterations", "num_envs"):
        v = getattr(ns, flag)
        if v is not None:
            argv += [f"--{flag}", str(v)]
    argv += rest
    if ns.fidelity == "benchmark":
        notes = ["benchmark-v0 training of a frozen v0.1 task: a new run is NOT one of the frozen baselines "
                 "(those are identified by sha256 in configs/frozen_baselines.yaml)."]
        return _plan([[sys.executable, os.path.join(SCRIPTS, "train.py"), *argv]], notes=notes)
    _launcher()._reject_unsupported_overrides(rest)
    if "--run_name" not in rest:
        # <stamp>_physical / <stamp>_stress: a v0.2-dev run is never mistaken for a v0 run in logs/rsl_rl/<exp>/
        argv += ["--run_name", ns.fidelity]
    notes = [f"robot profile {R.ROBOT_PROFILE[ns.fidelity]}; task {train}"]
    if spec:
        notes.append("perturbations applied at env-cfg construction: " + json.dumps(spec, sort_keys=True))
    notes.append("label and perturbations are recorded in <run>/params/env.yaml (hsrlab_*) and <run>/hsrlab_run.json")
    return _plan([_isaac_cmd("train", ns.fidelity, spec, argv)], label=R.label(ns.fidelity), notes=notes)


def plan_play(ns, rest) -> dict:
    fam = _family(ns.task)
    spec = perturbation_spec(ns)
    _check_fidelity_spec(fam, ns.fidelity, spec)
    _, play = _ids(fam, ns.fidelity)
    ck, notes = _checkpoint(fam, ns.fidelity, ns.checkpoint, ns.dry_run)
    argv = ["--task", play, "--checkpoint", ck, *rest]
    if ns.fidelity == "benchmark":
        return _plan([[sys.executable, os.path.join(SCRIPTS, "play.py"), *argv]], notes=notes)
    _launcher()._reject_unsupported_overrides(rest)
    return _plan([_isaac_cmd("play", ns.fidelity, spec, argv)], label=R.label(ns.fidelity), notes=notes)


def plan_evaluate(ns, rest) -> dict:
    fam = _family(ns.task)
    spec = perturbation_spec(ns)
    _check_fidelity_spec(fam, ns.fidelity, spec)
    _, evid = _ids(fam, ns.fidelity)
    ck, notes = _checkpoint(fam, ns.fidelity, ns.checkpoint, ns.dry_run)
    if ns.protocol and ns.fidelity != "benchmark":
        raise CLIError("--protocol paper-v0.1 is the v0.1 benchmark protocol; it does not apply to "
                       f"fidelity {ns.fidelity} (physical-v1 is experimental).")
    argv = ["--task", evid, "--checkpoint", ck,
            "--episodes", str(ns.episodes), "--num_envs", str(ns.num_envs), "--seed", str(ns.seed)]
    if fam in R.SAMPLED_GRIPPER_FAMILIES:
        argv.append("--stochastic_gripper")
    if ns.protocol:
        argv += ["--protocol", ns.protocol]
    out_dir = ns.out_dir
    if ns.fidelity != "benchmark" and out_dir is None:
        # Never next to the checkpoint: a canonical checkpoint's directory may hold its benchmark results.json.
        stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        out_dir = os.path.join(ROOT, "outputs", "v0.2-dev", "evaluate", f"{fam}-{ns.fidelity}", stamp)
    if out_dir:
        argv += ["--out_dir", out_dir]
    argv += rest
    if (ns.episodes, ns.num_envs, ns.seed) != tuple(R.STANDARD_PROTOCOL.values()):
        notes.append(f"NON-STANDARD protocol {ns.episodes}/{ns.num_envs}/{ns.seed}: not comparable with any reference figure")
    if ns.fidelity == "benchmark":
        if not ns.protocol:
            notes.append("standard protocol, development run; pass --protocol paper-v0.1 for the enforced v0.1 "
                         "protocol (reference machine, clean tree)")
        return _plan([[HSRLAB_SH, "-p", os.path.join(SCRIPTS, "evaluate.py"), *argv]], notes=notes)
    _launcher()._reject_unsupported_overrides(rest)
    notes.append(f"results -> {out_dir}/results.json; label -> {out_dir}/hsrlab_run.json")
    record = {"path": os.path.join(out_dir, "hsrlab_run.json"),
              "data": _run_record(fam, ns.fidelity, evid, "evaluate", spec, {"checkpoint": ck})}
    return _plan([_isaac_cmd("evaluate", ns.fidelity, spec, argv)], label=R.label(ns.fidelity), notes=notes,
                 record=record)


def plan_benchmark(ns, rest) -> dict:
    cmd = [sys.executable, os.path.join(SCRIPTS, "hsrlab_benchmark.py"), "--checkpoints", ns.checkpoints, *rest]
    return _plan([cmd])


def cmd_validate_result(ns, rest) -> int:
    V = _load("hsrlab_benchmark_validate", os.path.join(_HERE, "benchmark", "validate.py"))
    return V.main([*ns.result, *(["--strict"] if ns.strict else []), *rest])


# --------------------------------------------------------------------------------------------
# Isaac side: re-entered as `hsrlab.sh -p cli.py _isaac <action> ...`
# --------------------------------------------------------------------------------------------

#: Package holding the v0.2-dev experimental Physical-v1 variants (DEV02-RELACT, plan Amendment 1 A1.3).
_PHYSICAL_PKG = "hsrlab.tasks.manager_based.physical"


def _physical_variant_ids() -> tuple[str, ...]:
    """Ids registered in ``PHYSICAL_V1_RELATIVE_TASKS`` and ``PHYSICAL_V1_1_TASKS`` (DEV02-V11): accepted under
    physical/stress like the Physical-v1 ids.

    Isaac side only (the package registers them, so it is already imported when gym.make sees one)."""
    mod = sys.modules.get(_PHYSICAL_PKG)
    if mod is None:
        try:
            mod = importlib.import_module(_PHYSICAL_PKG)
        except Exception:  # noqa: BLE001 -- not importable: no variant is registered either
            return ()
    return (tuple(getattr(mod, "PHYSICAL_V1_RELATIVE_TASKS", {}) or ())
            + tuple(getattr(mod, "PHYSICAL_V1_1_TASKS", {}) or ())
            + tuple(getattr(mod, "PHYSICAL_V1_1_LINK_COST_TASKS", {}) or ()))  # DEV02-LSC, dev only


#: Profile label of the Physical-v1.1 ids (DEV02-V11, internal plan): physical-v1 values plus the
#: torso-coupling control-path fix.
PROFILE_V1_1 = "physical-v1.1"


def _variant_profile(env_id: str, fidelity: str) -> str:
    """``physical-v1.1`` for an id in ``PHYSICAL_V1_1_TASKS``, else the fidelity's profile (unchanged)."""
    mod = sys.modules.get(_PHYSICAL_PKG)
    if str(env_id) in (tuple(getattr(mod, "PHYSICAL_V1_1_TASKS", {}) or ())
                       + tuple(getattr(mod, "PHYSICAL_V1_1_LINK_COST_TASKS", {}) or ())):  # DEV02-LSC: v1.1 plant
        return PROFILE_V1_1
    return R.ROBOT_PROFILE[fidelity]


def _install_make_hook(fidelity: str, spec: dict, action: str) -> None:
    import gymnasium as gym

    original = gym.make
    pert = P  # loaded by path; its Isaac Lab imports are lazy and resolve here, under the Isaac python

    def make(env_id, *args, **kwargs):
        cfg = kwargs.get("cfg")
        if cfg is not None and str(env_id).startswith("HSR-") and getattr(cfg, "hsrlab_fidelity", None) is None:
            fam = R.family_of(str(env_id))
            if fidelity == "calibrated":
                if str(env_id) not in (R.calibrated_ids(fam) or ()):
                    # The label would be a lie: calibrated means the CalArm task, nothing else.
                    raise RuntimeError(f"fidelity calibrated requires a CalArm id, got {env_id}")
            elif fidelity != "benchmark" and str(env_id) not in (R.physical_ids(fam) or ()) + _physical_variant_ids():
                # The label would be a lie: physical/stress means the physical-v1 task, nothing else.
                raise RuntimeError(f"fidelity {fidelity} requires a Physical-v1 id, got {env_id}")
            if spec:
                pert.apply_spec(cfg, spec)
            cfg.hsrlab_fidelity = fidelity
            profile = _variant_profile(str(env_id), fidelity)
            cfg.hsrlab_robot_profile = profile
            cfg.hsrlab_label = R.label(fidelity)
            applied = pert.applied(cfg)
            print(f"[hsrlab] {R.label(fidelity)}", flush=True)
            print(f"[hsrlab] {env_id}: fidelity {fidelity} ({profile}); perturbations applied: "
                  + (json.dumps([{a['module']: a['params']} for a in applied]) if applied else "none"), flush=True)
            log_dir = getattr(cfg, "log_dir", None)
            if log_dir and action in ("train", "play"):
                os.makedirs(log_dir, exist_ok=True)
                with open(os.path.join(log_dir, "hsrlab_run.json" if action == "train" else "hsrlab_play.json"), "w") as fh:
                    json.dump(_run_record(fam, fidelity, str(env_id), action, spec, {"applied": applied}, profile), fh, indent=2)
        return original(env_id, *args, **kwargs)

    gym.make = make


def _isaac_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="hsrlab _isaac")
    ap.add_argument("action", choices=("train", "play", "evaluate"))
    ap.add_argument("--fidelity", required=True, choices=("physical", "stress", "calibrated"))  # never benchmark
    ap.add_argument("--spec", default="{}")
    if ARGV_SEP in argv:
        i = argv.index(ARGV_SEP)
        head, rest = argv[:i], argv[i + 1:]
    else:
        head, rest = argv, []
    ns = ap.parse_args(head)
    spec = P.validate_spec(json.loads(ns.spec))
    rest = [a for a in rest if a != "--headless"]  # Isaac Lab 3.0: headless = no visualizer (see _launcher)
    _banner(R.label(ns.fidelity))
    _install_make_hook(ns.fidelity, spec, ns.action)

    import runpy

    isaaclab = os.environ.get("ISAACLAB_PATH",
                              os.path.join(os.path.expanduser("~"), "Projects", "IsaacLab-3.0.0-beta2"))
    rl_root = os.path.join(isaaclab, "scripts", "reinforcement_learning")
    sys.path.insert(0, rl_root)
    if ns.action == "train":
        sys.path.insert(0, os.path.join(rl_root, "rsl_rl"))
        from common import import_local_module  # Isaac Lab's own loader, as its unified `train` uses

        mod = import_local_module("isaaclab_rl_train_rsl_rl", os.path.join(rl_root, "rsl_rl", "train_rsl_rl.py"))
        mod.run(["--external_callback", "hsrlab.register_external_tasks", *rest])
        return 0
    if ns.action == "play":
        script = os.path.join(rl_root, "rsl_rl", "play_rsl_rl.py")
        sys.path.insert(0, os.path.dirname(script))
        sys.argv = [script, "--external_callback", "hsrlab.register_external_tasks", *rest]
        runpy.run_path(script, run_name="__main__")
        return 0
    script = os.path.join(SCRIPTS, "evaluate.py")
    sys.argv = [script, *rest]
    runpy.run_path(script, run_name="__main__")  # evaluate.py closes the app with its own exit code
    return 0


# --------------------------------------------------------------------------------------------
# Parser
# --------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="hsrlab", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="See docs/fidelity_profiles.md. Unknown arguments are passed to the wrapped script.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list", help="public tasks per family and fidelity")
    p.add_argument("--all", action="store_true", help="every registered HSR-* id, grouped by family, with its class")

    p = sub.add_parser("audit", help="audit a robot profile (wraps scripts/audit_robot.py)")
    p.add_argument("--robot", required=True, choices=("benchmark", "physical"))
    p.add_argument("--level", choices=("basic", "physical", "strict"))

    p = sub.add_parser("validate", help="validate a Physical-v1 task (wraps scripts/validate_task.py)")
    p.add_argument("--task", required=True)
    p.add_argument("--fidelity", default="physical", choices=("physical",))
    p.add_argument("--mode", choices=("structural", "scripted", "physical"))

    p = sub.add_parser("compat", help="check a checkpoint against a profile (wraps scripts/check_policy_compatibility.py)")
    p.add_argument("--task", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fidelity", default="physical", choices=R.FIDELITIES[:2])

    p = sub.add_parser("train", help="train a policy")
    p.add_argument("--task", required=True, help="family: " + ", ".join(R.FAMILIES))
    p.add_argument("--fidelity", default="benchmark", choices=R.FIDELITIES)
    p.add_argument("--seed", type=int)
    p.add_argument("--max_iterations", "--max-iterations", dest="max_iterations", type=int)
    p.add_argument("--num_envs", "--num-envs", dest="num_envs", type=int)
    _add_perturbation_args(p)

    p = sub.add_parser("play", help="replay a checkpoint")
    p.add_argument("--task", required=True)
    p.add_argument("--checkpoint", required=True, help="'pretrained' (canonical seed 42, benchmark only) or a path")
    p.add_argument("--fidelity", default="benchmark", choices=R.FIDELITIES)
    _add_perturbation_args(p)

    p = sub.add_parser("evaluate", help="evaluate a checkpoint (wraps scripts/evaluate.py; 100 episodes / 16 envs / seed 1000)")
    p.add_argument("--task", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--fidelity", default="benchmark", choices=R.FIDELITIES)
    p.add_argument("--protocol", choices=("paper-v0.1",), help="enforce the frozen v0.1 evaluation protocol (explicit only)")
    p.add_argument("--episodes", type=int, default=R.STANDARD_PROTOCOL["episodes"])
    p.add_argument("--num_envs", "--num-envs", dest="num_envs", type=int, default=R.STANDARD_PROTOCOL["num_envs"])
    p.add_argument("--seed", type=int, default=R.STANDARD_PROTOCOL["seed"])
    p.add_argument("--out_dir", "--out-dir", dest="out_dir")
    _add_perturbation_args(p)

    p = sub.add_parser("benchmark", help="v0.1 mode: evaluate your checkpoints and compare them with the v0.1 PPO baseline figures (wraps scripts/hsrlab_benchmark.py)",
                       epilog="Benchmark 0.2.0-dev manifest runner: `hsrlab benchmark --task <Family> --help` "
                              "(--task selects it; without --task this is the v0.1 protocol mode, unchanged).")
    p.add_argument("--checkpoints", required=True, help="YAML {Family: path | [paths]} or a directory")

    p = sub.add_parser("validate-result", help="validate a benchmark 0.2.0-dev result file")
    p.add_argument("result", nargs="+")
    p.add_argument("--strict", action="store_true", help="exit 2 on warnings without errors")

    for name, s in sub.choices.items():
        if name not in ("list", "validate-result"):
            s.add_argument("--dry-run", action="store_true", help="print what would run; run nothing")
    return ap


PLANS = {"audit": plan_audit, "validate": plan_validate, "compat": plan_compat, "train": plan_train,
         "play": plan_play, "evaluate": plan_evaluate, "benchmark": plan_benchmark}


def make_plan(argv: list[str]) -> dict:
    """Parse ``argv`` and return the plan without executing it (tests use this)."""
    ns, rest = build_parser().parse_known_args(argv)
    return PLANS[ns.cmd](ns, rest)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "_isaac":
        return _isaac_main(argv[1:])
    if argv and argv[0] == "benchmark" and any(a == "--task" or a.startswith("--task=") for a in argv[1:]):
        return BCLI.main(argv[1:])   # benchmark 0.2.0-dev manifest mode; without --task: v0.1 mode, unchanged
    ns, rest = build_parser().parse_known_args(argv)
    if ns.cmd == "list":
        return cmd_list(ns, rest)
    if ns.cmd == "validate-result":
        return cmd_validate_result(ns, rest)
    if ns.cmd == "benchmark" and ns.dry_run:
        rest = [*rest, "--dry-run"]
        ns.dry_run = False
        return _execute(PLANS["benchmark"](ns, rest))
    plan = PLANS[ns.cmd](ns, rest)
    if getattr(ns, "dry_run", False):
        _print_plan(plan)
        return 0
    return _execute(plan)


if __name__ == "__main__":
    sys.exit(main())
