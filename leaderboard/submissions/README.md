# Leaderboard submissions (benchmark 0.2.0-dev, EXPERIMENTAL)

One JSON result file per **entry**: one method, all of its training seeds, one identity
([`docs/benchmark/specification.md`](../../docs/benchmark/specification.md) §3, §8a). The leaderboard
([`../README.md`](../README.md)) is generated from the files in this directory by
`scripts/build_leaderboard.py`; never edit it by hand. Step-by-step guide, including which checkpoints are
accepted: [`docs/benchmark/quickstart.md`](../../docs/benchmark/quickstart.md).

## Produce a result

```bash
# PickPlace, standard track, medium tier; >= 3 training seeds (Reach: --task Reach, Reach checkpoints)
bin/hsrlab benchmark --task PickPlace --track standard --difficulty medium \
    --checkpoint runs/my_s1/model.pt --checkpoint runs/my_s2/model.pt --checkpoint runs/my_s3/model.pt \
    --method "My method" --selection-rule "final iteration of each seed" \
    --out outputs/bench/my_method_pickplace_standard_medium.json
bin/hsrlab validate-result outputs/bench/my_method_pickplace_standard_medium.json
cp outputs/bench/my_method_pickplace_standard_medium.json leaderboard/submissions/
python3 scripts/build_leaderboard.py --out outputs/leaderboard_preview.md   # preview
```

- **Implemented slices:** standard track, medium tier, for **PickPlace**, **Reach** and **Grasp**. Any other family,
  track or tier exits with code 3 ("no manifest runner yet (not implemented)").
- **Accepted checkpoints:** rsl_rl `OnPolicyRunner` checkpoints whose networks match the agent registered
  for the family's standard evaluation id, e.g. from
  `bin/hsrlab train --task <Family> --fidelity benchmark --seed <N> --run_name s<N>`. Other frameworks are
  not supported yet. Network details: [quickstart §4](../../docs/benchmark/quickstart.md#4-what-checkpoints-are-accepted).
- **Seeds:** the training seed is read from `_s<N>` in each checkpoint path (followed by `_`, `/` or the end
  of the path), or from the keys when `--checkpoint` is a YAML `{seed: path}` file.
- **Defaults:** `--track standard`, `--difficulty medium`; without `--out` the file goes to
  `outputs/bench/<family>_standard_medium_entry.json` (e.g. `pickplace_standard_medium_entry.json`). Per-seed records and logs go to
  `outputs/bench/runs/<out name without .json>.runs/` (never inside `leaderboard/`). The result records
  each checkpoint by file name and sha256, not by local path.
- **Dry run:** `--dry-run` checks every input (files, ≥ 3 seeds, seeds determinable and distinct,
  `--selection-rule` for a user submission) before any simulation.
- **Runtime** (all on `spark-1afb`): seeds run one after another. PickPlace about 25 minutes per seed
  (20–28 min per PPO seed, 37 min for the scripted reference). Reach: the PPO 3-seed command took about
  11–12 min in total (194–234 s of stepping per seed plus roughly 0.5–1 min of start-up each). Grasp: the
  result files record `runtime_s` of 474–494 s per PPO seed and 764 s for the scripted reference.
- **`build_leaderboard.py` without `--out` overwrites `leaderboard/README.md`.** Use `--out` for a preview;
  maintainers regenerate the committed leaderboard.

Each seed is run by `scripts/bench/run_benchmark.py --family <Family> ...` (the CLI passes the family) on
the family's committed manifest (`benchmark_sets/pickplace_medium_100.json`,
`benchmark_sets/reach_medium_100.json`, `benchmark_sets/grasp_medium_100.json`) under protocol `bench-0.2.0-dev` (16 envs, env seed 1000, the
manifest-index scheduler, `scripts/evaluate.py`'s env-cfg mutations; the gripper is sampled with a
generator seeded 1000 iff the policy's gripper head is Bernoulli). Runs must come from a clean HSRLab
checkout (no uncommitted changes to tracked files); untracked code is recorded.

## Submit

Open a pull request that adds your validated file to this directory (spec §8a). The file must pass
`hsrlab validate-result` with no errors. Warnings are expected today:

* `W-THRESHOLDS` -- the safety thresholds are provisional, so safe_success is published as provisional;
* `W-PLATFORM` -- results not produced on the reference platform (`reference-node`) are listed in a separate
  section and never pooled with reference-platform results;
* `W-SEEDS` -- fewer than 5 seeds: no between-algorithm safe_success claim (only for a family whose
  safe_success on the track has violation components, e.g. PickPlace and Grasp on standard; not for Reach on standard).

* `W-START-SUCCESS` -- an episode succeeded at its first measurement, before any control step
  (`success_step` 0, flagged `success_before_first_control_step`); none in the committed files.

Errors that commonly matter: `E-COMPONENTS` -- a manifest that scores safe_success needs its frozen floor file
`benchmark_sets/<manifest>.floor.json` (bound to the manifest sha256, pinned by `record_sha256`);
`E-RESET` -- every seed must carry exactly the family plug-in's reset attestations in
`validity.reset_attestations`, all true (plus the injection readback and leak check). Full list: the
docstring of `source/hsrlab/hsrlab/benchmark/validate.py`.

**What validation proves.** A valid file is internally consistent (identity, manifest, protocol,
per-episode metrics recomputed from per-episode evidence, aggregates recomputed). Provenance is
self-reported, so validation does not prove authenticity.

**Reference-platform status.** A file you run yourself is `unverified-platform`. It becomes
`reference-platform`, and enters the main table, only when the maintainers re-run your submitted
checkpoints on the reference platform. To ask for that, state in the pull request where the checkpoints can
be obtained (by sha256). The re-run replaces the file's platform block; its identity stays the same.

Declare your checkpoint-selection rule honestly. Selection on the public manifest is allowed but must be stated
(spec §5.5); a held-out set is reserved.

## Files here

| file | entry |
|---|---|
| `scripted_reference_pickplace_standard_medium.json` | the scripted reference: the v0.1 phase controller (`ScriptedPickPlace`), n = 1 |
| `ppo_baseline_pickplace_standard_medium.json` | the PPO baseline (rsl_rl): the nine v0.1 canonical checkpoints (seeds 42-50) |
| `scripted_reference_reach_standard_medium.json` | the scripted Reach reference (`ReachDriver`, damped-least-squares IK, run as its mirror `hsrlab.benchmark.families.ReachScriptedPolicy`), n = 1 |
| `ppo_baseline_reach_standard_medium.json` | the PPO baseline (rsl_rl): the three v0.1 canonical Reach checkpoints (seeds 42-44, iteration 150) |
| `scripted_reference_grasp_standard_medium.json` | the scripted Grasp reference (`GraspDriver`, run as its mirror `hsrlab.benchmark.families.GraspScriptedPolicy`), n = 1 |
| `ppo_baseline_grasp_standard_medium.json` | the PPO baseline (rsl_rl): the three v0.1 Grasp headline checkpoints (medium DR G5, seeds 42-44) |
