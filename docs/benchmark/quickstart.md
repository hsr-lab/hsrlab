# HSRLab benchmark quickstart

**Benchmark version:** 0.2.0-dev (draft, experimental). Three slices run today, all on the standard track,
medium tier: **PickPlace**, **Reach** and **Grasp**. Navigation and the physical and stress tracks have no
manifest runner yet; asking for one exits with code 3 and "no manifest runner yet (not implemented)".
Normative text: [`specification.md`](specification.md).
Track cards: [standard](../tracks/standard.md), [physical](../tracks/physical.md), [stress](../tracks/stress.md).
Task cards: [PickPlace](../tasks/pickplace.md), [Reach](../tasks/reach.md), [Grasp](../tasks/grasp.md). Leaderboard: [`leaderboard/README.md`](../../leaderboard/README.md).

`hsrlab` below means `bin/hsrlab` from the repository root. It is a thin launcher that runs under plain
`python3` with PyYAML for the commands that do not start the simulator (`list`, `validate-result`,
every `--dry-run`).

**Names.** The standard track is the frozen v0.1 robot model. The same thing has three names:
track `standard` = CLI `--fidelity benchmark` (`train`, `play`, `evaluate`, `compat`) or `--robot benchmark`
(`audit`) = robot profile `benchmark-v0`. The physical track is robot profile `physical-v1.1`.

**Two `hsrlab benchmark` modes.** This page describes the **manifest benchmark**
(`hsrlab benchmark --task ... --checkpoint ...`, protocol `bench-0.2.0-dev`). The older
`hsrlab benchmark --checkpoints my_ckpts.yaml` is the **v0.1 protocol mode**. It compares your
checkpoints with the v0.1 reference results on the task's own reset stream. Its numbers are v0.1-style
numbers and never enter this leaderboard.

## 1. Install

**Software.** Linux, an NVIDIA GPU, Isaac Sim 6.0, Isaac Lab 3.0 (release `v3.0.0-beta2`), Python 3.12,
PyTorch 2.10, rsl-rl-lib 5.0.1.

Bit-exact numbers come from the **reference platform** pinned in
[`configs/reference_platform.yaml`](../../configs/reference_platform.yaml): `reference-node`, x86_64,
RTX 3090, Isaac Sim `6.0.0.1`, Isaac Lab commit `0603cb1`, PyTorch 2.10.0+cu128 (CUDA 12.8). Any other
machine works, but its results are labelled `unverified-platform` (see §8).

*Isaac Lab version numbers.* `reference_platform.yaml` records both `isaac_lab_version: "6.1.18"` and a
commit described as `v3.0.0-beta2.patch1-25`. Both are correct, because they count different things:
- **3.0.0-beta2** is the Isaac Lab *repository release*: its git tag and its top-level `VERSION` file
  (`3.0.0`). Commit `0603cb1` is 25 commits after the tag `v3.0.0-beta2.patch1`.
- **6.1.x** is the version of the `isaaclab` *extension package* inside that repository
  (`source/isaaclab/config/extension.toml`). Result files record this number under `isaaclab`.

The development machine (`spark-1afb`, a secondary platform) ran Isaac Sim `6.0.1.0` with `isaaclab`
6.1.14 from the same 3.0.0-beta2 line.

**Clone.** A plain `git clone` is enough; you do **not** need Git LFS. `.gitattributes` routes some
binary types (`*.pt`, `*.usd`, `*.mp4`, `*.gif`, ...) to LFS, but no tracked file currently matches those
patterns. Checkpoints and the HSR robot assets are not in git at all (see §4 and below).

```bash
git clone <this repo> HSRLab && cd HSRLab
export ISAACLAB_PATH=<the Isaac Lab checkout that contains env_isaaclab/>
./hsrlab.sh -p -m pip install -e source/hsrlab     # optional; hsrlab.sh sets PYTHONPATH
./hsrlab.sh -p scripts/setup_hsr_assets.py         # fetch, patch and convert the HSR description
```

The asset step downloads Toyota's HSR description into a git-ignored `third_party/`. No Toyota
asset is redistributed by this repository; read [`docs/assets_and_licenses.md`](../assets_and_licenses.md)
(the meshes are CC BY-NC-ND 4.0) before publishing anything built with it.

## 2. Check the install

```bash
hsrlab list                                    # plain python3; no simulator
./hsrlab.sh -p scripts/validate_robot.py       # 52 robot assertions + screenshots under outputs/validation/
hsrlab audit --robot benchmark                 # audits the standard-track robot profile (benchmark-v0)
```

If `validate_robot.py` passes, the articulation, joints and actuators match the recorded model.

## 3. List the tasks

```bash
hsrlab list          # public families x tracks: robot profile, tier status, learning baseline, manifest runner
hsrlab list --all    # the eval ids and every registered id, including internal research variants
```

Results and leaderboards use family names (Reach, Grasp, PickPlace, Navigation). The underlying
simulator id is recorded in each result for validation, but it is not a public name.

## 4. What checkpoints are accepted

The manifest benchmark evaluates **one kind of learned policy today**: an **rsl_rl `OnPolicyRunner`
checkpoint** (rsl-rl-lib 5.0.1; the `model_<iteration>.pt` files Isaac Lab's rsl_rl trainer writes) whose
networks match the agent configuration registered for the family's standard evaluation id.

**Reach** (`HSR-Reach-Play-v0`, `HSRReachPPORunnerCfg`): actor MLP 128-128-64 (ELU, observation
normalisation) on the 22-D policy observation with 5 Gaussian outputs; critic MLP 128-128-64 on policy +
privileged observations, without normalisation. Details: the [Reach task card](../tasks/reach.md#how-to-run).

**Grasp** (`HSR-Grasp-G5-Play-v0`, `HSRGraspPrivilegedCriticNormPPORunnerCfg`). Details: the
[Grasp task card](../tasks/grasp.md#how-to-run).

**PickPlace** (`HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0`). That configuration is
`HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg`
(`source/hsrlab/hsrlab/tasks/manager_based/pickplace/agents/rsl_rl_ppo_cfg.py`):

| network | input | layers | output |
|---|---|---|---|
| actor | the 29-D policy observation, normalised | MLP 256-128-64, ELU | 5 Gaussian arm-joint means + 1 Bernoulli gripper logit |
| critic | policy (29-D) + privileged (27-D) observations, normalised | MLP 256-128-64, ELU | value |

The runner builds this agent and calls `OnPolicyRunner.load(<checkpoint>)`. That restores the whole
runner state (actor, critic and their observation normalisers), so **both** networks must have these
shapes. The observation and action interface is described in the [task card](../tasks/pickplace.md).

**A compatible checkpoint** is what HSRLab's own training command produces:

```bash
bin/hsrlab train --task PickPlace --fidelity benchmark --seed 42 --run_name s42 --headless
#   -> scripts/train.py --task HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0 ...
#   -> logs/rsl_rl/hsr_pickplace/<date>_<time>_s42/model_<iteration>.pt
```

The training id `HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0` uses
`HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg`. It has the same networks. Its only difference
is a training-time floor of 0.001 on the probability of sampling "open". That floor affects sampling only
and is not stored in the weights. `--run_name s42` puts `_s42` in the run directory, which is how the
benchmark finds the training seed (§5). The v0.1 baselines used their final checkpoint, `model_2999.pt`
(3000 iterations); pass `--max_iterations` to choose the length of your run. You may change rewards and
PPO hyper-parameters. Changing the network shape, observations or actions makes the checkpoint
unloadable by the runner.

Check a checkpoint before a long run:

```bash
bin/hsrlab compat --task PickPlace --fidelity benchmark --checkpoint <model.pt>
```

(`--fidelity benchmark` is needed: without it `compat` checks against the physical task.)

**Not supported yet:** checkpoints from other frameworks (skrl, rl_games, Stable-Baselines3, plain
PyTorch modules), other network shapes, and external scripted controllers. The only scripted entry is
the built-in scripted reference (`--scripted`).

## 5. Run the benchmark

One command evaluates every training seed of one method and writes **one result file per entry**.
`--task` names the family (`PickPlace`, `Reach` or `Grasp`).
An entry needs **at least 3 seeds** (at least 5 for a between-algorithm safe_success claim), so a
single-checkpoint run does not produce a valid entry.

```bash
bin/hsrlab benchmark --task PickPlace --track standard --difficulty medium \
    --checkpoint logs/rsl_rl/hsr_pickplace/<run>_s42/model_2999.pt \
    --checkpoint logs/rsl_rl/hsr_pickplace/<run>_s43/model_2999.pt \
    --checkpoint logs/rsl_rl/hsr_pickplace/<run>_s44/model_2999.pt \
    --method "My method" --selection-rule "final iteration of each seed" \
    --out outputs/bench/my_method_pickplace_standard_medium.json
```

- **Reach** works the same way: `--task Reach` with Reach checkpoints (for example
  `--checkpoint <run>_s42/model_150.pt ...`); see the [Reach task card](../tasks/reach.md#how-to-run).
- **Defaults.** `--track standard` and `--difficulty medium` are the defaults; they are written out
  above for clarity. Without `--out` the file is written to
  `outputs/bench/<family>_standard_medium_entry.json`, e.g. `pickplace_standard_medium_entry.json`
  (`..._scripted.json` with `--scripted`).
  Per-seed run records and logs go to `outputs/bench/runs/<out name without .json>.runs/` (`--runs-dir` changes the
  parent; it may not be inside `leaderboard/`). `--resume` reuses run records already there after
  checking each one's checkpoint sha256.
- **Seeds.** The training seed of each checkpoint is read from `_s<N>` in its path (followed by `_`, `/`
  or the end of the path, as in `..._s42/model_2999.pt`). Alternatively, `--checkpoint seeds.yaml` takes
  a YAML file mapping training seed to path (`{42: path, 43: path, ...}`); the keys set the seeds and
  relative paths are resolved against the YAML file's directory. A checkpoint whose seed cannot be
  determined, duplicate seeds and duplicate files are refused.
- **Checkpoint record.** The result stores each checkpoint's file name and sha256, not its local path.
- **Entry type.** If every checkpoint's sha256 is one of the frozen v0.1 baselines, the entry is a
  `baseline`. Otherwise it is a `user-submission`, which must declare `--selection-rule` (how you chose
  the checkpoint of each seed; say so if you selected on the public manifest). `--method` is the name
  shown on the leaderboard.
- **Clean tree.** Runs refuse a checkout with uncommitted changes to tracked files, and record any
  untracked code. Write results under `outputs/` (git-ignored) and copy the final file for submission.
- **Runtime.** PickPlace: about **25 minutes per seed** on the evaluating machine: 20–28 min per PPO seed
  and 37 min for the scripted reference on the development machine `spark-1afb` (NVIDIA GB10), Isaac Sim
  start-up included. Reach, on `spark-1afb`: the PPO 3-seed command took about 11–12 min in total (194–234 s
  of stepping per seed plus roughly 0.5–1 min of start-up each). Grasp, on `spark-1afb`: the result files
  record `runtime_s` of 474–494 s per PPO seed and 764 s for the scripted reference.
  Seeds run one after another. A watchdog kills and retries (at most 3 times) a run that prints nothing
  for 10 minutes, because Isaac Sim start-up occasionally deadlocks.
- **Dry run.** Add `--dry-run` to check every input and print the exact per-seed commands and the output
  path without starting the simulator. It fails, as the real run would, on a missing checkpoint file,
  fewer than 3 seeds, an undeterminable or duplicate seed, a user submission without `--selection-rule`,
  or a frozen v0.1 checkpoint entered as a user submission.
- **The scripted reference:** `bin/hsrlab benchmark --task PickPlace --scripted` (or `--task Reach`, `--task Grasp`).

What is evaluated: the family's scenario manifest (100 fixed initial states) under protocol
`bench-0.2.0-dev`: 16 envs, env seed 1000, gripper **sampled** when the policy's gripper head is a
Bernoulli distribution (deterministic otherwise; Reach has no gripper, and the Grasp baselines'
gripper head is deterministic), observation noise off, curricula
frozen.

| family | manifest | sha256 |
|---|---|---|
| PickPlace | `benchmark_sets/pickplace_medium_100.json` | `de911ade102d9834586f4a97711d4ee169af5644c7136fa9ced0aa958d34b47e` |
| Reach | `benchmark_sets/reach_medium_100.json` | `688f2c7a383fa90ed2f23199c61a8fe81e35bec7c5fd0ba62cf64b1f46e4a03e` |
| Grasp | `benchmark_sets/grasp_medium_100.json` | `b5850a5a2b453a30b4b5ae32c7dc8063ca6b25ecab6a054f424e3a1c6b55e75f` |

The result file follows `schemas/hsrlab_result.schema.json`. It holds:
- the result identity: benchmark version, track, task, manifest id and sha256, protocol, gripper
  decision, perturbation, observation noise and modality;
- the entry description: entry type, method, checkpoint sha256s, selection rule, safety-thresholds sha256;
- the per-seed results and the summary across seeds: `success`, the family's own metrics (PickPlace
  `still_placed`; Reach `final_position_error_m`), `safe_success` with its status and components,
  per-violation rates, `completion_time_s` (from the 1-based `success_step`; a success already present at the
  reset-state measurement keeps `success_step` 0 and is flagged `success_before_first_control_step`),
  motion-efficiency metrics;
- the scenario floor, the safe_success status (`evaluated`, `not_rankable` or `not_applicable`) and the
  platform status.

At the end the command validates the file and prints a summary. The summary for the committed PPO
baseline entry (9 seeds, development machine), as the command prints it for that file; only the long
list of platform mismatches is elided as `…`:

```
Task                         Success        Safe Success                        Time (median of per-seed medians)                                                Joint Travel
---------------------------  -------------  ----------------------------------  -------------------------------------------------------------------------------  ----------------
PickPlace (standard/medium)  0.457 ± 0.224  not rankable (V2 unavoidable 0.91)  6.31 s (per seed: 3.02, ≥24.00, 2.82, 6.31, ≥24.00, 4.38, ≥24.00, 2.94, ≥24.00)  10.42 ± 1.22 rad

Reference platform:  NON-MATCH  (…)
Robot profile:       MATCH  (evaluated benchmark-v0; track standard requires benchmark-v0)
Scenario manifest:   VALID  (pickplace_medium_100 sha256 de911ade102d…, 100 episodes)
Result class:        experimental-v0.2-dev / unverified-platform
validate-result:     VALID (2 warning(s))
still_placed 0.454 ± 0.222   V1 0.960 ± 0.120   V2 0.999 ± 0.003   vendor_limit_exceedance (V3) 0.997 ± 0.010 (not in safe_success on this track)
n_seeds = 9; ± is the sample SD across training seeds
scenario floor (spec §5.4a): unavoidable V1 0.00, V2 0.91, V3 0.00; hold policy V1 0.00, V2 0.94, V3 0.00  -> safe_success not_rankable
```

For a Reach entry the family's own column replaces `still_placed`, V1/V2 are absent (no table), and
Safe Success reads `not applicable`. For a Grasp entry `held_at_end` replaces `still_placed`, and Safe
Success reads `not rankable (V2 unavoidable 0.59)`.

`≥24.00` is a censored per-seed median: that seed failed in at least half of its episodes, so its median
is only known to be at least the 24 s episode length.

### Numbers to compare against (standard / medium)

All entries were measured on the development machine `spark-1afb`, not on the reference platform
`reference-node`, so their platform status is `unverified-platform` and the leaderboard lists them
outside its main table.

**PickPlace:**

| entry | seeds | `success` (mean ± sample SD over seeds) | `still_placed` | `safe_success` (provisional) |
|---|---|---|---|---|
| PPO baseline (the v0.1 checkpoints, re-evaluated) | 9 | **0.457 ± 0.224** (per seed 0.75, 0.00, 0.63, 0.55, 0.35, 0.55, 0.32, 0.60, 0.36) | 0.454 ± 0.222 | not rankable (V2 unavoidable 0.91) |
| scripted reference (v0.1 phase controller) | 1 | **0.630** | 0.630 | not rankable (V2 unavoidable 0.91) |

**safe_success is not rankable on this manifest: V2 is structurally non-discriminative (91 % of starts are already inside the 10 mm clearance limit, unavoidable by any policy; spec §5.4a). Raw V1/V2 rates are shown.**

**Reach:**

| entry | seeds | `success` (mean ± sample SD over seeds) | `final_position_error_m` | `vendor_limit_success` |
|---|---|---|---|---|
| PPO baseline (the v0.1 checkpoints, re-evaluated) | 3 | **0.990 ± 0.010** (per seed 0.99, 0.98, 1.00) | 0.0274 ± 0.0028 | 0.130 ± 0.020 |
| scripted reference (`ReachDriver`, damped-least-squares IK) | 1 | **0.600** | 0.0828 | 0.600 |

Reach has no table, so safe_success is not applicable on the standard track; `vendor_limit_success`
(success ∧ ¬V3) is the speed-respecting comparison.

**Grasp:**

| entry | seeds | `success` (mean ± sample SD over seeds) | `held_at_end` | `safe_success` (provisional) |
|---|---|---|---|---|
| PPO baseline (the v0.1 headline checkpoints, re-evaluated) | 3 | **0.810 ± 0.020** (per seed 0.83, 0.79, 0.81) | 0.647 ± 0.032 | not rankable (V2 unavoidable 0.59) |
| scripted reference (`GraspDriver`) | 1 | **0.480** | 0.430 | not rankable (V2 unavoidable 0.59) |

**safe_success is not rankable on this manifest: V2 is structurally non-discriminative (59 % of starts are already inside the 10 mm clearance limit, unavoidable by any policy; spec §5.4a). Raw V1/V2 rates are shown.**

The full metric vectors, the scenario floors and how to read them are in the task cards
([PickPlace](../tasks/pickplace.md#how-to-read-the-published-numbers),
[Reach](../tasks/reach.md#how-to-read-the-published-numbers),
[Grasp](../tasks/grasp.md#how-to-read-the-published-numbers)). The v0.1 figures (PickPlace
0.601 ± 0.155, Reach 0.870 ± 0.036, Grasp 0.780 ± 0.095) were measured on the task's own reset stream under
protocol `paper-v0.1`. They are not comparable with manifest results; both are reported, not reconciled
(the task cards explain why).

## 6. Validate a result

```bash
hsrlab validate-result <result.json>
```

It checks the file against the result schema, checks that the derived fields (task family, difficulty,
robot profile) agree with the identity key, recomputes every per-episode metric from the per-episode
evidence and every aggregate from the per-episode rows, and checks the manifest and protocol. Run it on
every file before submitting. Warnings expected today: `W-THRESHOLDS` (the safety thresholds are
provisional), `W-PLATFORM` (not run on the reference platform), and, for a family whose safe_success on
the track has violation components (PickPlace and Grasp on standard), `W-SEEDS` (fewer than 5 seeds).
`W-START-SUCCESS` flags an episode that succeeded at its first measurement, before any control step
(`success_step` 0; none in the committed files). Errors to know: `E-COMPONENTS` (a manifest that scores
safe_success needs its frozen floor file `benchmark_sets/<manifest>.floor.json`, bound to the manifest
sha256 and matching its `record_sha256`) and `E-RESET` (every seed must carry exactly the family plug-in's
reset attestations in `validity.reset_attestations`, all true, besides the injection readback and leak
check). The full code list is in the docstring of `source/hsrlab/hsrlab/benchmark/validate.py`.

**What validation proves.** A valid file is *internally consistent*. It does not prove the file is
*authentic*: provenance (host, software versions, checkpoint) is self-reported.

## 7. Watch a trained policy

**No pretrained checkpoints are distributed with this release.** Train one (`bin/hsrlab train --task Reach ...`),
then pass its path:

```bash
bin/hsrlab play --task Reach --checkpoint logs/rsl_rl/hsr_reach/<run>/model_<iteration>.pt
```

## 8. Leaderboard and submission

```bash
python3 scripts/build_leaderboard.py                       # all of leaderboard/submissions/*.json
python3 scripts/build_leaderboard.py my.json --out outputs/leaderboard_preview.md   # a local preview
```

**Without `--out` the script overwrites `leaderboard/README.md`** (the committed, generated
leaderboard). Use `--out` for a local preview. Invalid files are listed as rejected and enter no table.

To submit, open a pull request that adds your validated, unmodified result file to
`leaderboard/submissions/` ([instructions](../../leaderboard/submissions/README.md)). State the algorithm
name, the checkpoint-selection rule, the training profile and condition, and how others can obtain the
checkpoints (by sha256). The leaderboard follows these rules:

- one section per family and track, one table per comparable identity (benchmark major.minor, track,
  task, manifest sha256, thresholds sha256, gripper decision); families are never pooled; no composite
  score;
- columns are per family: the base columns (method, entry_type, n_seeds, success mean ± SD and per seed),
  then the family's own columns, then safe_success, then efficiency and the V3 columns. V1/V2 and the
  table clearance appear only for families with a table, and "(provisional)" only where the track scores
  safe_success for that family;
- only `reference-platform` results occupy the main table; other platforms are listed separately, never
  pooled;
- scripted references are shown beside learned entries, never ranked with them;
- seeds are the unit: mean ± sample SD over seeds with every per-seed value, never pooled episodes;
- proposed (unadmitted) difficulty tiers do not appear.

**Reference-platform status for an external entry.** A result you run yourself is
`unverified-platform` (or `verified-secondary-platform` on a host with a cross-check record). It becomes
`reference-platform` only when the maintainers **re-run your submitted checkpoints on the reference
platform**. For that, the submission must make the checkpoints available. The re-run replaces the file's
platform block; its identity stays the same.

## Adding a task family

A family's benchmark support is one plug-in: write one `FamilyPlugin` subclass in
`source/hsrlab/hsrlab/benchmark/families.py` and register it (`@register`). No shared module (core,
validator, leaderboard, CLI, runner scripts) is edited; the subclass declares the family's identity,
safe_success components, row fields, leaderboard columns and Isaac hooks. The acceptance test is
`tests/test_bench_families.py`. A family without a plug-in raises `FamilyNotImplemented`.

Each new manifest also needs two data files in `benchmark_sets/`: the manifest itself (`<manifest>.json`)
and its frozen scenario-floor file (`<manifest>.floor.json`, bound to the manifest sha256 and pinned by its
`record_sha256`). A manifest that scores safe_success without a floor file is invalid (`E-COMPONENTS`).

## Further reading

- [`docs/fidelity_profiles.md`](../fidelity_profiles.md): the other CLI commands (train, evaluate, compat).
