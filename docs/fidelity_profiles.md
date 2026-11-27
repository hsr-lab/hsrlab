# Fidelity profiles and the `bin/hsrlab` CLI

**Status:** HSRLab v0.2.0. Simulation only.

HSRLab registers about 190 task ids. Most are ablations, diagnostics or historical arms. A user needs
five **task families** at three **fidelity levels**. `bin/hsrlab` maps those onto the right ids and
scripts. It is a thin wrapper: `scripts/train.py`, `scripts/play.py` and `scripts/evaluate.py` still do
the work, unchanged.

## 1. The three fidelity levels

| fidelity | robot profile | what it is | label |
|---|---|---|---|
| `benchmark` | `benchmark-v0` | v0.1 *original benchmark dynamics*, frozen. The canonical baselines live here. | the result class of the figure (`canonical`, `abstract-only`, ...) |
| `physical` | `physical-v1` | Only the corrections that have evidence behind them (contract, "What Physical-v1 encodes"): the full arm velocity table with arm_lift at 0.2 m/s, the HSR-B model with the v0.1 URDF corrections. The base stays abstract and is labelled that way. Grip force is unknown and **not** invented. Provenance: `configs/robot/hsr_physical_v1_provenance.yaml`. | `EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE` |
| `stress` | `physical-v1` + perturbation modules | `physical` with the perturbations you ask for, applied to the env config when it is built (§3). | same |

`physical` and `stress` print that label at the start and end of every train, play and evaluate run.
They also record it in the run:

- training: `params/env.yaml` gets `hsrlab_label`, `hsrlab_fidelity`, `hsrlab_robot_profile` and
  `hsrlab_perturbations`. `hsrlab_run.json` is written next to it. The run directory is named
  `<stamp>_physical` or `<stamp>_stress`.
- evaluation: `hsrlab_run.json` is written next to `results.json`. The output goes under
  `outputs/v0.2-dev/evaluate/<Family>-<fidelity>/<stamp>/`, never into the checkpoint's own directory,
  where a canonical `results.json` may already be.

## 2. Families × fidelity

`bin/hsrlab list` prints this table live. It reads the ids and reference figures from
`configs/frozen_baselines.yaml` and the registered ids from the task packages, so nothing is typed in
by hand.

| family | benchmark (train / eval id) | status | physical / stress |
|---|---|---|---|
| Reach | `HSR-Reach-v0` / `HSR-Reach-Play-v0` | canonical | `HSR-Reach-Physical-v1` / `HSR-Reach-Physical-Play-v1` |
| Grasp | `HSR-Grasp-G5-DR-v0` / `HSR-Grasp-G5-DR-Play-v0` | canonical | `HSR-Grasp-Physical-v1` / `-Play-v1` |
| PickPlace | `HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0` / `HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0` | canonical | `HSR-PickPlace-Physical-v1` / `-Play-v1` |
| Navigation | `HSR-Navigation-v0` / `HSR-Navigation-Play-v0` | canonical (abstract planar base) | **not provided**: abstract planar base |
| MobilePickPlace | `HSR-MobilePickPlace-ReleaseStopFloorArmFirstEMA-v0` / `HSR-MobilePickPlace-ArmFirstEMA-EvalPlay-v0` | abstract-only | **not provided**: abstract planar base |

No physical-v1 checkpoint is canonical. Physical-v1 has no reference figure yet.

`bin/hsrlab list --all` lists every registered `HSR-*` id, grouped by family. Each id shows the result
class(es) it carries in `frozen_baselines.yaml`, or `-` if it has none.

## 3. Perturbation modules (`stress`)

`source/hsrlab/hsrlab/profiles/perturbations.py`. Each module is a function `module(env_cfg, ...)` that
changes one env-config **instance**:

| CLI flag | module | effect | reuses |
|---|---|---|---|
| `--object-pose-noise M` | `object_pose_noise(cfg, M)` | uniform ±M **metres** on `object_position`, `object_ee_offset`, `object_target_offset` (whichever the task has); replaces the task's ±5 mm; kept on at evaluation | PickPlace perception arms (`PERCEIVED_OBJECT_TERMS`) |
| `--action-delay-steps N` or `MIN,MAX` | `action_delay(cfg, N)` | arm command delivered N policy steps late (1 step = 16.7 ms at 60 Hz); a range is sampled per episode | `DelayedActionCfg` (PickPlace latency arms) |
| `--mass-rand LO,HI` | `mass_randomization(cfg, (LO, HI))` | object mass × U(LO, HI), per reset | `randomize_rigid_body_mass` |
| `--friction-rand SLO,SHI[,DLO,DHI]` | `friction_randomization(cfg, ...)` | object static (and dynamic) friction, sampled at startup, dynamic ≤ static | `randomize_rigid_body_material` |
| `--gain-rand LO,HI` | `actuator_gain_randomization(cfg, (LO, HI))` | arm + wrist stiffness and damping × U(LO, HI), per reset; gripper excluded | `randomize_actuator_gains` |

Rules, all enforced by `tests/test_perturbations.py`:

- Arguments are validated before anything changes. Bad inputs are refused: mm typed as m, a 0-step
  delay, `low > high`, a scale of (1, 1).
- No class, class default or module constant is touched. Noise configs and event terms are new
  objects. The wrapped action term is a deep copy. A v0 class built afterwards serialises exactly as
  before.
- Each module records itself in `hsrlab_perturbations` and refuses to apply twice. Reach has no object,
  so only `--action-delay-steps` and `--gain-rand` apply there.
- `--fidelity stress` needs at least one module. Perturbation flags on `benchmark` or `physical` are refused.

**How they reach the env.** Isaac Lab 3.0 forwards only `physics=`, `renderer=` and `presets=` to
Hydra (`scripts/_launcher.py`). A perturbation therefore cannot be a command-line override, and no new
task id is registered for one. For `physical` and `stress`, `cli.py` restarts itself under the Isaac
python (`hsrlab.sh -p cli.py _isaac <train|play|evaluate> ...`) and wraps `gymnasium.make`. Isaac Lab's
own rsl_rl train and play entry points and `scripts/evaluate.py` all run unmodified. The env config they
pass to `gym.make("HSR-<Family>-Physical-…-v1", cfg=…)` gets the modules applied just before the env is
built. The wrapper refuses any id that is not the family's Physical-v1 id, so a run cannot carry the
physical label without running the physical task. `params/env.yaml` is written after this step, so it
records the configuration that actually ran.

## 4. Commands

```bash
bin/hsrlab list [--all]
bin/hsrlab audit    --robot benchmark|physical [--level basic|physical|strict]     # scripts/audit_robot.py
bin/hsrlab validate --task Grasp --fidelity physical [--mode structural|scripted|physical]   # scripts/validate_task.py
bin/hsrlab compat   --task PickPlace --checkpoint <path>                             # scripts/check_policy_compatibility.py
bin/hsrlab train    --task Reach --fidelity physical --seed 42 --num_envs 512
bin/hsrlab train    --task PickPlace --fidelity stress --action-delay-steps 1,3 --object-pose-noise 0.02
bin/hsrlab play     --task Grasp --checkpoint pretrained --viz kit
bin/hsrlab evaluate --task PickPlace --checkpoint <path>                             # 100 eps / 16 envs / seed 1000, sampled gripper
bin/hsrlab evaluate --task PickPlace --checkpoint <path> --protocol paper-v0.1       # enforced v0.1 protocol (explicit only)
bin/hsrlab benchmark --checkpoints my_ckpts.yaml [--dry-run]
```

- Any subcommand that would start Isaac Sim accepts `--dry-run`, which prints the exact commands and
  runs nothing.
- Arguments the CLI does not recognise are passed on to the wrapped script.
- A wrapped script that does not exist yet exits **3** with "not available yet". Usage errors exit **2**.
- `evaluate` always uses the standard protocol: 100 episodes, 16 envs, seed 1000, and
  `--stochastic_gripper` for PickPlace and MobilePickPlace. A non-standard value is flagged in the output.
- `evaluate` adds `--protocol paper-v0.1` only when you ask for it. That protocol refuses any machine
  other than the reference machine, and any tree that is not clean (`hsrlab.evaluation.paper_protocol`).
- `scripts/evaluate.py` refuses a dirty tree unless you pass `--allow_dirty`. A result produced that way
  is never a benchmark number.

## 5. Pretrained checkpoints

No pretrained checkpoints are distributed with this release. The v0.1 baseline checkpoints are identified by
sha256 in `configs/frozen_baselines.yaml`; `bin/hsrlab compat` recognises a checkpoint by that sha256.

## 6. `bin/hsrlab benchmark`: two modes

`bin/hsrlab benchmark` has two modes, chosen by the arguments. Their numbers never share a table.

| mode | command | protocol | what it evaluates |
|---|---|---|---|
| **manifest benchmark** (benchmark 0.2.0-dev) | `bin/hsrlab benchmark --task <PickPlace\|Reach\|Grasp> --checkpoint <pt> [--checkpoint <pt> ...] \| --scripted` | `bench-0.2.0-dev` | a fixed scenario manifest (`benchmark_sets/<family>_<tier>_100.json`); one result file per entry, for the leaderboard |
| **v0.1 protocol mode** | `bin/hsrlab benchmark --checkpoints <yaml\|dir>` | the v0.1 evaluation protocol on the task's own reset stream (100 episodes, 16 envs, seed 1000; `--paper-protocol` adds the enforced `--protocol paper-v0.1`) | your checkpoints against the v0.1 figures in `frozen_baselines.yaml` |

### 6.1 Manifest benchmark (`--task`)

`--task` selects this mode (`source/hsrlab/hsrlab/benchmark/cli_bench.py`; `bin/hsrlab benchmark --task <Family> --help`).
Its options: `--track {standard,physical,stress}` (default `standard`), `--difficulty {easy,medium,hard}`
(default `medium`), `--checkpoint` (one rsl_rl checkpoint per training seed, repeated, or a YAML
`{training_seed: path}` file) or `--scripted` (the track's scripted reference), `--out`, `--method`,
`--entry-type {baseline,user-submission}`, `--selection-rule`, `--policy-type`, `--stall-s`, `--runs-dir`,
`--resume` and `--dry-run`. Implemented today: PickPlace, Reach and Grasp on the standard track, medium tier; any
other slice exits with code 3 ("no manifest runner yet (not implemented)"). Each seed runs
`scripts/bench/run_benchmark.py --family <Family> ...`. The full guide (accepted checkpoints, seeds,
output, validation, submission) is [`docs/benchmark/quickstart.md`](benchmark/quickstart.md).

### 6.2 v0.1 protocol mode (`--checkpoints`, `scripts/hsrlab_benchmark.py`)

Give it your checkpoints per family, either as YAML `{Family: path | [paths]}` or as a directory
`<dir>/<Family>/**/*.pt`. It evaluates each checkpoint under the standard protocol and prints four sections:

1. **Task / Reference / Yours.** The reference comes from `frozen_baselines.yaml`. "Yours" is mean ±
   sample SD over your seeds.
2. **REFERENCE PLATFORM MATCH.** Each result's `platform` block is compared item by item with
   `configs/reference_platform.yaml`: host, CPU architecture, GPU and driver, Python, Isaac Sim, Isaac Lab
   commit, PyTorch, CUDA and rsl_rl.
3. **ROBOT PROFILE MATCH.** The profile you evaluated on, and the profile the run trained on, if the run
   recorded it (`hsrlab_robot_profile` in `params/env.yaml`).
4. **BENCHMARK CLASS.** One of:
   - `canonical`: reference platform, standard protocol, clean tree, benchmark-v0. This is the class of
     the result. It does not make the result one of the frozen baselines.
   - `unverified platform`: anything else on benchmark-v0 (registry §2.1 item 5).
   - `transfer`: trained on one profile, evaluated on another.
   - `physical-profile`: evaluated on physical-v1. Labelled experimental.

A platform mismatch makes a result **unverified**. It does not make the result wrong, and it does not
make it equivalent to the reference. HSRLab claims bit-reproducibility on the reference machine only.
`--dry-run` prints the plan and runs nothing. `--report <out_root>` reprints the four sections from the
saved results without starting Isaac Sim.

## 7. Files

| file | role |
|---|---|
| `bin/hsrlab` | launcher: runs the dispatcher under plain `python3` (stdlib + PyYAML); simulator work goes through `hsrlab.sh -p` inside `_launcher._call_and_verify` (traceback ⇒ failure, whatever the exit code) |
| `source/hsrlab/hsrlab/cli.py` | subcommands, plans, the `_isaac` re-entry and its `gym.make` hook |
| `source/hsrlab/hsrlab/profiles/registry.py` | families × fidelity, reference figures, registered ids (static scan), classes |
| `source/hsrlab/hsrlab/profiles/perturbations.py` | the five modules and their validators |
| `scripts/hsrlab_benchmark.py` | user benchmark |
| `tests/test_public_registry.py`, `tests/test_cli.py`, `tests/test_perturbations.py` | locks; the first two run in plain `python3 -m pytest`, the third needs `./hsrlab.sh -p -m pytest` for its application tests |
