# HSRLab

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](docs/getting_started/install.md)
[![Isaac Sim 6.0](https://img.shields.io/badge/Isaac%20Sim-6.0-76b900.svg)](docs/backends/isaaclab.md)
[![Isaac Lab 3.0.0-beta2](https://img.shields.io/badge/Isaac%20Lab-3.0.0--beta2-76b900.svg)](docs/backends/isaaclab.md)
[![MuJoCo: experimental](https://img.shields.io/badge/MuJoCo-experimental-lightgrey.svg)](docs/backends/mujoco.md)
[![Platform: Linux](https://img.shields.io/badge/platform-Linux-lightgrey.svg)](docs/getting_started/install.md)
[![Release: v0.2.0](https://img.shields.io/badge/release-v0.2.0-informational.svg)](docs/release_v0.2.md)

**HSRLab is a reproducible learning and evaluation framework for the Toyota Human Support Robot (HSR) that
evaluates not only whether a policy succeeds, but whether that success remains physically credible under explicit
robot models and evaluation criteria.**

<p align="center">
  <img src="docs/assets/img/hsrb_real_photo.jpg" height="300" alt="The real HSR-B in the lab with its arm raised after a Reach episode">
  <br><sub>Our HSR-B after a learned Reach episode (2026-11-24, project photo).</sub>
</p>

- **Isaac Lab environments** for Reach, Grasp, PickPlace, Navigation and MobilePickPlace on the HSR, with RSL-RL PPO
  training and evaluation kept separate from training.
- **Explicit robot profiles**: the frozen v0.1 dynamics (`benchmark-v0`), evidence-backed corrections
  (`physical-v1.1`) and an HSR-B arm whose lift, roll, flex and wrist-flex joints are **calibrated against one real robot** (`hsrb-calibrated-arm-v1`).
- **A metric vector, never one score**: success next to stable success, contact, clearance, speed-limit and
  joint-limit violations, and motion efficiency.
- **Versioned scenario manifests, a result schema and a validator**, so a number carries its identity.
- **A secondary MuJoCo backend** (experimental) for cross-simulator checks of the same arm and controller.

```bash
bin/hsrlab list                                            # public tasks; plain python3, no simulator
bin/hsrlab train --task Reach --seed 42                    # PPO on HSR-Reach-v0 (Isaac Lab)
bin/hsrlab evaluate --task Reach --checkpoint <model.pt>   # 100 episodes / 16 envs / seed 1000
```

## Why HSRLab

A task success rate hides how the success was reached. A policy can keep moving after reaching the goal, ride its
joint speed limits, push into joint limits, touch the table with its arm, or succeed only because the simulated robot
is not the real one. On the HSR this is not hypothetical: in our own studies a Grasp policy with 0.81 nominal
success had **zero** physically acceptable successes, and a Reach policy with 0.90 success had **zero** stable ones.

HSRLab makes these effects explicit. Each environment runs under a named, versioned robot profile; evaluation reports
the physical-validity terms next to success; and the HSR-B arm model is calibrated and validated against held-out
real-robot data. Negative results are kept and reported.

<p align="center">
  <img src="docs/assets/img/nominal_vs_acceptable.png" width="760"
       alt="Nominal success versus stable or physically acceptable success for Reach, Grasp, PickPlace and Navigation">
  <br><sub>Nominal success vs stable / physically acceptable success, per task (simulation). Sources in
  <a href="docs/evaluation/README.md#reference-results">docs/evaluation</a>.</sub>
</p>

## What is included

| Component | What exists today | Where |
|---|---|---|
| Robot model | HSR-B (`hsrb4s`) articulation with documented URDF fixes; HSR-C (`hsrc1s`) plant beside it | [docs/hsr_model.md](docs/hsr_model.md), [docs/robots/](docs/robots/README.md) |
| Robot profiles | `benchmark-v0`, `physical-v1`, `physical-v1.1`, `hsrb-calibrated-arm-v1` | [docs/fidelity_profiles.md](docs/fidelity_profiles.md) |
| Tasks | Reach, Grasp, PickPlace (arm, fixed base); Navigation, MobilePickPlace (abstract planar base) | [docs/tasks/](docs/tasks/README.md) |
| Training | RSL-RL PPO through Isaac Lab's trainer; domain randomisation; stress perturbations | [docs/fidelity_profiles.md](docs/fidelity_profiles.md) |
| Evaluation | fixed-protocol evaluator; benchmark 0.2.0-dev manifest runner, result schema and validator | [docs/evaluation/](docs/evaluation/README.md), [docs/benchmark/](docs/benchmark/quickstart.md) |
| Backends | Isaac Lab (primary); MuJoCo arm model (experimental, simulation only) | [docs/backends/](docs/backends/isaaclab.md) |
| Hardware path | HSR-B deployment adapter (rate limit, clamp, safety monitors) used for supervised robot sessions | [docs/hardware/](docs/hardware/README.md) |
| CLI | `bin/hsrlab`: `list`, `audit`, `validate`, `compat`, `train`, `play`, `evaluate`, `benchmark`, `validate-result` | [docs/getting_started/quickstart.md](docs/getting_started/quickstart.md) |

Not included: pretrained checkpoints (none are distributed; train your own with `bin/hsrlab train`), dataset adapters
(not implemented), a Docker image (none is provided), a calibrated base, gripper force or wrist_roll.

## Robot profiles

| Robot | Profile | Calibration | Backend | Status |
|---|---|---|---|---|
| **HSR-B** | `hsrb-calibrated-arm-v1` | **partially calibrated**: arm_lift, arm_roll, arm_flex, wrist_flex calibrated on held-out real data; wrist_roll, gripper, base, torso uncalibrated | Isaac Lab | released (v0.2.0) |
| HSR-B | `hsrb-calibrated-arm-mujoco-v*-dev` | arm_roll, arm_flex, wrist_flex calibrated; arm_lift tracks fresh real moves to 0.08 mm but is **not yet shown calibrated** (that test set cannot tell model variants apart) | MuJoCo | experimental candidate |
| HSR-B | `physical-v1.1` and its predecessor `physical-v1` | uncalibrated; evidence-backed corrections (e.g. arm_lift held to 0.2 m/s) | Isaac Lab | experimental (v0.2-dev) |
| HSR-B | `benchmark-v0` | uncalibrated; original v0.1 dynamics, frozen | Isaac Lab | frozen (v0.1) |
| **HSR-C** | `hsrc1s` / `hsrc_v2` robot models | **measured** only: kinematics, base response, command latency, gripper opening; arm dynamics uncalibrated | Isaac Lab | research variants |

**Which HSR do I have?**
- **HSR-B**: supported. The calibrated arm has its own Gym ids (`HSR-Reach-CalArm-v1` etc.; `train --fidelity calibrated` has a known issue, see Quickstart), or use the v0.1 / physical profiles.
- **HSR-C**: research variants only, with measured (not calibrated) parameters; you need the HSR-C description from
  your own robot.
- **Another unit or revision**: characterise it first ([Adding or characterising an HSR](#adding-or-characterising-an-hsr)).

HSR-C is **not** equivalent to HSR-B: different hand, wrist and joint ranges. Details:
[HSR-B](docs/robots/hsr_b.md) · [HSR-C](docs/robots/hsr_c.md) · machine-readable summaries in
[`release/profiles/`](release/profiles/).

## Tasks and environments

Representative public Gym ids (the full list of user-facing ids is in [docs/tasks/](docs/tasks/README.md);
`bin/hsrlab list --all` prints all 205 registered ids, most of them ablations).

| Task | Robot / profile | Backend | Environment ID (train / eval) | Status | Preview |
|---|---|---|---|---|---|
| Reach | HSR-B / `benchmark-v0` | Isaac Lab | `HSR-Reach-v0` / `HSR-Reach-Play-v0` | canonical (v0.1) | — |
| Reach | HSR-B / `hsrb-calibrated-arm-v1` | Isaac Lab | `HSR-Reach-CalArm-v1` / `HSR-Reach-CalArm-Play-v1` | released (v0.2.0) | — |
| Grasp | HSR-B / `benchmark-v0` | Isaac Lab | `HSR-Grasp-G5-DR-v0` / `HSR-Grasp-G5-DR-Play-v0` | canonical (v0.1) | — |
| Grasp | HSR-B / `hsrb-calibrated-arm-v1` | Isaac Lab | `HSR-Grasp-CalArm-v1` / `HSR-Grasp-CalArm-Play-v1` | released (v0.2.0) | — |
| PickPlace | HSR-B / `benchmark-v0` | Isaac Lab | `HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0` / `HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0` | canonical (v0.1) | — |
| PickPlace | HSR-B / `hsrb-calibrated-arm-v1` | Isaac Lab | `HSR-PickPlace-CalArm-v1` / `HSR-PickPlace-CalArm-Play-v1` | released, no reference result | — |
| Navigation | HSR-B / `benchmark-v0` (abstract base) | Isaac Lab | `HSR-Navigation-v0` / `HSR-Navigation-Play-v0` | canonical (v0.1) | — |
| MobilePickPlace | HSR-B / `benchmark-v0` (abstract base) | Isaac Lab | `HSR-MobilePickPlace-ReleaseStopFloorArmFirstEMA-v0` / `HSR-MobilePickPlace-ArmFirstEMA-EvalPlay-v0` | experimental, abstract-only | — |
| Reach, Grasp, PickPlace | HSR-B / `physical-v1.1` | Isaac Lab | `HSR-<Task>-Physical-v1.1` / `HSR-<Task>-Physical-Play-v1.1` | experimental (v0.2-dev) | — |

Status words: **canonical** = the frozen v0.1 headline configuration; **frozen** = never edited, a change is a
new id; **released** = part of the v0.2.0 release; **experimental** = available, not a benchmark baseline.

Images of the simulated HSR are rendered from Toyota's model and carry its attribution; see
[docs/assets/README.md](docs/assets/README.md).

## Support matrix

**MuJoCo in one line:** today you can build and check the HSR-B arm model and replay arm commands in it; the Reach
cross-simulator comparison reported in the docs needs study data that is not in this release. You cannot train in MuJoCo, there are no MuJoCo Gym environments, and
there are no contact tasks.

Verified repository state on 2026-11-27. "Hardware" means a supervised run on one real HSR-B, not a validated
deployment.

| Task | Isaac Lab, HSR-B v0.1 / physical | Isaac Lab, HSR-B calibrated arm | Isaac Lab, HSR-C | MuJoCo (HSR-B arm) | Real HSR-B |
|---|---|---|---|---|---|
| Reach | yes / yes | yes | research variant | cross-sim harness (no Gym id) | scripted reference + supervised learned demo |
| Grasp | yes / yes | yes | research variants (v1, v2) | no (no colliders) | no |
| PickPlace | yes / yes | yes | deployment-path variants | no (no colliders) | no |
| Navigation | yes / — (abstract base) | — (base not calibrated) | research variant | no | no |
| MobilePickPlace | experimental / — | — | no | no | no |

## Version compatibility

| Component | Version | Source |
|---|---|---|
| HSRLab | v0.2.0 (latest tag); this README describes a pre-release candidate built on it | [docs/release_v0.2.md](docs/release_v0.2.md) |
| Isaac Sim | 6.0.0.1 (reference platform) | [configs/reference_platform.yaml](configs/reference_platform.yaml) |
| Isaac Lab | release 3.0.0-beta2 line, commit `0603cb1`; `isaaclab` package 6.1.18 | same |
| Python | 3.12 (3.12.14 on the reference platform) | same |
| PyTorch / CUDA | 2.10.0+cu128 / 12.8 | same |
| RSL-RL | rsl-rl-lib 5.0.1 | same |
| MuJoCo | 3.8.0 (the version shipped in the Isaac Lab environment used) | [docs/backends/mujoco.md](docs/backends/mujoco.md) |
| OS | Ubuntu 24.04 LTS, x86_64, NVIDIA GPU | same |

Other versions are UNVERIFIED. aarch64 (NVIDIA DGX Spark, Isaac Sim 6.0.1.0) was used for development only.

## Installation

Full guide: [docs/getting_started/install.md](docs/getting_started/install.md).

**1. Minimal (no simulator).** Listing tasks, validating result files and dry runs need only Python 3.12 and PyYAML:

```bash
git clone https://github.com/hsr-lab/hsrlab.git HSRLab && cd HSRLab
python3 -m pip install pyyaml
bin/hsrlab list
```

**2. Isaac Lab backend.** Install Isaac Sim 6.0 and Isaac Lab 3.0.0-beta2 following NVIDIA's instructions, then point
HSRLab at the Isaac Lab checkout that owns the virtual environment:

```bash
export ISAACLAB_PATH=/path/to/IsaacLab           # the directory containing env_isaaclab/
./hsrlab.sh -p -m pip install -e source/hsrlab   # optional; hsrlab.sh sets PYTHONPATH
```

**3. Toyota HSR assets (required for any simulation).** HSRLab does not contain or host Toyota's robot model. The
setup script clones Toyota Research Institute's public `hsr_description` (Clear BSD) and `hsr_meshes`
(CC BY-NC-ND 4.0) into a git-ignored `third_party/`, patches the URDF and converts it to USD locally:

```bash
./hsrlab.sh -p scripts/setup_hsr_assets.py
```

Read [docs/assets_and_licenses.md](docs/assets_and_licenses.md) before using or sharing anything generated from
them. The HSR-C description (`hsrc_description`) is not published; HSR-C environments need a copy obtained from
an HSR-C owner's own robot ([docs/robots/hsr_c.md](docs/robots/hsr_c.md)).

**4. MuJoCo backend (experimental).** Uses the MuJoCo package in the Isaac Lab Python and the generated URDF from step 3:

```bash
PYTHONPATH=source/hsrlab_mujoco $ISAACLAB_PATH/env_isaaclab/bin/python -B -m hsrlab_mujoco.build_model
```

## Quickstart

Every command below was run for this release candidate; how each was tested is in
[docs/getting_started/quickstart.md](docs/getting_started/quickstart.md).

```bash
bin/hsrlab list                                        # public families x tracks x profiles
bin/hsrlab list --all                                  # every registered id with its result class
bin/hsrlab benchmark --task Reach --scripted           # run the scripted Reach reference on the standard manifest
bin/hsrlab train --task Reach --seed 42 --max_iterations 2 --num_envs 16 --headless   # smoke
bin/hsrlab evaluate --task Reach --checkpoint logs/rsl_rl/hsr_reach/<run>/model_1.pt --headless
bin/hsrlab validate-result leaderboard/submissions/scripted_reference_reach_standard_medium.json
```

Add `--dry-run` to any simulator command to print what would run without starting Isaac Sim.

## Train

One example: Reach PPO with RSL-RL on the v0.1 task.

```bash
bin/hsrlab train --task Reach --seed 42 --num_envs 1024 --headless
# -> logs/rsl_rl/hsr_reach/<date>_<time>_.../model_<iteration>.pt
```

`--fidelity calibrated` selects the calibrated HSR-B arm (`HSR-Reach-CalArm-v1`). Known issue in v0.2.0: on
the tested Isaac Lab install, `train --fidelity calibrated` stops at import with
`TypeError: 'module' object is not callable` in `calibrated_env_cfg.py`. `--fidelity benchmark` (the default) was verified.
`--fidelity physical` and `--fidelity stress` select the experimental profiles. Reach took about 8 minutes on one RTX
3090 with 1024 environments in our runs. Hyperparameters are Isaac Lab `@configclass` fields, overridable from the
command line ([docs/architecture.md](docs/architecture.md)).

## Evaluate

```bash
bin/hsrlab evaluate --task Reach --checkpoint <model.pt>                 # fixed protocol: 100 episodes, 16 envs, seed 1000
bin/hsrlab benchmark --task Reach --checkpoint <s42.pt> --checkpoint <s43.pt> --checkpoint <s44.pt> \
    --method "my method" --selection-rule "final iteration"              # manifest benchmark (0.2.0-dev)
bin/hsrlab validate-result outputs/bench/<result>.json
```

`evaluate` scores one checkpoint on the task's evaluation id under the fixed v0.1 protocol (a stream of seeded
resets). `benchmark --task` scores one checkpoint per training seed on a versioned scenario manifest and writes a
result file with the full metric vector, which `validate-result` checks. The manifest benchmark is versioned
separately as 0.2.0-dev (a draft specification shipped with HSRLab v0.2.0).

Evaluation reports a **metric vector**, never a composite score:

- **task completion**: `success`, plus `still_placed` (PickPlace), `held_at_end` (Grasp), `final_position_error_m`
  (Reach) and `completion_time_s`;
- **stable success** (Reach studies): success that is still held, without post-success hunting;
- **safe_success** = success without undesired table contact (V1) or unsafe clearance (V2), and without vendor
  speed-limit violation (V3) on the physical and stress tracks; `vendor_limit_success` on the standard track;
- **motion terms** (descriptive): joint travel, direction reversals, time near joint limits, post-success motion,
  minimum table clearance, contact counts and durations.

Definitions and statistics rules: [docs/evaluation/README.md](docs/evaluation/README.md) and
[docs/benchmark/specification.md](docs/benchmark/specification.md) §6.

## Reference results

Simulation unless stated. Every number comes from a checked evidence row or the result file it cites
([sources](docs/evaluation/README.md#reference-results)).

**v0.1 benchmark baselines** (PPO, v0.1 protocol: 100 episodes, 16 envs, seed 1000; mean ± SD over training seeds):

| Task | Success | Seeds |
|---|---|---|
| `HSR-Reach-v0` | 0.870 ± 0.036 | 3 |
| `HSR-Grasp-G5-DR-v0` (`medium` DR) | 0.780 ± 0.095 | 3 |
| `HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0` | 0.601 ± 0.155 | 9 |
| `HSR-Navigation-v0` | 0.750 ± 0.020 | 3 |
| `HSR-MobilePickPlace-ReleaseStopFloorArmFirstEMA-v0` (abstract base, abstract-only) | 0.103 ± 0.179 | 3 |

With arm_lift held to the vendor's 0.2 m/s, the canonical PickPlace policy falls from 0.601 to 0.134.

**v0.2.0 calibrated-arm results** (`hsrb-calibrated-arm-v1`, manifest protocol `bench-0.2.0-dev`):

| Kind | Task | Result | Physical validity |
|---|---|---|---|
| reference result (scripted controller) | Reach | success 1.00, stable 1.00 | vendor-speed violations 0/100, contacts 0 |
| reference result (retrained PPO, 3 seeds) | Grasp | success 0.963 [0.936, 0.979] | **physically acceptable 0/300**: every success has arm–table contact and exceeds vendor speed |
| — | PickPlace | no reference result; no learned candidate passed | — |
| negative result (diagnostic) | Grasp, frozen v0.1 policies | nominal success 0.81 (DR) / 0.72 (G5) | physically acceptable success 0.000 |
| negative result | Reach PPO, 7 studies | success up to 0.976 | no candidate passed the stability gates |

**Deployable candidates** (simulation, judged by pre-registered gates on held-out sets): a learned residual Reach
policy on the reference controller's IK posture passed on 2 of 3 seeds (success 1.000, stable 0.942 and 0.962). It is
not evidence that learning helped: the reference controller alone (residual zero) also passes. A follow-up robustness study found no controller, the reference
included, established as robust to 1–5 mm base-position error. A scripted PickPlace controller passed on 2 of 3
fresh 64-episode sets (pooled success 0.943, so success ≥ 0.95 is not established). **Supervised hardware demonstration:** see below.

## Real-robot evidence

On one lab HSR-B, arm only, with an operator at the run-stop:

- **Measured**: per-joint step and streamed-command responses (2026-11-10 to 11-12) and Coulomb friction (2026-11-16).
- **Calibrated-model validation** (one robot; the sim replays the logged controller reference): on held-out real trials the released profile reduces median trajectory error from
  9.61 mm to 0.051 mm (arm_lift) and from 25.8–58.9 mrad to 0.35–0.55 mrad (arm_roll, arm_flex, wrist_flex).
- **Physical Reach (scripted)**: the scripted reference controller completed 6/6 episodes (2026-11-19); the
  pre-registered session verdict was NOT VALIDATED (timing aborts were retried).
- **Supervised learned-policy demonstration**: the learned Reach policy CR s44, unmodified, ran 12 executions on
  2026-11-24 (8 complete, 4 aborted, 0 clamp events); final error 13.7–26.0 mm on the approved goals (controller FK
  estimate). Not benchmark-qualified. A second supervised session ran on 2026-11-27; its results are still under
  review and are not reported here.

<p align="center">
  <img src="docs/assets/img/hsrb_reach_s44.gif" width="320" alt="The real HSR-B executing the learned Reach policy s44 on one goal">
  <br><sub>The learned Reach policy CR s44, unmodified, on the real HSR-B (2026-11-24, goal G2, real time, approach
  and hold). Full videos: on request.</sub>
</p>
<p align="center">
  <img src="docs/assets/img/hsrb_reach_s44_strip.jpg" width="760" alt="Four frames of the real HSR-B Reach episode: start, moving, reaching, holding">
  <br><sub>The same episode at t = 0, 1, 2 and 5 s.</sub>
</p>
<p align="center">
  <img src="docs/assets/img/hsrb_arm_calibration.png" width="680" alt="Held-out tracking error of the simulated HSR-B arm, before and after calibration">
  <br><sub>Median held-out trajectory error of the simulated arm against one real HSR-B, before (physical-v1.1) and
  after calibration (hsrb-calibrated-arm-v1).</sub>
</p>

No broad sim-to-real claim is made. A short clip of the scripted Reach controller on the robot is on the project
website, <https://hsr-lab.github.io/>. Details: [docs/hardware/README.md](docs/hardware/README.md).

## Repository structure

```text
bin/hsrlab                  user CLI (plain python3 for list / validate-result / --dry-run)
hsrlab.sh                   runs a script under the Isaac Lab Python
source/hsrlab/hsrlab/
  robots/                   HSR-B (hsr.py, frozen) and HSR-C articulations
  tasks/manager_based/      Reach, Grasp, PickPlace, Navigation, MobilePickPlace, physical/, calibrated/
  profiles/                 public registry, calibrated-arm profile, perturbations
  benchmark/                manifest runner, metrics, result validator, leaderboard
  mdp/  command_path/  calibration/  sim2real/  evaluation/  assets/
source/hsrlab_mujoco/       experimental MuJoCo arm model and cross-simulation harness
scripts/                    train / play / evaluate / setup_hsr_assets / benchmark entry points
configs/                    frozen baselines, reference platform, robot cards, fingerprints
benchmark_sets/  schemas/  leaderboard/
docs/                       getting_started, robots, backends, tasks, benchmark, evaluation, hardware, contributing
tests/                      unit, environment and release tests (tests/run_all.sh)
release/profiles/           robot-profile summaries (HSR-B, HSR-C)
```

## Adding a task

A benchmark task family is one `FamilyPlugin` subclass plus its acceptance test; a new environment variant is a new
Gym id with a new version, never an edit of a frozen one. See [CONTRIBUTING.md](CONTRIBUTING.md) and
[docs/contributing/adding_a_task.md](docs/contributing/adding_a_task.md).

## Adding or characterising an HSR

1. **Identify the unit**: read its robot version and description name (HSR-B `hsrb4s`, HSR-C `hsrc1s`, ...).
2. **Run the measurement protocol** ([docs/hardware_measurement_protocol.md](docs/hardware_measurement_protocol.md)),
   with your own safety procedures.
3. **Create a profile**: a new, versioned profile identity; existing profiles are never edited.
4. **Validate it** on held-out trials that the fit never saw.
5. **Run the reference tasks** under the new profile.
6. **Submit** the profile card, evidence and results.

Packaged tooling for steps 2–4 is planned (future; not in this release). Today's process:
[docs/contributing/characterising_an_hsr.md](docs/contributing/characterising_an_hsr.md).

## Development

```bash
./tests/run_all.sh                      # full suite, one process per module (needs Isaac Lab and the assets)
python3 -m pytest -q tests/test_public_registry.py tests/test_cli.py tests/test_bench_validate.py  # no simulator
pre-commit run --all-files              # ruff lint + format, repository checks
bin/hsrlab list --all                   # registered ids
bin/hsrlab train --task Reach --max_iterations 2 --num_envs 16 --headless   # smoke
```

## License and Toyota assets

- **HSRLab source code**: Apache License 2.0 ([LICENSE](LICENSE)); files adapted from Isaac Lab keep their
  BSD-3-Clause licence ([THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)). Parameter cards are Apache-2.0.
- **Toyota HSR assets are not part of HSRLab** and are not in this repository: `hsr_description` is Clear BSD
  (© 2017 Toyota Motor Corporation) and `hsr_meshes` is **CC BY-NC-ND 4.0** (non-commercial, no derivatives). Users
  fetch them themselves. Anything rendered from the meshes needs the attribution "HSR model © Toyota Motor
  Corporation, CC BY-NC-ND 4.0". See [docs/assets_and_licenses.md](docs/assets_and_licenses.md).
- **Hardware traces** behind the calibration are not part of this release.

## Citation

Please cite the software:

```bibtex
@software{hsrlab2026,
  title  = {HSRLab: a reproducible learning and evaluation framework for the Toyota Human Support Robot},
  author = {Bezerra, Ranulfo and {HSRLab Developers}},
  year   = {2026},
  url    = {https://github.com/hsr-lab/hsrlab},
  note   = {Version 0.2.0}
}
```

## Community

- Project website: <https://hsr-lab.github.io/>
- Repository and issue tracker: <https://github.com/hsr-lab/hsrlab>
- Contact: ranulfo@tohoku.ac.jp

HSRLab builds on NVIDIA Isaac Lab and Isaac Sim, RSL-RL, MuJoCo, and Toyota Research Institute's published HSR
description.
