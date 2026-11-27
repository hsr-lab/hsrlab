# Task card: Reach

**Benchmark version:** 0.2.0-dev (draft). Normative text: [`docs/benchmark/specification.md`](../benchmark/specification.md).
Tracks: [standard](../tracks/standard.md), [physical](../tracks/physical.md), [stress](../tracks/stress.md).
How to run: [quickstart](../benchmark/quickstart.md). Leaderboard: [`leaderboard/README.md`](../../leaderboard/README.md).

**Names.** Track `standard` = CLI `--fidelity benchmark` (or `--robot benchmark` for `hsrlab audit`) =
robot profile `benchmark-v0`, the frozen v0.1 model. Track `physical` = robot profile `physical-v1.1`.

## TASK PURPOSE

Fixed-base position reaching with the HSR's 5-DOF arm: bring the hand (the palm point the task scores) to
within 5 cm of a commanded position in front of the robot. It tests arm control over the reachable
workspace, with no object, no table and no gripper.

## ROBOT PROFILE

| track | profile | summary |
|---|---|---|
| standard | `benchmark-v0` | frozen v0.1 dynamics; arm_lift effectively unlimited; torso not commanded |
| physical | `physical-v1.1` | vendor arm speed limits (arm_lift 0.2 m/s); torso commanded at 0.5 × arm_lift |
| stress | `physical-v1.1` + one perturbation | see the stress card |

Scene: Toyota HSR-B model with its base held in place; no table and no object.

## OBSERVATIONS

Policy input, 22-D, concatenated in this order. "base" = the robot root frame.

| term | dim | content | training noise |
|---|---|---|---|
| `joint_pos` | 5 | arm_lift, arm_flex, arm_roll, wrist_flex, wrist_roll, relative to default | ±0.01 |
| `joint_vel` | 5 | the same joints' velocities | ±0.01 |
| `pose_command` | 7 | the commanded pose, base frame (position + a fixed orientation) | none |
| `actions` | 5 | the previous action | none |

Noise is applied in training only; the benchmark protocol evaluates with it off. A 10-D privileged group
(the hand pose and the position error) is used by the critic during training; it is never a policy input.

## ACTIONS

5-D: one value in [−1, 1] per arm joint, rescaled to that joint's range as an absolute position target
(no filtering). There is no gripper action, so the protocol's gripper decision is `deterministic`.

## EPISODE LENGTH

12 s = 720 control steps (60 Hz control, 120 Hz physics). The only termination is the time-out. One goal
per episode: the command is sampled at reset and never resampled.

## RESET DISTRIBUTION

The task's own reset stream (equal to the **medium** tier):
- goal position: uniform in the box x ∈ [0.285, 0.562] m, y ∈ [0.01, 0.158] m, z ∈ [0.394, 1.087] m (base frame);
- goal orientation: fixed (roll = pitch = yaw = 0); it is not scored;
- arm joints: default pose × U(0.9, 1.1) per joint, zero velocity.

On the standard profile the reset leaves the torso, head, base and hand at their previous episode's
values, and it does **not** reset the joint position targets, so the arm is commanded back toward the
previous episode's last target on the first step. A scenario manifest writes every joint, sets every
joint target to the written position and every velocity to 0, so manifest results inherit neither.

## SUCCESS

`success`: the position error between the scored palm point (the `ee_frame` target) and the commanded
position falls below **0.05 m** at any control step of the episode (latched; the evaluator's own
criterion, `scripts/evaluate.py` `--success_threshold 0.05`). Orientation is not scored.

Family metrics, per episode:
- `final_position_error_m`: the position error at the episode's last measured step;
- `min_position_error_m`: the smallest error in the episode (the evidence for `success`);
- `completion_time_s`: `success_step` / 60, where `success_step` is the 1-based control step after which the
  measured error first falls below 0.05 m; null on failure. The one exception: a success already present at the reset-state measurement, before any control step, keeps `success_step` 0; such an episode is flagged `success_before_first_control_step` and the validator warns `W-START-SUCCESS` (0 such episodes in every committed result file).

## SAFE-SUCCESS CONDITIONS

| track | safe_success |
|---|---|
| standard | **not applicable**: there is no table, so V1 and V2 do not exist (spec §6.2 applicability) |
| physical, stress | success ∧ ¬V3 |

- **V3, vendor speed limit:** an arm joint exceeds 1.10 × its vendor limit for ≥ 3 consecutive control steps
  or > 50 ms in total. On the standard track it is reported as `vendor_limit_exceedance`, with
  `vendor_limit_success` = success ∧ ¬V3; it measures the plant there (the standard plant does not enforce
  the vendor arm-lift limit) and is never part of standard safe_success.
- **Scenario floor** of the standard manifest (spec §5.4a): the unavoidable V3 rate at the injected initial
  state is 0 (the state has zero velocity), and the hold policy, which keeps the reset pose, has a V3
  rate of 0 (its peak speed ratio is 0.034). `safe_success_status` = `not_applicable`.

## DIFFICULTY LEVELS

A tier changes only the scenario distribution; reward, success and task id are unchanged.

| tier | goal | status |
|---|---|---|
| easy | central 50 % of each axis | proposed |
| medium | the full box | = the v0.1 distribution; **admitted by definition** |
| hard | at least one axis in its outer 15 % | proposed |

Admission is a feasibility test (spec §4): medium is admitted by definition, with the scripted reference's
success on it published beside the tier (standard: 0.600). Easy and hard are admitted only when the
track's scripted reference reaches success ≥ 0.80 on the tier's frozen manifest on the reference platform.

## SCENARIO MANIFESTS

| track | manifest | status |
|---|---|---|
| standard | `benchmark_sets/reach_medium_100.json` | frozen; sha256 `688f2c7a383fa90ed2f23199c61a8fe81e35bec7c5fd0ba62cf64b1f46e4a03e` |
| physical | `reach_physical_medium_100` | **no physical manifest yet** |
| stress | the physical manifest, plus one perturbation | not yet run |

The standard manifest holds 100 fixed initial states: the first 100 resets of `HSR-Reach-Play-v0` at env
seed 1000 with 16 envs, under a policy that holds the reset pose (7 reset calls, each with all 16 envs;
only time-outs fired). Each episode stores every joint position and the whole pose command
(`goal_pos_base` and `goal_quat_base`, base frame). Episodes sha256:
`cd306d577627580f2d984df3d9c07e679a5e7ce27e28d3574ffce3c3f0117a35`. The Reach plug-in declares no reset
attestations, so its result files record `validity.reset_attestations` as `{}`; they carry only the V3
metric note (no V1/V2 or PickPlace notes) and no table-only across-seed fields (`V1_rate`, `V2_rate`,
clearance). The manifest's floor file is `benchmark_sets/reach_medium_100.floor.json`.

## PUBLISHED RESULTS

Standard track, medium tier, manifest `reach_medium_100`, protocol `bench-0.2.0-dev`, gripper
`deterministic`. Both entries were measured on the development machine `spark-1afb`, not on the reference
platform `reference-node`, so their platform status is `unverified-platform` and the
[leaderboard](../../leaderboard/README.md) lists them outside its main table. Columns are the leaderboard's
Reach columns: the base columns, then Reach's own `final_position_error_m`, then safe_success (no V1/V2 or
clearance columns: Reach has no table).

| method | entry_type | n_seeds | success (mean ± SD) | success per seed | final_position_error_m | safe_success | completion_time_median_s | total_joint_travel_rad | vendor_limit_exceedance | vendor_limit_success |
|---|---|---|---|---|---|---|---|---|---|---|
| PPO (rsl_rl), v0.1 canonical checkpoints | baseline | 3 | 0.990 ± 0.010 | 0.99, 0.98, 1.00 | 0.0274 ± 0.0028 | not applicable | 0.50 (per seed: 0.50, 0.55, 0.50) | 2.89 ± 0.60 | 0.863 ± 0.012 | 0.130 ± 0.020 |
| ReachDriver (v0 scripted Reach reference: damped-least-squares IK) | scripted-reference | 1 | 0.600 | — | 0.0828 | not applicable | 6.12 | 1.54 | 0.000 | 0.600 |

- `final_position_error_m`: mean over the 100 episodes (median: PPO 0.0259 ± 0.0023, scripted 0.0185).
- `total_joint_travel_rad` is over each entry's own successful episodes (success window), so it is **not
  comparable across entries**. Over the full 12 s episode the PPO baseline travels 41.8 ± 8.9 rad (it keeps
  moving after reaching), the scripted reference 1.89 rad.
- `vendor_limit_exceedance`: the PPO baseline exceeds a vendor joint-speed limit in 86 % of episodes; the
  scripted reference, which caps each joint's change at 0.06 per step, in none.
- **Correction (completion time).** The first published version of these files counted `success_step` from
  0 for the 16 episodes of each run's first reset call (the task's episode collector makes its first
  measurement of those episodes after the first control step). `success_step` is now the 1-based control
  step on which success first holds, for every family (with the one exception stated under SUCCESS). Re-run in a clean worktree, the correction moves
  those episodes' successes one control step (1/60 s) later: 16 episodes per PPO seed and 12 for the
  scripted reference. Success, the final error and the V3 rate are unchanged. The PPO completion-time
  median of seed 44 moves from 0.48 s to 0.50 s, the success-window joint travel from 2.88 to 2.89 rad,
  and one seed-42 episode's V3 now counts as before success.

The v0.1 figure, for the record only (never in a column with manifest results):

| entry | scenario set | `success` |
|---|---|---|
| PPO baseline (rsl_rl), v0.1, iteration 150 | v0.1 reset stream, protocol `paper-v0.1` | 0.870 ± 0.036 (seeds 42, 43, 44: 0.88, 0.83, 0.90) |

## HOW TO READ THE PUBLISHED NUMBERS

**Why the manifest success is higher than the v0.1 figure (0.99 against 0.87).** On the v0 Reach id the
reset changes the arm's joint positions but not its joint targets, and leaves torso, head and base where
the previous episode left them. In a v0.1 evaluation every episode after an env's first one therefore
began with the arm driven back toward the previous episode's last target. The manifest writes every
joint, sets every target to the written position and every velocity to 0, so each episode starts from
its recorded state. A measurement is consistent with this: in a v0.1 `scripts/evaluate.py` run of seed 42 (iteration 150, 100 episodes, 16 envs, env seed 1000; success 0.88, the published seed-42 figure), each env's first episode — which starts from a clean reset — succeeded 16/16, and the later episodes — which inherit the previous episode's joint targets and torso — 72/84 (0.86). One seed only, and the difference is not statistically significant (16/16 at a 0.86 rate has probability 0.085); the run is recorded in the internal DEV02-BENCH evidence record (Reach v0.1, seed 42, iteration 150). The two
figures measure different starting conditions and are never compared.

**The checkpoint is an early one.** The baseline uses iteration 150, the peak of a learning curve that
decays with further training (`configs/frozen_baselines.yaml`, `reach.also_measured`: 0.89 at 300, 0.28 at
999 on the v0.1 stream).

**Completion time favours speed-limit violations on this track.** The standard track does not limit arm
speed, so `completion_time_median_s` favours policies that exceed the vendor speed limits. The PPO
baseline exceeds a vendor limit (V3) in 85–87 % of episodes per seed, all of them on arm_lift, with a peak of
6.8 × the vendor limit, and the exceedance comes before success in 60–71 episodes per seed. The scripted
reference never exceeds a limit. `vendor_limit_success` (success ∧ ¬V3) is the speed-respecting comparison:
PPO 0.13 against scripted 0.60.

**The scripted reference is a simple one.** It is the task validator's v0 Reach driver (damped least
squares on the scored point, a per-step joint change of at most 0.06), not a tuned solver: success 0.600.
It proves feasibility, gives a motion reference within the vendor speed limits, and is not an upper bound.

## SCRIPTED REFERENCE

- **Standard:** `ReachDriver` from `scripts/validate_task.py` (the validator's default `--controller phase`
  path for Reach, not the time-aware speed-limited reference): damped-least-squares inverse kinematics on the
  scored palm point toward the commanded position, a 5 cm step saturation with gain 3, damping 0.03, a
  per-step joint change of at most 0.06, inside the soft joint limits. The benchmark runner mirrors it
  statement for statement (`hsrlab.benchmark.families.ReachScriptedPolicy`), because `validate_task.py`
  parses its own arguments on import; a test (`tests/test_bench_reach.py`) fails if the two bodies diverge.
  The result records the sha256 of the mirror's class source (the code that runs) and of the original
  `ReachDriver` class source; the validator warns (W-CONTROLLER) if either differs from the checkout's.
  `ReachDriver` was added in commit `41dbe88` (the v0.2-dev task validator); v0.1 had no scripted Reach
  controller (its
  internal file solve_reach_ik.py (not released) is an offline IK solver for hardware, not an env controller). Manifest result:
  success 0.600.
- **Physical:** a speed-limited reference. Manifest result: not yet run.

## KNOWN PHYSICAL LIMITATIONS

- **arm_lift speed (standard).** The v0.1 dynamics let arm_lift move far faster than the real HSR's 0.2 m/s.
  The PPO baseline uses this: V3 in 85–87 % of episodes per seed, all on arm_lift, peak 6.8 × the vendor
  limit, before success in 60–71 episodes per seed (n = 3 seeds).
- **Arm sag (standard).** The torso target is never commanded, so the hand sits below its command.
- **Orientation.** The HSR's arm is 5-DOF; the task holds the orientation command fixed and does not score
  it.
- No real-robot result is claimed for any Reach policy.

## HOW TO RUN

**What checkpoints are accepted.** An rsl_rl `OnPolicyRunner` checkpoint (rsl-rl-lib 5.0.1) whose networks
match the agent configuration registered for `HSR-Reach-Play-v0` (`HSRReachPPORunnerCfg`): actor MLP
128-128-64 (ELU, observation normalisation) on the 22-D policy observation with 5 Gaussian outputs; critic
MLP 128-128-64 on policy + privileged observations, without normalisation.

```bash
bin/hsrlab benchmark --task Reach --track standard --difficulty medium \
    --checkpoint <run>_s42/model_150.pt --checkpoint <run>_s43/model_150.pt --checkpoint <run>_s44/model_150.pt \
    --method "My method" --selection-rule "iteration 150 of each seed" \
    --out outputs/bench/my_method_reach_standard_medium.json
bin/hsrlab validate-result outputs/bench/my_method_reach_standard_medium.json
```

- One command runs every seed and writes one result file for the entry; `--dry-run` checks every input
  first. The training seed is read from `_s<N>` in each checkpoint path, or from the keys of a YAML
  `{seed: path}` file passed as `--checkpoint seeds.yaml`.
- Runtime on the evaluating machine `spark-1afb`: one command runs the seeds one after another; the PPO
  3-seed command took about 11–12 min in total (194–234 s of stepping per seed plus roughly 0.5–1 min of
  start-up each). With 4 runs in parallel, a PPO seed took 420–525 s of stepping and the scripted reference
  546 s. Run from a clean worktree.
- `--scripted` instead of `--checkpoint` runs the scripted reference.

## HOW TO SUBMIT A RESULT

As for every family: evaluate ≥ 3 training seeds in one `hsrlab benchmark` command, check the file with
`bin/hsrlab validate-result`, and add it unmodified under `leaderboard/submissions/` in a pull request
(see [`leaderboard/submissions/README.md`](../../leaderboard/submissions/README.md)). Families are listed in
separate leaderboard sections and never pooled.

---
<sub>**Recorded ids.** Standard: evaluation id `HSR-Reach-Play-v0`, baseline training id `HSR-Reach-v0`.
Physical: `HSR-Reach-Physical-Play-v1.1`. Baseline checkpoint sha256s: `configs/frozen_baselines.yaml`,
entry `reach`.</sub>
