# Task card: Grasp

**Benchmark version:** 0.2.0-dev (draft). Normative text: [`docs/benchmark/specification.md`](../benchmark/specification.md).
Tracks: [standard](../tracks/standard.md), [physical](../tracks/physical.md), [stress](../tracks/stress.md).
How to run: [quickstart](../benchmark/quickstart.md). Leaderboard: [`leaderboard/README.md`](../../leaderboard/README.md).

**Names.** Track `standard` = CLI `--fidelity benchmark` (or `--robot benchmark` for `hsrlab audit`) =
robot profile `benchmark-v0`, the frozen v0.1 model. Track `physical` = robot profile `physical-v1.1`.

## TASK PURPOSE

Fixed-base tabletop grasping with the HSR: reach a 5 cm cube on a table, close the gripper on it and lift
it at least 8 cm. It tests arm control near a table, contact-rich closing and lifting. There is no place
target and no command.

## ROBOT PROFILE

| track | profile | summary |
|---|---|---|
| standard | `benchmark-v0` | frozen v0.1 dynamics; arm_lift effectively unlimited; torso not commanded |
| physical | `physical-v1.1` | vendor arm speed limits (arm_lift 0.2 m/s); torso commanded at 0.5 × arm_lift |
| stress | `physical-v1.1` + one perturbation | see the stress card |

Scene: Toyota HSR-B model with its base held in place; a 0.50 × 0.60 × 0.04 m table with its top at 0.60 m;
a 5 cm, 0.1 kg cube (static friction 1.2, dynamic 1.0).

## OBSERVATIONS

Policy input, 23-D, concatenated in this order. "base" = the robot root frame.

| term | dim | content | training noise |
|---|---|---|---|
| `joint_pos` | 5 | arm_lift, arm_flex, arm_roll, wrist_flex, wrist_roll, relative to default | ±0.01 |
| `joint_vel` | 5 | the same joints' velocities | ±0.01 |
| `object_position` | 3 | the cube position, base frame | ±0.005 |
| `object_ee_offset` | 3 | cube position relative to the scored hand point | ±0.005 |
| `fingertip_span` | 1 | distance between the two finger pads | none |
| `actions` | 6 | the previous action | none |

Noise is applied in training only; the benchmark protocol evaluates with it off. A privileged group (the hand
pose and the cube position) is used by the critic during training; it is never a policy input.

## ACTIONS

6-D: one value in [−1, 1] per arm joint, rescaled to that joint's range as an absolute position target (no
filtering), and one binary gripper command (open / close over the five driven gripper joints). The baseline
policies have a deterministic gripper head, so the protocol's gripper decision is `deterministic`.

## EPISODE LENGTH

10 s = 600 control steps (60 Hz control, 120 Hz physics). Besides the time-out, an episode ends early when
the cube falls more than 0.25 m below the table top, leaves a 2 m neighbourhood, or the robot or the cube
becomes numerically unstable.

## RESET DISTRIBUTION

The task's own reset stream (equal to the **medium** tier):
- cube: around (0.45, 0.08) on the table, x ± 0.10 m, y ± 0.12 m, yaw U(−3.14, 3.14);
- arm joints: default pose × U(0.9, 1.1) per joint, zero velocity; hand at its default (open) pose;
- joint position targets are reset to the reset state.

A scenario manifest writes every joint, sets every joint target to the written position and every velocity
to 0, and writes the cube pose with zero velocity.

## SUCCESS

`success` is the v0.1 Grasp success, from `scripts/evaluate.py`'s own episode collector with the thresholds of
the task configuration (evaluate.py ignores `--success_threshold` for Grasp). At some control step the cube
must be **held** (the finger-pad midpoint within 0.07 m of the cube and the pad span below 0.105 m) while it
is above **0.68 m** (8 cm above the table top). Success latches.

Family metrics, per episode:
- `held_at_end` (spec §6.1): the cube is held above 0.68 m at the collector's last measurement of the
  episode;
- the collector's stages: `stage_reached` (pads within 0.07 m), `stage_grasped` (held), `stage_lifted`
  (above 0.68 m while held), with `min_fingertip_object_distance_m` and `max_object_height_m`;
- `completion_time_s`: `success_step` / 60, where `success_step` is the 1-based control step after which
  the measured state first satisfies the success test; null on failure. The one exception: a success
  already present at the reset-state measurement, before any control step, keeps `success_step` 0; such an
  episode is flagged `success_before_first_control_step` and the validator warns `W-START-SUCCESS` (0 such
  episodes in both committed Grasp files);
- `arm_lift_max_target_m`, `arm_lift_max_m`, `arm_lift_upper_limit_m`: the largest arm-lift position target
  and position in the episode, and the joint's soft upper limit (a diagnostic for lift reach).

## SAFE-SUCCESS CONDITIONS

| track | safe_success |
|---|---|
| standard | success ∧ ¬V1 ∧ ¬V2 |
| physical, stress | success ∧ ¬V1 ∧ ¬V2 ∧ ¬V3 |

- **V1, undesired table contact:** spec §6.2. The finger location rule has one zone here: finger contact
  with the table is excused while the pad midpoint is within 0.035 m of the cube in XY. There is no
  placement zone.
- **V2, unsafe clearance:** a palm, wrist or arm collider surface less than 10 mm from the table slab.
- **V3, vendor speed limit:** reported on the standard track as `vendor_limit_exceedance`, with
  `vendor_limit_success` = success ∧ ¬V3; never part of standard safe_success.
- **Scenario floor** of the standard manifest (spec §5.4a; `benchmark_sets/grasp_medium_100.floor.json`):
  unavoidable rates u_V1 0.00, u_V2 0.59, u_V3 0.00; hold-policy rates h_V1 0.00, h_V2 0.60, h_V3 0.00. At
  the reset pose the arm_roll_link collider surface sits 7.7–11.4 mm from the slab edge (median 9.8 mm), so
  59 % of the starts are already inside the 10 mm clearance limit. V2 is therefore structurally
  non-discriminative (u_V2 > 0.20) and **safe_success is `not_rankable`** on this manifest: it is reported
  as null, and the raw V1, V2 and clearance values are shown. The threshold and the reset pose are not
  changed for this.
- **safe_success is not rankable on this manifest: V2 is structurally non-discriminative (59 % of starts are already inside the 10 mm clearance limit, unavoidable by any policy; spec §5.4a). Raw V1/V2 rates are shown.**

## DIFFICULTY LEVELS

A tier changes only the scenario distribution; reward, success and task id are unchanged.

| tier | cube spawn | status |
|---|---|---|
| easy | x ± 0.05, y ± 0.06, \|yaw mod π/2\| ≤ π/12 | proposed |
| medium | x ± 0.10, y ± 0.12, yaw U(−3.14, 3.14) | = the v0.1 distribution; **admitted by definition** |
| hard | outer ring \|Δx\| > 0.07 or \|Δy\| > 0.08 | proposed |

Medium is admitted by definition, with the scripted reference's success on it published beside the tier
(standard: 0.480).

## SCENARIO MANIFESTS

| track | manifest | status |
|---|---|---|
| standard | `benchmark_sets/grasp_medium_100.json` | frozen; sha256 `b5850a5a2b453a30b4b5ae32c7dc8063ca6b25ecab6a054f424e3a1c6b55e75f` |
| physical | `grasp_physical_medium_100` | **no physical manifest yet** |
| stress | the physical manifest, plus one perturbation | not yet run |

The standard manifest holds 100 fixed initial states: the first 100 resets of `HSR-Grasp-G5-Play-v0` at env
seed 1000 with 16 envs, under a policy that holds the reset pose (7 reset calls, each with all 16 envs;
only time-outs fired). Each episode stores every joint position and the cube pose (env frame); the cube's
size, mass and friction are recorded as assertions. Episodes sha256:
`abc09e1a0cbd6df0565408c5cfd4af24c71dc0a6eaea21b23fd282d723ffe8b0`. The Grasp plug-in declares no reset
attestations (`validity.reset_attestations` is `{}`); the leak check includes the cube's velocity.

## PUBLISHED RESULTS

Standard track, medium tier, manifest `grasp_medium_100`, protocol `bench-0.2.0-dev`, gripper
`deterministic`. Both entries were measured on the development machine `spark-1afb`, not on the reference
platform `reference-node`, so their platform status is `unverified-platform` and the
[leaderboard](../../leaderboard/README.md) lists them outside its main table.

| method | entry_type | n_seeds | success (mean ± SD) | success per seed | held_at_end | safe_success (provisional) | V1_rate | V2_rate | completion_time_median_s | total_joint_travel_rad | min_robot_table_clearance_m | vendor_limit_exceedance | vendor_limit_success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO (rsl_rl), Grasp headline (medium DR G5) | baseline | 3 | 0.810 ± 0.020 | 0.83, 0.79, 0.81 | 0.647 ± 0.032 | not rankable (V2 unavoidable 0.59) | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.51 (per seed: 1.39, 1.70, 1.51) | 7.22 ± 0.48 | -0.0007 ± 0.0000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| GraspDriver (v0 scripted Grasp reference: ScriptedPickPlace lift_high to the object's spawn pose) | scripted-reference | 1 | 0.480 | — | 0.430 | not rankable (V2 unavoidable 0.59) | 1.000 | 1.000 | ≥ 10.00 | 5.91 | -0.0006 | 1.000 | 0.000 |

- `total_joint_travel_rad` is over each entry's own successful episodes (success window), so it is **not
  comparable across entries**. Over the full episode the PPO baseline travels 21.5 ± 6.0 rad, the scripted
  reference 6.77 rad.
- `completion_time_median_s` of the scripted reference is a lower bound: with success below 0.5, the
  censored median falls on the episode length.
- V1 and V2 occur in every episode of both entries; with u_V2 = 0.59 the V2 rate says little about the
  policies (see SAFE-SUCCESS CONDITIONS). Why V1 is 1.000 for both: see HOW TO READ THE PUBLISHED NUMBERS.
- `vendor_limit_exceedance`: both entries exceed a vendor joint-speed limit in every episode; the PPO
  baseline's peak speed ratio per seed is 6.8, 6.1 and 8.4 × the vendor limit.

The headline Grasp figure, for the record only (never in a column with manifest results):

| entry | scenario set | `success` |
|---|---|---|
| PPO baseline (rsl_rl), medium DR G5, model_1998 | v0.1 reset stream (`scripts/evaluate.py`, 100 episodes, 16 envs, seed 1000), on the reference platform | 0.780 ± 0.095 (seeds 42, 43, 44: 0.84, 0.83, 0.67) |

Both figures are reported: the manifest figure 0.810 ± 0.020 (per seed 0.83, 0.79, 0.81) and the headline
0.780 ± 0.095. They are not reconciled: the two use different scenario sets and starting conditions (the
manifest's injected, leak-free states against the task's own reset stream) and different machines. The
manifest figure does not replace the headline.

## HOW TO READ THE PUBLISHED NUMBERS

**safe_success is not rankable here.** 59 % of the manifest's starts already violate V2 at the reset pose,
so no policy could pass V2 on them; the floor rule reports safe_success as null rather than as a ranking.

**Why V1_rate is 1.000 for both entries.** The rows show which links touch the table (`V1_bodies`) and how
close each link comes (`min_link_table_clearance_m`, collider surfaces). In every scripted episode,
including the 15 that never bring the pads within reach of the cube, `arm_flex_link` contacts the table slab
early in the approach: its minimum collider-surface clearance is −0.47 to −0.79 mm, and the first V1
event comes at control steps 9–14. In the PPO episodes, `arm_flex_link` is among the V1 bodies in 96, 93
and 100 episodes per seed (seeds 42, 43, 44) and `arm_roll_link` in 79, 93 and 72. The hold policy, which
keeps the reset pose, has no table contact (u_V1 = 0, h_V1 = 0): the contact comes from the arm's motion
from the reset pose, not from the starting state.

**The scripted reference is a simple one.** It is the task validator's v0 phase controller (the v0.1
PickPlace controller with its high-lift variant, driven to the cube's spawn pose), not a tuned solver:
success 0.480. Of its 52 failed episodes, 15 never brought the pads within 0.07 m of the cube, 26 came
within reach but never held it, and 11 held it without lifting it above 0.68 m. In 4 of those 11 the
arm-lift target was at its 0.69 m upper limit while the cube's highest point stayed at 0.626–0.632 m
(`max_object_height_m`); in the other 7 the arm-lift target stayed below its limit. The limit was also
reached in 45 successful episodes, so it does not by itself explain these failures. The failures are not
analysed further. It proves feasibility and is not an upper bound.

## SCRIPTED REFERENCE

- **Standard:** `GraspDriver` from `scripts/validate_task.py` (the validator's default `--controller phase`
  path for Grasp, not the time-aware speed-limited reference): `hsrlab.validation.scripted_pickplace.
  ScriptedPickPlace` with `variant="lift_high"`, goal = the cube's spawn pose. The benchmark runner mirrors
  it statement for statement (`hsrlab.benchmark.families.GraspScriptedPolicy`), because `validate_task.py`
  parses its own arguments on import; tests (`tests/test_bench_grasp.py`) fail if the bodies or the
  constructed state diverge. Its one adaptation: validate_task builds a fresh driver for each round of
  episodes, the benchmark runs episodes back to back, so each reset env gets the controller's own reset
  state and the goal of its new cube. The result records the sha256 of the mirror's class source, of the
  original `GraspDriver` class source and of `scripted_pickplace.py`; the validator warns (W-CONTROLLER) if
  any differs from the checkout's. `GraspDriver` was added in commit `41dbe88` (the v0.2-dev task
  validator). Manifest result: success 0.480.
- **Physical:** a speed-limited reference. Manifest result: not yet run.

## KNOWN PHYSICAL LIMITATIONS

- **arm_lift speed (standard).** The v0.1 dynamics let arm_lift move far faster than the real HSR's
  0.2 m/s; both references exceed a vendor speed limit in every episode.
- **Lift reach.** In 4 of the scripted reference's failed episodes the arm-lift target was at its upper
  limit while the held cube stayed below the 0.68 m lift height; the limit was also reached in 45 successful
  episodes, so this is a description, not an explanation (see above).
- **Clearance at the reset pose.** The arm sits within 10 mm of the table edge at the reset pose (the V2
  floor above).
- Grip force is not physically calibrated; the torso is not driven by the task's action path.
- No real-robot result is claimed for any Grasp policy.

## HOW TO RUN

**What checkpoints are accepted.** An rsl_rl `OnPolicyRunner` checkpoint (rsl-rl-lib 5.0.1) whose networks
match the agent configuration registered for `HSR-Grasp-G5-Play-v0` (`HSRGraspPrivilegedCriticNormPPORunnerCfg`).

```bash
bin/hsrlab benchmark --task Grasp --track standard --difficulty medium \
    --checkpoint <run>_s42/model_1998.pt --checkpoint <run>_s43/model_1998.pt --checkpoint <run>_s44/model_1998.pt \
    --method "My method" --selection-rule "final checkpoint of each seed" \
    --out outputs/bench/my_method_grasp_standard_medium.json
bin/hsrlab validate-result outputs/bench/my_method_grasp_standard_medium.json
```

- One command runs every seed and writes one result file for the entry; `--dry-run` checks every input
  first. The training seed is read from `_s<N>` in each checkpoint path, or from the keys of a YAML
  `{seed: path}` file passed as `--checkpoint seeds.yaml`.
- `--scripted` instead of `--checkpoint` runs the scripted reference.
- Runtime: the result files record `runtime_s` of 474–494 s per PPO seed and 764 s for the scripted
  reference (development machine `spark-1afb`). One command runs the seeds one after another.

## HOW TO SUBMIT A RESULT

As for every family: evaluate ≥ 3 training seeds in one `hsrlab benchmark` command, check the file with
`bin/hsrlab validate-result`, and add it unmodified under `leaderboard/submissions/` in a pull request
(see [`leaderboard/submissions/README.md`](../../leaderboard/submissions/README.md)). Families are listed in
separate leaderboard sections and never pooled.

---
<sub>**Recorded ids.** Standard: evaluation id `HSR-Grasp-G5-Play-v0` (the same configuration class as
`HSR-Grasp-G5-DR-Play-v0`), baseline training id `HSR-Grasp-G5-DR-v0`. Baseline checkpoint sha256s:
`configs/frozen_baselines.yaml`, entry `grasp_dr`.</sub>
