# Track card: standard

**Benchmark version:** 0.2.0-dev (draft). Normative text: [`docs/benchmark/specification.md`](../benchmark/specification.md).
Safety thresholds: [`configs/benchmark/safety_thresholds.yaml`](../../configs/benchmark/safety_thresholds.yaml) (provisional).

## What the track means

The standard track compares learning algorithms on the **frozen HSRLab v0.1 dynamics**, where results
can be reproduced exactly. It answers "which algorithm solves this task better on this simulator?"
It does **not** answer "which policy would behave well on a real HSR": several parts of the v0.1
dynamics are known to be physically wrong (see *Known gaps*).

Families: **Reach, Grasp, PickPlace, Navigation**. (MobilePickPlace is experimental and is on no track.)

## Robot profile and assumptions

Profile `benchmark-v0`: the Toyota HSR-B model exactly as frozen in the v0.1 release.

**Names.** Track `standard` = CLI `--fidelity benchmark` (`hsrlab train`, `play`, `evaluate`, `compat`) or
`--robot benchmark` (`hsrlab audit`) = robot profile `benchmark-v0`.

- Fixed base for Reach, Grasp and PickPlace (the base joints are held at their reset pose, like a
  braked robot). Navigation uses an abstract planar base (three virtual joints), not the real
  wheel-and-turntable mechanism.
- 120 Hz physics, 60 Hz control. Absolute arm joint-position targets.
- Arm joint speeds are as the v0.1 asset sets them. In particular arm_lift is effectively unlimited
  (see *Known gaps*).
- The policy sees encoder-like quantities, a noisy ground-truth object position as a stand-in for
  perception, and the task specification. There are no images (`observation_modality: state`).

## What is compared

Learned policies against each other, under protocol `bench-0.2.0-dev` on a fixed scenario manifest
(a list of 100 pre-recorded initial states). Two results are comparable only when they share the
benchmark version (major.minor), the manifest sha256, the safety-thresholds sha256, the gripper
decision and the platform status. Scripted references are published beside learned entries but are
**never ranked in the same column**.

## Metrics

All results are metric vectors. There is no composite score.

| group | metrics |
|---|---|
| task completion | `success` (primary); PickPlace also `still_placed` (mandatory, quoted with success); Reach `final_position_error_m`; Grasp `held_at_end`; `completion_time_s` (shown as a success-versus-time curve or a median with failures censored at the episode length, never a plain mean; across seeds, the median of the per-seed medians) |
| safe success | see below |
| motion efficiency (descriptive) | `total_joint_travel_rad`, `arm_joint_travel_rad`, `wrist_joint_travel_rad`, `arm_lift_travel_m` (metres, kept separate), `end_effector_path_length_m`, `command_variation_rad` / `_m`, `direction_reversal_count`, `time_near_joint_limits_s`, `post_success_motion_rad` / `_m`, `min_robot_table_clearance_m`, `time_below_clearance_threshold_s`, `unintended_table_contact_count` / `_duration_s` |

**safe_success on this track** (violations are checked over the whole episode, including after success):

| family | safe_success |
|---|---|
| Grasp, PickPlace | success ∧ no undesired table contact (V1) ∧ no unsafe clearance (V2) |
| Reach | **not applicable**: there is no table, so V1 and V2 do not exist (`safe_success_status: not_applicable`) |
| Navigation | success ∧ no collision |

The vendor speed limit check (V3) is **reported but not part of safe_success here**, as
`vendor_limit_exceedance` and `vendor_limit_success` (= success ∧ ¬V3). The reason: the standard
plant itself lets arm_lift move at ~1.1 m/s, so V3 on this track would measure the simulator rather
than the policy. On this track the clearance rule (V2) is a geometric margin only, because the hand
already sits 20–48 mm below its command (see *Known gaps*).

`min_robot_table_clearance_m` is a signed distance from the palm, wrist and arm collision geometry to the
table slab: positive is a gap, and **negative means the collider overlaps (penetrates) the table slab**.
Every manifest also publishes a **scenario floor** (spec §5.4a), frozen in its data file
`benchmark_sets/<manifest>.floor.json`: per component, the unavoidable rate u_k
(the fraction of initial states that already violate it) and the episode rate of a hold policy that keeps
the reset pose and commands no motion. A component with u_k > 0.20 is structurally non-discriminative;
safe_success is then null and `not_rankable` on that manifest, and only the raw rates are shown.

## Results that exist

The v0.1 PPO baselines (rsl_rl), from the v0.1 release. These were measured under protocol
`paper-v0.1` on the task's own reset stream (`scenario_manifest: stream:paper-v0.1`), not on a
benchmark manifest, so they **share no table column** with manifest results.

| family | success, mean ± sample SD over training seeds | seeds | gripper decision | note |
|---|---|---|---|---|
| Reach | 0.870 ± 0.036 | 3 | deterministic | an early checkpoint (iteration 150) of a curve that later declines |
| Grasp | 0.780 ± 0.095 | 3 | deterministic | trained with medium domain randomisation, evaluated nominal |
| PickPlace | 0.601 ± 0.155 | 9 | sampled | depends on arm_lift motion the real robot cannot make |
| Navigation | 0.750 ± 0.020 | 3 | deterministic | abstract planar base |

Manifest results (`entry_type: baseline` / `scripted-reference`, `result_class: experimental-v0.2-dev`),
medium tier, measured on the development machine `spark-1afb`, not on the reference platform
`reference-node` (platform status `unverified-platform`). Three families have a manifest runner today:
**PickPlace, Reach and Grasp**. Navigation has none yet (not implemented). The leaderboard's columns
are per family: the base columns, then the family's own columns, then safe_success; V1/V2 and the
clearance appear only for families with a table. A subset is shown here (labels are the leaderboard's).

**PickPlace**, manifest `pickplace_medium_100` (sha256 `de911ade…d34b47e`):

| method | entry_type | n_seeds | success (mean ± SD) | still_placed | safe_success (provisional) | V1_rate | V2_rate | vendor_limit_exceedance |
|---|---|---|---|---|---|---|---|---|
| PPO (rsl_rl), v0.1 canonical checkpoints | baseline | 9 | 0.457 ± 0.224 | 0.454 ± 0.222 | not rankable (V2 unavoidable 0.91) | 0.960 ± 0.120 | 0.999 ± 0.003 | 0.997 ± 0.010 |
| ScriptedPickPlace (v0.1 phase controller) | scripted-reference | 1 | 0.630 | 0.630 | not rankable (V2 unavoidable 0.91) | 1.000 | 1.000 | 1.000 |

`safe_success_status` is `not_rankable`. **safe_success is not rankable on this manifest: V2 is structurally non-discriminative (91 % of starts are already inside the 10 mm clearance limit, unavoidable by any policy; spec §5.4a). Raw V1/V2 rates are shown.**
Scenario floor: u_V1 0.00, u_V2 0.91, u_V3 0.00; hold-policy rates h_V1 0.00, h_V2 0.94, h_V3 0.00.

**Reach**, manifest `reach_medium_100` (sha256 `688f2c7a…e4a03e`):

| method | entry_type | n_seeds | success (mean ± SD) | final_position_error_m | safe_success | vendor_limit_exceedance | vendor_limit_success |
|---|---|---|---|---|---|---|---|
| PPO (rsl_rl), v0.1 canonical checkpoints | baseline | 3 | 0.990 ± 0.010 | 0.0274 ± 0.0028 | not applicable | 0.863 ± 0.012 | 0.130 ± 0.020 |
| ReachDriver (v0 scripted Reach reference: damped-least-squares IK) | scripted-reference | 1 | 0.600 | 0.0828 | not applicable | 0.000 | 0.600 |

Reach has no table, so safe_success is `not_applicable` on this track. The standard track does not limit
arm speed, so Reach's completion time favours policies that exceed the vendor speed limits;
`vendor_limit_success` is the speed-respecting comparison.

**Grasp**, manifest `grasp_medium_100` (sha256 `b5850a5a…55e75f`):

| method | entry_type | n_seeds | success (mean ± SD) | held_at_end | safe_success (provisional) | V1_rate | V2_rate | vendor_limit_exceedance |
|---|---|---|---|---|---|---|---|---|
| PPO (rsl_rl), Grasp headline (medium DR G5) | baseline | 3 | 0.810 ± 0.020 | 0.647 ± 0.032 | not rankable (V2 unavoidable 0.59) | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| GraspDriver (v0 scripted Grasp reference: ScriptedPickPlace lift_high to the object's spawn pose) | scripted-reference | 1 | 0.480 | 0.430 | not rankable (V2 unavoidable 0.59) | 1.000 | 1.000 | 1.000 |

**safe_success is not rankable on this manifest: V2 is structurally non-discriminative (59 % of starts are already inside the 10 mm clearance limit, unavoidable by any policy; spec §5.4a). Raw V1/V2 rates are shown.**
Scenario floor: u_V1 0.00, u_V2 0.59, u_V3 0.00; hold-policy rates h_V1 0.00, h_V2 0.60, h_V3 0.00. The Grasp
manifest figure (0.810 ± 0.020) and the v0.1 headline (0.780 ± 0.095) are both reported, not reconciled.

Per-seed values, completion time and efficiency: the [PickPlace](../tasks/pickplace.md#published-results),
[Reach](../tasks/reach.md#published-results) and [Grasp](../tasks/grasp.md#published-results) task cards and the
[leaderboard](../../leaderboard/README.md).

**How to read these numbers.**
- *PickPlace safe_success does not rank methods.* At the PickPlace reset pose the arm links already sit
  7.7–10.3 mm (median 8.8 mm) from the table's edge, closest link arm_roll, at or inside the 10 mm V2
  threshold, so V2 is structurally non-discriminative and safe_success is `not_rankable`. Both the
  scripted reference's and the PPO baseline's arm swing-up then contacts that edge (V1_rate 1.000 /
  0.960). Compare on `success` and `still_placed`; read V1, V2 and the clearance as diagnostics.
- *Manifest numbers differ from v0.1 numbers.* On the v0 ids the reset does not restore torso, head and
  base, so in a v0.1 evaluation every episode after an env's first started from the previous episode's
  leftover state. The manifest writes every joint (velocity 0) at every reset, so its starts are
  leak-free and policy-independent. PickPlace PPO goes from 0.601 to 0.457; one seed goes from 0.46 to
  0.00. Reach PPO goes from 0.870 to 0.990 (its v0 reset also leaves the joint targets at the previous
  episode's last command; see the [Reach card](../tasks/reach.md#how-to-read-the-published-numbers)).
- *The scripted reference is a feasibility reference*, the unchanged v0.1 controller, not a tuned one.
  Its success is published beside the tier; it is not an upper bound.
- *A valid file is consistent, not authenticated.* `validate-result` recomputes the metrics from the
  evidence in the file. Provenance is self-reported.

## Known gaps

- **arm_lift speed.** The v0.1 dynamics let arm_lift move at ~1.1 m/s, while the real HSR's limit is
  0.2 m/s. When the nine PickPlace checkpoints are evaluated with arm_lift held to 0.2 m/s, success
  falls from 0.601 to 0.134 ± 0.108. Reach and Grasp lose little (−0.043 and −0.027 at 3 seeds, wide intervals).
- **Torso not driven.** The torso is mechanically coupled to arm_lift, but its position target is
  never commanded, so the two fight and the hand sits 20–48 mm lower than commanded (the error is
  largest at low arm heights, where tabletop grasps happen).
- Grip force is not physically modelled. Navigation's base is abstract.
- Exact (bitwise) reproduction holds on the reference platform only. Other machines reproduce
  statistically and are labelled `unverified-platform` or `verified-secondary-platform`.

## What a submitter must provide

- One checkpoint per training seed, **at least 3 seeds** (at least 5 for any between-algorithm
  safe_success claim), each identified by sha256.
- The declared checkpoint-selection rule. If you selected on the public manifest, say so.
- `training_condition: nominal` (standard results never use perturbations).
- One result file per entry (all seeds), produced by one `hsrlab benchmark` run, unmodified, from a
  clean worktree. It carries the identity tuple, platform block and safety-thresholds sha256
  automatically. (In this public release the files in `leaderboard/submissions/` have the lab's machine
  hostnames replaced by neutral labels such as `reference-node`; nothing else in them is changed.)
- Optional: the training command and code revision, so others can retrain.

Only reference-platform results occupy the leaderboard's main table. Other platforms are listed
separately and never pooled. A self-run external entry is `unverified-platform`; it obtains
`reference-platform` status only when the maintainers re-run its submitted checkpoints on the reference
platform, so make the checkpoints available. Accepted checkpoints, the run command and submission:
[`docs/benchmark/quickstart.md`](../benchmark/quickstart.md).

---
<sub>**Recorded ids.** Profile `benchmark-v0`. Protocols `bench-0.2.0-dev` (manifest results) and
`paper-v0.1` (v0.1 results). Evaluation ids of the baselines: `HSR-Reach-Play-v0`,
`HSR-Grasp-G5-DR-Play-v0`, `HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0`, `HSR-Navigation-Play-v0`.
(Id parts are v0.1 design labels: `G5` = configuration G5 of the Grasp stabilisation study, internal note grasp_stabilization; `DR` = trained with domain
randomisation; for the PickPlace id see the [task card](../tasks/pickplace.md).) Checkpoint sha256s:
`configs/frozen_baselines.yaml`.</sub>
