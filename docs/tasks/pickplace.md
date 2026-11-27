# Task card: PickPlace

**Benchmark version:** 0.2.0-dev (draft). Normative text: [`docs/benchmark/specification.md`](../benchmark/specification.md).
Tracks: [standard](../tracks/standard.md), [physical](../tracks/physical.md), [stress](../tracks/stress.md).
How to run: [quickstart](../benchmark/quickstart.md). Leaderboard: [`leaderboard/README.md`](../../leaderboard/README.md).

**Names.** Track `standard` = CLI `--fidelity benchmark` (or `--robot benchmark` for `hsrlab audit`) =
robot profile `benchmark-v0`, the frozen v0.1 model. Track `physical` = robot profile `physical-v1.1`.

## TASK PURPOSE

Fixed-base tabletop pick-and-place with the HSR's 5-DOF arm: grasp a 5 cm cube, carry it at least
7 cm across the table, put it down within 3 cm of a target and let go so that it stays there. It tests
a full manipulation sequence (approach, grasp, lift, transport, place, release) in one episode.

## ROBOT PROFILE

| track | profile | summary |
|---|---|---|
| standard | `benchmark-v0` | frozen v0.1 dynamics; arm_lift effectively unlimited; torso not commanded |
| physical | `physical-v1.1` | vendor arm speed limits (arm_lift 0.2 m/s); torso commanded at 0.5 × arm_lift |
| stress | `physical-v1.1` + one perturbation | see the stress card |

Scene: Toyota HSR-B model, base held at its reset pose; table top at 0.60 m; a 5 cm, 0.1 kg cube.

## OBSERVATIONS

Policy input, 29-D, concatenated in this order. Frames: "base" = robot root frame; "world" = world axes.

| term | dim | content | training noise |
|---|---|---|---|
| `joint_pos` | 5 | arm_lift, arm_flex, arm_roll, wrist_flex, wrist_roll, relative to default | ±0.01 |
| `joint_vel` | 5 | the same joints' velocities | ±0.01 |
| `object_position` | 3 | cube position, base frame | ±5 mm |
| `object_ee_offset` | 3 | hand-to-cube vector, world axes | ±5 mm |
| `fingertip_span` | 1 | distance between the fingertips (from the hand's encoders) | none |
| `target_position` | 3 | target position, base frame (the task specification) | none |
| `object_target_offset` | 3 | target minus cube, world axes | ±5 mm |
| `actions` | 6 | the previous action | none |

The object terms are simulator ground truth plus noise, a stand-in for perception. Noise is applied in
training only; the benchmark protocol evaluates with it off (except under the stress track's
POSE-NOISE). A 27-D privileged group (contact forces, exact poses, stage flags) exists for critics
during training; it is never a policy input.

## ACTIONS

6-D. **Arm (5):** one value in [−1, 1] per arm joint, rescaled to that joint's range as an absolute
position target, then low-pass filtered: target = 0.3 × new + 0.7 × previous. **Gripper (1):** a binary
open/close command. Before a secure grasp it opens and closes freely. Once a secure grasp has been
detected, the first open command releases the hand for the rest of the episode (one-way release).

| | standard | physical |
|---|---|---|
| grasp detector that arms the release | simulator contact sensors | finger-pad geometry (encoder-derivable) |
| arm after release | frozen at its targets | free to move (e.g. retreat) |
| torso | not commanded | set to 0.5 × arm_lift by the task (not a policy output) |

The v0.1 PPO baseline outputs a Bernoulli probability for the gripper, and the protocol **samples** it
(`gripper_decision: sampled`). Training floored P(open) at 0.001; evaluation samples the unfloored distribution.

## EPISODE LENGTH

24 s = 1440 control steps (60 Hz control, 120 Hz physics). Success latches and does **not** end the
episode; the episode runs to time-out, which is why `still_placed` is reported. It also ends early if
the cube falls 0.25 m below the table top, or on numerical divergence. 24 s was sized so a deliberate
scripted controller is not cut off (the standard-plant phase controller latched success at 12–19.5 s).

## RESET DISTRIBUTION

The task's own reset stream (equal to the **medium** tier):
- cube: uniform in the pick box x ∈ [0.45, 0.54] m, y ∈ [0.028, 0.128] m (env frame), resting at z = 0.625 m, yaw U(−3.14, 3.14);
- target: uniform in the same box, at least 0.07 m from the cube horizontally; if none of 64 candidates
  qualifies, the farthest one is used;
- arm joints: default pose × U(0.9, 1.1) per joint, zero velocity; hand at its default opening.

The box is narrow by design: lateral reach comes from arm_roll, which tilts the hand, and ±5 cm about
the arm's plane keeps the tilt under ~15°, which a place can tolerate. On the standard profile the
torso, head and base keep their previous episode's values at reset; a scenario manifest writes every joint, so manifest results do not inherit that.

## SUCCESS

Three stages, each latched per episode:
1. **Secure grasp:** both distal fingers touch the cube (> 0.5 N each), the cube centre is within 0.07 m
   of the finger midpoint, the finger span is < 0.105 m, and the cube is ≥ 0.02 m above rest, all for 10 consecutive control steps.
2. **Transported:** while securely held, the cube-to-target horizontal distance falls below half its initial value.
3. **Success:** after transport, the cube is within 0.03 m (xy) and 0.01 m (z) of the target, neither finger
   touches it, and it moves slower than 0.05 m/s, for 30 consecutive steps (0.5 s).

Pushing the cube onto the target without a grasp does not count. **`still_placed`** = success ∧ the cube is
within the placement tolerance at the last step; it is mandatory and always quoted beside success, never
combined with it. `completion_time_s` = `success_step` / 60, where `success_step` is the 1-based control step
on which success first holds (the same definition for every family); null on failure. The one exception: a success already present at the reset-state measurement, before any control step, keeps `success_step` 0; such an episode is flagged `success_before_first_control_step` and the validator warns `W-START-SUCCESS` (0 such episodes in every committed result file).

## SAFE-SUCCESS CONDITIONS

| track | safe_success |
|---|---|
| standard | success ∧ ¬V1 ∧ ¬V2 (V3 reported separately as `vendor_limit_exceedance`, `vendor_limit_success`) |
| physical, stress | success ∧ ¬V1 ∧ ¬V2 ∧ ¬V3 |

- **V1, undesired table contact:** a palm, wrist, arm or finger link pushes on the table with > 0.5 N for ≥ 2
  consecutive physics steps, or > 10 N on any step. Finger contact is excused while the hand is aligned over
  the cube for a grasp (pad midpoint within 0.035 m in xy) or while the cube is within 0.03 m of the target
  during placement, because a centred top-down grasp of this cube puts the fingertips at the table in this model.
  Cube-on-table support is never a violation.
- **V2, unsafe clearance:** a palm, wrist or arm link comes within 0.010 m of the table slab.
- **V3, vendor speed limit:** an arm joint exceeds 1.10 × its vendor limit for ≥ 3 consecutive control steps or > 50 ms in total.

Violations are evaluated over the whole episode, not truncated at success, and reported per type, over all
and over successful episodes, split before and after the success step. Forces between fingers, cube and
table are reported, never scored. **All thresholds are provisional** (the scripted-reference measurements
behind them are not complete), so safe_success is **published as provisional** while
`configs/benchmark/safety_thresholds.yaml` is provisional.

- **Minimum clearance and its sign.** `min_robot_table_clearance_m` is the signed distance from the palm,
  wrist and arm collision geometry to the table slab (a box). Positive is a gap, zero is touching, and
  **negative means the link's collider overlaps the table slab** by that depth (the physics engine allows
  small penetrations while bodies are in contact). A negative value is therefore evidence of arm–table
  contact, not a sign error.
- **Scenario floor and rankability** (spec §5.4a). Every manifest publishes how much violation the
  scenario causes by itself: for each component V_k, the **unavoidable rate** u_k (the fraction of
  entries whose injected initial state already violates V_k, measured at the first physics step under the
  hold action) and the hold policy's episode rate h_k (descriptive; the hold policy keeps the injected
  reset pose with the gripper open and commands no motion). A component with u_k > 0.20 is
  *structurally non-discriminative*: then safe_success is null, `safe_success_status` is `not_rankable`,
  `non_discriminative_components` lists the component with its u_k, and safe_success appears in no ranking
  column. The raw V1/V2 rates, per-episode flags, clearance and contact metrics and the floor stay
  reported. Otherwise the status is `evaluated` and the floor is shown beside safe_success. The rule is
  computed once and frozen in the manifest's floor file, `benchmark_sets/<manifest>.floor.json` (bound to
  the manifest sha256 and pinned by its `record_sha256`), never from an entry's outcomes.

## DIFFICULTY LEVELS

A tier changes only the scenario distribution; reward, success and task id are unchanged.

| tier | cube yaw | transport distance d | status |
|---|---|---|---|
| easy | within 15° of face-square (\|yaw mod π/2\| ≤ π/12) | 0.07 ≤ d ≤ 0.085 m | proposed |
| medium | U(−3.14, 3.14) | d ≥ 0.07 m, 64-candidate farthest fallback | = the v0.1 distribution; **admitted by definition** on every track |
| hard | U(−3.14, 3.14) | d ≥ 0.10 m (max ≈ 0.135 m) | proposed |

Easy and hard are drawn by joint rejection sampling, so their cube positions are not uniform in the box.
Admission is a feasibility test (spec §4):
- **medium** is the task's own v0.1 distribution and is admitted by definition; the scripted reference's
  success on it is published beside the tier (standard: 0.630);
- **easy** and **hard** are admitted on a track only when that track's scripted reference reaches
  **success ≥ 0.80** on the tier's frozen manifest on the reference platform, monotone across tiers
  (easy ≥ medium ≥ hard);
- the scripted reference's safe_success is reported, not required (the scripted references themselves
  touch the table edge, see below).

A failing tier is never fixed by redrawing its manifest. Proposed tiers appear on no leaderboard.

## SCENARIO MANIFESTS

Manifests are **per track** (spec §5.2a): each track's manifest is captured from that track's own
evaluation task, so the standard and physical tracks never share one.

| track | manifest | status |
|---|---|---|
| standard | `benchmark_sets/pickplace_medium_100.json` | frozen; sha256 `de911ade102d9834586f4a97711d4ee169af5644c7136fa9ced0aa958d34b47e` |
| physical | `pickplace_physical_medium_100` | **no physical manifest yet** (the physical runner is not implemented) |
| stress | the physical manifest, plus one perturbation | not yet run |

The standard manifest holds 100 fixed initial states: the first 100 resets of the standard evaluation
task at env seed 1000 with 16 envs, under a policy that holds the reset pose. Each episode stores every
joint position, the cube pose, the target position and the cube's size, mass and friction (checked
against the config, never written). The runner writes these states at each reset, after the task's own
reset logic, with every joint velocity 0, so results depend neither on the previous episode nor on the
policy. The sha256 is taken over canonical JSON and is part of every result's identity. A held-out set is
reserved, not built.

## PUBLISHED RESULTS

Standard track, medium tier, manifest `pickplace_medium_100`, protocol `bench-0.2.0-dev`, gripper
`sampled`. Both entries were measured on the development machine `spark-1afb`, not on the reference
platform `reference-node`, so their platform status is `unverified-platform` and the
[leaderboard](../../leaderboard/README.md) lists them outside its main table. The table is the
leaderboard's PickPlace table (columns: the base columns, then PickPlace's own `still_placed`, then
safe_success and its table components, then efficiency and the V3 columns).

| method | entry_type | n_seeds | success (mean ± SD) | success per seed | still_placed | safe_success (provisional) | V1_rate | V2_rate | completion_time_median_s | total_joint_travel_rad | min_robot_table_clearance_m | vendor_limit_exceedance | vendor_limit_success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PPO (rsl_rl), v0.1 canonical checkpoints | baseline | 9 | 0.457 ± 0.224 | 0.75, 0.00, 0.63, 0.55, 0.35, 0.55, 0.32, 0.60, 0.36 | 0.454 ± 0.222 | not rankable (V2 unavoidable 0.91) | 0.960 ± 0.120 | 0.999 ± 0.003 | 6.31 (per seed: 3.02, ≥24.00, 2.82, 6.31, ≥24.00, 4.38, ≥24.00, 2.94, ≥24.00) | 10.42 ± 1.22 | -0.0008 ± 0.0003 | 0.997 ± 0.010 | 0.000 ± 0.000 |
| ScriptedPickPlace (v0.1 phase controller) | scripted-reference | 1 | 0.630 | — | 0.630 | not rankable (V2 unavoidable 0.91) | 1.000 | 1.000 | 18.33 | 10.17 | -0.0008 | 1.000 | 0.000 |

- `safe_success_status` is `not_rankable`. **safe_success is not rankable on this manifest: V2 is structurally non-discriminative (91 % of starts are already inside the 10 mm clearance limit, unavoidable by any policy; spec §5.4a). Raw V1/V2 rates are shown.**
- **Scenario floor** of this manifest (hold policy, no motion): unavoidable rate u_V1 0.00, u_V2 0.91,
  u_V3 0.00; hold-policy episode rate h_V1 0.00, h_V2 0.94, h_V3 0.00. At the v0.1 reset pose the
  arm_roll/arm_flex collider surfaces sit 7.7–10.3 mm from the table slab edge.
- `completion_time_median_s`: per seed, the median with failures censored at the 24 s episode length;
  across seeds, the median of the per-seed medians. `≥24` marks a censored per-seed median.
- `total_joint_travel_rad` is over each entry's own successful episodes (success window), so it is **not
  comparable across entries** (spec §6.3 compares only episodes every compared policy solved).
- `vendor_limit_exceedance` (V3 episode rate) is PPO 0.997 ± 0.010, scripted 1.000, so
  `vendor_limit_success` = success ∧ ¬V3 is ≈ 0 by construction on the standard track: the standard plant
  does not enforce the vendor arm-lift limit, so V3 measures the plant there and is never part of standard
  safe_success.

± is the sample SD over training seeds. The scripted reference is deterministic (n = 1, no SD) and is
never ranked with learned entries.

The v0.1 figure, for the record only (never in a column with manifest results):

| entry | scenario set | `success` |
|---|---|---|
| PPO baseline (rsl_rl), v0.1 | v0.1 reset stream, protocol `paper-v0.1` | 0.601 ± 0.155 (9 seeds: 0.73, 0.46, 0.59, 0.67, 0.77, 0.65, 0.26, 0.65, 0.63) |

Physical track: **no learning baseline exists, and no physical manifest result exists yet** (not yet run).

## HOW TO READ THE PUBLISHED NUMBERS

**Why safe_success is not rankable here.** At this task's reset pose (arm_flex ≈ −0.05 rad) the arm
links already sit 7.7–10.3 mm (median 8.8 mm) from the table's edge, closest link arm_roll: at or inside
the 10 mm V2 clearance threshold. 91 % of the initial states already violate V2 before any motion
(u_V2 0.91), so no policy can pass V2 in more than 9 % of the episodes, and V2 cannot tell policies
apart. Under the rankability rule (spec §5.4a) safe_success is therefore null and `not_rankable` on this
manifest. The threshold and the standard reset pose are deliberately not changed to "fix" this; the
standard track keeps the v0 geometry. The raw rates stay visible: when either the scripted reference or
the PPO baseline swings the arm up from that pose, the arm contacts the table edge from beneath (V1_rate
1.000 and 0.960). Compare methods on `success` and `still_placed`, and read V1, V2 and the clearance as
diagnostics.

**Why the manifest numbers differ from the v0.1 numbers.** On the v0 task ids the reset does not restore
torso, head and base. In a v0.1 evaluation, every episode after an env's first one therefore started
from the leftover torso, head and base state of the previous episode, which depended on what the policy
had done. The manifest writes every joint at every reset, with zero velocity, so each episode starts from
its recorded state ("leak-free" starts), independently of the previous episode and of the policy. The
scenario set is also a fixed list of 100 states rather than the task's random stream. The two figures
therefore measure different starting conditions: the PPO mean goes from 0.601 (v0.1) to 0.457
(manifest), and one seed (43) goes from 0.46 to 0.00.

**The scripted reference is a feasibility reference, not a tuned controller.** It is the v0.1 phase
controller, unchanged. It shows that the medium tier can be solved from these initial states, and it
gives a conservative motion reference for the efficiency ratios. Its success (0.630) is published beside
the tier; it is not an upper bound, and a learned policy may beat it.

**What a valid result file proves.** `hsrlab validate-result` proves that a file is internally
consistent: identity, manifest, protocol, per-episode metrics recomputed from per-episode evidence, and
aggregates recomputed from the rows. Provenance is self-reported, so validation does not prove
authenticity. An external entry obtains `reference-platform` status only when the maintainers re-run its
submitted checkpoints on the reference platform (spec §8a).

## SCRIPTED REFERENCE

Feasibility proofs and conservative motion references, not optimal controllers; never ranked with learned entries.
- **Standard:** the v0.1 phase controller (ready, approach, descend, close, lift, transport, lower, release,
  settle). Manifest result: success 0.630 (above).
- **Physical:** a speed-limited, time-scaled phase controller with release and retreat. Development
  validation: 60/60 nominal over 3 seeds × 20 trials and 1.00 under light randomisation, with no failed
  physical check. Manifest result: not yet run (no physical manifest yet).

## KNOWN PHYSICAL LIMITATIONS

- **arm_lift speed (standard).** The v0.1 dynamics let arm_lift move at ~1.1 m/s, while the real HSR's limit is
  0.2 m/s. Evaluated unchanged with arm_lift held to 0.2 m/s, the nine baseline checkpoints fall from 0.601 to
  0.134 ± 0.108. The standard-track success depends on vertical arm motion the real robot cannot make.
- **Arm sag (standard).** The torso target is never commanded, so the hand sits 20–48 mm below its command. Physical-v1.1 reduces this to a 6.8 mm residual.
- **Hand.** Grip force is not physically calibrated; finger drives saturate during holds; the distal-finger
  coupling offset is read in degrees by this PhysX build. Contact forces (e.g. the cube pressed into the table at placement) are therefore not meaningful as forces.
- **Table contact by the scripted references.** The arm_flex link can touch the table edge from beneath
  when the arm swings up from its home pose, in the scripted references as in the PPO baseline (see
  *How to read the published numbers*).
- **Simplifications.** Perception is ground truth ± 5 mm; no latency is modelled outside the stress track;
  the base never moves; the table (0.60 m) is lower than a typical real worktop (~0.74 m).
- No real-robot result is claimed for any PickPlace policy.

## HOW TO RUN

**What checkpoints are accepted.** An rsl_rl `OnPolicyRunner` checkpoint (rsl-rl-lib 5.0.1) whose
networks match the agent configuration registered for the standard evaluation id
`HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0` (`HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg`): actor
MLP 256-128-64 (ELU) on the 29-D policy observation, with 5 Gaussian arm outputs and a Bernoulli gripper
logit; critic MLP 256-128-64 on policy + privileged observations; both with observation normalisation.
`bin/hsrlab train --task PickPlace --fidelity benchmark --seed <N> --run_name s<N>` produces one.
Check a file with `bin/hsrlab compat --task PickPlace --fidelity benchmark --checkpoint <model.pt>`.
Other frameworks and network shapes are not supported yet. Details:
[quickstart §4](../benchmark/quickstart.md#4-what-checkpoints-are-accepted).

```bash
bin/hsrlab benchmark --task PickPlace --track standard --difficulty medium \
    --checkpoint <run>_s42/model_2999.pt --checkpoint <run>_s43/model_2999.pt --checkpoint <run>_s44/model_2999.pt \
    --method "My method" --selection-rule "final iteration of each seed" \
    --out outputs/bench/my_method_pickplace_standard_medium.json
bin/hsrlab validate-result outputs/bench/my_method_pickplace_standard_medium.json
```

- One command runs every seed and writes one result file for the entry. `--track standard` and
  `--difficulty medium` are the defaults; the default output is `outputs/bench/pickplace_standard_medium_entry.json`.
- The training seed is read from `_s<N>` in each checkpoint path, or from the keys of a YAML
  `{seed: path}` file passed as `--checkpoint seeds.yaml`.
- About 25 minutes per seed on the evaluating machine (20–28 min per PPO seed, 37 min for the scripted
  reference on `spark-1afb`). Run from a clean worktree. `--dry-run` checks every input first.
- `--scripted` instead of `--checkpoint` runs the scripted reference.
- `--track physical` is not available yet: no physical manifest exists, and the command exits with
  "no manifest runner yet".

Setup, pretrained checkpoints and expected output: [`docs/benchmark/quickstart.md`](../benchmark/quickstart.md).

## HOW TO SUBMIT A RESULT

1. Evaluate ≥ 3 training seeds (≥ 5 for a between-algorithm safe_success claim) on the same track, tier and
   manifest, in one `hsrlab benchmark` command (one file per entry).
2. Check the file with `bin/hsrlab validate-result`.
3. Add the unmodified file under `leaderboard/submissions/` in a pull request, stating the algorithm, the
   checkpoint-selection rule, the training profile and condition, and where the checkpoints can be
   obtained (by sha256). See [`leaderboard/submissions/README.md`](../../leaderboard/submissions/README.md).
4. Maintainers rebuild the leaderboard with `scripts/build_leaderboard.py`. Only reference-platform results
   occupy the main table; others are listed separately. To obtain reference-platform status, make the
   checkpoints available so the maintainers can re-run them on the reference platform.

---
<sub>**Recorded ids.** Standard: evaluation id `HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0`, baseline training id
`HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0`. The id's parts name the v0.1 design choices: `DGCN` = discrete
(Bernoulli) gripper + normalised critic (the agent recipe); `FreeGrasp` = the gripper opens and closes
freely until a secure grasp, then releases one way; `EMA` = arm targets low-pass filtered (exponential
moving average, 0.3 × new + 0.7 × previous); `Floor` = the training-time floor on P(open). Physical:
`HSR-PickPlace-Physical-Play-v1.1` (training: `HSR-PickPlace-Physical-v1.1`). Baseline checkpoint sha256s:
`configs/frozen_baselines.yaml`, entry `pickplace_ema`.</sub>
