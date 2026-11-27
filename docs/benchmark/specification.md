# HSRLab Benchmark Specification — 0.2.0-dev (DRAFT 3.3)

HSRLab is a reproducible simulation benchmark for learning-based control on the Toyota HSR. It evaluates
task success, safety, efficiency, robustness and physical-model validity under versioned robot
assumptions.

**Design rules**
- Every result is a **metric vector**. There is no weighted or composite score, and none of the pairs
  listed in §10 is ever aggregated.
- **The v0.1 release (tag `v0.1`) is unchanged.** Its task ids, success definitions, protocol
  (`paper-v0.1`) and published numbers stay as they are.
- A result produced under this specification never replaces a v0.1 number and never shares a table
  column with one.

## 1. Tracks

| track | robot profile | families | purpose | learning baselines |
|---|---|---|---|---|
| **standard** | `benchmark-v0`: the frozen v0.1 dynamics | Reach, Grasp, PickPlace, Navigation | algorithm comparison, exact reproducibility | the v0.1 PPO checkpoints |
| **physical** | `physical-v1.1`: the vendor arm speed limits; torso commanded at 0.5 × arm-lift; for PickPlace, a finger-pad release gate and no arm freeze after release | Reach, Grasp, PickPlace | development toward physically credible HSR behaviour | **none exist; none are invented** |
| **stress** | physical + **exactly one** standard perturbation | Reach, Grasp, PickPlace | robustness, one factor at a time | none yet |

- **MobilePickPlace** is experimental and abstract-base only. It is on no track and no leaderboard.
- **Navigation** has a standard track only, because its base is abstract.

**Known physical gaps.** Every physical and stress result lists these in `known_gaps`:
1. Grip force is not physically calibrated.
2. The hand's distal-finger coupling offset is read in degrees by this PhysX build.
3. Finger drives saturate during holds.
4. The mobile base is abstract.

**Reserved, not built:**
- the `observation_modality` field: `state` now, `vision` later;
- a MobilePickPlace physical track, once a validated wheel and turntable base profile exists;
- a held-out scenario set (§5.5).

## 2. Public names

| shown by | content |
|---|---|
| `hsrlab list` | the public families and their tracks only |
| `hsrlab list --all` | every registered id, including internal research variants and the physical-v1.1 ids |

- Results and leaderboards use family names. The gym id is recorded and validated, but it is not a
  public identifier.

## 3. Result identity

```
key     = (benchmark_version, track, task_id, scenario_manifest{id, sha256},
           protocol, gripper_decision, perturbation{dimension, level, params} | null,
           observation_noise: off | kept, observation_modality: state)
derived = task_family, difficulty, robot_profile   (validated against the key)
entry   = entry_type, policy_type,
          checkpoint_sha256 | controller{name, source_sha256},
          n_seeds, checkpoint_selection_rule, training_condition: nominal | trained-with-perturbation,
          safety_thresholds_sha256
```

**Protocol.** Manifest results use protocol `bench-0.2.0-dev`. The protocol fixes:
- `num_envs` = 16, and the manifest-index scheduler of §5.3;
- the gripper rule: **sampled** if the policy's gripper head is a Bernoulli distribution, as in the
  v0.1 PickPlace baselines; **deterministic** otherwise. The mode is recorded, and modes are never
  mixed in one entry;
- corruption off, except under POSE-NOISE;
- curricula frozen;
- no release-start curriculum.

`paper-v0.1` remains the protocol of the v0.1 results. It is identified as
`scenario_manifest: stream:paper-v0.1`.

**Versioning.**
- Task ids follow the v0.1 bump rule: an id `HSR-<Task>-v<N>` gets a new N whenever its observations,
  actions, success criterion, termination conditions, reset distribution, task-relevant robot physics or
  evaluation distribution change; learner-side changes (rewards, training hyper-parameters, network
  architecture) never bump it. A scenario manifest is an evaluation set applied by the benchmark runner. It is **not**
  part of an id's definition, and difficulty never changes an id.
- `benchmark_version` follows semver over:
  - track definitions;
  - metric definitions;
  - thresholds;
  - the manifests within an identity;
  - the result schema.
- **Major** bumps for any change to an existing metric, threshold, safe_success composition or
  manifest. **Minor** bumps for additions. **Patch** bumps when no recorded value can change.
- Comparability requires equal `major.minor`, equal manifest sha and equal thresholds sha.

## 4. Difficulty tiers

A tier changes the **scenario distribution only**. It never changes the reward, success, termination
or the task id.

**Admission is a feasibility test.**
- A **non-nominal** tier (easy, hard) is *admitted* for one (track, family) pair only when the scripted
  reference reaches **success ≥ 0.80** on its manifest, on the reference platform.
- The **medium** tier is the id's own v0.1 distribution. It is admitted by definition, and its
  scripted-reference success is published beside it.
- The scripted reference's safe_success is **reported, not required**. The scripted references
  themselves make table contact (arm↔table edge on swing-up), so requiring it would test the scripted
  reference's motion quality, not the tier's feasibility.
  - *Amendment (draft 3)*, made before any manifest result existed. It replaces an earlier draft's
    "safe_success ≥ 0.80" condition.

Further conditions:
- the scripted reference must be monotone across tiers (easy ≥ medium ≥ hard);
- the manifest sha is frozen before the admission run;
- a failing tier is never fixed by redrawing its manifest;
- unadmitted tiers are *proposed* and appear on no leaderboard.

**PickPlace.**
- Object and target lie in the validated pick box: x ∈ [0.45, 0.54] m, y ∈ [0.028, 0.128] m (env
  frame), resting at z = 0.625 m.
- d is the object-to-target distance.
- The easy and hard bands are drawn by joint rejection sampling over (object, target), so the object
  marginal is non-uniform.

| tier | object yaw | transport distance d | status |
|---|---|---|---|
| medium | U(−3.14, 3.14) | d ≥ 0.07 m, with the task's 64-candidate farthest fallback | = the v0.1 nominal distribution |
| easy | \|yaw mod π/2\| ≤ π/12 (face-square within 15°) | 0.07 ≤ d ≤ 0.085 m | proposed |
| hard | U(−3.14, 3.14) | d ≥ 0.10 m (maximum ≈ 0.135, near the box diagonal) | proposed |

**Reach** (goal box x [0.285, 0.562], y [0.01, 0.158], z [0.394, 1.087]; orientation not scored):

| tier | goal | status |
|---|---|---|
| easy | central 50 % of each axis | proposed |
| medium | the full box | = v0.1 |
| hard | at least one axis in its outer 15 % | proposed |

**Grasp** (spawn around (0.45, 0.08)):

| tier | spawn | status |
|---|---|---|
| easy | x ± 0.05, y ± 0.06, \|yaw mod π/2\| ≤ π/12 | proposed |
| medium | x ± 0.10, y ± 0.12, yaw U(−3.14, 3.14) | = v0.1 |
| hard | outer ring \|Δx\| > 0.07 or \|Δy\| > 0.08 | proposed |

On the physical track, the Grasp scripted reference passed its validation gate at 50/60 pooled (one
seed at 0.75). Its manifest result is published beside the tier.

**Navigation.**
- medium = v0.1 (3 obstacles).
- easy and hard keep exactly 3 obstacles and vary the layout:
  - easy: obstacles at least 1.2 m from the start-to-goal segment;
  - hard: goal 2.5–3.0 m away, with at least one obstacle within 0.5 m of the segment.
- Both are proposed. A different obstacle count would need a new task id.

## 5. Scenario manifests (`benchmark_sets/`)

### 5.1 File
A manifest file holds `manifest_id`, `family`, `tier`, `set` (public | heldout), `generator`
{script, commit, eval-id fingerprint}, `definition` (text) and `episodes[]`.

Each episode holds:
- `index`;
- `joint_pos` {every joint: value};
- `object_pose` {pos_env, quat_xyzw};
- `target_pos_env` (PickPlace), `goal_pos_base` (Reach), or `goal_env`, `base_pose`, `obstacles[]`
  (Navigation);
- `object_params` {size, mass, static_friction, dynamic_friction}. These are assertions checked against
  the cfg, never written.

Values are float32 values stored as float64 decimal. The **sha256** is taken over
`json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.

### 5.2 Medium definition
`<family>_medium_100` is built from the family's standard eval id, with these settings:
- exactly `scripts/evaluate.py`'s env-cfg mutations;
- `env_cfg.seed` = 1000 and `num_envs` = 16;
- stepping by a hold policy (action = reset pose, gripper open), for which only `time_out` fires.

It takes the first 100 resets in (reset call, env ascending) order, read from sim data at the end of
`_reset_idx`. The capture asserts that every reset call contains all 16 envs, so manifest index k is
(call ⌊k/16⌋, env k mod 16).

On v0 ids the reset leaves torso, head and base at the previous episode's values. Because the manifest
writes every joint, its initial states are leak-free and policy-independent. That is a property of the
manifest identity, not of the id.

### 5.2a Per-track manifests
- A manifest is keyed by (track reset definition, family, tier, size).
- The physical track uses its own `<family>_physical_<tier>_100`, captured from the physical eval id by
  the same procedure.

### 5.3 Injection and collection
**Injection.** The runner wraps `ManagerBasedRLEnv._reset_idx`. It calls the original first, so all
events and manager resets run unchanged and consume the same RNG. Then, for the reset env ids and
before any observation is computed, it writes:
- every joint position from the manifest, with velocity 0;
- joint position targets equal to those positions, and velocity targets 0;
- the object root pose and zero velocity;
- the task command;
- the arm action filter's previous value, set to the injected arm joints (the arm action term is an
  exponential moving average, EMA, of the policy's joint targets, so it carries state across steps);
- on physical-v1.1, torso = 0.5 × arm-lift.

It asserts that the success tracker will re-initialise (`need_init`), and that no release-start state is
set. With no manifest attached, it does nothing.

**Collection.**
- Envs receive manifest indices in reset order, and the runner records exactly one row per index.
- Collection stops when every index has completed. Filler episodes are discarded.
- The sampled gripper's generator is run-seeded, so per-episode gripper draws are reproducible only
  with this scheduler.

### 5.4 Validity (required before a manifest is used)
1. Installing the runner leaves v0.1 unchanged: the *maintainer gates* below pass with the runner
   installed.
2. Every injected reset reproduces its manifest entry to 1e-6 (m, rad, quaternion component), read back
   after `_reset_idx` **from the physics engine's views** (not from the buffers the write just filled,
   which would make the check tautological).
3. **Null-injection test (machinery).**
   - Inject a manifest captured from the stream into a stream run of the same checkpoint, writing the
     stream's **own captured joint velocities** instead of 0 (a test-only switch; benchmark runs never
     use it). This makes the injection a true no-op, so the test isolates ordering, RNG, scheduler and
     tracker effects.
   - It must reproduce the stream's rows bitwise wherever its reset is covered: every env's first
     episode, and all rows of runs without early termination.
   - This is run on the reference platform before publication; until then, on the evaluating
     platform, with that stated.
   - *Amendment 3.1 (2026-11-05, before any scripted-reference or baseline run on a manifest).* Draft 3 required this test with
     velocity 0, which is not a no-op: v0 resets leave base, torso, head and wheel joints moving
     (~1e-5 rad/s at the construction reset, up to 1.1 rad/s later), so zeroing them perturbs the
     stream and its chaotic rollout. Measured on the development machine (secondary host `spark-1afb`)
     with the seed-42 checkpoint, 16 first
     episodes: velocity-0 injection 0/16 bitwise rows; the same run with only the velocity write
     disabled 16/16. The only data seen before this amendment were those 16 diagnostic episodes.
     Benchmark injection keeps velocity 0 (§5.3), which is the leak-free intent.
3a. **Leak check.** At every injected reset, read back after `_reset_idx` from the physics engine's
   views: every joint velocity is exactly 0 and, for a family with a manipulated object, the object velocity is exactly 0 (in addition to item 2). Residual solver state
   (contact caches, warm starts) is not observable and is not claimed to be reset.
4. With the safety recorder enabled, per-episode success and every per-episode outcome flag the task family
   declares (for PickPlace, still_placed) are bitwise unchanged.

> **Maintainer gates** (regression checks the maintainers run whenever the runner changes; submitters do
> not run them): (a) the configuration fingerprint of every v0.1 (`-v0`) task id is unchanged, i.e. all
> 174 ids recorded in `configs/v01_task_fingerprints.json` match; (b) the recorded v0.1 reference evaluations
> (240) reproduce `EXACT`.

### 5.4a Scenario floor (per manifest)
Every manifest carries a **scenario floor**: the V1 and V2 episode rates of the **hold policy** (action =
the injected reset pose, gripper open; it commands no motion) run on the whole manifest with injection
and the safety recorder on, plus the fraction of entries whose initial state (first physics step) already
has a non-finger link inside the V2 clearance or in V1 contact. It is published beside every
safe_success on that manifest. It answers: how much of a violation rate does the scenario itself cause?
**Rankability rule (per manifest and track).** For every component V_k in the track's safe_success
(V1, V2, and V3 where it applies):
- u_k, the **unavoidable rate**, is the fraction of manifest entries whose injected initial state already
  violates V_k. It is measured at the first physics step after injection, under the hold action. For V1,
  it counts an event active at that step. No policy can avoid these violations, so every entry's pass
  rate on V_k is at most 1 − u_k.
- h_k is the hold policy's episode rate. It is descriptive and is not used by the rule.
- V_k is **structurally non-discriminative** on the manifest when u_k > 0.20. At that point the scenario
  alone caps V_k's pass rate below 0.80, which is the feasibility level used to admit a tier (§4).
- If any component is non-discriminative:
  - safe_success is null;
  - `safe_success_status = not_rankable`;
  - `non_discriminative_components` lists each such component with its u_k;
  - safe_success appears in no ranking column.
- In every case, the following stay reported and visible:
  - every component's raw rates (all episodes, successful episodes, before/after success);
  - the per-episode flags;
  - clearance and contact metrics;
  - the floor.
- Otherwise `safe_success_status = evaluated`, and the floor is shown beside it.
- The rule depends only on the manifest and the track's thresholds. It is computed once, from the
  hold/initial-state run when the manifest is admitted, and frozen in the manifest's floor record. It is
  never computed from an entry's outcomes.
- A non-discriminative component is never "fixed" by changing its threshold or by moving a frozen track's
  reset pose. The standard track keeps the v0 geometry by design.
- *Amendment 3.3 (2026-11-06, maintainers' decision).*
  - It replaces amendment 3.2's ≥ 95 % rule.
  - It was formalised after the PickPlace medium floor had been measured (u_V2 = 0.91, h_V2 = 0.94,
    u_V1 = 0, h_V1 = 0) and the references had been run.
  - Neither the 10 mm V2 threshold nor the standard reset pose was changed.
  - Under it, PickPlace / standard / medium is `not_rankable`, with V2 non-discriminative.

### 5.5 Held-out set (reserved)
- The same generator at an undisclosed seed, at least as large as the public set.
- Its sha256 is committed before any submission.
- Maintainers evaluate it and report it beside the public number, together with the gap.
- Submissions declare their checkpoint-selection rule. Selection on the public manifest is disclosed.

## 6. Metrics

### 6.1 Task completion (per family, unchanged)

| metric | definition |
|---|---|
| `success` | the family's v0.1 success. Primary metric |
| `still_placed` | PickPlace only, mandatory, quoted with success: success ∧ the object is within the placement tolerance at the last step |
| `final_position_error_m` | Reach |
| `held_at_end` | Grasp: the object is held above the lift height at the last step |
| `completion_time_s` | the step of success divided by the control rate; null on failure |

Completion time is summarised as a success-versus-time curve, or as a median with failures censored
at the episode length. It is never a plain mean. Across seeds, report the median of the per-seed censored
medians (a per-seed median that falls on a censored value is a lower bound, shown as `≥`), with the
per-seed list; never a mean over only the seeds whose median is uncensored.

### 6.2 safe_success
`safe_success = success ∧ ¬V1 ∧ ¬V2 [∧ ¬V3 on physical and stress]`.
- Violations are evaluated over the **whole episode**, from the first step after reset to termination
  or time-out. They are never truncated at success.
- Each result reports, per violation type:
  - the episode rate over all episodes and over successful episodes;
  - the split before versus after the success step.
- Every result lists its `safe_success_components`.

| violation | condition |
|---|---|
| **V1 undesired table contact** | On a palm, wrist, arm or finger link, the table contact force is > 0.5 N on ≥ 2 consecutive physics steps, or > 10 N on any physics step. Events less than 3 control steps apart are merged. The table force is \|net − object-filtered\| per body, because PhysX cannot filter against the static table. Every physics substep is recorded. **Not a violation:** object↔table support at any time. Finger↔table contact is also not a violation while (i) the hand is aligned over the object for a grasp, with the pad midpoint within 0.035 m of the object in XY, or (ii) the object is within 0.03 m of the target in XY during placement. A centred top-down grasp of the 5 cm cube puts the fingertips at the table in this model. |
| **V2 unsafe clearance** | A non-finger link (palm, wrist, arm) comes closer than **0.010 m** to the table slab. This is the signed distance of its collision geometry to the slab box (negative = the collider overlaps the slab), computed on the collider surfaces (not vertices only) at a sampling resolution of ≤ 2 mm, declared in the result as `clearance_resolution_m`. *Amendment 3.2:* the slice's first implementation used collider vertices only, which overstates clearance where a slab edge meets a link face; corrected before publication, with the scripted reference, the baseline and the scenario floor re-run; the threshold is unchanged. Basis: the 6.8 mm measured residual arm-lift sag under gravity on physical-v1.1, plus a tracking margin. On the standard track (sag 20–48 mm) it is a geometric margin only. Sampled at every physics step where implemented, otherwise per control step, as declared in the result. |
| **V3 vendor speed limit** | An arm joint's displacement-based speed (Δq per control step divided by control_dt) exceeds 1.10 × its vendor limit on ≥ 3 consecutive control steps, or for > 50 ms in total. **In safe_success on physical and stress only.** On standard it is reported as `vendor_limit_exceedance`, together with `vendor_limit_success` = success ∧ ¬V3: the standard plant does not enforce the vendor arm-lift limit (1.12 against 0.2 m/s), so V3 there would measure the plant, not the policy. The 1.10 ratio is **provisional** until the scripted references' finite-difference speed distribution is measured. |

**Applicability.**

| family | safe_success |
|---|---|
| Reach | standard: no table, so not reported (it equals success); physical: success ∧ ¬V3 |
| Navigation | success ∧ ¬collided |
| MobilePickPlace | none |

**Reported, not scored:**
- finger↔object, grip and object↔table forces (forces are not calibrated);
- `contact_impulse` (unverified);
- clearance bands;
- retreat after release (no v0.1 task requires it).

Thresholds live in `configs/benchmark/safety_thresholds.yaml`. Its header carries the derivations. They
come from geometry and task tolerances, and from scripted-reference measurements only. Learned-policy
outcomes never revise V1–V3 within a `benchmark_version`.

### 6.3 Motion efficiency (descriptive, never weighted)
Each metric is summarised two ways:
- over successful episodes, with n_success stated, in the window up to the success step;
- over the full episode.

Between-policy comparisons use only manifest episodes that every compared policy solved, expressed as
ratios to the scripted reference per episode.

| metric | definition |
|---|---|
| `total_joint_travel_rad` | Σ\|Δq\| over arm_flex, arm_roll, wrist_flex and wrist_roll |
| `arm_joint_travel_rad` | Σ\|Δq\| over arm_flex and arm_roll |
| `wrist_joint_travel_rad` | Σ\|Δq\| over wrist_flex and wrist_roll |
| `arm_lift_travel_m` | Σ\|Δq\|, kept separate because it is in metres |
| `end_effector_path_length_m` | the hand's path length |
| `command_variation_rad` / `_m` | Σ\|Δ(commanded joint target)\|; defined for learned and scripted controllers alike |
| `direction_reversal_count` | Δq sign changes with \|Δq\| > 1e-3 per step, after a 3-step dead-band |
| `time_near_joint_limits_s` | time within 0.02 rad / 0.002 m of a limit |
| `post_success_motion_rad` / `_m` | travel after success. Descriptive; in PickPlace it includes legitimate release |
| `min_robot_table_clearance_m` | over the monitored links |
| `time_below_clearance_threshold_s` | time below the clearance threshold |
| `unintended_table_contact_count` / `_duration_s` | V1 events |

### 6.4 Statistics
- **Unit of analysis: the training seed.**
- **Per seed:** the rate over the manifest, with a Wilson 95 % interval labelled *within-instance*.
- **Across seeds:** mean ± sample SD (n−1), n, every per-seed value, and a 95 % t interval.
- Pooled-episode intervals are never presented as algorithm uncertainty.
- **Same checkpoint under two conditions** (stress vs nominal; success vs safe_success): paired
  per-seed differences, plus the count of seeds moving in the stated direction.
- **Independent algorithms:** a Welch interval, with the minimum detectable difference stated.
- **Zero events:** report the count and the 95 % upper bound (3.7 % at 100 episodes).
- Results are conditional on the manifest.
- At least 3 seeds per entry, and at least 5 for a between-algorithm safe_success claim.
- A deterministic scripted reference has n = 1 and no SD.

## 7. Stress track (one factor at a time)

Kinds of result:
- `eval-only`: the same checkpoint and the same manifest. This is the paired design.
- `trained-with-perturbation`: a separately trained arm, paired by training seed.

The two kinds are never mixed.

| dimension | levels | model |
|---|---|---|
| POSE-NOISE | nominal (the task's own ±5 mm), 20 mm, 40 mm | uniform per step on the object-derived policy observations; noise kept at evaluation |
| LATENCY | 0 (no module), 1 step (16.7 ms), 2 steps (33.3 ms) at 60 Hz | arm action term only |
| MASS | object mass × U(0.75, 1.25) per episode | |
| FRICTION | object static/dynamic friction U(0.9, 1.5), 64 buckets | |
| GAINS | arm stiffness and damping × U(0.8, 1.2) per episode | |

**Reporting.**
- Each level is reported separately, with its delta, CI and n.
- A level whose CI includes 0 is reported as **unresolved**, and is never pooled into a range with
  resolved levels.
- "No effect" requires a pre-declared equivalence margin.
- Single-factor deltas carry the interaction caveat: factors combined can cost more than their sum in
  isolation.
- There is no robustness score.
- The v0.1 sensitivity results came from trained-with-perturbation ids. They stay v0.1
  results.

## 8. Scripted references and learning baselines

**Scripted reference.**
- Proves feasibility, and provides a physically conservative motion reference. It is not optimal.
- Published in the same schema, with `entry_type: scripted-reference` and the controller's name and
  source sha256.
- It is never ranked in one column with learned entries.

| track | PickPlace | Reach | Grasp |
|---|---|---|---|
| standard | the v0.1 phase controller | inverse kinematics | the phase controller |
| physical | the speed-limited, time-scaled phase controller with release and retreat | speed-limited reference | speed-limited reference |

**Learning baseline.**
- PPO (rsl_rl) with the v0.1 canonical checkpoints (sha256 in `configs/frozen_baselines.yaml`).
- Never described as state of the art.
- Re-evaluated on a manifest, it is `entry_type: baseline`, `result_class: experimental-v0.2-dev`.

## 8a. Entries and submission
- **One result file per entry.** An entry is one method, with all its seeds evaluated on one identity.
  `n_seeds` is at least 3, and per-seed results are inside the file.
- **To submit:** open a pull request adding the validated file to `leaderboard/submissions/`.
- **What validation proves.** `validate-result` proves a file is internally consistent (identity, manifest,
  protocol, per-row metrics recomputed from per-row evidence, aggregates recomputed). Provenance is
  self-reported, so it does not prove authenticity.
- **Reference-platform status for external entries.** A self-run entry is `unverified-platform` (or
  `verified-secondary-platform`). It becomes `reference-platform` only when maintainers re-run the
  submitted checkpoint(s) on the reference platform; the submission must then make the checkpoints
  available. Re-run results replace the self-run file's platform block, not its identity.
- The stress-track CLI (choosing a dimension and level) is specified with the stress slice.

## 9. Classification and platform

| field | values |
|---|---|
| `result_class` | `experimental-v0.2-dev` for every result under this specification. The v0.1 classes (`canonical`, `ablation`, `historical`, `physical-fidelity-only`, `abstract-only`) are read from the frozen record and never assigned by tooling |
| `entry_type` | `baseline` (sha256 in the frozen registry), `scripted-reference`, `user-submission` |
| `platform_status` | `reference-platform` (every platform check matches `reference_platform.yaml` `reference`); `verified-secondary-platform` (the host is listed under `secondary`, and a `cross_checks` record exists for this track, task and manifest); `unverified-platform` (otherwise; reported, never rejected) |
| `transfer` | whether the training profile differs from the evaluation profile |
| `caveats[]` | free list |

- A leaderboard column holds only reference-platform results.
- Other platform statuses are listed separately and never pooled.
- Cross-platform tolerances for safe_success, V1–V3 and efficiency are **to be defined** before any
  secondary platform is verified.

## 10. Never aggregated

1. success with safe_success, with still_placed, or with any violation rate;
2. results from different tracks, profiles, gripper decisions, benchmark versions, manifests, or public
   and held-out sets;
3. robustness deltas across dimensions or levels, or across result kinds;
4. efficiency metrics into a score; radians with metres; success-window with full-episode values;
5. standard-track V3 into standard safe_success;
6. scripted references with learned entries;
7. episodes pooled across seeds as algorithm uncertainty.
