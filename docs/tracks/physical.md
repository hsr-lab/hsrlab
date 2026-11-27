# Track card: physical

**Benchmark version:** 0.2.0-dev (draft). Normative text: [`docs/benchmark/specification.md`](../benchmark/specification.md).
Safety thresholds: [`configs/benchmark/safety_thresholds.yaml`](../../configs/benchmark/safety_thresholds.yaml) (provisional).

## What the track means

The physical track is for developing policies toward **physically credible HSR behaviour** in
simulation: the arm is held to the vendor's speed limits and the torso follows the arm as on the real
robot. It is a development track. A good physical-track result is evidence that a policy does not rely
on the known errors of the v0.1 dynamics; it is **not** evidence of real-robot performance, and no
real-robot result is claimed.

Families: **Reach, Grasp, PickPlace**. Navigation has no physical track because its base is abstract.

## Robot profile and assumptions

Profile `physical-v1.1`: the same HSR-B model as the standard track, with only these evidence-backed changes.

**Names.** Track `physical` = robot profile `physical-v1.1` (evaluation ids `HSR-<Family>-Physical-Play-v1.1`).
The standard track it is compared with is track `standard` = CLI `--fidelity benchmark` / `--robot benchmark`
= profile `benchmark-v0`. Note that `hsrlab train/play/evaluate --fidelity physical` currently selects the
predecessor profile `physical-v1` (ids `HSR-<Family>-Physical[-Play]-v1`), not `physical-v1.1`.

| item | standard (`benchmark-v0`) | physical (`physical-v1.1`) |
|---|---|---|
| arm_lift speed limit | effectively none (~1.1 m/s measured) | 0.2 m/s (vendor) |
| arm_flex / arm_roll / wrist_flex / wrist_roll | asset values | 1.2 / 2.0 / 1.5 / 1.5 rad/s (vendor), enforced |
| torso | target never commanded; hand sags 20–48 mm | commanded at 0.5 × arm_lift, as the real coupling; residual sag 6.8 mm under gravity |
| torso speed limit | 5.73 in the asset (a unit-conversion error; effectively none) | 0.1 m/s (vendor) |

For PickPlace, the action path also differs from the standard task in two deliberate ways:
1. **Release gate.** After a grasp, an open command releases the hand for the rest of the episode.
   On the physical track, "grasped" is judged from the finger-pad positions (encoder-derivable),
   not from simulator contact sensors.
2. **No arm freeze after release.** The arm may move after release, so a controller can retreat.

Unchanged from standard: observations (29-D for PickPlace), action widths, rewards, success
criteria, episode lengths and reset distributions, except that the physical tasks also restore torso,
head and base at every reset (under a scenario manifest every joint is written anyway). The base stays
fixed (held like a braked robot).

## What is compared

Policies trained or evaluated on `physical-v1.1`, under protocol `bench-0.2.0-dev`, on the family's
**physical** scenario manifest (`<family>_physical_<tier>_100`, captured from the physical evaluation id;
manifests are per track, spec §5.2a). A checkpoint trained on `benchmark-v0` and evaluated here is a **transfer** result
(`transfer: true`) and is labelled as such. Physical-track numbers are never placed in a column with
standard-track numbers.

## Metrics

The same metric set as the standard track (task completion, safe success, motion efficiency; see the
[standard card](standard.md)), with one difference: **the vendor speed limit (V3) is part of safe_success here.**

| family | safe_success on this track |
|---|---|
| Grasp, PickPlace | success ∧ ¬V1 (undesired table contact) ∧ ¬V2 (non-finger link within 0.010 m of the table) ∧ ¬V3 (arm joint above 1.10 × its vendor limit for ≥ 3 control steps or > 50 ms in total) |
| Reach | success ∧ ¬V3 |

The 1.10 ratio in V3 is provisional until the speed distribution of the scripted references is measured.
The 0.010 m clearance in V2 is set by the 6.8 mm residual arm sag on this profile plus a tracking margin.
Forces between fingers, object and table are reported but never scored: grip force is not calibrated.

Every physical result lists these `known_gaps`:
1. Grip force is not physically calibrated.
2. The hand's distal-finger coupling offset is read in degrees by this PhysX build.
3. Finger drives saturate during holds.
4. The mobile base is abstract.

## Results that exist

**Scripted references only. There are no learning baselines on this track, and none are invented.**
No PPO policy has been trained on `physical-v1.1`.

Scripted-reference validation runs (task validator, 3 seeds × 20 trials, nominal; these are
development checks, **not manifest results**):

| family | scripted reference | nominal success | light randomisation |
|---|---|---|---|
| PickPlace | speed-limited, time-scaled phase controller with release and retreat | 60/60 (about 11.3 s to success in a development run) | 1.00 |
| Reach | speed-limited reference | 60/60 | 1.00 |
| Grasp | speed-limited reference | 50/60 (0.75 / 0.95 / 0.80 per seed) | 0.75 |

Every run had zero failed physical checks, and the median torso deviation from 0.5 × arm_lift was at most 4.0 mm.

**Tier admission** (spec §4). The **medium** tier is admitted by definition on this track for Reach,
Grasp and PickPlace, as on every track: it is the task's own distribution. Its scripted-reference result
is published beside it. A scripted-reference success below 0.80 on medium (the Grasp validation runs
above measured 50/60) is reported, not disqualifying. Easy and hard need the scripted reference to reach success ≥ 0.80 on
their frozen manifest on the reference platform; they are proposed. The scripted reference's
safe_success is reported, not required.

**No physical manifest yet.** The physical manifest runner is not implemented, so no
`<family>_physical_medium_100` manifest has been captured, and `hsrlab benchmark --track physical` exits
with "no manifest runner yet". Manifest results for the scripted references: not yet run.

## Known gaps

- The four listed `known_gaps` above.
- A preliminary contact audit of the scripted references (a few episodes per controller) found
  undesired table contact in every scripted reference: the fingertips reach the table in a centred
  top-down grasp of the 5 cm cube, and the arm_flex link can touch the table edge from beneath as the arm
  swings up from its home pose. The safe_success rules excuse the first case (see the spec) but not the
  second. This is why scripted-reference safe_success is reported but not required for admission.
- The real HSR's latency, perception error and base dynamics are not modelled here; latency and pose
  noise are available only on the [stress track](stress.md).
- v0.1 checkpoints are not physical-track baselines. They were trained on different dynamics, the
  compatibility checker currently reports them structurally incompatible with the physical PickPlace
  task (it has an extra zero-width torso-coupling action term), and the standard PickPlace policy relies
  on the post-release arm freeze that this track removes.

## What a submitter must provide

- One checkpoint per training seed, at least 3 seeds (at least 5 for a between-algorithm
  safe_success claim), each identified by sha256; or, for a scripted controller, its name and source sha256.
- The training profile (to set `transfer`), `training_condition: nominal`, and the checkpoint-selection rule.
- One unmodified result file per entry from the benchmark runner on a clean worktree, including
  `known_gaps` and `safe_success_components`.

Submissions on this track cannot be produced yet (no physical manifest). How to run and submit on the
standard track: [`docs/benchmark/quickstart.md`](../benchmark/quickstart.md).

---
<sub>**Recorded ids.** Profile `physical-v1.1`. Protocol `bench-0.2.0-dev`. Evaluation ids:
`HSR-Reach-Physical-Play-v1.1`, `HSR-Grasp-Physical-Play-v1.1`, `HSR-PickPlace-Physical-Play-v1.1`
(training ids without `-Play`).</sub>
