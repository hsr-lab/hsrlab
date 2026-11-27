# Track card: stress

**Benchmark version:** 0.2.0-dev (draft). Normative text: [`docs/benchmark/specification.md`](../benchmark/specification.md) §7.

## What the track means

The stress track measures **robustness, one factor at a time**. Each stress result is the physical
track plus **exactly one** standard perturbation at one declared level, compared with the same policy's
nominal physical-track result. It asks "how much does this one change cost this policy?", not "how
robust is this policy overall". There is no robustness score.

Families: **Reach, Grasp, PickPlace**. Reach has no object, so only LATENCY and GAINS apply to it.

## Robot profile and assumptions

**Names.** Track `stress` = robot profile `physical-v1.1` plus one perturbation. (Track `standard` =
CLI `--fidelity benchmark` / `--robot benchmark` = profile `benchmark-v0`. The CLI's `--fidelity stress`
for `train` applies perturbation modules to the `physical-v1` ids; it is not the stress-track runner.)

Profile `physical-v1.1` (see the [physical card](physical.md)) plus one perturbation from this table:

| dimension | levels | what changes |
|---|---|---|
| POSE-NOISE | nominal (the task's own ±5 mm), 20 mm, 40 mm | uniform noise, every step, on the object-derived policy observations; the noise is **kept** at evaluation |
| LATENCY | 0 (no delay module), 1 step (16.7 ms), 2 steps (33.3 ms) at 60 Hz | the arm command is delivered late; the gripper command is not delayed |
| MASS | object mass × U(0.75, 1.25), drawn per episode | |
| FRICTION | object static and dynamic friction U(0.9, 1.5), 64 buckets | |
| GAINS | arm stiffness and damping × U(0.8, 1.2), drawn per episode | gripper excluded |

Everything else is the physical track: the same (physical) manifest, metrics, safe_success components (V1, V2
and V3 for Grasp and PickPlace; V3 for Reach) and `known_gaps`. Observation noise is off except under
POSE-NOISE, where it is recorded as `observation_noise: kept`.

## What is compared

Two kinds of stress result exist, and they are **never mixed**:

| kind | design | pairing |
|---|---|---|
| `eval-only` | the same checkpoint, evaluated on the same manifest, nominal and perturbed | paired per checkpoint |
| `trained-with-perturbation` | a separately trained policy, with the perturbation present during training | paired with the nominal policy of the same training seed |

## Reporting rules

- Each level is reported separately, with its delta against nominal, a 95 % interval and n.
- The unit of analysis is the training seed. Deltas are paired per-seed differences, plus the count of
  seeds that move in the stated direction.
- A level whose interval includes 0 is reported as **unresolved**. It is never pooled into a range with
  resolved levels.
- "No effect" may be claimed only against an equivalence margin declared before the run.
- Every single-factor delta carries the interaction caveat: factors combined can cost more than the
  sum of their costs in isolation.
- Deltas are never aggregated across dimensions, levels or result kinds.

## Results that exist

**None yet (not yet run).** No stress result has been produced under this specification, and there
is no physical manifest yet for a stress result to be measured on (see the [physical card](physical.md)).
No scripted-reference or baseline stress result exists.

The v0.1 sensitivity results (for example PickPlace under latency or pose error) were
trained-with-perturbation results on the v0.1 dynamics. They remain v0.1 results and are not stress-track entries.

## Known gaps

- Everything listed on the [physical card](physical.md) applies.
- The perturbation ranges are standard test levels, not measurements of the real HSR. In particular,
  the real arm's command latency has not been measured, so the LATENCY levels are not a model of the robot.
- The levels are a coarse grid; effects between levels are not characterised.

## What a submitter must provide

- The nominal physical-track result for the same checkpoints and manifest (for `eval-only`), or for the
  matched nominal policies by training seed (for `trained-with-perturbation`).
- One result per (dimension, level), each with `perturbation{dimension, level, params}` and
  `training_condition` filled in.
- At least 3 training seeds; the checkpoint-selection rule; unmodified result files from the runner on a clean worktree.
- Any equivalence margin, declared before the run.

The benchmark runner has no options yet for selecting a stress dimension and level; they are
specified with the stress runner (spec §8a). How to run and submit in general:
[`docs/benchmark/quickstart.md`](../benchmark/quickstart.md).

---
<sub>**Recorded ids.** Profile `physical-v1.1` plus one perturbation. Protocol `bench-0.2.0-dev`.</sub>
