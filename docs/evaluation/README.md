# Evaluation: the metric vector

HSRLab never reduces a policy to one score. Evaluation is separate from training, runs under a fixed protocol, and
reports task completion **next to** the physical-validity terms that show *how* the task was completed.

## Two evaluation modes

| mode | command | protocol | use |
|---|---|---|---|
| fixed-protocol evaluator | `bin/hsrlab evaluate --task <Family> --checkpoint <pt>` | 100 episodes, 16 envs, seed 1000 on the task's eval id; `--protocol paper-v0.1` enforces the v0.1 rules | v0.1-comparable numbers |
| manifest benchmark (0.2.0-dev, draft) | `bin/hsrlab benchmark --task <Family> --checkpoint <pt> ...` or `--scripted` | a versioned list of initial states (`benchmark_sets/`), a result schema and `bin/hsrlab validate-result` | the metric vector below |

Numbers from the two modes never share a table. Normative text: [`../benchmark/specification.md`](../benchmark/specification.md);
protocol rules for v0.1 numbers: `--protocol paper-v0.1` (100 episodes, 16 envs, seed 1000, clean tree, reference machine).

## The metrics

| group | metrics | notes |
|---|---|---|
| task completion | `success`; `still_placed` (PickPlace, mandatory); `held_at_end` (Grasp); `final_position_error_m` (Reach); `completion_time_s` | completion time is summarised as a censored median or a success-vs-time curve, never a plain mean |
| safe success | `safe_success` = success ∧ ¬V1 ∧ ¬V2 [∧ ¬V3 on physical and stress] | V1 undesired table contact; V2 non-finger link closer than 10 mm to the table; V3 arm joint above 1.10 × its vendor speed limit (provisional ratio). Violations count over the **whole** episode, not only until success |
| speed | `vendor_limit_exceedance`, `vendor_limit_success` (standard track) | the v0.1 plant does not enforce the vendor arm_lift limit, so V3 is reported separately there |
| motion (descriptive) | joint travel (arm, wrist, arm_lift), end-effector path length, command variation, direction reversals, time near joint limits, post-success motion, minimum table clearance, contact count and duration | never weighted into a score |

Study-level gates used in the research record (not benchmark metrics):

- **stable success** (Reach): success that is held to the end of the episode without post-success hunting;
- **T1–T8 gates** (Reach deployability studies): speed, reference, contact, reversals, stability, lost successes,
  joint-limit pushing; defined per study in its pre-registration (study records are not part of this release);
- **PAS, physically acceptable success** (Grasp studies): success with no arm–table contact, no vendor-speed
  violation and no success credited mid-motion; a pre-registered diagnostic, not a benchmark metric.

**Statistics.** The training seed is the unit of analysis: per seed a Wilson 95 % interval (within-instance); across
seeds mean ± sample SD, n, every per-seed value; at least 3 seeds per entry ([specification](../benchmark/specification.md) §6.4).

## Reference results

Every number in the README's reference-results and real-robot sections is taken from a row marked CHECKED in the
project's evidence register, or from the result file that row cites. The register and the study records are research
records kept with the maintainers; they are available on request (ranulfo@tohoku.ac.jp).

| README statement | evidence row |
|---|---|
| v0.1 baselines (Reach 0.870 ± 0.036, ...) | B1 |
| PickPlace 0.601 → 0.134 at 0.2 m/s arm_lift | P4 |
| calibrated Reach reference 1.00 / 1.00 | R18 |
| calibrated Grasp reference 0.963, PAS 0/300 | G14 |
| Grasp 0.81 / 0.72 nominal → 0.000 PAS | G1 |
| Reach PPO 0.90 success, 0.00 stable | R4 |
| learned Reach closed after seven studies, best 0.976 | R15 |
| Reach deployable candidate (2 of 3 seeds) | R22 |
| no controller robust to 1–5 mm base error | R24 |
| PickPlace scripted candidate on 2 of 3 sets, pooled 0.943 | PP10 |
| calibration held-out errors | C1, C4 |
| friction measured 2026-11-16 | H1 |
| scripted Reach on HSR-B, 6/6, NOT VALIDATED | H2 |
| supervised learned Reach demonstration 2026-11-24 | H4 |
| MuJoCo arm_lift 0.083 mm, not shown calibrated | R40 |
| MuJoCo vs Isaac Reach cross-simulation | R25 |
| HSR-B → HSR-C swap costs PickPlace 0.168 | P1 |
| nominal-vs-acceptable figure | R4, R6, G1, PP1, N1 |

