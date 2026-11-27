# Tasks and environments

Five task families. Reach, Grasp and PickPlace use the arm with the base fixed; Navigation and MobilePickPlace use an
**abstract planar base** (three virtual joints), so no physical claim rests on their base motion.

| family | what succeeds | base |
|---|---|---|
| Reach | the palm reaches a sampled goal pose | fixed |
| Grasp | a 5 cm cube is grasped and lifted | fixed |
| PickPlace | the cube is picked and placed at a target (`still_placed` reported with success) | fixed |
| Navigation | the base reaches a goal among obstacles without collision | abstract |
| MobilePickPlace | drive, pick and place (experimental, abstract-only) | abstract |


## User-facing environment ids

These are the ids `bin/hsrlab` resolves (`source/hsrlab/hsrlab/profiles/registry.py`). Train on the first id and
evaluate on the second (`-Play-` / `-EvalPlay-`). All are Isaac Lab ids.

| family | profile (`--fidelity`) | train id | eval id | status |
|---|---|---|---|---|
| Reach | `benchmark-v0` (`benchmark`) | `HSR-Reach-v0` | `HSR-Reach-Play-v0` | canonical (v0.1) |
| Grasp | `benchmark-v0` (`benchmark`) | `HSR-Grasp-G5-DR-v0` | `HSR-Grasp-G5-DR-Play-v0` | canonical (v0.1, medium DR) |
| PickPlace | `benchmark-v0` (`benchmark`) | `HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0` | `HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0` | canonical (v0.1) |
| Navigation | `benchmark-v0` (`benchmark`) | `HSR-Navigation-v0` | `HSR-Navigation-Play-v0` | canonical (v0.1) |
| MobilePickPlace | `benchmark-v0` (`benchmark`) | `HSR-MobilePickPlace-ReleaseStopFloorArmFirstEMA-v0` | `HSR-MobilePickPlace-ArmFirstEMA-EvalPlay-v0` | experimental, abstract-only; on no track |
| Reach | `physical-v1` (`physical`, `stress`) | `HSR-Reach-Physical-v1` | `HSR-Reach-Physical-Play-v1` | experimental (v0.2-dev) |
| Grasp | `physical-v1` | `HSR-Grasp-Physical-v1` | `HSR-Grasp-Physical-Play-v1` | experimental |
| PickPlace | `physical-v1` | `HSR-PickPlace-Physical-v1` | `HSR-PickPlace-Physical-Play-v1` | experimental |
| Reach | `physical-v1.1` (physical track) | `HSR-Reach-Physical-v1.1` | `HSR-Reach-Physical-Play-v1.1` | experimental |
| Grasp | `physical-v1.1` | `HSR-Grasp-Physical-v1.1` | `HSR-Grasp-Physical-Play-v1.1` | experimental |
| PickPlace | `physical-v1.1` | `HSR-PickPlace-Physical-v1.1` | `HSR-PickPlace-Physical-Play-v1.1` | experimental |
| Reach | `hsrb-calibrated-arm-v1` (`calibrated`) | `HSR-Reach-CalArm-v1` | `HSR-Reach-CalArm-Play-v1` | released (v0.2.0) |
| Grasp | `hsrb-calibrated-arm-v1` | `HSR-Grasp-CalArm-v1` | `HSR-Grasp-CalArm-Play-v1` | released (v0.2.0) |
| PickPlace | `hsrb-calibrated-arm-v1` | `HSR-PickPlace-CalArm-v1` | `HSR-PickPlace-CalArm-Play-v1` | released (v0.2.0) |

The `stress` fidelity is `physical-v1` plus exactly one perturbation module (pose noise, latency, mass, friction or
gains), chosen with CLI flags. The benchmark-0.2.0-dev *physical track* is defined on `physical-v1.1`
([specification](../benchmark/specification.md) §1); `bin/hsrlab --fidelity physical` currently resolves the
`physical-v1` ids (a known v0.2.0 CLI limitation; use the `-Physical-v1.1` Gym ids directly for the physical track).

**HSR-C research variants** (not user-facing benchmark ids): listed in [`../robots/hsr_c.md`](../robots/hsr_c.md).

**All other ids.** `bin/hsrlab list --all` prints all 205 registered `HSR-*` ids with their result class (ablations,
diagnostics and historical arms). They exist so that recorded results stay reproducible; new work should not need them.

Images and their attribution: [`../assets/README.md`](../assets/README.md).

## Task documentation index

Benchmark task cards (normative for benchmark 0.2.0-dev): [Reach](reach.md), [Grasp](grasp.md),
[PickPlace](pickplace.md). Navigation and MobilePickPlace have no benchmark task card yet.


The per-family development and validation logs (reward tuning, validation studies, abstract-base design) are research
records kept in the development repository; they are not part of the public documentation.
