# HSRLab v0.2.0: a calibrated HSR-B arm for Isaac Lab

**Status:** released as tag `v0.2.0` (2026-11-19).

**In short:**
- v0.2.0 adds **`hsrb-calibrated-arm-v1`**, an HSR-B arm profile calibrated against a real HSR-B.
- It comes with six public environment ids for Reach, Grasp and PickPlace, and with reference results.
- v0.1 and its benchmark (`benchmark-v0`, `physical-v1`, `physical-v1.1`, every frozen id, checkpoint and result) are
  unchanged.

## 1. What is new

### The calibrated profile (`docs/robot/calibrated_hsrb.md`, card `configs/robot/hsrb_calibrated_arm_v1.yaml`)

It is built on `physical-v1.1`.

**Calibrated against held-out data from one real HSR-B:**

| joint | what is calibrated |
|---|---|
| arm_lift | drive, speed ceiling, command path |
| arm_roll | drive, speed ceiling, command path |
| arm_flex | drive, speed ceiling, command path |
| wrist_flex | drive, speed ceiling, command path |

**Released profile vs each calibration study's published held-out result** (median trajectory RMSE):

| joint | released | published | ratio |
|---|---|---|---|
| arm_lift | 0.0513 mm | 0.0515 mm | 0.997 |
| arm_roll | 0.3536 mrad | 0.354 mrad | 0.999 |
| arm_flex | 0.5529 mrad | 0.552 mrad | 1.002 |
| wrist_flex | 0.3584 mrad | 0.357 mrad | 1.004 |

The uncalibrated `physical-v1.1` replay of the same data gives 9.61 mm, 58.9 mrad, 25.8 mrad and 43.8 mrad.

**Not calibrated:** wrist_roll, gripper force, base, torso dynamics, head, gravity sag, velocity observation, joint
friction and wrist coupling. The card states what to assume for each.

### Public ids

| family | train id | eval id |
|---|---|---|
| Reach | `HSR-Reach-CalArm-v1` | `HSR-Reach-CalArm-Play-v1` |
| Grasp | `HSR-Grasp-CalArm-v1` | `HSR-Grasp-CalArm-Play-v1` |
| PickPlace | `HSR-PickPlace-CalArm-v1` | `HSR-PickPlace-CalArm-Play-v1` |

Each id is its `physical-v1.1` parent with only the arm profile replaced.

**Load it** by Gym id, or with `bin/hsrlab train --task Grasp --fidelity calibrated`. The `calibrated` level refuses
Navigation, MobilePickPlace and perturbation options.

## 2. Reference results

These are reference evaluations, not benchmark-track entries:
- protocol `bench-0.2.0-dev`;
- the standard 100-episode manifests;
- 16 envs, env seed 1000.

| family | reference | success | physical validity |
|---|---|---|---|
| Reach | the scripted reaching controller at 0.60 speed, through the bounded-increment, floor-safe action layer (a run-time layer, not a public id; see §5) | **1.00** (stable 1.00) | vendor-speed violations 0/100; contacts 0 |
| Grasp | 3 retrained checkpoints (seeds 42–44, `model_1998`), shipped as a release asset | **0.963** [0.936, 0.979]; stable lift 0.957 | **physically acceptable 0/300**: every success has arm–table contact and exceeds the vendor speed limits |
| PickPlace | none | — | — |

**Read the Grasp row with care:** task success is reproduced, but these policies are not physically acceptable. That is
the benchmark's central point.

## 3. Release assets

No files are attached to v0.2.0. The Grasp reference checkpoints (`HSR-Grasp-CalArm-T_s4{2,3,4}_model_1998.pt`)
and the held-out real-robot trace bundle are not distributed in this release.

**Not shipped:** HSR meshes and model files. The HSR model is © Toyota Motor Corporation, CC BY-NC-ND 4.0; fetch it
with `scripts/setup_hsr_assets.py`.

## 4. Tests that hold the release

- `tests/test_hsrb_calibrated_arm_v1.py`: the pinned card, the registry and the licence check.
- The v0.1 task fingerprints are unchanged (174/174, checked in the development checkout, whose recorded paths they
  include). The all-ids record also pins the six CalArm ids (205/205).

## 5. Known limits

- **Simulation-level calibration.** The arm was calibrated on one HSR-B unit.
- **Hardware status.** The scripted reaching controller ran 6/6 goals on that robot (2026-11-19). Its pre-registered
  session is not yet validated; the full session is pending.
- **Learned policies.** None has been run on the robot.
- **Reach reference action layer.** The Reach reference uses a Reach-local action layer (bounded increments,
  floor-safe projection, tracking; internal study 2026-11-19-calarm-reference). It is **not a public
  id in v0.2.0**. The layer needs a collision-geometry file derived from the HSR meshes, which cannot be distributed.
  Regenerating that file is not byte-reproducible: points differ by up to 1.7 µm across runs and GPUs
  (internal study 2026-11-19-calarm-safeaction-id). So the exact reference configuration cannot be
  rebuilt from the release. The result is reported with its evidence (summary sha256 `52480998…`).
  `HSR-Reach-CalArm-Play-v1` uses the standard Reach action.

## 6. Evidence

These rows are in the project's internal evidence register (not part of the public release):

| row | what it backs |
|---|---|
| C4 | the release replay |
| R18 | the Reach reference |
| G14 | the Grasp reference |
| C1 / C3 / H1 | the per-joint calibrations |
