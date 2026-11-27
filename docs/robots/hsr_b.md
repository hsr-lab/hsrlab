# HSR-B

<p align="center">
  <img src="../assets/img/hsrb_real_photo.jpg" height="260" alt="The lab HSR-B">
  <img src="../assets/img/hsrb_reach_s44.gif" height="260" alt="The learned Reach policy s44 on the real HSR-B">
  <br><sub>The lab HSR-B (project photo) and the learned Reach policy CR s44 on it, 2026-11-24, real time.</sub>
</p>

**Status: partially calibrated.** HSR-B is HSRLab's primary robot. Every simulated environment is built from the
HSR-B 4S description (`hsrb4s`), and the released profile `hsrb-calibrated-arm-v1` calibrates **four of the five arm
joints** against one real HSR-B. It is *a calibrated arm, not a calibrated robot.*

Full parameter card and evidence: [`docs/robot/calibrated_hsrb.md`](../robot/calibrated_hsrb.md); machine-readable
card [`configs/robot/hsrb_calibrated_arm_v1.yaml`](../../configs/robot/hsrb_calibrated_arm_v1.yaml); summary
[`release/profiles/hsr_b.yaml`](../../release/profiles/hsr_b.yaml).

## Profiles

| profile | status | what it is |
|---|---|---|
| `benchmark-v0` | uncalibrated, frozen | v0.1 original benchmark dynamics; arm_lift has no effective speed ceiling |
| `physical-v1`, `physical-v1.1` | uncalibrated, experimental | evidence-backed corrections ([physical_profile.md](../physical_profile.md), [fidelity_profiles.md](../fidelity_profiles.md)) |
| `hsrb-calibrated-arm-v1` | partially calibrated, released in v0.2.0 | `physical-v1.1` + the calibrated arm and its command path |

## What is calibrated

Held-out median trajectory RMSE on real trials the fit never saw (physical-v1.1 → calibrated):

| joint | status | held-out error | trials | speed ceiling used (vendor) |
|---|---|---|---|---|
| arm_lift | calibrated | 9.61 mm → 0.051 mm | 62 | 0.15 m/s (0.20), measured |
| arm_roll | calibrated | 58.9 → 0.354 mrad | 62 | 1.0 rad/s (2.0), measured |
| arm_flex | calibrated | 25.8 → 0.552 mrad | 66 | 1.0 rad/s (1.2), servo configuration |
| wrist_flex | calibrated | 43.8 → 0.36 mrad | 66 | 1.0 rad/s (1.5), servo configuration |
| wrist_roll | **uncalibrated** | — | — | 1.5 rad/s (vendor) |

The robot's own arm controller is emulated (joint trajectory controller, 100 Hz; commands streamed at 20 Hz). The
emulator reproduces the logged real controller reference to ≤ 5.2e-5 mm on 32 arm_lift trials.

**Evidence source.** One pre-registered study per joint, each accepted on its own held-out set, with data recorded on
one HSR-B on 2026-11-10 to 2026-11-12. The study records stay in the development repository; the traces are planned
as a CC BY 4.0 release asset.

## Operating constraints (validity ranges)

All calibration data: position commands through the robot's own arm controller, bare hand, no payload. arm_lift was
tested with the arm vertical, moves ≤ 0.12 m and reference speed ≤ 0.15 m/s; arm_roll within [−1.0, 1.0] rad;
arm_flex and wrist_flex in two posture families each. Outside these ranges the parameters are an extrapolation
([card §4](../robot/calibrated_hsrb.md#4-validity-ranges-what-was-tested-on-the-robot)).

## What is not calibrated

wrist_roll; gripper and grip force; the base (abstract planar base); torso dynamics (0.5 × arm_lift kinematic
coupling); head, cameras and sensors; static gravity sag (the sim sags about −7 mm on arm_lift, the robot about 0);
joint friction (measured on the robot, not modelled); the wrist_flex → wrist_roll drag seen on hardware. What to
assume for each: [card §5](../robot/calibrated_hsrb.md#5-what-is-not-calibrated-and-what-to-assume).

## Environments that use it

| backend | ids |
|---|---|
| Isaac Lab | `HSR-Reach-CalArm-v1`, `HSR-Reach-CalArm-Play-v1`, `HSR-Grasp-CalArm-v1`, `HSR-Grasp-CalArm-Play-v1`, `HSR-PickPlace-CalArm-v1`, `HSR-PickPlace-CalArm-Play-v1` |
| MuJoCo | none (experimental arm model for cross-simulation, [backends/mujoco.md](../backends/mujoco.md)) |

No Navigation or MobilePickPlace id uses it, because the base is not calibrated. CLI: `--fidelity calibrated`.

## Hardware observations


Summarised in [docs/hardware/README.md](../hardware/README.md): commanded arm motion and friction measurement
(2026-11-16), scripted Reach on the robot (2026-11-19), a supervised learned-Reach demonstration (2026-11-24) and a
second supervised session (2026-11-27, results under review). These are supervised runs on one unit, not a validated
deployment.
