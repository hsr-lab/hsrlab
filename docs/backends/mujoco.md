# MuJoCo backend (experimental, secondary)

**Status: experimental cross-simulator candidate, simulation only. Included in HSRLab v0.2.0 as experimental; not a supported backend.**

MuJoCo is used to check that HSRLab's arm model, controller emulation and policies do not depend on one physics
engine. It is not a second full backend: there are no Gym ids, no colliders and no contact tasks.

| item | value |
|---|---|
| package | `source/hsrlab_mujoco/` (imports no Isaac module) |
| model | HSR-B arm built from the locally generated `hsrb4s` URDF; 6 DOF (arm_lift, arm_flex, arm_roll, wrist_flex, wrist_roll, torso_lift as 0.5 × lift); base, wheels, head and gripper welded |
| geometry | **none**: no colliders, so no contact tasks (Grasp, PickPlace, Navigation are not available) |
| drive | position actuator with the PhysX implicit-drive law; velocity clipped to the ceiling; controller emulation shared with Isaac Lab |
| software | MuJoCo 3.8.0 (from the Isaac Lab Python), numpy; integrator `implicitfast`, step 1/4800 s |
| profile | `hsrb-calibrated-arm-mujoco-v*-dev`, a separately fitted **candidate**; the released Isaac profile is untouched |

## Calibration status of the MuJoCo profile

| joint | status |
|---|---|
| arm_roll, arm_flex, wrist_flex | calibrated (held-out bar passed) |
| arm_lift | **not yet shown calibrated**: on a fresh set of 15 real HSR-B streamed lift moves (2026-11-27 logs) it tracks the robot to a median 0.083 mm and is closer to the robot than Isaac on 15 of 15 trials, but that test does not discriminate between model variants, and 0.083 mm would miss the earlier absolute 0.0643 mm bar |
| wrist_roll, gripper, base, torso | uncalibrated, as in Isaac |

Do not read this as "4 of 4 joints calibrated".

## Tasks

| task | MuJoCo | note |
|---|---|---|
| Reach (cross-simulation) | yes, harness only | the learned Reach policy CR s44 runs **unmodified** through the Isaac-free hardware-client path |
| Grasp, PickPlace, Navigation, MobilePickPlace | no | no colliders / no base |

**Reach cross-simulation result** (208 held-out goals, simulation): Isaac Lab and MuJoCo agree on success
(1.000 / 1.000), stable success (0.966 / 0.976), median final error (30.2 / 30.2 mm) and completion time (2.82 /
2.80 s); they disagree on measured speed ratio (0.905 vs 0.811; both within the robot limit) and on paired final error
(1.88 mm against a 1.0 mm bar). For the scripted reference the two disagree only on median final error (≈1 mm).

## Parity gaps

- arm_lift not shown calibrated (above);
- no colliders: no contact, table or object;
- base welded: no Navigation or MobilePickPlace;
- an Isaac-side ≈1 mm palm-vs-joint-FK term in the scripted Reach comparison is open;
- no Gym registration, no `bin/hsrlab` support (future).

Build and test: [getting_started/install.md §4](../getting_started/install.md#4-mujoco-backend-experimental).
