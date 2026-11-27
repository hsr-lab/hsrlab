# HSR-C

**Status: measured, not calibrated.** HSR-C is currently characterized only for **kinematics and geometry, base
response, command latency and gripper opening**, from sessions on the lab's HSR-C between 2026-10-09 and 2026-10-21.
Its arm dynamics are uncalibrated, it has no MuJoCo model, and no policy has been evaluated on the HSR-C hardware.
**HSR-C is not equivalent to HSR-B.**

Summary: [`release/profiles/hsr_c.yaml`](../../release/profiles/hsr_c.yaml). Code:
`source/hsrlab/hsrlab/robots/hsr_c.py` (HSR-C-v1, `hsrc1s`) and `source/hsrlab/hsrlab/assets/hsrc_v2.py` (HSR-C-v2).

## How HSR-C differs from HSR-B

The two descriptions share every joint name, so observation and action layouts match and an HSR-B checkpoint runs
unchanged on the HSR-C plant. The geometry differs where precision matters:

| quantity | HSR-B | HSR-C |
|---|---|---|
| end-effector parent body | `wrist_roll_link` | `wrist_ft_sensor_mount_link` |
| palm offset | (0.012, 0, 0.1405) m | (0, 0, 0.155) m |
| `arm_roll_joint` range | [−2.09, 3.84] rad | [−1.92, 3.67] rad |
| `wrist_flex_joint` range | [−1.92, 1.22] rad | [−1.75, 1.22] rad |
| arm_lift / torso declared effort | 100 N | 300 N |

## What is known, by component

| component | status | source |
|---|---|---|
| kinematics, geometry | measured: the converted asset's rotational chain agrees with the robot to sub-millimetre, except gravity sag | the lab hardware record §12.16 (lab measurement record, not public) |
| joint limits | measured on the live robot | §12.2 |
| base response | measured: first-order lag, 340 ms to 90 % of the command | §10.4 |
| command latency | measured: about 29 ms (actuator) to 57 ms (body) onset on the base command path | §9.1, §10.6 |
| gripper | measured: opening and fingertip distance; grip force **not** measured | §10.2, §12.4 |
| arm drives | uncalibrated: HSR-B gains reused | `robots/hsr_c.py` |
| hand inertia | uncalibrated: HSR-C-v2 uses geometry-derived values (about ±30 %) | `assets/hsrc_v2.py` |
| Reach command ranges | not evaluated: re-measure before training Reach on HSR-C | `robots/hsr_c.py` |

In simulation, swapping the robot from HSR-B to HSR-C costs a frozen PickPlace policy 0.168 success.

**Unit identity.** The lab unit reported `ROBOT_VERSION=HSRC-PHASE1` on 2026-10-09. Its software was relabelled
`HSRD-PHASE1` (`hsrd1s`) on 2026-10-16; every arm, hand and IK quantity checked was identical and the extra links are
sensors, so HSRLab keeps the `hsrc1s` plant and calls this unit HSR-C.

## Environments

Isaac Lab research variants (not on any benchmark track): `HSR-Reach-HSRC-v0` / `-Play-v0`,
`HSR-Grasp-G5-HSRC-v0` / `-Play-v0`, `HSR-Grasp-G5-HSRCv2-Play-v0`, `HSR-Navigation-HSRC-v0` / `-Play-v0`,
`HSR-PickPlace-HSRC-Play-v0`, twelve `HSR-PickPlace-FullyDeployable-HSRC-*` ids and
`HSR-PickPlace-PickOnly-HSRC-30Hz-Latency-Friction[-Play]-v0`. MuJoCo: not available.

## Assets

`hsrc_description` is **not published** by Toyota. HSRLab cannot fetch it; an HSR-C owner reads the expanded
description from their own robot. It is never committed.

## Missing evidence

- arm drive identification (step responses, speed ceilings) for HSR-C;
- grip force;
- a calibrated HSR-C profile and its held-out validation;
- any policy run on the HSR-C hardware;
- a MuJoCo HSR-C model.
