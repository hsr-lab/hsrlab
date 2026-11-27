# Real-robot evidence

**Scope.** One lab HSR-B unit, arm only (base stationary), every run supervised by an operator at the run-stop and
approved by the researcher. These are measurements and supervised demonstrations, not a validated deployment, and
HSRLab makes **no broad sim-to-real claim**. The learned-Reach robot runner (`source/hsrlab/hsrlab/sim2real/hsrb_reach.py`) builds its
action path from internal study modules that are not in this release, so it does not run from the public tree; the
safety monitors, the JTC adapter and the hardware bridge do. Earlier measurements (2026-10) were made on the lab's HSR-C
([`../robots/hsr_c.md`](../robots/hsr_c.md)).

## What was done on the HSR-B

| date | what | outcome |
|---|---|---|
| 2026-11-10 to 11-12 | per-joint response measurements (step, streamed and Reach-like commands) for arm_lift, arm_roll, arm_flex, wrist_flex | basis of `hsrb-calibrated-arm-v1`; held-out median error 9.61 mm → 0.051 mm (arm_lift), 25.8–58.9 → 0.35–0.55 mrad (rotary joints) |
| 2026-11-16 | first commanded arm motion; single-joint friction trials | Coulomb friction measured per joint (e.g. arm_lift about 148–179 N); not modelled in simulation |
| 2026-11-19 | scripted Reach reference controller through the HSR-B deployment adapter | 6/6 episodes completed, 0 clamp events; pre-registered session verdict **NOT VALIDATED** (timing aborts retried on instruction, one step not run) |
| 2026-11-19 | full session, single-joint trials | 24/24 single-joint trials, 0 clamp events; the reference-controller episodes were not run (robot-load gate); session verdict **NOT VALIDATED** |
| 2026-11-24 | **supervised learned-policy demonstration**: learned Reach policy CR s44, unmodified | 12 executions: 8 complete, 4 aborted (2 robot-host timing after the goal was reached, 2 base-motion checks); 0 clamp events; final error 13.7 / 19.1 / 26.0 mm on the three approved goals (controller FK estimate, not an external measurement). Benchmark qualification: **not qualified** |
| 2026-11-26 | safety-check window calibration (measurement only) | monitoring windows issued for future sessions |
| 2026-11-27 | second supervised CR s44 session | results under review; no numbers are given here |

## What this does and does not show

- It shows that the calibrated arm model tracks this robot's arm on held-out data, and that a learned Reach policy
  trained in simulation can be executed on the arm under supervision.
- It does not show a validated hardware benchmark, grasping or placing on hardware, base motion, or behaviour on
  another HSR unit.

## Software used on the robot side

The HSR-B deployment adapter in `source/hsrlab/hsrlab/sim2real/` (joint-trajectory command path with the HSR-B
limits, per-tick rate limit, clamp, run-stop / bumper / stale-state watchdogs, checkpoint and observation-layout
identity checks, dry-run mode) is tested with mock robots in `tests/`. Robot-session scripts and session plans are
are not part of this release. Anyone running HSRLab on their own robot
is responsible for its safety procedures ([`../../CONTRIBUTING.md`](../../CONTRIBUTING.md)).

Measurement protocol: [`../hardware_measurement_protocol.md`](../hardware_measurement_protocol.md).
Sources for every number above: [`../evaluation/README.md`](../evaluation/README.md#reference-results).
