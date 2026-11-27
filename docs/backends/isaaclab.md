# Isaac Lab backend (primary)

Isaac Lab is HSRLab's primary and mature backend. Every Gym id, every benchmark number and every released profile
runs on it.

| item | value |
|---|---|
| framework | Isaac Lab 3.0.0-beta2 line (reference commit `0603cb1`, `isaaclab` package 6.1.18), manager-based environments |
| simulator | Isaac Sim 6.0 (6.0.0.1 on the reference platform), PhysX GPU pipeline, TGS solver |
| timing | physics 1/120 s, decimation 2, policy at 60 Hz (`configs/reference_platform.yaml`) |
| RL | RSL-RL PPO (rsl-rl-lib 5.0.1) through Isaac Lab's trainer; an skrl config exists for Reach |
| configuration | `@configclass` dataclasses with Hydra overrides ([architecture.md](../architecture.md)) |
| robots | HSR-B (`hsrb4s`, all profiles); HSR-C (`hsrc1s`, `hsrc_v2`) research variants |
| tasks | Reach, Grasp, PickPlace, Navigation, MobilePickPlace ([tasks](../tasks/README.md)) |

**Determinism.** Results are tied to the reference platform; other machines are reported as `unverified-platform`
and never pooled with it ([benchmark/specification.md](../benchmark/specification.md) §9).

**Change control.** Every registered task configuration is fingerprinted (`configs/v01_task_fingerprints.json`,
`configs/task_fingerprints_v0_2_dev.json`); a frozen definition that changes is a failure, not an update.

**Known simulator sensitivities** (documented, not hidden): PhysX static-only friction causes wrist stick-slip in
Reach friction cells; PhysX-reported joint velocity can spike under contact; the arm sags under gravity in sim but
not on the robot ([robot card §5](../robot/calibrated_hsrb.md#5-what-is-not-calibrated-and-what-to-assume)).

Install: [getting_started/install.md](../getting_started/install.md).
