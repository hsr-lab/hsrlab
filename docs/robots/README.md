# Robots and robot profiles

HSRLab separates five things that are easy to conflate:

| concept | what it is | examples |
|---|---|---|
| **robot** | a physical HSR model and unit | HSR-B, HSR-C |
| **robot profile** | a named, versioned set of simulated physical parameters for a robot | `benchmark-v0`, `physical-v1.1`, `hsrb-calibrated-arm-v1` |
| **simulator backend** | the physics engine and framework that runs a profile | Isaac Lab (PhysX), MuJoCo |
| **task** | an environment family with its observations, actions, success and reset distribution | Reach, Grasp, PickPlace, Navigation, MobilePickPlace |
| **policy / algorithm** | what acts in the task | RSL-RL PPO, scripted reference controllers |

A Gym id fixes a task, a robot profile and a backend; a result is additionally tied to a policy and an evaluation
protocol. Profiles are never edited in place: a change is a new profile identity.

| robot | page | profile metadata | status in one line |
|---|---|---|---|
| HSR-B | [hsr_b.md](hsr_b.md) | [`release/profiles/hsr_b.yaml`](../../release/profiles/hsr_b.yaml) | arm partially calibrated (4 of 5 joints) against one real HSR-B |
| HSR-C | [hsr_c.md](hsr_c.md) | [`release/profiles/hsr_c.yaml`](../../release/profiles/hsr_c.yaml) | measured (kinematics, base, latency, gripper opening); not calibrated |

Status vocabulary used everywhere: **calibrated**, **partially calibrated**, **measured**, **uncalibrated**,
**not evaluated**.

The `release/profiles/*.yaml` files are descriptive summaries for readers and tools. They are not read by any
environment; the frozen definitions are in code and in [`configs/robot/`](../../configs/robot/).
