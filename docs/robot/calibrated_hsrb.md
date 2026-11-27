# The calibrated HSR-B arm: robot profile `hsrb-calibrated-arm-v1`

**HSRLab v0.2.0.** This is **a calibrated arm, not a calibrated robot.**
- Four of the five HSR-B arm joints were calibrated against one real Toyota HSR-B: arm_lift, arm_roll, arm_flex and
  wrist_flex. The robot's own arm controller path was calibrated with them.
- Each joint was validated on held-out real data that was not used to fit it.
- Not calibrated: wrist_roll, the gripper, the base and the torso dynamics (§5).

The profile is the frozen identity `hsrb-calibrated-arm-v1`. It builds on `physical-v1.1` and changes nothing
outside the arm. The v0.1 benchmark (`benchmark-v0`) and the `physical-v1` / `physical-v1.1` profiles are
unchanged.

## 1. Quick start

There is one supported way in: the Gym ids.

```python
import hsrlab  # registers the ids
import gymnasium as gym
from isaaclab_tasks.utils import parse_env_cfg

cfg = parse_env_cfg("HSR-Grasp-CalArm-v1", device="cuda:0", num_envs=64)
env = gym.make("HSR-Grasp-CalArm-v1", cfg=cfg)
assert cfg.robot_profile == "hsrb-calibrated-arm-v1"
```

The same through the CLI:

```bash
bin/hsrlab list                                         # shows the calibrated ids
bin/hsrlab train    --task Grasp --fidelity calibrated
bin/hsrlab evaluate --task Grasp --fidelity calibrated --checkpoint <path>
```

**What the CLI records.**
- Calibrated runs print the label
  `CALIBRATED ARM v1 (hsrb-calibrated-arm-v1: 4/5 arm joints; wrist_roll, gripper, base uncalibrated)`.
- They record it, with `hsrlab_robot_profile = hsrb-calibrated-arm-v1`, in `params/env.yaml` and
  `hsrlab_run.json`.
- There is no `--fidelity calibrated` for perturbations. Stress testing is `--fidelity stress` on physical-v1.

| id | parent | what differs from the parent |
|---|---|---|
| `HSR-Reach-CalArm-v1`, `HSR-Reach-CalArm-Play-v1` | `HSR-Reach-Physical[-Play]-v1.1` | only the calibrated arm (§3) |
| `HSR-Grasp-CalArm-v1`, `HSR-Grasp-CalArm-Play-v1` | `HSR-Grasp-Physical[-Play]-v1.1` | only the calibrated arm |
| `HSR-PickPlace-CalArm-v1`, `HSR-PickPlace-CalArm-Play-v1` | `HSR-PickPlace-Physical[-Play]-v1.1` | only the calibrated arm |

**Unchanged from the parent:** observations, rewards, terminations, events, scene, domain randomisation and
agents.

**Not provided:** Navigation and MobilePickPlace, because the base is not calibrated.

**Advanced, unsupported:** `hsrlab.profiles.hsrb_calibrated_arm_v1.apply(env_cfg)` applies the profile to a cfg
built from the Physical-v1.1 HSR cfg. It refuses any other cfg, because it asserts every parent value it replaces.

## 2. What the profile does to an environment

1. **The HSR-B arm command path.**
   - An action term, `arm_command_path`, sits between `arm_action` and `torso_coupling`. It is the emulated
     `arm_trajectory_controller` (ros2_controllers JTC 2.52.1, 100 Hz).
   - Commands are streamed at 20 Hz, each with time_from_start = 1/20 s.
   - The servo follows the controller's interpolated reference, not the raw command.
   - The emulator reproduces the real controller's logged reference at every 100 Hz tick to ≤ 5.2e-5 mm
     (arm_lift, 32 trials).
2. **Calibrated drives and HSR-B operational speed ceilings** for the four calibrated joints (§3).
3. **A servo delay of 1/120 s** on arm_flex, after the controller reference.

**Consequences for policies.**
- A policy trained on `physical-v1.1` sees a slower, smoothed command response and lower speed ceilings.
- Expect to retrain. For example, a Grasp policy trained on Physical-v1.1 fell from 0.953 to 0.280 success on
  this profile, and one retrained on it recovers (0.963, §6).

## 3. Parameter card

The machine-readable twin is `configs/robot/hsrb_calibrated_arm_v1.yaml`. Tests keep it, the code and the promoted
candidate identical.

| joint | status | stiffness | damping (Physical-v1.1 → v1) | extra delay | speed ceiling (vendor) | ceiling measured? | held-out median trajectory RMSE, Physical-v1.1 → v1 |
|---|---|---|---|---|---|---|---|
| arm_lift | calibrated | 1.0e4 N/m | 4500 → **900** N·s/m | 0 | **0.15 m/s** (0.20) | yes (plateau 0.150) | 9.61 mm → **0.051 mm** (62 trials) |
| arm_roll | calibrated | 2000 | 900 → **30** | 0 | **1.0 rad/s** (2.0) | yes (plateau 1.000) | 58.9 → **0.354 mrad** (62) |
| arm_flex | calibrated | 4000 | 1800 → **640** | **1/120 s** | **1.0 rad/s** (1.2) | no (servo configuration) | 25.8 → **0.552 mrad** (66) |
| wrist_flex | calibrated | 1500 | 700 → **18.75** | 0 | **1.0 rad/s** (1.5) | no (servo configuration) | 43.8 → **0.36 mrad** (66) |
| wrist_roll | **uncalibrated** | 1500 | 700 (unchanged) | 0 | 1.5 rad/s (vendor) | — | — |

Rotary stiffness is in N·m/rad and rotary damping in N·m·s/rad.

**Timing.** The calibrated responses also match in time: arm_lift |t50| / |t90| errors fall from 266 / 562 ms to
1.5 / 0.9 ms, and wrist_flex's from 393 / 728 ms to 2.1 / 2.0 ms.

**The vendor speed limits are kept separately.** The ceilings above are the tested robot's servo configuration.
For arm_lift and arm_roll, the robot was also measured saturating at them.

## 4. Validity ranges (what was tested on the robot)

All tests used position commands through the robot's own arm controller, with the bare hand (no payload), on one
HSR-B.

| joint | tested |
|---|---|
| arm_lift | arm vertical; start 0.24–0.40 m; moves ≤ 0.12 m; reference ≤ 0.15 m/s; targets 0.15–0.50 m. Command types: single point, sparse, cubic, 30/60 Hz streamed, pre-emption, Reach-like random walk. |
| arm_roll | arm vertical, lift 0.30 m; start 0 (± 0.40) rad; within [−1.0, 1.0] rad; reference ≤ 0.6 rad/s |
| arm_flex | lift 0.45, roll −1.57, wrist −1.57; posture A within [−0.90, −0.30] rad; held-out posture B within [−1.35, −0.85] |
| wrist_flex | lift 0.45, arm vertical, roll 0; posture A within [−1.55, −0.65] rad; held-out posture B within [−1.00, −0.50] |

**Outside these ranges** the parameters are an extrapolation of a first-order drive. It is plausible but not
hardware-validated. One example is the wrist under arm_flex extension, as in Reach.

## 5. What is NOT calibrated, and what to assume

| item | in this profile | assume |
|---|---|---|
| wrist_roll | Physical-v1.1 drive, vendor 1.5 rad/s | Its timing is uncalibrated. It is about 1.7× too slow in sim, and the robot's servo configuration says 1.0 rad/s (unmeasured). |
| gripper / grip force | Physical-v1.1 | Not physically calibrated; Grasp success transfers qualitatively only. |
| base | abstract planar base | No base dynamics claim. |
| torso | 0.5 × arm_lift kinematic coupling | Torso dynamics not measured separately. |
| static gravity hold | sim sags: arm_lift ≈ −7 mm, arm_flex −1.45 / −2.39 mrad, wrist_flex −0.5 to −0.6 mrad; the robot ≈ 0 | Add the sag to any absolute-position error budget. |
| reported joint velocity | PhysX-reported | It can spike under contact while the position does not. Do not gate safety on it. |
| joint friction | zero | Measured on the robot but not modelled; stop and settle behaviour is optimistic. |
| wrist_flex → wrist_roll coupling | none | On the robot, a fast wrist_flex start drags wrist_roll by ≈ 31 mrad. |
| head, cameras, sensors | Physical-v1.1 | Not calibrated. |

## 6. Reference results

Reference results are published as **v0.2.0 release assets**. They are evaluation-only runs on the Play ids.
- **Reach:** the scripted C1 reference controller (no learned baseline; learned Reach was closed after seven
  studies).
- **Grasp:** the retrained policy, 3 seeds. On the calibrated arm it reached 0.963 success, against 0.280 for a
  policy trained on Physical-v1.1.
- **PickPlace:** no reference result. No learned candidate passed on the calibrated arm.

## 7. Data and licences

- **Code and this parameter card:** Apache-2.0.
- **Hardware traces:** the calibration and held-out traces behind §3 are licensed **CC BY 4.0** (profile card), but
  they are not distributed with this release.
- **Meshes: NOT shipped.**
  - The HSR meshes (`hsr_meshes`) are **CC BY-NC-ND 4.0** (NonCommercial, NoDerivatives).
  - HSRLab ships parameters and code only. You fetch the assets yourself with `scripts/setup_hsr_assets.py`
    (`docs/assets_and_licenses.md`), and your use of them is under Toyota's licence.
  - The URDF (`hsr_description`) is Clear BSD.
- **The speed ceilings** are numbers read from the tested robot's servo configuration, stated with their
  provenance. No vendor file is shipped.

## 8. How to cite, and where the evidence is

Cite HSRLab v0.2.0 and the profile name `hsrb-calibrated-arm-v1`.

**Evidence:** one pre-registered study per joint (arm_lift, arm_roll, arm_flex, wrist_flex), each accepted on its own
held-out set. The study records are kept in the project's development records and are not part of this release.

**The command path:** internal note hsrb_arm_command_path.

**Tests:**
- `tests/test_hsrb_calibrated_arm_v1.py`: the pinned card, registry and licence (pure Python);
