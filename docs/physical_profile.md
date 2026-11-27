# Physical-v1 robot profile

**EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.** Every run and checkpoint on a Physical-v1 id
carries that label. The v0.1 benchmark (`benchmark-v0`, every `HSR-*-v0` id) is unchanged.

## What Physical-v1 is — and is not

Physical-v1 is the v0.1 simulated HSR-B with **only the evidence-backed corrections** applied, plus a
machine-checked record of where every physical parameter comes from. It is **not a claim of hardware
fidelity**: most of what distinguishes the real robot (base lag, grip force, latency, perception) is
either unknown or measured-but-not-encoded, and the record says which.

What `hsrlab.profiles.physical_v1.apply_physical_v1(env_cfg)` changes, and nothing else:

| joint | `velocity_limit_sim` | unit | source | benchmark-v0 |
|---|---:|---|---|---|
| arm_lift_joint | 0.2 | m/s | hsrb4s.urdf:840 (prismatic) | 11.459 in the converted asset — unit error, effectively unlimited (N45) |
| arm_flex_joint | 1.2 | rad/s | hsrb4s.urdf:865 | asset value 1.2 (unset in Reach/Grasp/EMA PickPlace) |
| arm_roll_joint | 2.0 | rad/s | hsrb4s.urdf:890 | asset value 2.0 |
| wrist_flex_joint | 1.5 | rad/s | hsrb4s.urdf:969 | asset value 1.5 |
| wrist_roll_joint | 1.5 | rad/s | hsrb4s.urdf:1003 | asset value 1.5 |

Two more groups get full tables, both correcting the same N45-class unit error in the v0 asset's prismatic
joints (the URDF importer converts their m/s limits as if rad/s → deg/s). **v0 keeps the error.**

| actuator group | joint | built in the v0 asset | `velocity_limit_sim` in physical-v1 | source |
|---|---|---:|---:|---|
| base | odom_x_joint | 114.592 | 2.0 m/s | `urdf_patch._PLANAR_LINEAR_VELOCITY` (HSRLab's intended cap) |
| base | odom_y_joint | 114.592 | 2.0 m/s | idem |
| base | odom_t_joint | 3.0 | 3.0 rad/s | `urdf_patch._PLANAR_ANGULAR_VELOCITY` (revolute; converts correctly) |
| torso | torso_lift_joint | 5.7296 | 0.1 m/s | hsrb4s.urdf:445 (vendor) |

The torso cap restates what the mimic already imposes under physical-v1 (0.5 × arm_lift's 0.2 m/s); the
base caps are fictitious-joint limits, not robot limits (the Physical-v1 tasks hold the base).

Always the full table: a dict naming only arm_lift makes Isaac Lab write 0.0 to the other joints of the
group (measured, `tasks/manager_based/arm_lift_v1.py`). The function refuses (AssertionError) if the parent
already carries an arm table other than `None` or the v0 `VELOCITY_LIMITS_DECLARED`, a base/torso table at all,
if a group does not hold exactly the joints of its table, if the profile was already applied, or
if the code table and the provenance YAML disagree. The cfg is mutated in place (never rebuilt — N42) and
tagged `env_cfg.robot_profile = "physical-v1"`.

The plant is the HSR-B (`hsrb4s`) model with the v0.1 URDF patch corrections (`assets/urdf_patch.py`).
HSR-C-v2 (`assets/hsrc_v2.py`) is an optional variant only where the user has the HSR-C description; no
Physical-v1 id uses it this week.

### Task ids

| id | parent (v0 canonical) | agent (reused from) |
|---|---|---|
| `HSR-Reach-Physical-v1` / `-Play-v1` | `HSRReachEnvCfg` / `_PLAY` | `HSR-Reach-v0` / `HSR-Reach-Play-v0` |
| `HSR-Grasp-Physical-v1` / `-Play-v1` | `HSRGraspSmoothLateDREnvCfg` (DR-trained G5) / `HSRGraspSmoothLateEnvCfg_PLAY` | `HSR-Grasp-G5-DR-v0` / `-Play-v0` |
| `HSR-PickPlace-Physical-v1` / `-Play-v1` | `HSRPickPlaceFreeGraspEMAEnvCfg` / `_PLAY` | `HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0` / `HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0` |

Defined in `source/hsrlab/hsrlab/tasks/manager_based/physical/`. Each differs from its parent's `to_dict()`
only in the arm/base/torso velocity tables and, for PickPlace, the two gripper-action fields below (tested). Rewards, terminations, actions, scene and commands are the parent's.
Navigation and MobilePickPlace physical variants are **not provided** (abstract planar base).

**PickPlace actor/critic split.** The actor group is restricted to deployable terms — encoders
(`joint_pos`, `joint_vel`, `fingertip_span`), the perception stand-in (`object_position`, `object_ee_offset`,
`object_target_offset`), the task spec (`target_position`) and `actions` — each pinned to its exact function.
Privileged functions (object-filtered finger forces, stage flags, exact object orientation/velocity, ee pose,
and the `*_after_grasp` target terms masked on the privileged `secure_grasp` latch) are moved to the critic.
The critic is explicit: rsl_rl `obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}`, with
the privileged group's seven canonical terms asserted at build time. On the canonical EMA parent this is a
verified no-op (29-D actor layout unchanged).

**PickPlace action path — deliberate semantic changes against the canonical task** (new id; v0 unchanged):

1. **Deployable release gate**: `grasp_gate = "proprioceptive"`, set by the same helper FullyDeployable uses
   (`pickplace_env_cfg._deployable_grasp_gate`), instead of the canonical `"privileged"` (contact-sensor
   `secure_grasp` + true object pose). The EMA arm and the one-way latch are kept.
2. **No post-release arm freeze**: `freeze_joint_names = None`. The canonical task holds the arm at its
   achieved pose once the hand opens; Physical-v1 lets the arm move after release so it can retreat
   (ReleaseRetreat below). A policy trained on the canonical id relied on the freeze, so frozen EMA
   checkpoints are not expected to behave identically here.

**Remaining actor-path dependencies on simulator state** (listed, not hidden):

* `secure_grasp_proprioceptive` reads finger-pad positions and pad-midpoint height from the simulated body
  poses (`_pad_positions`) — the FK quantities a real HSR gets from encoders — with thresholds
  (`grasp_min_span`, `grasp_max_span`, `span_stall_eps`, `lift_min`) calibrated on the HSR-B sim hand, not on
  hardware (the real grip needs ~4 s to settle, hardware_facts §10.3).
* The tracker that carries this flag also computes privileged flags (`secure_grasp`, contact forces); the
  action term reads only the proprioceptive one.
* The actor's object terms are simulator ground truth ± 5 mm — the ABSTRACTED stand-in for perception.

### Not encoded this week (reported only)

* **Base**: the virtual planar base stays and is ABSTRACTED. The measured first-order lag (τ ≈ 150 ms),
  rise time, stopping distances, the 1.8 rad/s yaw limit, the velocity-controlled turntable and its
  acceleration-limited step response are provenance entries with `encoded_in_sim: false`.
* **Grip force**: UNKNOWN (no `hand_force_params.yaml` on the robot). The measured ~8 N·m motor stall is a
  LAB_MEASUREMENT, not encoded. The sim gripper `effort_limit_sim` (20 N·m) is an engineering cap.
* **Latency**: base-path onsets only (joint states 17–37 ms threshold-dependent; gyro 52.3–53.7 ms). Arm
  latency is UNKNOWN. Action delay and pose noise are off in `physical`; they are `stress` modules.
* **N32** (torso target never written by the action path, 20–48 mm arm sag in sim) is **not fixed**.
* URDF surface friction is not bound (the canonical asset carries no robot physics material).

### Verification (2026-10-31, local GPU, ≤ 16 envs)

* Each Physical-v1 id (train and Play) builds and steps 120 random-action steps at 8 envs, 0 non-finite
  observations; PhysX reports odom_x/odom_y/odom_t 2.0/2.0/3.0, torso_lift 0.1, arm 0.2/1.2/2.0/1.5/1.5
  (v0 asset: odom_x/odom_y 114.592, torso_lift 5.7296).
* The arm-lift speed probe (an internal script, run on `HSR-PickPlace-Physical-Play-v1`): arm_lift peak **0.200 m/s**
  (travel 0.632 m per leg, 0 non-finite). Driving each revolute joint end to end through the same action
  term: peaks arm_flex 1.200, arm_roll 2.0001, wrist_flex 1.5001, wrist_roll 1.5002 rad/s — not frozen.

## Release-and-retreat controller

`hsrlab.controllers.release_retreat.ReleaseRetreatController`: a batched pure-torch state machine
PLACE → OPEN → CONFIRM_RELEASE → RETREAT → CONFIRM_CLEARANCE → HOLD. Release is confirmed only after N
consecutive steps with the span open and no fingertip contact; RETREAT ramps the arm_lift target at ≤ 0.2 m/s
(validated), starting from max(held command, measured arm_lift) — at a place the held command presses the
hand down and sits up to ~0.14 m below the measured lift, so a ramp from the command first only unloads that
press (measured: median actual rise 7.6 mm for a 0.10 m retreat before the rebase) — plus an optional wrist retract; clearance is the fingertip-to-cube-surface distance. Timeouts go to
HOLD with a failure code. Per-episode metrics: placement error, object displacement after release, fingertip
contact duration, peak fingertip force, success. Thresholds are engineering defaults, not hardware data; the
real gripper needs ~4 s to settle (hardware_facts §10.3).

`ScriptedPickPlaceReleaseRetreat` (same module, resolved lazily) subclasses the v0 `ScriptedPickPlace` and
takes over each environment from the step the parent enters RELEASE; `ScriptedPickPlace` itself is untouched.
It needs a task without the post-release arm freeze, which HSR-PickPlace-Physical-v1 now is.

Scratch check on **HSR-PickPlace-Physical-Play-v1**, 16 envs, one 24 s episode (terminations other than
time-out disabled), same seed:

| | parent `ScriptedPickPlace` | with ReleaseRetreat |
|---|---:|---:|
| task success (latched) | 0.8125 | 0.75 |
| secure grasp | 1.00 | 1.00 |
| released / cleared (ReleaseRetreat) | — | 16/16 / 16/16, no timeouts |
| ReleaseRetreat success | — | 0.75 (the 4 failures are placement error > 3 cm, decided before release) |
| median placement error | 16.9 mm (final) | 20.5 mm |
| object displacement after release | — | median 0.0 mm, max 2.0 mm |
| arm_lift rise after release (measured) | — | median 42 mm (target +100 mm or to the 0.69 m limit; the shortfall is the N32 torso-fight sag) |
| pad-to-cube-surface distance | — | 24.9 mm at release → 90.3 mm final (median) |
| fingertip contact after OPEN | — | median 0.033 s |
| peak fingertip force | — | median 398 N (sim contact impulses, N4 — not a hardware force) |
| arm_lift peak speed | 0.2011 m/s | 0.2035 m/s |

## Provenance

Source of truth: `configs/robot/hsr_physical_v1_provenance.yaml`, validated by
`hsrlab.profiles.provenance` and `tests/test_physical_provenance.py` (schema; every `encoded_by` resolves;
encoded values equal the code's constants; vendor values re-read from the URDF). Categories:

* **VERIFIED from vendor spec** (`VENDOR_SPEC`): Toyota URDF / controller configuration.
* **MEASURED** (`LAB_MEASUREMENT`): on the lab robot (the lab hardware record) — none encoded this week.
* **DERIVED**: computed from sourced values, or measured in simulation.
* **ESTIMATED** (`ENGINEERING_ESTIMATE`): HSRLab choices for stability/behaviour (gains, efforts, inertia
  patches) — not hardware data.
* **ABSTRACTED**: modelling abstractions (planar base, ground-truth object pose, fingertip contact sensors).
* **UNKNOWN**: `value: null`, never a guessed number.

"encoded" = HSRLab code sets it in a simulated plant of the robot in `applies_to`; "in P-v1 tasks" = active
in the six Physical-v1 ids (HSR-B plant). Contradictions between sources are recorded in each entry's `notes`.

The tables below are generated (`./hsrlab.sh -p -c "from hsrlab.profiles.provenance import render_markdown; print(render_markdown())"`)
and checked against the YAML by the test suite.

<!-- BEGIN GENERATED PROVENANCE -->
#### Summary

92 parameters; 56 encoded in a simulated plant, 36 reported only; 44 active in the Physical-v1 tasks; 7 written by `apply_physical_v1` itself.

| source_type | encoded | reported only | total |
|---|---:|---:|---:|
| VENDOR_SPEC | 27 | 12 | 39 |
| LAB_MEASUREMENT | 0 | 17 | 17 |
| DERIVED | 8 | 1 | 9 |
| ENGINEERING_ESTIMATE | 16 | 0 | 16 |
| ABSTRACTED | 4 | 1 | 5 |
| UNKNOWN | 1 | 5 | 6 |

| confidence | count |
|---|---:|
| high | 42 |
| medium | 27 |
| low | 17 |
| none | 6 |

#### arm

| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |
|---|---|---|---|---|---|---|---|---|
| `arm.velocity_limit.arm_lift_joint` | 0.2 | m/s | VENDOR_SPEC | high | **SET BY PHYSICAL-V1** (`hsrlab.profiles.physical_v1.apply_physical_v1`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:840 (limit velocity=0.2, prismatic); third_party/hsrc1s_robot_description.urdf arm_lift_joint <limit> (identical) |
| `arm.velocity_limit.arm_flex_joint` | 1.2 | rad/s | VENDOR_SPEC | high | **SET BY PHYSICAL-V1** (`hsrlab.profiles.physical_v1.apply_physical_v1`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:865 (velocity=1.2); hsrc1s URDF identical |
| `arm.velocity_limit.arm_roll_joint` | 2.0 | rad/s | VENDOR_SPEC | high | **SET BY PHYSICAL-V1** (`hsrlab.profiles.physical_v1.apply_physical_v1`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:890 (velocity=2.0); hsrc1s URDF identical |
| `arm.velocity_limit.wrist_flex_joint` | 1.5 | rad/s | VENDOR_SPEC | high | **SET BY PHYSICAL-V1** (`hsrlab.profiles.physical_v1.apply_physical_v1`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:969 (velocity=1.5); hsrc1s URDF identical |
| `arm.velocity_limit.wrist_roll_joint` | 1.5 | rad/s | VENDOR_SPEC | high | **SET BY PHYSICAL-V1** (`hsrlab.profiles.physical_v1.apply_physical_v1`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:1003 (velocity=1.5); hsrc1s URDF identical |
| `arm.velocity_limit.arm_lift_joint_benchmark_v0_asset` | 11.459 | deg/s (unit error; applied to a prismatic joint) | DERIVED | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | no | both | internal note known_issues N45; pickplace/pickplace_env_cfg.py:1160-1166 (VELOCITY_LIMITS_DECLARED) |
| `arm.velocity_limit.torso_lift_joint` | 0.1 | m/s | VENDOR_SPEC | high | **SET BY PHYSICAL-V1** (`hsrlab.profiles.physical_v1.apply_physical_v1`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:445 (limit velocity=0.1, prismatic); hsrc1s URDF identical |
| `arm.velocity_limit.torso_lift_joint_benchmark_v0_asset` | 5.7296 | deg/s (unit error; applied to a prismatic joint) | DERIVED | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | no | both | PhysX joint_vel_limits read from the built HSR-PickPlace-Physical-Play-v1 scene (2026-10-31, scratch read-out); 0.1 x 180/pi |
| `arm.joint_range.arm_lift_joint` | [0.0, 0.69] | m | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:840; hsrc1s URDF identical; the lab hardware record §2 (Arm), §12.35 |
| `arm.joint_range.arm_flex_joint` | [-2.62, 0.0] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:865; hsrc1s URDF identical; the lab hardware record §2 (Arm) |
| `arm.joint_range.arm_roll_joint.hsrb4s` | [-2.09, 3.84] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | hsrb4s | third_party/hsr_description/robots/hsrb4s.urdf:890 |
| `arm.joint_range.arm_roll_joint.hsrc` | [-1.92, 3.67] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr_c.hsr_c_articulation_cfg`) | no | hsrc | third_party/hsrc1s_robot_description.urdf arm_roll_joint <limit>; the lab hardware record §2 (Arm), §12.2 (live /robot_description); robots/hsr_c.py:42 |
| `arm.joint_range.wrist_flex_joint.hsrb4s` | [-1.92, 1.22] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | hsrb4s | third_party/hsr_description/robots/hsrb4s.urdf:969 |
| `arm.joint_range.wrist_flex_joint.hsrc` | [-1.75, 1.22] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr_c.hsr_c_articulation_cfg`) | no | hsrc | third_party/hsrc1s_robot_description.urdf wrist_flex_joint <limit>; the lab hardware record §2 (Wrist), §12.2 (live), §12.16 (refused posture) |
| `arm.joint_range.wrist_roll_joint` | [-1.92, 3.67] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:1003; hsrc1s identical (the lab hardware record §2 Wrist) |
| `arm.joint_range.torso_lift_joint` | [0.0, 0.345] | m | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:445; robots/hsr.py:44 |
| `arm.actuator.stiffness` | arm_lift_joint: 10000.0, arm_flex_joint: 4000.0, arm_roll_joint: 2000.0, wrist_flex_joint: 1500.0, wrist_roll_joint: 1500.0 | N/m (arm_lift), N*m/rad (revolute) | ENGINEERING_ESTIMATE | low | yes (`hsrlab.robots.hsr._ARM_STIFFNESS`) | yes | both | source/hsrlab/hsrlab/robots/hsr.py:315-321 (_ARM_STIFFNESS) |
| `arm.actuator.damping` | arm_lift_joint: 4500.0, arm_flex_joint: 1800.0, arm_roll_joint: 900.0, wrist_flex_joint: 700.0, wrist_roll_joint: 700.0 | N*s/m (arm_lift), N*m*s/rad (revolute) | ENGINEERING_ESTIMATE | low | yes (`hsrlab.robots.hsr._ARM_DAMPING`) | yes | both | source/hsrlab/hsrlab/robots/hsr.py:322-328 (_ARM_DAMPING) |
| `arm.actuator.effort_limit_sim` | arm_lift_joint: 1500.0, arm_flex_joint: 800.0, arm_roll_joint: 400.0, wrist_flex_joint: 200.0, wrist_roll_joint: 150.0 | N (arm_lift), N*m (revolute) | ENGINEERING_ESTIMATE | low | yes (`hsrlab.robots.hsr._ARM_EFFORT`) | yes | both | source/hsrlab/hsrlab/robots/hsr.py:329-335 (_ARM_EFFORT) |
| `arm.actuator.effort_vendor_declared.hsrb4s` | arm_lift_joint: 100.0, arm_flex_joint: 100.0, arm_roll_joint: 100.0, wrist_flex_joint: 100.0, wrist_roll_joint: 100.0, torso_lift_joint: 100.0 | N (prismatic), N*m (revolute) | VENDOR_SPEC | low | no | no | hsrb4s | third_party/hsr_description/robots/hsrb4s.urdf:445,840,865,890,969,1003 |
| `arm.actuator.effort_vendor_declared.hsrc` | arm_lift_joint: 300.0, arm_flex_joint: 100.0, arm_roll_joint: 100.0, wrist_flex_joint: 100.0, wrist_roll_joint: 100.0, torso_lift_joint: 300.0 | N (prismatic), N*m (revolute) | VENDOR_SPEC | low | no | no | hsrc | third_party/hsrc1s_robot_description.urdf <limit effort> of each joint; robots/hsr_c.py:71-72 |
| `arm.torso_mimic_ratio` | 0.5 |  | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:448 (<mimic joint=arm_lift_joint multiplier=0.5>); the lab hardware record §12.14 (measured 0.4999 on the robot and on both converted assets) |
| `arm.torso_target_written_by_action_path` | False |  | DERIVED | high | yes (`hsrlab.robots.hsr.HOME_JOINT_POS`) | yes | both | internal note known_issues N32 |
| `arm.n32_sag` | [20.01, 47.98] | mm | DERIVED | medium | yes (`hsrlab.robots.hsr._ARM_STIFFNESS`) | yes | both | internal note known_issues N32 (internal file measure_arm_lift_sag.py (not released), HSR-PickPlace-HSRC-Play-v0); the lab hardware record §12.16 |
| `arm.real_arm_lift_tracking_error` | 3e-05 | m | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §12.14 (internal file m9_arm_lift.py (not released), 0.01 -> 0.21 m over 5 s) |
| `arm.real_peak_speed` | **null** | m/s | UNKNOWN | none | no | no | both | none -- no hardware arm speed test recorded (the lab hardware record §12.14 moved arm_lift 0.2 m in 5 s only) |

#### control

| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |
|---|---|---|---|---|---|---|---|---|
| `control.policy_rate` | 60.0 | Hz | ENGINEERING_ESTIMATE | high | yes (`hsrlab.tasks.manager_based.grasp.grasp_env_cfg.HSRGraspEnvCfg`) | yes | both | tasks/manager_based/grasp/grasp_env_cfg.py:431-433 (decimation 2, sim.dt 1/120); reach/reach_env_cfg.py:275-277 |
| `control.physics_dt` | 0.008333333333333333 | s | ENGINEERING_ESTIMATE | high | yes (`hsrlab.tasks.manager_based.grasp.grasp_env_cfg.HSRGraspEnvCfg`) | yes | both | tasks/manager_based/grasp/grasp_env_cfg.py:433 (sim.dt = 1/120) |
| `control.real_arm_command_rate` | **null** | Hz | UNKNOWN | none | no | no | hsrc | none recorded |
| `control.arm_action_ema_alpha` | 0.3 |  | ENGINEERING_ESTIMATE | high | yes (`hsrlab.tasks.manager_based.grasp.grasp_env_cfg.ARM_ACTION_EMA_ALPHA`) | yes | both | tasks/manager_based/grasp/grasp_env_cfg.py:526 (ARM_ACTION_EMA_ALPHA); pickplace_env_cfg.py:968-982 |
| `control.arm_action_delay` | 0.0 | s | ABSTRACTED | high | yes (`hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg.HSRPickPlaceFreeGraspEMAEnvCfg`) | yes | both | contract (the internal v0.2-dev contract: 'action delay / pose noise: off in physical'); pickplace_env_cfg.py:1115-1137 (DelayedAction exists only in Latency variants) |

#### hand

| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |
|---|---|---|---|---|---|---|---|---|
| `hand.inertial.hsrb4s.palm` | mass: 0.15, radius: 0.04, ixx_iyy_izz: 9.6e-05 | kg, m, kg*m^2 | ENGINEERING_ESTIMATE | low | yes (`hsrlab.assets.urdf_patch._PLACEHOLDER_INERTIA_FIXES`) | yes | both | source/hsrlab/hsrlab/assets/urdf_patch.py:99 (_InertiaFix(0.15, 0.04), I = 2/5 m r^2); vendor value hsrb4s.urdf:1090 (0.15 kg, 0.015 kg*m^2 placeholder) |
| `hand.inertial.hsrb4s.frame_links` | mass: 0.01, radius: 0.01, ixx_iyy_izz: 4e-07 | kg, m, kg*m^2 | ENGINEERING_ESTIMATE | low | yes (`hsrlab.assets.urdf_patch._PLACEHOLDER_INERTIA_FIXES`) | yes | hsrb4s | source/hsrlab/hsrlab/assets/urdf_patch.py:106-121 (hand_motor_dummy, *_proximal, *_mimic_distal, *_finger_tip_frame, hand_l_finger_vacuum_frame) |
| `hand.inertial.hsrb4s.finger_links_vendor` | hand_l_spring_proximal_link: 0.043589, hand_r_spring_proximal_link: 0.043956, hand_l_distal_link: 0.027731, hand_r_distal_link: 0.020927 | kg | VENDOR_SPEC | medium | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | hsrb4s | third_party/hsr_description/robots/hsrb4s.urdf:1142,1183,1252,1293 (<inertial> mass; tensors kept as given) |
| `hand.inertial.hsrc_v2.finger_links` | hand_l_spring_proximal_link: 0.0393093, hand_r_spring_proximal_link: 0.0402671, hand_l_distal_link: 0.0357859, hand_r_distal_link: 0.0247696 | kg | DERIVED | medium | yes (`hsrlab.assets.hsrc_v2.N44_HAND_INERTIALS`) | no | hsrc | source/hsrlab/hsrlab/assets/hsrc_v2.py:49-61 (N44_HAND_INERTIALS, full tensors there); internal note known_issues N44 |
| `hand.inertial.hsrc_v1.placeholder` | mass: 0.001, ixx_iyy_izz: 0.001 | kg, kg*m^2 | VENDOR_SPEC | low | yes (`hsrlab.robots.hsr_c.hsr_c_articulation_cfg`) | no | hsrc | internal note known_issues N44; third_party/hsrc1s_robot_description.urdf hand links; assets/hsrc_v2.py:9-13 |
| `hand.real_hand_mass.hsrc` | 0.6358709074774644 | kg | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §4 (hand_weight_config.yaml on the robot; CoG [-0.0017, 0.0016, -0.0437] m in wrist_ft_sensor_frame) |
| `hand.joint_range.hand_motor_joint` | [-0.798, 1.24] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr._GRIPPER_LIMITS`) | yes | both | third_party/hsr_description/robots/hsrb4s.urdf:1109; robots/hsr.py:206; hsrc1s identical (hardware_facts §12.35) |
| `hand.joint_range.spring_proximal` | [0.0, 0.698] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr._GRIPPER_LIMITS`) | yes | both | robots/hsr.py:211-212; hsrb4s.urdf hand_l_spring_proximal_joint <limit> |
| `hand.joint_range.distal` | [-1.24, 0.798] | rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr._GRIPPER_LIMITS`) | yes | both | robots/hsr.py:209-210; hsrb4s.urdf hand_l_distal_joint <limit> |
| `hand.mimic.distal` | multiplier: -1.0, offset: -0.087 | -, rad | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr._GRIPPER_MIMIC`) | yes | both | robots/hsr.py:220-225 (_GRIPPER_MIMIC, from hsrb4s.urdf <mimic>) |
| `hand.command.open_closed_motor` | open: 1.1, closed: -0.7 | rad | ENGINEERING_ESTIMATE | medium | yes (`hsrlab.robots.hsr.GRIPPER_OPEN_MOTOR`) | yes | both | robots/hsr.py:232-233 (GRIPPER_OPEN_MOTOR / GRIPPER_CLOSED_MOTOR) |
| `hand.fingertip_span` | open: 0.1432, closed: 0.0632 | m | DERIVED | medium | yes (`hsrlab.robots.hsr.GRIPPER_FINGERTIP_SPAN_OPEN`) | yes | hsrb4s | robots/hsr.py:235-244 (GRIPPER_FINGERTIP_SPAN_OPEN/CLOSED, scripts/validate_robot.py) |
| `hand.geometry.fingertip_offset.hsrb4s` | [0.01675, 0.0193, 0.0379] | m | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.LEFT_FINGER_TIP_OFFSET`) | yes | hsrb4s | robots/hsr.py:123-130 (hand_l_finger_tip_frame_joint origin; right is y-mirrored) |
| `hand.geometry.fingertip_offset.hsrc` | [0.0195, 0.0226, 0.0409] | m | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr_c.LEFT_FINGER_TIP_OFFSET`) | no | hsrc | robots/hsr_c.py:145-152; the lab hardware record §2 (Hand), §12.35 (identical on hsrd1s) |
| `hand.geometry.finger_pad_centre.hsrb4s` | left: [0.04418, -0.03775, 0.02932], right: [0.0445, 0.0325, 0.02979] | m | DERIVED | medium | yes (`hsrlab.robots.hsr.LEFT_FINGER_PAD_OFFSET`) | yes | hsrb4s | robots/hsr.py:132-152 (measured from collider bounds on the converted asset) |
| `hand.actuator.gripper` | stiffness: 500.0, damping: 100.0, effort_limit_sim: 20.0, armature: 0.05 | N*m/rad, N*m*s/rad, N*m, kg*m^2 | ENGINEERING_ESTIMATE | low | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | robots/hsr.py:649-693 (actuators['gripper']) |
| `hand.grip_force` | **null** | N | UNKNOWN | none | no | no | both | the lab hardware record §4 (hand_force_params.yaml absent on the robot), §10.2; contract |
| `hand.motor_stall_torque` | 8.0 | N*m | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §10.2 (hand_motor_joint peak -7.80 / -7.90 / -7.99 / -8.09 over four closes) |
| `hand.vendor_drive_parameters.hsrc` | torque_constant: 0.0184, gear_ratio: 0.005090909, controller_velocity_limit: 3.0 | N*m/A, -, rad/s | VENDOR_SPEC | medium | no | no | hsrc | the lab hardware record §10.2 (hsrc hand_v0 ros2_control parameters) |
| `hand.release_settling_time` | 4.0 | s | LAB_MEASUREMENT | low | no | no | hsrc | the lab hardware record §10.3 (span_still 100 % only for t > 4.0 s after the close) |

#### contact

| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |
|---|---|---|---|---|---|---|---|---|
| `contact.surface_friction_urdf` | hand_links: 1.0, drive_wheels: 1.0, shell: 0.9, casters: 0.1 |  | VENDOR_SPEC | medium | yes (`hsrlab.robots.hsr.URDF_SURFACE_FRICTION`) | no | both | robots/hsr.py:378-424 (URDF_SURFACE_FRICTION, from both URDFs' Gazebo mu1/mu2) |
| `contact.robot_friction_in_physical_v1` | **null** |  | UNKNOWN | none | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | robots/hsr.py:380-385 (no PhysicsMaterial on the converted asset; PhysX scene default applies) |
| `contact.finger_contact_sensing` | PhysX contact sensors on hand_l/r_distal_link, filtered to the object, update_period 0 |  | ABSTRACTED | high | yes (`hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg.HSRPickPlaceEnvCfg`) | yes | both | tasks/manager_based/pickplace/pickplace_env_cfg.py:299-305 |
| `contact.bounce_threshold_velocity` | 0.2 | m/s | ENGINEERING_ESTIMATE | medium | yes (`hsrlab.tasks.manager_based.grasp.grasp_env_cfg._PHYSX_SETTINGS`) | yes | both | tasks/manager_based/grasp/grasp_env_cfg.py:101 (_PHYSX_SETTINGS) |
| `contact.solver_iterations` | position: 32, velocity: 8 |  | ENGINEERING_ESTIMATE | medium | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | both | robots/hsr.py:598-606 |

#### base

| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |
|---|---|---|---|---|---|---|---|---|
| `base.virtual_planar_base` | odom_x_joint / odom_y_joint (prismatic) + odom_t_joint (revolute, [-pi, pi]); wheels and casters present but undriven |  | ABSTRACTED | high | yes (`hsrlab.assets.urdf_patch._add_planar_base`) | yes | both | source/hsrlab/hsrlab/assets/urdf_patch.py:124-163, 409-452 (_add_planar_base); the lab hardware record §3-§4 |
| `base.virtual_joint_velocity_caps` | linear: 2.0, angular: 3.0 | m/s, rad/s | ENGINEERING_ESTIMATE | low | **SET BY PHYSICAL-V1** (`hsrlab.profiles.physical_v1.apply_physical_v1`) | yes | both | source/hsrlab/hsrlab/assets/urdf_patch.py:158-163 (_PLANAR_LINEAR_VELOCITY, _PLANAR_ANGULAR_VELOCITY) |
| `base.virtual_joint_velocity_built_v0` | odom_x_joint: 114.5916, odom_y_joint: 114.5916, odom_t_joint: 3.0 | as built by PhysX (m/s for the prismatic joints; the value is a deg/s conversion of 2.0) | DERIVED | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | no | both | PhysX joint_vel_limits read from the built HSR-PickPlace-Physical-Play-v1 scene before the base cap (2026-10-31, scratch read-out); urdf_patch.py:158-163 |
| `base.task_velocity_caps` | max_lin_vel: 0.3, max_ang_vel: 0.6 | m/s, rad/s | ENGINEERING_ESTIMATE | low | yes (`hsrlab.mdp.actions_cfg.HSRBaseVelocityActionCfg`) | no | both | source/hsrlab/hsrlab/mdp/actions_cfg.py:35-45 (HSRBaseVelocityActionCfg); navigation_env_cfg.py:59-60 |
| `base.yaw_velocity_limit` | 1.8 | rad/s | VENDOR_SPEC | high | no | no | hsrc | the lab hardware record §3 (controllers_hsrc.yaml yaw_velocity_limit, read on the lab robot) |
| `base.wheel_velocity_limit` | 20.8 | rad/s | VENDOR_SPEC | high | no | no | both | the lab hardware record §3 (controllers_hsrc.yaml wheel_velocity_limit; common file says 8.5 and is overridden); hsrb4s.urdf:106 velocity=20.8 |
| `base.linear_speed_ceiling_derived` | 0.9256 | m/s | DERIVED | medium | no | no | hsrc | the lab hardware record §3 (20.8 rad/s x 0.0445 m) |
| `base.linear_speed_reached` | 0.827 | m/s | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §12.9 (m3_speed_ceiling.py, 0.8 m/s rung; LiDAR-corroborated) |
| `base.wheel_acceleration_limit` | 41.7 | rad/s^2 | VENDOR_SPEC | medium | no | no | hsrc | the lab hardware record §3 (controllers_hsrc.yaml) |
| `base.first_order_lag_tau` | 0.15 | s | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §10.4 (identical 340 ms rise at 0.2 and 0.5 m/s); docs/hardware_latency_reconciliation.md |
| `base.rise_time_90` | 0.34 | s | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §10.4 |
| `base.stopping_distance` | from_0p2_mps: [0.008, 0.009], from_0p5_mps: 0.044 | m | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §9.5, §10.4 |
| `base.turntable_control_mode` | velocity |  | VENDOR_SPEC | high | no | no | hsrc | the lab hardware record §3 (use_base_roll_velocity: true; limiter use_command_velocity: true), §12.7 |
| `base.turntable_step_response` | transport_lag: 0.047, transport_lag_sd: 0.009, angular_acceleration: 6.05, angular_acceleration_sd: 0.89 | s, s, rad/s^2, rad/s^2 | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §12.23 (m15_turntable_step.py, 7 rungs; accel from the 4 identifiable rungs) |
| `base.drive_wheel_radius.hsrb4s` | 0.04 | m | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr.hsr_articulation_cfg`) | yes | hsrb4s | third_party/hsr_description/robots/hsrb4s.urdf:115 (cylinder radius 0.04) |
| `base.drive_wheel_radius.hsrc` | 0.0445 | m | VENDOR_SPEC | high | yes (`hsrlab.robots.hsr_c.hsr_c_articulation_cfg`) | no | hsrc | third_party/hsrc1s_robot_description.urdf base_r_drive_wheel_link collision; the lab hardware record §2 (Base) |
| `base.drive_wheel_effort` | hsrb4s: 11.067, hsrc: 28.0 | N*m | VENDOR_SPEC | medium | no | no | both | hsrb4s.urdf:106; hsrc1s URDF base_r_drive_wheel_joint <limit>; the lab hardware record §2 (Base) |
| `base.base_link_mass` | 11.017971 | kg | VENDOR_SPEC | medium | yes (`hsrlab.assets.urdf_patch._BASE_LINK_REAL_MASS`) | yes | hsrb4s | source/hsrlab/hsrlab/assets/urdf_patch.py:46-54 (vendor comment 'real value: 11.017971'; hsrb4s.urdf:60 carries 50.00) |
| `base.odometry_rate` | 50.0 | Hz | VENDOR_SPEC | high | no | no | hsrc | the lab hardware record §3, §6 (omni_base_controller odometry/transform publish rate) |
| `base.controller_arrival_tolerance` | odom_xy: 0.05, odom_t: 0.1 | m, rad | VENDOR_SPEC | high | no | no | hsrc | the lab hardware record §3 (constraints) |

#### latency

| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |
|---|---|---|---|---|---|---|---|---|
| `latency.base_joint_state_onset` | [17.0, 37.0] | ms | LAB_MEASUREMENT | medium | no | no | hsrc | internal note hardware_latency_reconciliation ('actuator onset' row); the lab hardware record §9.1 note |
| `latency.base_gyro_onset` | [52.3, 53.7] | ms | LAB_MEASUREMENT | medium | no | no | hsrc | internal note hardware_latency_reconciliation ('body onset' row); the lab hardware record §9.1 |
| `latency.base_actuator_onset_recorded_29ms` | 29.0 | ms | LAB_MEASUREMENT | low | no | no | hsrc | configs/robot/hsr_realistic_base.yaml:595-604 (controller.command_latency) |
| `latency.first_command_after_startup` | 81.3 | ms | LAB_MEASUREMENT | low | no | no | hsrc | the lab hardware record §9.1 (spin, odom onset) |
| `latency.arm_command` | **null** | ms | UNKNOWN | none | no | no | both | internal note hardware_latency_reconciliation ('No arm command latency was ever measured on hardware') |

#### sensors

| parameter | value | unit | source_type | conf. | encoded | in P-v1 tasks | applies to | source |
|---|---|---|---|---|---|---|---|---|
| `sensors.object_pose_source` | simulator ground truth + uniform noise +/-5 mm (object_position, object_ee_offset, object_target_offset) |  | ABSTRACTED | high | yes (`hsrlab.mdp.observations.object_position_b`) | yes | both | tasks/manager_based/pickplace/pickplace_env_cfg.py:144-148; mdp/observations.py:91-109 |
| `sensors.joint_observation_noise` | 0.01 | rad (m for arm_lift), uniform +/- | ENGINEERING_ESTIMATE | low | yes (`hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg.ObservationsCfg`) | yes | both | tasks/manager_based/pickplace/pickplace_env_cfg.py:137,142 |
| `sensors.joint_state_rate` | 100.29 | Hz | LAB_MEASUREMENT | high | no | no | hsrc | the lab hardware record §12.2 (/joint_states, 13 joints) |
| `sensors.head_rgbd_camera_in_sim` | False |  | ABSTRACTED | high | no | no | both | no CameraCfg in any task config under source/hsrlab/hsrlab/tasks (searched); mount constants robots/hsr.py:154-189 used only by scripts/validate_robot.py |
| `sensors.head_rgbd_mount_offset.hsrb4s` | [-0.079796, 0.022, 0.215172] | m | VENDOR_SPEC | medium | no | no | hsrb4s | robots/hsr.py:156-158 (head_rgbd_sensor_joint origin in head_tilt_link) |
| `sensors.head_rgbd_mount_offset.hsrc` | [-0.0786, 0.022, 0.248] | m | VENDOR_SPEC | low | no | no | hsrc | robots/hsr_c.py:179-190 |
| `sensors.head_rgbd_intrinsics_live` | fx: 386.71, hfov_deg: 79.22 | px, deg | LAB_MEASUREMENT | medium | no | no | hsrc | robots/hsr_c.py:186-188; the lab hardware record §11.1 |
| `sensors.hand_camera_in_sim` | type: raycast depth, width: 80, height: 48, hfov_deg: 87.0, mount_pos: [-0.027, 0.0, 0.136] | -, px, px, deg, m | ENGINEERING_ESTIMATE | low | yes (`hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg._add_hand_depth_camera`) | no | hsrb4s | tasks/manager_based/pickplace/pickplace_env_cfg.py:512-551 (_add_hand_depth_camera, HAND_CAMERA_POS) |
| `sensors.hand_camera_live_intrinsics` | width: 848, height: 480, fx: 434.96, fy: 433.75, cx: 423.555, cy: 240.443 | px | LAB_MEASUREMENT | high | no | no | hsrc | the lab hardware record §12.3 (/hand_camera/realsense2_camera_node/color/camera_info) |
| `sensors.hand_camera_mount_pose` | **null** | m | UNKNOWN | none | no | no | hsrc | the lab hardware record §12.3 (TF: hand_palm_link -> camera_color_optical_frame ConnectivityException) |
| `sensors.wrist_force_torque` | Leptrino (retrofit) |  | LAB_MEASUREMENT | medium | no | no | hsrc | the lab hardware record §5 (WRIST_FT_SENSOR_TYPE=leptrino in /etc/opt/tmc/robot/docker.ros2.hsrb) |
<!-- END GENERATED PROVENANCE -->
