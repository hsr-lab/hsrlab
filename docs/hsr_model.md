# The HSR model

How Toyota's `hsrb4s` URDF becomes an Isaac Lab articulation, and what changes
along the way. Every number here was read off the converted articulation with
`scripts/inspect_hsr.py` or measured with `scripts/validate_robot.py`; none is
quoted from a datasheet.

## Pipeline

```
hsr_description/robots/hsrb4s.urdf   (upstream, read-only, Clear BSD)
        │
        ├── hsrlab.assets.urdf_patch      6 patches, plain XML
        ▼
generated/hsrb4s_hsrlab_<flags>.urdf (gitignored)
        │
        ├── isaaclab.sim.converters.UrdfConverter   (stock)
        ▼
generated/hsrb4s_hsrlab_<flags>/…usda (gitignored, layered)
        │
        ├── hsrlab.robots.hsr.HSR_CFG    actuators, init state, solver settings
        ▼
Articulation: 29 DOF, 30 bodies, 47.886 kg
```

The USD filename encodes the patch flags, so changing one produces a different
cache entry rather than silently reusing a stale conversion.

## The six URDF patches

| # | Patch | Why |
|---|---|---|
| 1 | `torso_v0/torso.**std**` → `.stl` | Upstream typo for a file that does not exist. The importer silently drops the collider, leaving the torso column — which the head is mounted on — with no collision geometry. |
| 2 | `base_link` mass 50 → **11.017971 kg** | The 50 kg is a Gazebo stability hack; the URDF's own comment gives the real value. Being 4.5× too heavy changes every base acceleration and every torque the arm sees. |
| 3 | 17 placeholder inertia tensors corrected | `ixx=iyy=izz=0.015` regardless of link size — a radius of gyration of ~0.32 m for parts a few centimetres across. Next to `hand_l_distal_link`'s genuine 4.5e-6 that is a ~3300:1 spread inside one chain. |
| 4 | `base_footprint` replaced by an `odom_x`/`odom_y`/`odom_t` chain | Makes the base holonomic (see below). |
| 5 | `package://` → absolute mesh paths | Isaac Lab's `UrdfConverterCfg` has no ROS package search path. |
| 6 | — | (patches 1–5 plus the mesh-path rewrite are counted separately in `PatchReport`.) |

Patch 3 has a consequence worth stating plainly: **correcting the inertias
destabilised the gripper.** Driving a 4e-7 kg·m² link at stiffness 500 gives an
undamped natural frequency near 35,000 rad/s, roughly 290× the physics rate. The
articulation diverged 0.035 → 744 → 3.3×10⁶ → NaN within 200 steps. The bogus
inertia had been accidentally masking the problem. The fix is `armature` on the
gripper actuators — physically, a geared actuator's reflected rotor inertia —
swept empirically: every value ≥ 1e-3 is stable; 1e-2 is used.

## The base is not holonomic in the URDF

HSR's real base is a **differential drive on a steerable turntable**
(`base_roll_joint`, two driven wheels, two 3-DOF casters). Lateral motion is
only reachable by first rotating the drive unit.

HSRLab injects three orthogonal virtual joints — `odom_x_joint` (prismatic X),
`odom_y_joint` (prismatic Y), `odom_t_joint` (revolute Z) — between the world
and `base_link`, and leaves the real wheels present but undriven. This is how
HSR's own Gazebo model is driven, what the predecessor project did, and what
Isaac Lab's `RIDGEBACK_FRANKA_PANDA_CFG` does with its `dummy_base_*` joints.

It matters because **Isaac Lab ships no holonomic action term**. The full
inventory is joint position/velocity/effort, binary joint, non-holonomic,
differential IK, operational space, surface gripper, Pink-IK and RMPflow —
and `NonHolonomicAction` bakes in `vy = 0`, which is wrong for HSR. With three
virtual joints and one velocity-mode actuator group, a stock
`JointVelocityActionCfg` delivers true `(vx, vy, ω)` with no custom code.

The chain replaces `base_footprint` rather than sitting above it. Keeping it
would make `base_link` a fixed-joint child, and fixed-joint merging would then
fold `base_link` into `base_footprint` — the name would vanish from the
articulation.

## Joint groups (29 DOF)

| Group | Joints | Control |
|---|---|---|
| `base` | `odom_x_joint`, `odom_y_joint`, `odom_t_joint` | **velocity** (stiffness 0, damping 1e4) |
| `torso` | `torso_lift_joint` | position; target written as 0.5 × `arm_lift_joint` |
| `arm` | `arm_lift`, `arm_flex`, `arm_roll`, `wrist_flex`, `wrist_roll` | position |
| `head` | `head_pan_joint`, `head_tilt_joint` | position |
| `gripper` | `hand_motor` + 4 mimicking joints | position, with armature 1e-2 |
| `gripper_passive` | 2 spring-proximal + 2 mimic-distal | **free** (stiffness 0) |
| `passive_wheels` | `base_roll` + 2 wheels + 6 caster | free |

Measured limits (radians / metres, as Isaac Lab presents them — the importer
emits degrees):

| Joint | Range |
|---|---|
| `arm_lift_joint` | [0.0, 0.69] m |
| `arm_flex_joint` | [−2.62, 0.0] rad |
| `arm_roll_joint` | [−2.09, 3.84] rad |
| `wrist_flex_joint` | [−1.92, 1.22] rad |
| `wrist_roll_joint` | [−1.92, 3.67] rad |
| `torso_lift_joint` | [0.0, 0.345] m |
| `head_pan_joint` | [−3.84, 1.75] rad |
| `head_tilt_joint` | [−1.57, 0.52] rad |
| `hand_motor_joint` | [−0.798, 1.24] rad |

Note `arm_flex_joint`: its **neutral value 0.0 is its own upper limit**, not an
interior point. HSRLab's home pose uses −0.05 for this reason.

## The torso mimic

`hsrb4s.urdf` declares `<mimic joint="arm_lift_joint" multiplier="0.5"/>` on
`torso_lift_joint`. PhysX imports mimics as an inert `NewtonMimicAPI` and
ignores them, and importer 3.0 dropped `convert_mimic_joints_to_normal_joints`.
HSRLab therefore writes the coupling in software.

Validated: commanding `arm_lift_joint = 0.40` gives `torso_lift_joint = 0.1948`
(expected 0.20) and raises `head_tilt_link` by 0.1948 m.

## The gripper

One motor plus eight coupled joints — but **not all coupled the same way**.
Four carry real `<mimic>` tags against `hand_motor_joint`. The other four (two
spring-proximal, two mimic-distal) are a **compliant sub-loop**: on hardware the
spring joints are passive springs deflected by contact force, and they carry no
`<mimic>` tag at all.

Driving all nine, as the predecessor project did, over-constrains the linkage.
Solving the per-joint limits for a mutually consistent command shows why:

| Driven set | Consistent `hand_motor_joint` range |
|---|---|
| All nine | **[0.000, 0.698]** — a third of the real range |
| Excluding the spring sub-loop | **[−0.798, 1.153]** — essentially all of it |

The binding constraints are exactly the two spring sub-loops. Measured effect:
with nine drives fighting, the motor settled 0.64 rad from its target; with the
sub-loop left passive, 0.026 rad.

Measured fingertip separation: **0.1458 m open**, **0.0176 m closed**. The open
value cross-validates against the predecessor project's independent runtime-FK
measurement of 0.141 m. The closed value is much tighter than its 0.087 m,
because freeing the sub-loop lets the fingers actually close — that project had
to enlarge its target object from 6 cm to 10 cm because its gripper could not.

## Finger geometry, measured

Facts about this gripper that the URDF does not state and that anything doing
contact needs. All measured on the converted asset.

| Quantity | Value |
|---|---|
| Distal-link separation, gripper open | 0.180 m |
| Distal-link separation, closed on nothing | 0.029 m |
| Distal-link separation, closed on a 5 cm cube | **0.086 m** |
| Distal-link separation, blocked by the table | 0.172 m |
| Pad extent past the distal-link origin | 0.0532 m |
| Pad centre offset from the distal-link origin | 0.0316 m |

The third and fourth rows are the useful ones: separation after closing says
*what the gripper closed on*, and distinguishes a real grasp from a gripper
that shut on air or jammed against the furniture.

**The URDF's `*_finger_tip_frame`s are not the finger pads.** In the closed pose
the two frames **cross past each other** (world y 0.0447 and 0.1124) while the
pads stay 1.3 cm apart (y 0.1016 and 0.0604). The frames are fine for reporting
a fingertip separation — that value cross-validates against the predecessor
project's independent measurement (0.1458 m open here, 0.141 m there) — and
wrong for deciding whether an object is between the fingers, where they are
about 3 cm out. Use the distal links' body state for anything about grasping.

**A top-down grasp must aim above the object.** The pads hang 0.0532 m below the
grasp centre when the hand is inverted, so aiming at a cube on a 0.60 m table
puts them at 0.572 m — 2.8 cm into the table top. Aiming ~0.030 m above the
object's centre puts the pad centre at the object's mid-height.

## Bodies, and what fixed-joint merging removes

The conversion uses `merge_fixed_joints=True`. This is not an optimisation: 14
links have no `<inertial>` at all, two of which (`base_range_sensor_link`,
`head_rgbd_sensor_link`) nevertheless carry collision meshes. PhysX reports
those as *"a possibly invalid inertia tensor… and a negative mass"* and guesses.
All 14 are fixed-joint children, so merging removes the problem at its source.
After merging, **zero** such warnings remain.

Frames that disappear, and how they are recovered:

| Frame | Folded into | Recovered as |
|---|---|---|
| `hand_palm_link` | `wrist_roll_link` | `FrameTransformer` offset `(0.012, 0, 0.1405)`, rot `(0,0,1,0)` XYZW |
| `hand_l/r_finger_tip_frame` | `hand_l/r_distal_link` | `FrameTransformer` offsets |
| `head_rgbd_sensor_link` | `head_tilt_link` | `CameraCfg` offset |
| `base_footprint` | removed by patch 4 | identity offset from `base_link` |

`wrist_roll_link`'s mass is 0.91169 kg = 0.761692 + 0.15, which is exactly
`hand_palm_link` folded in — a useful arithmetic check that merging did what was
expected.

## Head camera

Mounted at the URDF's own `head_rgbd_sensor_joint` origin
`(−0.079796, 0.022, 0.215172)` relative to `head_tilt_link`, with **identity
rotation in the `"world"` convention** (forward +X, up +Z).

Two things about this were only settled by measurement:

- **Use `convention="world"`, not `"ros"`.** All 16 sign combinations of
  `(±0.5, ±0.5, ±0.5, ±0.5)` were rendered and scored against coloured
  landmarks; none gave a correct forward-facing upright view. `"world"` plus
  identity did, immediately.
- **Do not trust `Camera.data.quat_w_world` or `.pos_w`.** They are stale in
  this build: they report the spawn pose and never update, even as the head
  moves. Calibrating against them produced a camera aimed backwards into the
  robot's own tablet housing — which still rendered a sharp, high-variance,
  fully-valid-depth image, of the inside of the shell.

The rendering itself is correct and does track the head. Verified: at rest, a
landmark 1.5 m ahead sits at image centre (row 0.52, col 0.51); tilting −0.9 rad
or panning +1.2 rad removes it from frame; raising the torso 0.345 m moves it
down the image to row 0.74.

Near plane is 0.02 m rather than the usual 0.05, because the sensor sits inside
the tablet housing (which spans x[−0.132, −0.051], z[0.084, 0.249] in
`head_tilt_link`'s frame).

## Measured reachable workspace

3000 uniform samples over the five arm/wrist joints, torso coupled, base at the
origin, in the `base_link` frame:

| Axis | Full envelope | p10–p90 |
|---|---|---|
| x | [+0.012, +0.627] | [+0.251, +0.596] |
| y | [−0.063, +0.219] | [−0.009, +0.177] |
| z | [+0.043, +1.418] | [+0.308, +1.174] |

Horizontal radius: [0.038, 0.633] m.

**The y envelope is strikingly asymmetric, and that is real hardware geometry.**
`hsrb4s.urdf` mounts `arm_flex_joint` at y = +0.078 off the base centreline, so
the arm sweeps to the robot's left. HSR-Reach-v0's command box was originally a
symmetric ±0.35 m guess; most of it lay outside the arm's reach entirely, and
the resulting flat success rate would have looked like an RL failure rather than
a specification error. Regenerate with `scripts/measure_workspace.py`.
