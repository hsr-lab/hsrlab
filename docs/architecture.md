# Architecture

## Why manager-based, not direct

HSRLab uses `ManagerBasedRLEnv`.

The brief asks for modular observations, individually-weighted and
individually-logged reward terms, configurable domain randomisation, and
curricula. Isaac Lab's manager workflow provides exactly those as first-class
config objects; the direct workflow would require reimplementing them inside a
single environment class, where they stop being separable.

This matters concretely for a benchmark. Isaac Lab's `RewardManager` logs each
term's mean contribution as `Episode_Reward/<term>`, so a reward ablation is a
config edit rather than a code change. A fused scalar reward cannot be ablated,
and a benchmark whose reward cannot be ablated cannot support controlled
comparisons.

The cost is that the direct workflow is somewhat faster per step. For a
29-DOF robot with 16 mesh colliders, physics dominates that difference.

## Why PhysX

Isaac Lab 3.0 is multi-backend (PhysX / Newton / OvPhysX). HSRLab targets
**PhysX**:

- Isaac Lab documents it as *"the historical default… production-ready… the
  reference for behavior parity"*. Newton is beta.
- Newton ships **no wheeled or mobile-base assets at all**, and no validated
  manipulation-with-gripper tasks — only reach, cabinet and dexsuite.
- Its renderer supports `rgb` and `depth` only, which forecloses segmentation
  for later perception work.
- Every empirical finding inherited from the predecessor project is
  PhysX-specific.

Physics settings are nonetheless expressed as a `PresetCfg` with `default` and
`physx` branches, so adding `newton_mjwarp` later is a config addition rather
than a refactor.

## Layout

```
HSRLab/
├── hsrlab.sh                    launcher: ISAACLAB_PATH, venv, libgomp preload
├── scripts/                     entry points (thin)
│   ├── setup_hsr_assets.py      fetch -> patch URDF -> convert to USD
│   ├── inspect_hsr.py           report the articulation as it actually is
│   ├── measure_workspace.py     FK-sample the reachable envelope
│   ├── validate_robot.py        52 assertions + 9 screenshots
│   ├── train.py / play.py       wrappers over Isaac Lab's own entry points
│   ├── evaluate.py              N-episode evaluation -> results.json/csv
│   └── benchmark.py             throughput vs num_envs
├── source/hsrlab/hsrlab/
│   ├── assets/                  vendor.py, urdf_patch.py, hsr_usd.py
│   ├── robots/hsr.py            HSR_CFG, joint groups, frames, gripper coupling
│   ├── mdp/                     observations.py, rewards.py (lazy_export)
│   ├── evaluation/              check framework, episode statistics
│   └── tasks/manager_based/
│       └── reach/               HSR-Reach-v0
├── tests/
└── docs/
```

### Dependency direction

`tasks` → `mdp` → `robots` → `assets`. Nothing points back up. A task can be
deleted without touching the robot; the robot can be used without any task
(`inspect_hsr.py`, `validate_robot.py` and `measure_workspace.py` all do).

### Scripts are thin

`train.py` and `play.py` translate an HSRLab-flavoured command line and hand
over to `isaaclab.sh train|play`. They do not reimplement training. Consequences
worth stating: checkpointing, TensorBoard/W&B logging, distributed launch,
`--resume`, and Hydra overrides all work because they are Isaac Lab's, not
HSRLab's, and they keep working when Isaac Lab changes.

## Two observation groups, from the start

- `policy` — only what a real HSR can measure: joint encoders, the commanded
  goal, the previous action.
- `privileged` — simulator ground truth: exact end-effector pose, exact error.

This split costs nothing now and makes the sim-to-real claim checkable later: if
a term is in `policy`, there has to be a sensor behind it. Retrofitting the
split after policies exist means retraining them.

## The base

Three virtual planar joints (`odom_x`, `odom_y`, `odom_t`) injected into the
URDF, with the real wheels present but undriven. This mirrors HSR's own Gazebo
model, the predecessor project, and Isaac Lab's `RIDGEBACK_FRANKA_PANDA_CFG`.

The decisive practical reason: **Isaac Lab has no holonomic action term**, and
its `NonHolonomicAction` bakes in `vy = 0`, which is wrong for HSR. Three
virtual joints plus one velocity-mode actuator group make a stock
`JointVelocityActionCfg` deliver true `(vx, vy, ω)` with no custom code.

One consequence to be aware of when adding mobile tasks: the articulation root
(`odom_root_link`) is welded to the environment origin, so **the "root frame" is
the environment frame and does not rotate with the robot**. `UniformPoseCommandCfg`
samples in that frame. For a fixed-base reach task this is exactly right; a
mobile task wanting goals relative to the moving chassis must express them
against `base_link`.

## Asset pipeline: patch XML, not USD

Fixes are applied to the URDF before conversion, not to the USD afterwards.

- `hsr_description` is Clear BSD, which permits modification. `hsr_meshes` is
  CC BY-NC-ND and is never touched.
- XML surgery is reviewable and diffable; the alternative is `pxr` edits on a
  converted stage, which is what the predecessor project did and whose module
  docstring is a multi-paragraph postmortem of how fragile that was.
- Everything then flows through Isaac Lab's stock `UrdfConverter`, so HSRLab
  does not maintain a parallel importer.

## Configuration: configclasses and Hydra, not a parallel YAML tree

HSRLab has no `configs/` directory. That is a deliberate departure from the
original project sketch, on the grounds that Isaac Lab already has a
configuration system and a second one layered on top would be a liability.

Configuration lives in `@configclass` dataclasses, and Isaac Lab wires Hydra
over them, so any field is overridable from the command line:

```bash
# Reward ablation: drop the saturating position term
./hsrlab.sh -p scripts/train.py --task HSR-Reach-v0     env.rewards.ee_position_tracking_fine.weight=0.0

# Turn the curriculum off
./hsrlab.sh -p scripts/train.py --task HSR-Reach-v0 env.curriculum=null

# Change the goal box
./hsrlab.sh -p scripts/train.py --task HSR-Reach-v0     "env.commands.ee_pose.ranges.pos_z=[0.5, 0.9]"

# Agent hyperparameters
./hsrlab.sh -p scripts/train.py --task HSR-Reach-v0 agent.algorithm.entropy_coef=0.01
```

So the brief's requirement — that task settings be configurable rather than
hard-coded — is met, and met in the form a user of any other Isaac Lab task
already knows. Named experiment variants belong as `@configclass` subclasses
registered as their own task ids (`HSR-Reach-Play-v0` is the first example),
which get type checking and IDE completion that a YAML file would not.

One Hydra caveat worth knowing: `__post_init__` does **not** re-run after
command-line overrides. Anything computed there from another field will not
recompute, so derived values must be overridden directly.

## Video and screenshots

There is no `scripts/record_video.py`. Isaac Lab's train and play entry points
already take `--video`, `--video_length` and `--video_interval` and wrap the
environment in gymnasium's recorder, and HSRLab's wrappers forward them
unchanged. Adding a parallel recorder would be a second thing to maintain that
does less.

Screenshots are a different matter and HSRLab does own that code, because the
requirement is different: `scripts/validate_robot.py` needs deterministic,
scripted views of specific robot poses, rendered headlessly, as *evidence* --
not a recording of whatever a policy happened to do. It renders from
`isaaclab.sensors.Camera` and writes PNGs with a small built-in encoder, so it
adds no image-library dependency.

## Reproducibility

Every training run records the git commit and diff, the resolved environment and
agent configs, and the seed, under
`logs/rsl_rl/<experiment>/<date>_<run_name>/`. This is Isaac Lab's own
behaviour, kept rather than replaced. Evaluation is separate from training and
takes an explicit `--seed`, because training-time statistics are collected under
exploration noise with a curriculum in flight and are not a clean measure of the
policy.
