# Hardware measurement protocol — five recordings, a few minutes of robot time

What to record on the lab's HSR so that internal file analyse_hardware_logs.py (not released) can replace the
simulation's remaining guesses with measurements. **Nothing in this document requires HSRLab to run on
the robot.** It is five short teleoperation-style commands and a log.

Written because the simulation side of sim-to-real has converged and these are the items it cannot
settle (internal note sim_to_real_critical_path, §4). One of them — latency — is the largest unknown in the
entire transfer estimate.

## Before anything moves

- **Clear floor, 3 × 3 m, nothing fragile within 2 m.** Step 1 drives the base at its ceiling and
  step 2 deliberately measures how far it fails to stop.
- **The arm stays stowed and the gripper empty for all five steps.** None of these measures
  manipulation; an extended arm changes the base's load distribution and adds a collision risk for no
  benefit.
- **Someone on the e-stop, watching, for every run.** Steps 1 and 3 command sustained motion.
- **Record who ran it and on what date.** Every value these produce is going into
  `configs/robot/hsr_realistic_base.yaml` tagged VERIFIED FROM LAB SYSTEM, and a provenance tag with
  no operator and no date is not a provenance tag.

If any run behaves unexpectedly, stop and write down what happened. A surprise here is a finding —
three of the five steps exist specifically to test a prediction that could be wrong.

## What to log, and at what rate

One CSV per step, into one directory, named exactly as below. Log at the highest rate the interface
offers; **200 Hz or better for step 5**, because it measures a quantity expected to be tens of
milliseconds. 50 Hz is adequate for steps 1–4.

| file | columns |
|---|---|
| `01_forward_step.csv` | `t, cmd_vx, odom_x, odom_vx` |
| `02_stop.csv` | `t, cmd_vx, odom_x, odom_vx` |
| `03_lateral.csv` | `t, cmd_vy, base_roll_pos, odom_x, odom_y` |
| `04_spin.csv` | `t, cmd_wz, wheel_l_vel, wheel_r_vel, base_roll_pos` |
| `05_latency.csv` | `t, cmd_vx, odom_vx` |

`t` is seconds and monotonic; extra columns are ignored, so logging everything and filtering later is
fine. `cmd_*` is **the commanded value as sent**, not an echo from the controller — the whole point of
step 5 is the delay between those two things.

Sources: `odom_*` from the base odometry topic, `base_roll_pos` from the joint state of
`base_roll_joint`, `wheel_*_vel` from the joint states of `base_r_drive_wheel_joint` and
`base_l_drive_wheel_joint`.

## The five steps

### 1 — Forward step: speed ceiling and acceleration

From rest, command a constant forward velocity of **0.8 m/s** and hold it for 3 s, then stop. Log
throughout.

Gives the achievable speed ceiling and the 10–90 % acceleration. The model derives a ceiling of
**0.832 m/s** from `r × θ̇_max`; there is **no acceleration figure in the model at all**, so this is
the first measurement of it.

### 2 — Stop: how far it carries

Reach a steady **0.5 m/s**, then command exactly zero and let it coast to rest without braking
commands. Log until it is stationary.

**This is the number that should set thresholds currently chosen by hand**: the mobile tasks'
`ready_speed` (0.05 m/s) and the modular validator's `arrived` tolerance (0.012 m) were picked, not
derived. Stopping distance is UNKNOWN in the model today.

### 3 — Pure lateral: the prediction most likely to be wrong

From rest, command **pure lateral velocity of 0.2 m/s**, zero forward and zero yaw, for 3 s.

Two predictions, both falsifiable:

- **The body should move sideways on the first control step.** With the turntable axis offset
  `d = 0.110 m` from the wheel axle, the base is *instantaneously holonomic*; lateral velocity should
  not wait for the turntable.
- **The turntable should reach 80° at t = 1.3399 s**, from
  `ln tan(φ/2 + π/4) = (V/d)·t`.

If lateral motion instead ramps up as the turntable rotates, **the mechanism is not what the official
model describes and every mobile-base conclusion in this project needs revisiting.** That is why this
step is worth the floor space.

### 4 — Pure yaw: do the wheels turn?

From rest, command **pure yaw of 0.5 rad/s**, zero linear, for 2 s. Watch the wheels.

This settles the largest INFERRED element outright. The kinematics admit a solution with **the wheels
still and the turntable counter-rotating**, and that is what the simulation assumes. If the real wheels
turn, Toyota rotates the body about the axle midpoint and the V2 base model's default allocation is
wrong. Either answer is worth having; the current state is a guess.

### 5 — Latency: the number that bounds everything

With the robot at rest and logging at **200 Hz or better**, send a single forward velocity command of
0.3 m/s from a known timestamp. Repeat **at least five times** with a few seconds between, into one
file or five.

Measured in simulation: 33 ms of actuation latency costs **0.345 success**, worse on 6 of 6 seeds, and
17 ms costs 0.203. **The 33 ms is an assumption.** Until this is measured the transfer estimate has an
unbounded term in it, and this is the cheapest measurement on the list.

Repeat it because a single sample of a latency is not a latency — report the median and the spread, and
if the spread is large, that is itself a finding, since the simulation models a fixed integer delay
rather than a distribution.

## Then

```bash
python3 internal file analyse_hardware_logs.py (not released) --run outputs/hardware/<date>/
```

It prints each measured quantity beside the simulation's current assumption, flags any disagreement
beyond 15 %, and says what each one changes. It needs no Isaac Lab and no GPU.

To check the derivations before trusting them on real data:

```bash
python3 internal file analyse_hardware_logs.py (not released) --selftest
```

which synthesises logs with known answers and verifies all six recovered values. Two real bugs were
found that way while writing it, one of which would have silently reported the turntable as never
reaching 80°.

## One thing this protocol does not cover

**A force or torque ceiling on the arm chain** (`sim_to_real_critical_path.md` §5 item 6). Simulation
shows the arm pressing into the table with grip-level authority for a median 21.5 s in 20.7 % of
deployable episodes, but its force magnitudes are inflated by a known factor (N4) and cannot set the
threshold. That has to come from the robot's rated limits and be enforced in the controller, with the
trial aborting above it. It is a prerequisite for a *manipulation* trial, not for the five base
measurements here, which keep the arm stowed.
