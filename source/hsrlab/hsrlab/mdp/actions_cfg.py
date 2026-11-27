# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Action term configurations. Config-only imports: resolved before the app launches."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.actions_cfg import (
    EMAJointPositionToLimitsActionCfg,
)
from isaaclab.managers import ActionTermCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from .actions import (
        DelayedAction,
        DeltaJointPositionAction,
        HSRBaseVelocityAction,
        LatchedOpenBinaryJointPositionAction,
    )


@configclass
class HSRBaseVelocityActionCfg(ActionTermCfg):
    """Omnidirectional base command in the BASE frame: (vx, vy, yaw rate), each in [-1, 1].

    HSRLab's base is three joints -- odom_x, odom_y in the world frame, then
    odom_t -- so a joint-velocity action would be a world-frame command, which
    no real mobile base accepts. This rotates the policy's body-frame command by
    the current yaw before writing joint velocity targets.

    The speed limits are conservative placeholders, NOT measured HSR limits;
    they are recorded as such in docs/known_issues.md and should be replaced by
    the hardware's before any sim-to-real claim.
    """

    class_type: type["HSRBaseVelocityAction"] | str = "hsrlab.mdp.actions:HSRBaseVelocityAction"
    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    """[x joint, y joint, yaw joint], in that order."""
    max_lin_vel: float = 0.3
    max_ang_vel: float = 0.6
    """Action-scale ceilings, NOT the robot's envelope -- and deliberately left alone.

    PROVENANCE: self-declared. Neither value is derived from a measurement or a datasheet; they
    are the scale a policy's [-1, 1] action maps onto.

    AGAINST THE HARDWARE (docs/hardware_facts.md 12.9): the real base reaches **at least
    0.827 m/s**, so 0.3 is about **36 %** of measured capability. That gap is in the SAFE
    direction -- every command a policy can emit is well inside what the robot can do -- but it
    means a policy trained here under-uses the robot, and any "the base is too slow" conclusion
    drawn in simulation is a statement about this constant rather than about the HSR.

    NOT CHANGED, on purpose. These scales are part of the plant every published figure was
    trained and evaluated against; raising them would silently re-baseline Navigation,
    MobilePickPlace and every mobile result at once. A corrected envelope belongs in a NEW
    variant with a pre-registered question, exactly as the friction (§0t) and torso (§0y) fixes
    were handled."""
    hold_position: bool = False
    """Integrate the commanded velocity into a pose target and track it with the base's position gain.

    What a real base's odometry controller does: zero command means stay put. Needed wherever the base
    must not be pushed by the arm's contact forces, since a damping-only base slid 0.109 m under a
    grasp (docs/known_issues.md B2). Requires stiffness > 0 on the base actuator."""


@configclass
class DeltaJointPositionActionCfg(ActionTermCfg):
    """Incremental joint position targets: each action in [-1, 1] moves the joint's TARGET by at most ``step`` per env step.

    ``target_t = clamp(target_{t-1} + step * clamp(a, -1, 1))``, kept inside the soft joint limits and
    within ``max_lead`` of the measured position (anti-windup against a blocked joint).

    Unlike Isaac Lab's ``RelativeJointPositionAction``, the increment integrates on the previous
    target, not on the measured position, so a zero action holds the pose instead of sagging under
    gravity. Unlike ``JointPositionToLimits``, a policy that alternates between two outputs can move a
    target by at most ``2 * step`` per step, never across the joint's range: the bound on target
    discontinuity is a property of the interface, not something the reward has to teach.

    Deploys as a rate-limited joint trajectory stream. Step sizes are conservative placeholders,
    NOT measured HSR joint velocity limits (docs/known_issues.md N8 covers the same for the base).
    """

    class_type: type["DeltaJointPositionAction"] | str = "hsrlab.mdp.actions:DeltaJointPositionAction"
    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    step: dict[str, float] = MISSING
    """Per-joint maximum target change per env step (rad or m), keyed by joint name."""
    max_lead: float = 0.60
    """Largest allowed gap between target and measured position. The HSR arm PD is heavily damped (D/K = 0.45 s),
    so tracking 1.2 rad/s needs a ~0.54 rad lead; a tighter bound silently caps joint speed (0.1 capped it at 0.12 rad/s)."""


@configclass
class LatchedOpenBinaryJointPositionActionCfg(ActionTermCfg):
    """Binary gripper (``a < 0`` close, else open) whose OPEN command is held for ``open_hold_steps`` env steps.

    Same fields and thresholding as Isaac Lab's ``BinaryJointPositionActionCfg`` (declared here rather than
    subclassed so task configs stay importable before the app starts).

    Why (docs/known_issues.md B3): releasing a grasped object takes the hand many consecutive open commands, one
    per 1/60 s control step. A stochastic policy explores one step at a time, so an exploratory open followed by
    close only loosens the grip: it forfeits the holding rewards without ever reaching ``placed``. Measured
    2026-09-17 on the discrete-gripper arms started from recorded placed states: the trained policy keeps
    P(open) below 1e-5 on the target, i.e. it learned that opening is punished. A latched open turns one
    sampled decision into a whole release. Deploys as a discrete "open the hand" command, which is how the HSR
    gripper is driven anyway; close commands are never delayed.
    """

    class_type: type["LatchedOpenBinaryJointPositionAction"] | str = (
        "hsrlab.mdp.actions:LatchedOpenBinaryJointPositionAction"
    )
    joint_names: list[str] = MISSING
    open_command_expr: dict[str, float] = MISSING
    close_command_expr: dict[str, float] = MISSING
    open_hold_steps: int = 30
    """Env steps an open command is kept after it is issued (30 = 0.5 s at 60 Hz). Includes the issuing step."""
    permanent_after_grasp: bool = False
    """Once the object has been securely grasped and lifted (the PickPlace tracker's latched ``secure_grasp``), an
    open command keeps the hand open for the rest of the episode: release becomes a one-way decision.

    Found necessary 2026-09-17: with a 0.5 s latch the policy must ALSO keep commanding open after the latch, or
    the hand closes on the placed object again, ``placed`` stops paying and the holding rewards are already off
    (validated from placed starts: 12.7 reward/s after a latched release that recloses vs 39.7 for holding). The
    trained policies learned to avoid the table instead, hovering the object 12-15 cm above the target. On the
    robot this is a "release" command issued after a detected grasp."""
    latch_before_grasp: bool = True
    """Whether the 0.5 s open latch also applies BEFORE the object has been securely grasped.

    The latch re-arms whenever its counter runs out while open is still commanded, so a controller (or policy) that
    switches from open to close can have that close ignored for up to ``open_hold_steps - 1`` steps. Before a grasp
    exists that delay is pure cost: it mistimes the closing of the hand on the object. It was measured on the
    scripted controller, which loses a third of its grasps under the latch (mobile 0.94 -> 0.48, fixed base
    0.775 -> 0.68) purely through this path. The latch was introduced for the RELEASE decision, which
    ``permanent_after_grasp`` already makes one-way, so ``False`` keeps the plain binary gripper until the task's
    latched ``secure_grasp`` is true and the release semantics after it.

    Kept ``True`` by default so the arms trained up to 2026-09-18 keep their exact interface."""

    grasp_gate: str = "privileged"
    """Which grasp detector gates the latched release. One of:

      "privileged"      `secure_grasp`: per-finger force FILTERED TO THE OBJECT plus the true object
                        pose. The default, and what every existing PickPlace number was measured with,
                        so it stays the default for comparability. No real HSR can compute it.
      "proprioceptive"  `secure_grasp_proprioceptive`: the gripper's own opening stalls on something
                        cube-sized and the HAND then rises by the lift clearance. Joint encoders only,
                        NO CAMERA.
      "perceived"       `secure_grasp_deployable`: the span stall plus a +-20 mm perception estimate of
                        the object pose.

    Measured agreement with the privileged detector on policies trained against it, 3 seeds x 100
    episodes: privileged 0.893, proprioceptive 0.677, perceived 0.490. **"proprioceptive" is the
    deployable choice** -- it beats the camera-based variant by 0.19 while needing no camera, because
    a +-20 mm pose estimate against a 0.07 m proximity threshold is half the threshold.
    See `hsrlab.mdp.pickplace` for each substitution and why scoring stays privileged regardless."""

    freeze_joint_names: list[str] | None = None
    """With ``permanent_after_grasp``: joints whose position targets are held at their value at the moment of release
    for the rest of the episode (the arm stops once it has let go).

    Found necessary 2026-09-18: from placed starts, one-way-release policies released 4/16 times and succeeded 1/16,
    because the arm kept moving after opening and knocked the object off the target; a release followed by a still
    arm succeeds 0.969 (scripted validation). Holding rewards are off after a release, so a knocked object pays
    nothing, and lowering toward the target (where the policy opens) was learned as a bad idea. On the robot:
    release, then stop. Requires this term to be declared AFTER the arm action term, so its targets win."""


@configclass
class DelayedActionCfg(ActionTermCfg):
    """Apply ``wrapped`` ``delay_steps`` policy steps late. See :class:`DelayedAction`."""

    class_type: type["DelayedAction"] | str = "hsrlab.mdp.actions:DelayedAction"

    asset_name: str = MISSING
    """Unused by the wrapper itself; the wrapped term names its own asset. Present because
    ``ActionTermCfg`` requires it, and set from the wrapped term's asset so the two agree."""

    wrapped: ActionTermCfg = MISSING
    """The action term whose command is delayed."""

    delay_steps: int | tuple[int, int] = 2
    """Policy steps of delay: a fixed count, or an inclusive ``(min, max)`` range resampled per
    episode per environment. Must be >= 1 (a 0-step delay is no delay; omit the wrapper).

    At 60 Hz one step is 16.7 ms, so 2 steps is 33 ms. That 33 ms was chosen before anybody had
    driven the robot -- "the middle of a plausible ROS command path for the HSR" -- and it is now
    known to be optimistic: command-to-motion onset measured on the lab's HSR-C on 2026-10-09 runs
    from roughly 17 ms at the wheels to ~53-60 ms at the body, i.e. 1-3.5 steps
    (``docs/hardware_facts.md`` 9.1 and 10.6, 11 recorded base manoeuvres). A real command path
    has a SPREAD, which no single integer can express, hence the tuple form.

    The default stays 2. Changing it would silently re-plant every task that wraps an action term
    in this wrapper, including the two published latency arms that measured -0.345 at 33 ms; the
    per-task value belongs in the task config (``ACTION_DELAY_STEPS`` in
    ``tasks/manager_based/pickplace/pickplace_env_cfg.py``), where it is visible next to the
    result it produced."""


@configclass
class TorsoCoupledEMAJointPositionToLimitsActionCfg(EMAJointPositionToLimitsActionCfg):
    """:class:`~hsrlab.mdp.actions.TorsoCoupledEMAJointPositionToLimitsAction`.

    Identical to the upstream EMA action in every field; it only also writes ``torso_lift_joint``'s
    position target as ``0.5 * arm_lift``, which nothing in the task action path has ever done
    (N32). No published task uses this: it exists for the variant that pre-registers the question.
    """

    class_type: type = "hsrlab.mdp.actions:TorsoCoupledEMAJointPositionToLimitsAction"
