# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The ``physical-v1`` robot profile: ``apply_physical_v1(env_cfg)``.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Not a claim of hardware fidelity: it encodes only
what the provenance record (``configs/robot/hsr_physical_v1_provenance.yaml``) backs with evidence,
and reports everything else there without encoding it.

What it changes against ``benchmark-v0``, and nothing else:

* the arm actuator's ``velocity_limit_sim`` = the FULL vendor table -- arm_lift 0.2 m/s (prismatic;
  benchmark-v0's converted asset carries the 11.459 unit error, N45) plus the four revolute joints
  restated at their vendor values (1.2 / 2.0 / 1.5 / 1.5 rad/s). Always the full table: a dict naming
  only arm_lift makes Isaac Lab write 0.0 to the other joints of the group (measured,
  ``tasks/manager_based/arm_lift_v1.py``).

* the base actuator group's ``velocity_limit_sim`` = the FULL table of the virtual planar joints at
  their INTENDED caps (odom_x / odom_y 2.0 m/s, odom_t 3.0 rad/s; ``assets/urdf_patch.py``
  ``_PLANAR_LINEAR_VELOCITY`` / ``_PLANAR_ANGULAR_VELOCITY``). The v0 asset builds odom_x/odom_y at
  114.592 (2.0 x 180/pi): the same prismatic-joint unit error as N45. The v0 asset keeps it.
* the torso actuator group's ``velocity_limit_sim`` = {torso_lift_joint: 0.1 m/s} (vendor, hsrb4s.urdf:445);
  the v0 asset builds 5.7296 (0.1 x 180/pi). Under physical-v1 the mimic already bounds the torso to
  0.5 x arm_lift's 0.2 = 0.1 m/s, so this cap restates rather than changes the motion.

What it deliberately does NOT do (see ``docs/physical_profile.md``): no base lag/stopping model (the
virtual planar base stays ABSTRACTED), no grip-force value (UNKNOWN), no action delay or pose noise
(those are ``stress`` modules), no fix of N32 (torso target), no friction binding.

The cfg is mutated in place (never rebuilt -- rebuilding the robot silently reinstates actuator
defaults, N42) and tagged ``env_cfg.robot_profile = "physical-v1"``.
"""

from __future__ import annotations

from hsrlab.tasks.manager_based.arm_lift_v1 import ARM_VELOCITY_LIMITS_V1
from hsrlab.tasks.manager_based.pickplace.pickplace_env_cfg import VELOCITY_LIMITS_DECLARED

from hsrlab.assets import urdf_patch as _urdf_patch

from . import provenance as _prov

PROFILE_NAME = "physical-v1"
BENCHMARK_PROFILE_NAME = "benchmark-v0"
LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"

#: The arm table physical-v1 writes. Reused from ``arm_lift_v1`` so there is one source in code.
ARM_VELOCITY_LIMITS: dict[str, float] = dict(ARM_VELOCITY_LIMITS_V1)

#: The base group's intended caps (the planar joints' URDF values, which the importer mis-converts for the
#: two prismatic ones). Full table for every joint of the group.
BASE_VELOCITY_LIMITS: dict[str, float] = {
    "odom_x_joint": _urdf_patch._PLANAR_LINEAR_VELOCITY,
    "odom_y_joint": _urdf_patch._PLANAR_LINEAR_VELOCITY,
    "odom_t_joint": _urdf_patch._PLANAR_ANGULAR_VELOCITY,
}
#: The torso group's vendor cap (hsrb4s.urdf:445, velocity=0.1, prismatic). Its group has one joint.
TORSO_VELOCITY_LIMITS: dict[str, float] = {"torso_lift_joint": 0.1}

#: Parent tables this profile may replace: none set (Reach, Grasp, the canonical EMA PickPlace) or
#: the v0 declared table with its arm_lift unit error. Anything else means the parent was changed
#: and the profile's assumptions no longer hold.
ACCEPTED_PARENT_TABLES = (None, dict(VELOCITY_LIMITS_DECLARED))

#: Provenance key of each arm joint's limit.
PROVENANCE_KEYS = {j: f"arm.velocity_limit.{j}" for j in ARM_VELOCITY_LIMITS}
#: Provenance keys of the base and torso tables (mapping-valued for the base).
BASE_PROVENANCE_KEY = "base.virtual_joint_velocity_caps"
TORSO_PROVENANCE_KEY = "arm.velocity_limit.torso_lift_joint"


def provenance_mismatches(path: str | None = None) -> list[str]:
    """Differences between :data:`ARM_VELOCITY_LIMITS` and the provenance record (empty = agree).

    Also checks that the record's ``set_by_physical_v1`` entries are exactly these five.
    """
    prov = _prov.load_provenance(path)
    out = []
    for joint, key in PROVENANCE_KEYS.items():
        e = prov.get(key)
        if e is None:
            out.append(f"{key} missing from provenance")
            continue
        if e.value != ARM_VELOCITY_LIMITS[joint]:
            out.append(f"{key}: provenance {e.value!r} != code {ARM_VELOCITY_LIMITS[joint]!r}")
        if not e.set_by_physical_v1:
            out.append(f"{key}: not marked set_by_physical_v1")
    base = prov.get(BASE_PROVENANCE_KEY)
    want_base = {"linear": BASE_VELOCITY_LIMITS["odom_x_joint"], "angular": BASE_VELOCITY_LIMITS["odom_t_joint"]}
    if base is None or base.value != want_base or not base.set_by_physical_v1:
        out.append(f"{BASE_PROVENANCE_KEY}: provenance {getattr(base, 'value', None)!r} != code {want_base!r} "
                   "or not marked set_by_physical_v1")
    torso = prov.get(TORSO_PROVENANCE_KEY)
    if torso is None or torso.value != TORSO_VELOCITY_LIMITS["torso_lift_joint"] or not torso.set_by_physical_v1:
        out.append(f"{TORSO_PROVENANCE_KEY}: provenance {getattr(torso, 'value', None)!r} != code "
                   f"{TORSO_VELOCITY_LIMITS['torso_lift_joint']!r} or not marked set_by_physical_v1")
    expected = set(PROVENANCE_KEYS.values()) | {BASE_PROVENANCE_KEY, TORSO_PROVENANCE_KEY}
    marked = {e.key for e in prov.values() if e.set_by_physical_v1}
    if marked != expected:
        out.append(f"set_by_physical_v1 entries {sorted(marked)} != {sorted(expected)}")
    return out


def apply_physical_v1(env_cfg):
    """Apply the physical-v1 profile to an env cfg, in place, after the parent's ``__post_init__``.

    Raises:
        AssertionError: the parent already carries a velocity table other than ``None`` or the v0
            ``VELOCITY_LIMITS_DECLARED`` (so this would silently overwrite an unknown choice, or the
            profile was already applied), or the code table and the provenance record disagree.
    """
    drift = provenance_mismatches()
    if drift:
        raise AssertionError("physical-v1 code and provenance disagree: " + "; ".join(drift))
    arm = env_cfg.scene.robot.actuators["arm"]
    current = arm.velocity_limit_sim
    current_cmp = dict(current) if isinstance(current, dict) else current
    if current_cmp not in ACCEPTED_PARENT_TABLES:
        raise AssertionError(
            f"the arm actuator already carries velocity_limit_sim={current!r}; physical-v1 accepts only None or "
            f"the v0 VELOCITY_LIMITS_DECLARED table. Either the parent changed or the profile was applied twice.")
    if getattr(env_cfg, "robot_profile", BENCHMARK_PROFILE_NAME) == PROFILE_NAME:
        raise AssertionError("physical-v1 was already applied to this cfg")
    acts = env_cfg.scene.robot.actuators
    for group, table in (("base", BASE_VELOCITY_LIMITS), ("torso", TORSO_VELOCITY_LIMITS)):
        act = acts[group]
        if act.velocity_limit_sim is not None:
            raise AssertionError(f"the {group} actuator already carries velocity_limit_sim={act.velocity_limit_sim!r}; "
                                 "physical-v1 assumes the asset's (mis-converted) limits are the only ones")
        if sorted(act.joint_names_expr) != sorted(table):
            raise AssertionError(f"the {group} actuator holds {act.joint_names_expr}, not exactly {sorted(table)}: "
                                 "a partial velocity table would zero the others")
    arm.velocity_limit_sim = dict(ARM_VELOCITY_LIMITS)
    acts["base"].velocity_limit_sim = dict(BASE_VELOCITY_LIMITS)
    acts["torso"].velocity_limit_sim = dict(TORSO_VELOCITY_LIMITS)
    env_cfg.robot_profile = PROFILE_NAME
    return env_cfg


def profile_of(env_cfg) -> str:
    """``"physical-v1"`` for a cfg this profile was applied to, else ``"benchmark-v0"``."""
    return getattr(env_cfg, "robot_profile", BENCHMARK_PROFILE_NAME)


def encoded_parameters(path: str | None = None) -> dict[str, object]:
    """Provenance key -> value of everything ``apply_physical_v1`` writes."""
    return {e.key: e.value for e in _prov.entries(set_by_physical_v1=True, path=path)}


__all__ = ["ARM_VELOCITY_LIMITS", "BASE_VELOCITY_LIMITS", "TORSO_VELOCITY_LIMITS", "LABEL", "PROFILE_NAME", "apply_physical_v1", "encoded_parameters",
           "profile_of", "provenance_mismatches"]
