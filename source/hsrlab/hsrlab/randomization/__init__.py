# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Domain randomisation for sim-to-real (internal note domain_randomization).

:func:`apply_domain_randomization` adds physics randomisation events and scales observation noise on an existing
task config, at one of the documented levels. Two levels are used by the Grasp sim-to-real experiment:

- ``medium`` for TRAINING;
- ``perturbed``, wider on every dimension, as a HELD-OUT evaluation of robustness. A policy is never trained on it.

What is randomised, and what deliberately is not:

- the manipulated object's mass (scale) and friction (absolute range around the nominal 1.2 static / 1.0 dynamic);
- the arm and wrist actuators' stiffness and damping (scale): the gap between a PD drive in simulation and the
  HSR's real servo tracking;
- observation noise (every policy term's existing noise, scaled).
- NOT the gripper's mass, gains or armature: gripper armature sits near a measured stability cliff
  (docs/hsr_model.md), so randomising it would test the simulator, not the policy.

Nothing here imports ``omni`` or Isaac Lab's env stack at module import time, so task configs can use it before the
simulation app starts.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg

LEVELS: dict[str, dict] = {
    "medium": {
        "object_mass_scale": (0.75, 1.25),
        "object_static_friction": (0.9, 1.5),
        "object_dynamic_friction": (0.75, 1.25),
        "arm_gain_scale": (0.8, 1.2),
        "obs_noise_scale": 2.0,
    },
    "perturbed": {
        "object_mass_scale": (0.5, 1.5),
        "object_static_friction": (0.6, 1.8),
        "object_dynamic_friction": (0.5, 1.5),
        "arm_gain_scale": (0.7, 1.3),
        "obs_noise_scale": 3.0,
    },
}


def apply_domain_randomization(env_cfg, level: str, arm_joint_names: list[str], object_name: str = "object") -> None:
    """Add randomisation events and scale policy observation noise on ``env_cfg`` in place.

    Must be called at the END of a config's ``__post_init__`` (after the scene, events and observations exist).
    ``env_cfg.observations.policy.enable_corruption`` is left as the caller set it: a training config corrupts,
    a PLAY config that wants noisy evaluation must enable it explicitly.
    """
    import hsrlab.mdp as mdp  # lazy MDP package; resolves Isaac Lab's randomisation terms on first use

    if level not in LEVELS:
        raise ValueError(f"Unknown randomisation level {level!r}; known: {sorted(LEVELS)}")
    p = LEVELS[level]
    ev = env_cfg.events
    ev.dr_object_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg(object_name),
            "static_friction_range": p["object_static_friction"],
            "dynamic_friction_range": p["object_dynamic_friction"],
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )
    ev.dr_object_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg(object_name),
            "mass_distribution_params": p["object_mass_scale"],
            "operation": "scale",
        },
    )
    ev.dr_arm_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=arm_joint_names),
            "stiffness_distribution_params": p["arm_gain_scale"],
            "damping_distribution_params": p["arm_gain_scale"],
            "operation": "scale",
        },
    )
    scale = p["obs_noise_scale"]
    for name, term in vars(env_cfg.observations.policy).items():
        noise = getattr(term, "noise", None)
        if name.startswith("_") or noise is None:
            continue
        if hasattr(noise, "n_min") and hasattr(noise, "n_max"):
            noise.n_min *= scale
            noise.n_max *= scale
        elif hasattr(noise, "std"):
            noise.std *= scale
    env_cfg.domain_randomization_level = level
