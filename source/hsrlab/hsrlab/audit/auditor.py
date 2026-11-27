# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Orchestration for ``scripts/audit_robot.py``: resolve the target, run the layers, build a Report."""

from __future__ import annotations

import importlib
import os

from . import rules as R
from .report import Finding, Report

#: Profile name -> representative Play task id (contract names).
PROFILE_TASKS = {
    "benchmark": "HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0",   # canonical PickPlace EMA eval id (release_v0.1 §2)
    "physical": "HSR-PickPlace-Physical-Play-v1",
}


def resolve_task(robot: str) -> str:
    return PROFILE_TASKS.get(robot, robot)


def env_cfg_class(task_id: str):
    import gymnasium as gym

    import hsrlab.tasks  # noqa: F401  registers every id (and, if present, the physical package)

    if task_id not in gym.registry:
        raise KeyError(task_id)
    ep = gym.registry[task_id].kwargs["env_cfg_entry_point"]
    if callable(ep):
        return ep
    mod, cls = ep.split(":")
    return getattr(importlib.import_module(mod), cls)


def plant_of(usd_path: str) -> str:
    b = os.path.basename(str(usd_path))
    for p in ("hsrc_v2", "hsrc1s", "hyb_bbody_chand", "hyb_cbody_bhand", "hyb_c_bhandinertia", "hsrb4s"):
        if b.startswith(p):
            return p
    return f"unknown ({b})"


def profile_tag(cfg) -> str | None:
    """The tag ``hsrlab.profiles.physical_v1.apply_physical_v1`` sets (``env_cfg.robot_profile``), if any.

    Untagged cfgs return None (``profile_of`` would say benchmark-v0 for every untagged cfg, which hides
    the -v1 eval variants that carry the physical arm table without the tag)."""
    v = getattr(cfg, "robot_profile", None)
    return v if isinstance(v, str) else None


def detect_profile(cfg, asset_arm_lift: float | None) -> tuple[str, str]:
    """``(profile, how)``."""
    tag = profile_tag(cfg)
    if tag:
        return tag, "profiles tag robot_profile"
    table = cfg.scene.robot.actuators["arm"].velocity_limit_sim
    prof = R.arm_profile(table, asset_arm_lift)
    how = "untagged; inferred from the arm velocity table" + (" + built asset arm_lift" if table is None else "")
    if table is None and asset_arm_lift is None:
        how += " (asset not read: assumed the v0.1 asset)"
    return prof, how


def header_for(task_id: str, cfg) -> dict:
    hz = 1.0 / (cfg.sim.dt * cfg.decimation)
    return {
        "task": task_id,
        "env cfg": f"{type(cfg).__module__}:{type(cfg).__name__}",
        "plant": plant_of(cfg.scene.robot.spawn.usd_path),
        "asset": str(cfg.scene.robot.spawn.usd_path),
        "control": f"{hz:.1f} Hz (sim dt {cfg.sim.dt:.6g} s x decimation {cfg.decimation})",
        "label": "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE (tool output, not a result)",
    }


def run_config_only(task_id: str, level: str) -> Report:
    from .config_layer import check_config
    from .provenance import check_provenance

    cfg = env_cfg_class(task_id)()
    rep = Report(target=task_id, level=level, header=header_for(task_id, cfg))
    rep.add(*check_config(cfg, task_id))
    prof, how = detect_profile(cfg, None)
    rep.header["profile"] = f"{prof} ({how}; built layer not run)"
    rep.add(*check_provenance(None, prof, cfg, plant_of(cfg.scene.robot.spawn.usd_path)))
    rep.add(Finding("Provenance", "built layer", "skipped (--config-only): PhysX values, masses, inertias and the "
                    "asset's own velocity limits were NOT read", "advisory"))
    return rep


def run_full(task_id: str, level: str, num_envs: int = 1) -> Report:
    """Config + built layers. Requires a running SimulationApp."""
    import gymnasium as gym

    from .built_layer import body_extents, built_summary, check_built, read_articulation
    from .config_layer import check_config
    from .provenance import check_provenance

    cls = env_cfg_class(task_id)
    cfg = cls()
    cfg.scene.num_envs = max(1, min(4, num_envs))
    rep = Report(target=task_id, level=level, header=header_for(task_id, cfg))
    env = gym.make(task_id, cfg=cfg).unwrapped
    try:
        env.reset()
        robot = env.scene["robot"]
        snap = read_articulation(robot)
        rep.add(*check_config(cfg, task_id, joints=snap["joints"]))
        root = robot.cfg.prim_path.replace("env_.*", "env_0").replace("{ENV_REGEX_NS}", "/World/envs/env_0")
        try:
            ext = body_extents(root, snap["bodies"])
        except Exception as e:  # pragma: no cover - geometry is a refinement, never a blocker
            ext = None
            rep.add(Finding("Provenance", "body extents", f"not computed ({type(e).__name__}: {e}); "
                            "radius-of-gyration check falls back to 0.5 m", "info", layer="built"))
        sensors = {k: type(v).__name__ for k, v in env.scene.sensors.items()}
        upath = R.urdf_for_usd(cfg.scene.robot.spawn.usd_path)
        urdf = R.parse_urdf(upath) if upath else None
        rep.header["source URDF"] = upath or "not found next to the asset (vendor table used)"
        rep.add(*check_built(snap, cfg, ext, sensors, urdf=urdf))
        lift = snap["max_velocity"][snap["joints"].index("arm_lift_joint")] if "arm_lift_joint" in snap["joints"] else None
        prof, how = detect_profile(cfg, lift)
        rep.header["profile"] = f"{prof} ({how})"
        rep.header["actor obs dim / action dim"] = (f"{tuple(env.observation_manager.group_obs_dim['policy'])} / "
                                                    f"{env.action_manager.total_action_dim}")
        rep.add(*check_provenance(snap, prof, cfg, plant_of(cfg.scene.robot.spawn.usd_path), urdf))
        rep.built = {"joints": built_summary(snap), "extents": ext}
    finally:
        env.close()
    return rep
