# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Where a number came from: machine, software stack, and physics settings.

Every evaluation result carries this block. The same checkpoint scores
differently on different machines -- HSR-Grasp-v0 seed 43 reads 0.87 on the
aarch64 development machine and 0.82 on the x86 RTX 3090 node under an
identical protocol -- so a success rate without its platform is not a
reproducible claim. See internal note cross_machine_reproducibility.
"""

from __future__ import annotations

import os
import platform
import socket
import subprocess
from datetime import datetime, timezone
from importlib import metadata


def _run(cmd: list[str], cwd: str | None = None) -> str | None:
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _git(path: str) -> dict:
    head = _run(["git", "rev-parse", "HEAD"], cwd=path)
    dirty = _run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=path)
    return {"commit": head, "dirty": bool(dirty) if dirty is not None else None,
            "describe": _run(["git", "describe", "--tags", "--always"], cwd=path)}


def _cpu_model() -> str | None:
    text = _run(["lscpu"])
    if text:
        for line in text.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def _gpu() -> dict:
    q = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    names = [row.split(", ") for row in q.splitlines()] if q else []
    return {
        "devices": [{"name": n[0], "driver": n[1], "memory": n[2]} for n in names if len(n) == 3],
        "cuda_visible_devices": visible,
    }


def _physics(env_cfg) -> dict | None:
    if env_cfg is None:
        return None
    sim = env_cfg.sim
    physics = getattr(sim, "physics", None)
    try:
        physics_repr = physics.to_dict() if hasattr(physics, "to_dict") else repr(physics)
    except Exception:  # noqa: BLE001 -- provenance must never break an evaluation
        physics_repr = repr(physics)
    return {
        "sim_dt": sim.dt,
        "decimation": env_cfg.decimation,
        "control_dt": sim.dt * env_cfg.decimation,
        "render_interval": sim.render_interval,
        "device": getattr(sim, "device", None),
        "physics": physics_repr,
    }


HSRLAB_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))


def hsrlab_git() -> dict:
    return _git(HSRLAB_ROOT)


def dirty_tree_refusal(git: dict, allow_dirty: bool) -> str | None:
    """The message to refuse an evaluation with, or None to let it run.

    A result from a dirty tree records a commit that is not the code that produced it. Four of the
    25 evaluations audited for benchmark gap A5 were like that, and their exact code is
    unrecoverable (the internal benchmark plan A11). Recording the flag did not prevent it;
    refusing does. ``--allow_dirty`` exists for development runs, and the result says it was used.
    An unknown state (git unavailable) is refused too: it cannot be told apart from dirty.
    """
    if allow_dirty or git.get("dirty") is False:
        return None
    state = "has uncommitted changes to tracked files" if git.get("dirty") else "could not be checked"
    return (f"the HSRLab tree at {HSRLAB_ROOT} {state}, so the commit this result would record "
            f"({git.get('commit')}) is not the code that produced it. Commit first, or pass "
            "--allow_dirty for a development run that will never be quoted.")


def collect(env_cfg=None) -> dict:
    """Return the provenance block. Cheap, and safe to call after the app has launched."""
    import torch

    try:
        import isaaclab

        isaaclab_src = os.path.dirname(os.path.dirname(os.path.abspath(isaaclab.__file__)))
    except ImportError:
        isaaclab_src = None
    os_release = {}
    if os.path.isfile("/etc/os-release"):
        with open("/etc/os-release") as f:
            os_release = dict(line.rstrip().split("=", 1) for line in f if "=" in line)
    return {
        # UTC. Without it an evaluation can only be dated by file mtime, which any copy destroys (A11).
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "cpu_arch": platform.machine(),
        "cpu_model": _cpu_model(),
        "os": os_release.get("PRETTY_NAME", "").strip('"') or platform.platform(),
        "kernel": platform.release(),
        "gpu": _gpu(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "isaacsim": _version("isaacsim"),
        "isaaclab": _version("isaaclab"),
        "isaaclab_git": _git(isaaclab_src) if isaaclab_src else None,
        "rsl_rl_lib": _version("rsl-rl-lib"),
        "hsrlab_git": hsrlab_git(),
        "physics": _physics(env_cfg),
    }
