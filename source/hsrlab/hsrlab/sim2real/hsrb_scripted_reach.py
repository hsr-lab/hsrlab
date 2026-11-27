# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The G8 C1 scripted Reach reference OUTSIDE Isaac Lab, on the adapter's observation stream (deployment increment 3).

**STATUS: SOFTWARE ONLY. Never run against the robot.** Maintainer review (R12).

**What runs.** C1 = ``hsrlab.controllers.time_aware_reach.TimeAwareReach`` with ``TimeAwareCfg(vel_frac=0.72,
guard_frac=0.76)`` in the command state ``qcmd`` (G8 RESULTS, internal commit d0f6132; ``results/C1.json``
summary). The controller classes are the **unedited** ones. ``TimeAwareReach`` and its base ``TimeAwarePickPlace``
are pure torch, but their factories import four modules that need Isaac Lab at import time. Each is supplied
read-only:

| module | what the Reach path uses | supplied as |
|---|---|---|
| ``isaaclab.utils.math`` | ``quat_apply``, ``matrix_from_quat`` | a minimal module. They are only ever called on the fake env's identity base and root quaternions, where the result is convention-free; a test asserts this |
| ``hsrlab.robots.hsr`` | ``ARM_CHAIN_JOINTS``, ``TORSO_LIFT_JOINT``, ``TORSO_LIFT_RATIO`` | a module with those constants, AST-read from the frozen ``hsr.py`` (pinned by sha256 in :mod:`hsrb_reach`) |
| ``hsrlab.validation.scripted_pickplace`` | ``_ee_parent_body_from_scene`` | returns ``"wrist_roll_link"``, which is HSR-B's EE parent body; HSR-B identity is checked by the adapter |
| ``hsrlab.mdp.rewards`` | ``_pad_positions`` (PickPlace only, never called by Reach) | a function that raises |
| ``hsrlab.tasks.manager_based.physical.torso_coupling`` | ``has_torso_coupling`` | its committed source text, executed (as increment 2 does) |

These stubs are installed only into a process WITHOUT Isaac Lab (:func:`install_shims` refuses otherwise) and never
replace a real module.

**The plant model the controller reads** (:class:`FakeReachEnv`) is the calibrated HSR-B v3-dev model:
- stiffness and damping: ``hsr.py``'s arm tables overridden by the v3-dev candidate's;
- torso: k 5000, d 1000;
- velocity limits: v3-dev ``EFFECTIVE_VELOCITY_LIMITS`` (wrist_roll 1.5, the sim's value);
- soft limits: ``safety.HSRB_JOINT_LIMITS``.

On hardware the palm comes from ``fk_chain`` (there is no palm measurement); the test runs on FK too.

Per 60 Hz step (as ``run_g8.py``):
- ``a = ctrl.step()`` reads the measured q and the term's q_cmd;
- then ``BIncFSTActionPath.step(a)`` (no squash: a scripted controller, not an A3 policy).
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import os
import sys
import types
from collections.abc import Sequence

try:
    from . import hsrb_jtc as JTC
    from . import hsrb_reach as R
    from . import safety
except ImportError:  # top-level import (tests outside the package; robot without Isaac Lab)
    import hsrb_jtc as JTC  # type: ignore[no-redef]
    import hsrb_reach as R  # type: ignore[no-redef]
    import safety  # type: ignore[no-redef]

C1_CFG = {"vel_frac": 0.72, "guard_frac": 0.76, "accel_time": 0.2}
"""G8 C1 (``results/C1.json`` summary ``cfg``; ``accel_time`` is the controller default it records)."""
C1_STATE = "qcmd"
TORSO_GAINS = {"stiffness": 5.0e3, "damping": 1.0e3}
"""``hsr.py`` torso ImplicitActuatorCfg (frozen; asserted against the AST in the tests)."""
SHIM_NAMES = ("isaaclab", "isaaclab.utils", "isaaclab.utils.math", "hsrlab.robots", "hsrlab.robots.hsr",
              "hsrlab.validation", "hsrlab.validation.scripted_pickplace", "hsrlab.mdp", "hsrlab.mdp.rewards",
              "hsrlab.tasks", "hsrlab.tasks.manager_based", "hsrlab.tasks.manager_based.physical",
              "hsrlab.tasks.manager_based.physical.torso_coupling")


# ---------------------------------------------------------------------------------------------------------------
# Shims (installed only without Isaac Lab)
# ---------------------------------------------------------------------------------------------------------------


def _torch():
    import torch  # noqa: PLC0415

    return torch


def _is_identity_quat(q) -> bool:
    torch = _torch()
    ident_xyzw = torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=q.dtype)
    ident_wxyz = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=q.dtype)
    flat = q.reshape(-1, 4)
    return bool(((flat - ident_xyzw).abs().max(-1).values < 1e-12).all()
                or ((flat - ident_wxyz).abs().max(-1).values < 1e-12).all())


def _matrix_from_quat(q):
    if not _is_identity_quat(q):
        raise JTC.Refused("isaaclab.utils.math shim: only identity quaternions are supported (base frame = world)")
    torch = _torch()
    return torch.eye(3, dtype=q.dtype).expand(*q.shape[:-1], 3, 3).clone()


def _quat_apply(q, v):
    if not _is_identity_quat(q):
        raise JTC.Refused("isaaclab.utils.math shim: only identity quaternions are supported (base frame = world)")
    return v.clone()


def _hsr_constants() -> dict:
    out = {}
    for n in R._tree("source/hsrlab/hsrlab/robots/hsr.py").body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            name = n.targets[0].id
            if name in ("ARM_JOINTS", "WRIST_JOINTS", "TORSO_LIFT_JOINT", "TORSO_LIFT_RATIO"):
                out[name] = ast.literal_eval(n.value)
    out["ARM_CHAIN_JOINTS"] = out["ARM_JOINTS"] + out["WRIST_JOINTS"]       # hsr.py:60
    if tuple(out["ARM_CHAIN_JOINTS"]) != safety.ARM_CHAIN_JOINTS:
        raise JTC.Refused("hsr.py arm chain order differs from the adapter's")
    return out


def install_shims() -> None:
    """Install the stand-ins listed in the module docstring. Refuses if Isaac Lab is importable."""
    if "isaaclab" in sys.modules and not getattr(sys.modules["isaaclab"], "_hsrlab_shim", False):
        raise JTC.Refused("real Isaac Lab is loaded: use the real controller, not the shims")
    if "isaaclab" not in sys.modules and importlib.util.find_spec("isaaclab") is not None:
        raise JTC.Refused("Isaac Lab is installed in this interpreter: the shims would shadow it")
    R.verify_sources()
    R._ensure_controllers_importable()            # synthetic 'hsrlab' package entry (hsrlab/__init__ never runs)

    def mod(name, **attrs):
        if name in sys.modules and not getattr(sys.modules[name], "_hsrlab_shim", False):
            raise JTC.Refused(f"{name} already imported for real")
        m = sys.modules.get(name) or types.ModuleType(name)
        m._hsrlab_shim = True
        if name.count(".") < 3 and not hasattr(m, "__path__"):
            m.__path__ = []
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    for n in ("isaaclab", "isaaclab.utils"):
        mod(n)
    mod("isaaclab.utils.math", quat_apply=_quat_apply, matrix_from_quat=_matrix_from_quat)
    H = _hsr_constants()
    mod("hsrlab.robots")
    mod("hsrlab.robots.hsr", **H)
    mod("hsrlab.validation")
    mod("hsrlab.validation.scripted_pickplace", _ee_parent_body_from_scene=lambda env: env.ee_parent_body)

    def _pad_positions(*a, **k):
        raise JTC.Refused("hsrlab.mdp.rewards._pad_positions is PickPlace-only; not available outside Isaac")

    mod("hsrlab.mdp")
    mod("hsrlab.mdp.rewards", _pad_positions=_pad_positions)
    tc = "source/hsrlab/hsrlab/tasks/manager_based/physical/torso_coupling.py"
    ns = R._exec_defs(tc, [R._find(R._tree(tc).body, ast.FunctionDef, "has_torso_coupling")],
                      {"COUPLING_TERM": R._module_const(tc, "COUPLING_TERM")})
    for n in ("hsrlab.tasks", "hsrlab.tasks.manager_based", "hsrlab.tasks.manager_based.physical"):
        mod(n)
    mod("hsrlab.tasks.manager_based.physical.torso_coupling", has_torso_coupling=ns["has_torso_coupling"],
        COUPLING_TERM=ns["COUPLING_TERM"])


# ---------------------------------------------------------------------------------------------------------------
# The fake env (base frame = world; one env)
# ---------------------------------------------------------------------------------------------------------------


class _T:
    """An Isaac-Lab-3-style buffer: ``.torch`` is the tensor."""

    def __init__(self, t):
        self.torch = t


def plant_model() -> dict:
    """The calibrated HSR-B v3-dev plant, from committed source (hsr.py defaults overridden by the candidate)."""
    v3 = R._load_by_path("hsrlab_cand_v3", "source/hsrlab/hsrlab/profiles/candidates/hsrb_calibrated_arm_v3_dev.py")
    hsr = "source/hsrlab/hsrlab/robots/hsr.py"
    k = dict(R._module_const(hsr, "_ARM_STIFFNESS"), **v3.STIFFNESS)
    d = dict(R._module_const(hsr, "_ARM_DAMPING"), **v3.DAMPING)
    return {"stiffness": k, "damping": d, "velocity_limit": dict(v3.EFFECTIVE_VELOCITY_LIMITS),
            "torso": dict(TORSO_GAINS), "soft_limits": dict(safety.HSRB_JOINT_LIMITS), "profile": v3.NAME}


class FakeReachEnv:
    """What ``TimeAwareReach`` reads, filled from the observation stream, the BIncFST term and the v3-dev plant."""

    ee_parent_body = "wrist_roll_link"

    def __init__(self, path: R.BIncFSTActionPath, q_meas: Sequence[float], goal_b: Sequence[float]):
        torch = _torch()
        self.torch, self.path = torch, path
        self.device, self.num_envs, self.step_dt = "cpu", 1, 1.0 / R.POLICY_HZ
        P = self.plant = plant_model()
        joints = list(safety.ARM_CHAIN_JOINTS) + ["torso_lift_joint"]
        env = self

        class _Data:
            def __init__(self):
                z = torch.zeros
                self._q = z(1, 6)
                self.soft_joint_pos_limits = _T(torch.tensor([[list(P["soft_limits"][j]) for j in joints[:5]] + [[0.0, 0.345]]]))
                self.joint_vel_limits = _T(torch.tensor([[P["velocity_limit"][j] for j in joints[:5]] + [0.1]]))
                self.joint_stiffness = _T(torch.tensor([[P["stiffness"][j] for j in joints[:5]] + [P["torso"]["stiffness"]]]))
                self.joint_damping = _T(torch.tensor([[P["damping"][j] for j in joints[:5]] + [P["torso"]["damping"]]]))
                self.body_pos_w = _T(z(1, 1, 3))
                self.body_quat_w = _T(torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]))
                self.root_pos_w = _T(z(1, 3))
                self.root_quat_w = _T(torch.tensor([[0.0, 0.0, 0.0, 1.0]]))

            @property
            def joint_pos(self):
                return _T(self._q)

            @property
            def joint_pos_target(self):                  # C1 state "qcmd": the term's accepted command
                t = self._q.clone()
                t[:, :5] = env.path.state.q_cmd
                return _T(t)

        class _Robot:
            joint_names = joints

            def __init__(self):
                self.data = _Data()

            def find_joints(self, names, preserve_order=True):
                names = [names] if isinstance(names, str) else list(names)
                return [joints.index(n) for n in names], names

            def find_bodies(self, name):
                if name != "base_link":
                    raise KeyError(name)
                return [0], [name]

        class _Frame:
            def __init__(self):
                self.data = types.SimpleNamespace(target_pos_w=_T(torch.zeros(1, 1, 3)),
                                                  target_quat_w=_T(torch.tensor([[[0.0, 0.0, 0.0, 1.0]]])))

        class _Term:
            def __init__(self, p):
                self.cfg, self.is_bounded_relative, self._p = types.SimpleNamespace(), True, p

            @property
            def q_cmd(self):
                return self._p.state.q_cmd

            @property
            def delta(self):
                return self._p.state.delta

        self.robot, self.frame = _Robot(), _Frame()
        self.scene = _Scene({"robot": self.robot, "ee_frame": self.frame}, torch.zeros(1, 3))
        coupling = types.SimpleNamespace(is_torso_lift_coupling=True)
        terms = {"arm_action": _Term(path), "arm_command_path": object(), "arm_servo_delay": object(),
                 "torso_coupling": coupling}
        self.action_manager = types.SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__)
        self._goal = torch.zeros(1, 7)
        self.command_manager = types.SimpleNamespace(get_command=lambda name: self._goal)
        self.set_state(q_meas)
        self.set_goal(goal_b)

    def set_state(self, q_meas: Sequence[float]) -> None:
        from hsrlab.controllers.time_aware_pickplace import fk_chain  # noqa: PLC0415

        torch = self.torch
        q = torch.tensor([list(q_meas)], dtype=torch.float32)
        self.robot.data._q[:, :5] = q
        self.robot.data._q[:, 5] = 0.5 * q[:, 0]                    # torso mimic
        self.frame.data.target_pos_w.torch[:, 0, :] = fk_chain(q.double())["palm_pos"].float()

    def set_goal(self, goal_b: Sequence[float]) -> None:
        self._goal[0, :3] = self.torch.tensor(list(goal_b), dtype=self.torch.float32)
        self._goal[0, 3:] = self.torch.tensor([0.0, 0.0, 0.0, 1.0])


class _Scene(dict):
    def __init__(self, items, env_origins):
        super().__init__(items)
        self.env_origins = env_origins


# ---------------------------------------------------------------------------------------------------------------
# The reference
# ---------------------------------------------------------------------------------------------------------------


class ScriptedReachC1:
    """``step(q_meas) -> action`` for the BIncFST path; the controller itself is the unedited ``TimeAwareReach``."""

    def __init__(self, path: R.BIncFSTActionPath, q_meas: Sequence[float], goal_b: Sequence[float],
                 cfg: dict | None = None):
        """``cfg`` overrides :data:`C1_CFG` keys (design review: the HSR-B session runs vel_frac 0.60, from its
        pinned ``session.json``). The default is the frozen G8-C1 configuration, unchanged."""
        install_shims()
        from hsrlab.controllers import time_aware_pickplace as tap  # noqa: PLC0415
        from hsrlab.controllers import time_aware_reach as tr  # noqa: PLC0415

        self.env = FakeReachEnv(path, q_meas, goal_b)
        tcfg = tap.TimeAwareCfg()
        for k, v in dict(C1_CFG, **(cfg or {})).items():
            setattr(tcfg, k, v)
        self.ctrl = tr.TimeAwareReach(self.env, tcfg)

    def step(self, q_meas: Sequence[float]) -> list[float]:
        self.env.set_state(q_meas)
        a = self.ctrl.step()
        return [float(x) for x in a[0, :5]]

    def describe(self) -> dict:
        return self.ctrl.describe(0)
