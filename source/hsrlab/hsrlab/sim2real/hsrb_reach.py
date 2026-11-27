# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSR-B Reach: observation assembly and the BIncFST action path, outside Isaac Lab (deployment increment 2).

**STATUS: SOFTWARE ONLY. Never run against the robot.** Maintainer review. It feeds
:class:`hsrlab.sim2real.hsrb_jtc.HsrbArmCommander` (increment 1) and is driven, in dry-run only, by
internal file hsrb_reach_dryrun.py (not released) over a joint-state stream read from a FILE.

**Task family.** ``HSRX-Reach-HSRB-CalArm-v3-BIncFST-*`` (``fst_tasks.S1``). Its observation and action definitions
are spread over frozen and experiment files that import Isaac Lab at module level. Nothing here copies or edits that
code. Instead:

* **Observation layout** (:data:`REACH_POLICY_LAYOUT`). Derived once from the committed cfg source and pinned.
  - The policy group is ``reach_env_cfg.ObservationsCfg.PolicyCfg``, in declaration order and concatenated:
    joint_pos_rel(5), joint_vel_rel(5), pose_command(7), actions(5) = 22. Physical-v1/v1.1, v3, BIncFS and BIncFST
    add no policy term.
  - The auxiliary action terms (command path, servo delay, torso coupling) have ``action_dim`` 0, so
    ``last_action`` is the 5-D arm action.
  - ``joint_pos_rel`` subtracts ``hsr.HOME_JOINT_POS`` (the articulation ``init_state``).
  - ``pose_command`` is Isaac Lab 3.0's ``UniformPoseCommand.command`` = [pos_b (3), quat (x, y, z, w)], with the
    orientation held at identity (roll = pitch = yaw = 0).
  - :data:`LAYOUT_SHA256` is the sha256 of the canonical JSON of the layout. A run config must name it.
  - :func:`verify_sources` refuses if any defining file differs from :data:`SOURCE_SHA256`.
* **Action path** (:class:`BIncFSTActionPath`, 60 Hz):
  1. policy mean a;
  2. A3 squash ``a := 0.8 * tanh(a / 0.8)`` (``a3_ppo.squash``; the squash is in the training VecEnv wrapper, not the
     actor, so a deployed actor needs it applied here);
  3. the frozen bounded-relative update (``relative_action.RelativeCommand``);
  4. the floor-safe projection ``fs_tasks.FloorSafeBoundedRelative.process_actions`` on clearance
     ``geom.CompleteGeometry.clearance(q) - (M_FLOOR + DELTA_TRACK)`` (``fst_tasks``, geometry v2 npz pinned by
     sha256);
  5. q_cmd.

  The functions and the method are **executed from the committed source text** (AST-extracted, read-only) against a
  minimal state object, so the semantics are the frozen ones byte for byte. ``fk_chain`` is imported read-only from
  ``hsrlab.controllers.time_aware_pickplace`` through a synthetic ``hsrlab`` package entry, so ``hsrlab/__init__.py``
  (which needs Isaac Lab) is not executed.

  Every :data:`SEND_EVERY`-th step, q_cmd goes to the commander (DEPLOYMENT semantics ``stream-20hz-tfs1of20``,
  ``command_path/semantics.py``).

What this path does NOT reproduce:
* the sim's servo model, the emulated JTC and the torso coupling (the real HSR-B performs them);
* observation noise (off at evaluation, as in the Play cfg).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import os
import sys
import types
from collections.abc import Callable, Sequence

try:
    from . import hsrb_jtc as JTC
    from . import safety
except ImportError:  # top-level import (tests outside the package; robot without Isaac Lab)
    import hsrb_jtc as JTC  # type: ignore[no-redef]
    import safety  # type: ignore[no-redef]

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(_HERE, "..", "..", "..", ".."))
"""Repository root (``source/hsrlab/hsrlab/sim2real`` -> four levels up)."""

# ---------------------------------------------------------------------------------------------------------------
# Pinned sources (origin/v0.2-dev b18d8bc; last commit of each file in the comment)
# ---------------------------------------------------------------------------------------------------------------

SOURCE_SHA256: dict[str, str] = {
    # observation definition
    "source/hsrlab/hsrlab/tasks/manager_based/reach/reach_env_cfg.py":
        "ff13b1319a3eee5cc0176a18181ba58f78afc05c280ee21ce22d31d8f245d27f",          # frozen
    "source/hsrlab/hsrlab/tasks/manager_based/physical/physical_env_cfg.py":
        "253e1ac8ee2bcb562f02d2355c7db150484bcc88d95a3dd53ed46fb3723d6588",    # frozen
    "source/hsrlab/hsrlab/robots/hsr.py":
        "d5444ff263aeb28e36668b33255f6284e3178f8e863a33ae26f1a484647ea849",                                       # frozen (HOME_JOINT_POS)
    "source/hsrlab/hsrlab/mdp/commands.py":
        "7f7b7747f97cd00bd7f1e7328b435de0ba860bba3733fd27352c2c88cdf766e8",                                     # frozen (PositionGoalCommand)
    "source/hsrlab/hsrlab/command_path/action.py":
        "449330592ab9d9bbabbfbc48302ccaa88cec961029811b0e26c7954fbe8325ad",                              # action_dim 0
    "source/hsrlab/hsrlab/command_path/delay.py":
        "614d426d3048117c885c3846ccff69f7e5e7c59e03b92dc4698e2287c72ed9e7",                               # action_dim 0
    "source/hsrlab/hsrlab/tasks/manager_based/physical/torso_coupling.py":
        "72c25a741f17b82df2fd6d4a1a9c4701e2becf46fe25967c87e0b750bb325a20",      # action_dim 0 (frozen)
    # action path
    "source/hsrlab/hsrlab/tasks/manager_based/physical/relative_action.py":
        "7feb71b86aa12da52093784ecc6253baf41f60a49d99358e7b7945e62dbfd52b",     # frozen
    "source/hsrlab/hsrlab/controllers/time_aware_pickplace.py":
        "681a3ce5d237c2ca5e289652f1da7f83b91c4bc5f9c83641102737335d996e12",                 # fk_chain
    "source/hsrlab/hsrlab/controllers/release_retreat.py":
        "d2595f8967fca17e5f3108da004780fae5f9fe5b352ef620a9d000b716537161",                      # imported by the above
    "source/hsrlab/hsrlab/command_path/semantics.py":
        "4a3bc7a259b37b82a3660444ae3edd80c869070bb822a85a1a9dc656454a7e66",                           # DEPLOYMENT
    "experiments/reach/2026-11-11-reach-floor-safe-projection/fs_tasks.py":
        "2f5bb569ffca78797ae86f2102ec3ab193396dc40a9e4291770b485e4b218b03",     # projection rule, BISECT
    "experiments/reach/2026-11-11-hsrb-calarm-v3-bincfs/v3fs_tasks.py":
        "a46865b357644f59fc5a22e2ba9082701f51ec9ef4ed2fe194acb6587aa2a114",         # EXPECTED_DQ_MAX
    "experiments/reach/2026-11-12-reach-floor-safe-tracking/fst_tasks.py":
        "eb8842bf73ef22fa181f03b881caffa3fc9997fc746c0b3c8fb9888fb55b41c0",      # M_FLOOR, DELTA_TRACK
    "experiments/reach/2026-11-12-reach-floor-safe-tracking/geom.py":
        "00879a6ef62fe69bbdc04dfc1117077e81b12ec5c3d11da2c768182d49534ff4",           # CompleteGeometry
    "experiments/reach/2026-11-12-reach-ppo-training-prereg/a3_ppo.py":
        "1ab139607b8221c4160b108dc3590a7035b10f83d5af0194a87a237181df9e11",         # A3 squash
}
"""Filled by ``python3 -B hsrb_reach.py --pin`` and committed; :func:`verify_sources` refuses any drift."""

GEOMETRY_V2_SHA256 = "24fb03c7e363ac971b0e25b52243c17a1b305fcacb4f669d340ef5e609d954a1"
"""``fst_tasks.GEOMETRY_V2_SHA256`` (re-read from the source by :func:`frozen_constants`, which asserts equality)."""

POLICY_HZ = 60.0
SEND_EVERY = 3
"""DEPLOYMENT = ``stream-20hz-tfs1of20`` (``command_path/semantics.py:142``): one message every 3 policy steps."""

# ---------------------------------------------------------------------------------------------------------------
# Observation layout
# ---------------------------------------------------------------------------------------------------------------

REACH_POLICY_LAYOUT: dict = {
    "task_family": "HSRX-Reach-HSRB-CalArm-v3-BIncFST",
    "group": "policy",
    "concatenate": True,
    "terms": [
        {"name": "joint_pos", "func": "joint_pos_rel", "dim": 5, "joints": list(safety.ARM_CHAIN_JOINTS)},
        {"name": "joint_vel", "func": "joint_vel_rel", "dim": 5, "joints": list(safety.ARM_CHAIN_JOINTS)},
        {"name": "pose_command", "func": "generated_commands", "dim": 7, "command": "ee_pose",
         "frame": "robot root (odom_root_link = base_link at the origin)", "quat_order": "xyzw",
         "orientation": [0.0, 0.0, 0.0, 1.0]},
        {"name": "actions", "func": "last_action", "dim": 5, "what": "previous A3-squashed arm action"},
    ],
    "default_joint_pos": {"arm_lift_joint": 0.0, "arm_flex_joint": -0.05, "arm_roll_joint": 0.0,
                          "wrist_flex_joint": 0.0, "wrist_roll_joint": 0.0},
    "default_joint_vel": 0.0,
    "noise": "none (evaluation / Play)",
    "dim": 22,
}


def layout_sha256(layout: dict = REACH_POLICY_LAYOUT) -> str:
    return hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


LAYOUT_SHA256 = layout_sha256()


def assemble_obs(q: Sequence[float], qd: Sequence[float], goal_b: Sequence[float], last_action: Sequence[float],
                 state_age_s: float, stale_s: float = safety.JOINT_STATES_STALE_S) -> list[float]:
    """The 22-D policy observation, or :class:`hsrb_jtc.Refused` (stale state, non-finite, wrong width)."""
    if -1e-6 <= state_age_s < 0.0:      # clock rounding between the stream stamps and the control clock, not a future sample
        state_age_s = 0.0
    if not (0.0 <= state_age_s <= stale_s):
        raise JTC.Refused(f"joint state age {state_age_s * 1e3:.1f} ms outside [0, {stale_s * 1e3:.0f}] ms")
    if len(q) != 5 or len(qd) != 5 or len(goal_b) != 3 or len(last_action) != 5:
        raise JTC.Refused("observation inputs: wrong width")
    d = REACH_POLICY_LAYOUT["default_joint_pos"]
    obs = ([float(q[i]) - d[j] for i, j in enumerate(safety.ARM_CHAIN_JOINTS)] + [float(x) for x in qd]
           + [float(x) for x in goal_b] + list(REACH_POLICY_LAYOUT["terms"][2]["orientation"])
           + [float(x) for x in last_action])
    if not all(math.isfinite(x) for x in obs):
        raise JTC.Refused("non-finite observation")
    return obs


# ---------------------------------------------------------------------------------------------------------------
# Source pinning and read-only extraction
# ---------------------------------------------------------------------------------------------------------------


def _abs(rel: str) -> str:
    return os.path.join(REPO, rel)


def source_digests() -> dict[str, str]:
    return {rel: JTC.file_sha256(_abs(rel)) for rel in SOURCE_SHA256}


def verify_sources() -> None:
    bad = {rel: (want, got) for rel, want in SOURCE_SHA256.items() if (got := JTC.file_sha256(_abs(rel))) != want}
    if bad:
        raise JTC.Refused(f"defining sources changed since the pinned layout/action path: {sorted(bad)}")


def _tree(rel: str) -> ast.Module:
    return ast.parse(open(_abs(rel)).read(), filename=rel)


def _find(nodes, kind, name):
    for n in nodes:
        if isinstance(n, kind) and getattr(n, "name", None) == name:
            return n
    raise JTC.Refused(f"{kind.__name__} {name!r} not found in the pinned source")


def _module_const(rel: str, name: str):
    for n in _tree(rel).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return eval(compile(ast.Expression(n.value), rel, "eval"), {"__builtins__": {}})   # literals / arithmetic
    raise JTC.Refused(f"constant {name!r} not found in {rel}")


def _exec_defs(rel: str, nodes: list[ast.AST], ns: dict) -> dict:
    mod = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)] + nodes,
                     type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, rel, "exec"), ns)    # noqa: S102 - the pinned, committed source text, read-only
    return ns


def policy_tree_terms() -> list[tuple[str, str]]:
    """(term name, func name) of ``reach_env_cfg.ObservationsCfg.PolicyCfg`` in declaration order, from the AST."""
    t = _tree("source/hsrlab/hsrlab/tasks/manager_based/reach/reach_env_cfg.py")
    obs = _find(t.body, ast.ClassDef, "ObservationsCfg")
    pol = _find(obs.body, ast.ClassDef, "PolicyCfg")
    out = []
    for n in pol.body:
        if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call):
            func = next((k.value for k in n.value.keywords if k.arg == "func"), None)
            out.append((n.targets[0].id, func.attr if isinstance(func, ast.Attribute) else None))
    return out


def home_arm_joint_pos() -> dict[str, float]:
    """The arm entries of ``hsr.HOME_JOINT_POS`` (the articulation init_state), from the AST."""
    for n in _tree("source/hsrlab/hsrlab/robots/hsr.py").body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "HOME_JOINT_POS" for t in n.targets):
            out = {}
            for k, v in zip(n.value.keys, n.value.values):
                if isinstance(k, ast.Constant) and k.value in safety.ARM_CHAIN_JOINTS:
                    out[k.value] = float(ast.literal_eval(v))
            return out
    raise JTC.Refused("HOME_JOINT_POS not found")


def frozen_constants() -> dict:
    fst = "experiments/reach/2026-11-12-reach-floor-safe-tracking/fst_tasks.py"
    c = {"M_FLOOR": _module_const(fst, "M_FLOOR"), "DELTA_TRACK": _module_const(fst, "DELTA_TRACK"),
         "GEOMETRY_V2_SHA256": _module_const(fst, "GEOMETRY_V2_SHA256"),
         "BISECT": _module_const("experiments/reach/2026-11-11-reach-floor-safe-projection/fs_tasks.py", "BISECT"),
         "EXPECTED_DQ_MAX": _module_const("experiments/reach/2026-11-11-hsrb-calarm-v3-bincfs/v3fs_tasks.py",
                                          "EXPECTED_DQ_MAX"),
         "A3_BOUND": _module_const("experiments/reach/2026-11-12-reach-ppo-training-prereg/a3_ppo.py", "A3_BOUND")}
    if c["GEOMETRY_V2_SHA256"] != GEOMETRY_V2_SHA256:
        raise JTC.Refused("fst_tasks geometry sha256 differs from the pinned one")
    return c


def _load_by_path(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, _abs(rel))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _ensure_controllers_importable():
    """Make ``hsrlab.controllers.time_aware_pickplace`` importable WITHOUT executing ``hsrlab/__init__.py``."""
    if "hsrlab" not in sys.modules:
        pkg = types.ModuleType("hsrlab")
        pkg.__path__ = [os.path.join(REPO, "source", "hsrlab", "hsrlab")]
        sys.modules["hsrlab"] = pkg
    import importlib  # noqa: PLC0415

    importlib.import_module("hsrlab.controllers.time_aware_pickplace")


# ---------------------------------------------------------------------------------------------------------------
# The action path
# ---------------------------------------------------------------------------------------------------------------


class _TermShim:
    """The attributes ``FloorSafeBoundedRelative.process_actions`` reads/writes, and nothing else."""

    def __init__(self, torch, state, clearance):
        self._state, self.num_envs, self.device = state, 1, "cpu"
        self._raw = torch.zeros(1, 5, dtype=torch.float32)
        self.clearance = clearance
        self.last_scale = torch.ones(1)
        self.projected_steps = torch.zeros(1, dtype=torch.long)


class BIncFSTActionPath:
    """policy action (60 Hz) -> A3 squash -> frozen bounded-relative update -> frozen floor-safe projection -> q_cmd."""

    def __init__(self, q_meas: Sequence[float], geometry_npz: str | None, *, squash: bool = True, check_sources: bool = True,
                 clearance: Callable | None = None):
        """``clearance`` (TESTS ONLY) replaces geometry v2 + fk_chain with a given h(q) >= 0 constraint, so the frozen
        projection method can be exercised without the uncommitted geometry file. Deployment passes the npz."""
        import torch  # noqa: PLC0415

        if check_sources:
            verify_sources()
        self.torch = torch
        c = self.const = frozen_constants()
        if clearance is None and JTC.file_sha256(geometry_npz) != c["GEOMETRY_V2_SHA256"]:
            raise JTC.Refused("geometry npz sha256 != fst_tasks.GEOMETRY_V2_SHA256")
        # frozen pure logic of relative_action.py (functions + RelativeCommand), executed from its source text
        ra = "source/hsrlab/hsrlab/tasks/manager_based/physical/relative_action.py"
        t = _tree(ra)
        nodes = [_find(t.body, ast.FunctionDef, f) for f in ("relative_update", "delta_table", "commandable_bounds")]
        nodes.append(_find(t.body, ast.ClassDef, "RelativeCommand"))
        self._RA = _exec_defs(ra, nodes, {"torch": torch, "MARGIN_FRACTION": _module_const(ra, "MARGIN_FRACTION")})
        # the projection method of fs_tasks.FloorSafeBoundedRelative, executed from its source text
        fs = "experiments/reach/2026-11-11-reach-floor-safe-projection/fs_tasks.py"
        tc = _find(_tree(fs).body, ast.FunctionDef, "_term_class")
        cls = _find(tc.body, ast.ClassDef, "FloorSafeBoundedRelative")
        pa = _find(cls.body, ast.FunctionDef, "process_actions")
        self._process = _exec_defs(fs, [pa], {"torch": torch, "BISECT": c["BISECT"]})["process_actions"]
        # squash = a3_ppo.squash, from its source text
        a3 = "experiments/reach/2026-11-12-reach-ppo-training-prereg/a3_ppo.py"
        sq = _find(_tree(a3).body, ast.FunctionDef, "squash")
        self._squash = _exec_defs(a3, [sq], {"torch": torch, "A3_BOUND": c["A3_BOUND"]})["squash"] if squash else None
        # geometry v2 + fk_chain (read-only imports)
        self.required = float(c["M_FLOOR"]) + float(c["DELTA_TRACK"])
        self._override = clearance
        if clearance is None:
            _ensure_controllers_importable()
            GM = _load_by_path("hsrlab_fst_geom", "experiments/reach/2026-11-12-reach-floor-safe-tracking/geom.py")
            self.geom = GM.CompleteGeometry.load(geometry_npz)
        # term state exactly as BoundedRelativeJointPositionAction.__init__ builds it (margin_fraction 0.0 in BIncFST)
        dq = c["EXPECTED_DQ_MAX"]
        delta = torch.tensor([dq[j] for j in safety.ARM_CHAIN_JOINTS], dtype=torch.float32)
        lo = torch.tensor([[safety.HSRB_JOINT_LIMITS[j][0] for j in safety.ARM_CHAIN_JOINTS]], dtype=torch.float32)
        hi = torch.tensor([[safety.HSRB_JOINT_LIMITS[j][1] for j in safety.ARM_CHAIN_JOINTS]], dtype=torch.float32)
        q0 = torch.tensor([list(q_meas)], dtype=torch.float32)
        self.state = self._RA["RelativeCommand"](q0, delta, lo, hi, 0.0)
        self.shim = _TermShim(torch, self.state, self.clearance)
        self.last_action = [0.0] * 5
        self.steps = 0

    def clearance(self, q):
        if self._override is not None:
            return self._override(q)
        return self.geom.clearance(q) - self.required

    def reset(self, q_meas: Sequence[float]) -> None:
        self.state.reset(self.torch.tensor([list(q_meas)], dtype=self.torch.float32))
        self.last_action = [0.0] * 5

    def step(self, action: Sequence[float]) -> dict:
        """One 60 Hz step. Returns q_cmd, the squashed action (the next obs's last_action) and the projection scale."""
        torch = self.torch
        a = torch.tensor([list(action)], dtype=torch.float32)
        if not bool(torch.isfinite(a).all()):
            raise JTC.Refused("non-finite policy action")
        if self._squash is not None:
            a = self._squash(a)
        self._process(self.shim, a)
        self.last_action = [float(x) for x in a[0]]
        self.steps += 1
        return {"q_cmd": [float(x) for x in self.state.q_cmd[0]], "action": self.last_action,
                "scale": float(self.shim.last_scale[0]), "send": self.steps % SEND_EVERY == 0}


if __name__ == "__main__" and "--pin" in sys.argv:
    print(json.dumps(source_digests(), indent=4))
    print("LAYOUT_SHA256", LAYOUT_SHA256)
