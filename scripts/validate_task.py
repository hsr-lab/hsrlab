# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Is a task fit to develop on? One report: structure, observations, reward/success alignment,
scripted solvability and physical plausibility. SIMULATION ONLY -- never hardware evidence.

    ./hsrlab.sh -p scripts/validate_task.py --task HSR-PickPlace-Physical-Play-v1 --mode physical --trials 20
    ./hsrlab.sh -p scripts/validate_task.py --task HSR-PickPlace-Physical-Play-v1 --mode physical --randomize light
    ./hsrlab.sh -p scripts/validate_task.py --task HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0 --mode scripted
    ./hsrlab.sh -p scripts/validate_task.py --task HSR-Reach-Play-v0 --mode structural --json out.json

Modes are cumulative: ``structural`` < ``scripted`` < ``physical``.

* STRUCTURAL -- registration, env build, action / observation widths per group, resets, the reset
  distribution against the configured event ranges, and reset LEAKAGE (is step 0 of an episode
  independent of how the previous one ended? HSRLab lost a frozen headline to exactly this, N43).
* OBSERVATIONS -- every actor term classified deployable / perceived / privileged; a privileged
  actor term FAILs on a task that claims a deployable actor (Physical-v1), WARNs on v0.
* REWARD/SUCCESS -- do successful episodes earn more than failures (random actions, and the scripted
  controller in scripted/physical mode)? Does any reward pay for a state the success criterion
  forbids (PickPlace: holding on the target without releasing, pressing the cube into the table,
  fingers pressing on the table)?
* SCRIPTED -- the task's REAL action interface driven by the validated scripted controller
  (``hsrlab.validation.scripted_pickplace``; ``ReleaseRetreatController`` for the release when it is
  installed). Success is the task's own (the PickPlace tracker / ``episode_stats`` collectors).
  Per-stage rates: reach, grasp, lift, transport, place, release, retreat, success.
* PHYSICAL -- during the scripted run: per-joint ACHIEVED speed against the active velocity limit (profile
  / ``velocity_limit_sim`` / USD). ACHIEVED is the displacement speed ``|q[t] - q[t-1]| / step_dt`` per control
  step (``achieved_velocity_fd``; undefined at a round start and across a reset); PhysX ``joint_vel``
  (``reported_velocity_physx``) is reported as a diagnostic only -- it spikes during held-object-on-table contact
  while the joint does not move faster than its limit (the internal DEV02-CHAT plan, Outcome M).
  Also joint-limit utilisation, contact loads, per-stage and per-phase
  timing. Grip force is not hardware calibrated, so contact magnitudes always carry a WARN.

The judging logic lives in ``hsrlab.validation.task_checks`` (pure python, unit-tested). Exit 1 on any
FAIL. Every number this prints is EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", required=True)
parser.add_argument("--mode", choices=("structural", "scripted", "physical"), default="structural")
parser.add_argument("--trials", type=int, default=20, help="Scripted trials (first episode per env per round).")
parser.add_argument("--randomize", choices=("none", "light"), default="none",
                    help="light: object mass x U(0.9,1.1), friction static U(1.05,1.35) / dynamic U(0.875,1.125), "
                         "arm gains x U(0.9,1.1) -- half of Grasp's 'medium' DR, centred on nominal.")
parser.add_argument("--profile", choices=("registered", "physical-v1"), default="registered",
                    help="registered: the id as registered. physical-v1: apply hsrlab.profiles.apply_physical_v1 "
                         "on top (for comparing a v0 id under the physical profile).")
parser.add_argument("--num_envs", type=int, default=None, help="Parallel envs (<= 16). Default min(trials, 16).")
parser.add_argument("--seed", type=int, default=2024)
parser.add_argument("--reset_samples", type=int, default=128, help="Plain resets sampled for the range check.")
parser.add_argument("--leak_rounds", type=int, default=2, help="Perturb-then-reset rounds for the leakage check.")
parser.add_argument("--probe_steps", type=int, default=30, help="Hold-arm/close-gripper probe length after a reset.")
parser.add_argument("--random_rounds", type=int, default=1, help="Full random-action episodes per env (alignment).")
parser.add_argument("--min_success", type=float, default=0.75,
                    help="Scripted success below this FAILs; below 0.90 WARNs. The v0.1 scripted reference on "
                         "HSR-PickPlace-Play-v0 measured 0.85 at n=100 (sim_to_real_critical_path 0p).")
parser.add_argument("--release_retreat", choices=("auto", "on", "off"), default="auto",
                    help="Use hsrlab.controllers.release_retreat.ReleaseRetreatController for the release phase.")
parser.add_argument("--controller_shaping", choices=("auto", "off"), default="auto",
                    help="ScriptedPickPlaceReleaseRetreat interface shaping: EMA inversion (alpha from the task's "
                         "action cfg) and command rate limit at the plant's velocity limits. 'off' = the bare v0.1 "
                         "controller output (for before/after comparisons).")
parser.add_argument("--command_rate_limit", choices=("auto", "off"), default=None,
                    help="Override the controller's command rate limit alone (default: follows --controller_shaping).")
parser.add_argument("--episode_length_s", type=float, default=None,
                    help="DIAGNOSTIC ONLY, changes the task: override the episode length to test whether failures "
                         "are clock-bound. Labelled in the report; never use for a gate verdict.")
parser.add_argument("--lower_step", type=float, default=None,
                    help="Softer LOWER: max joint-target change per step while lowering (rad|m). Default off.")
parser.add_argument("--lower_hold", action="store_true",
                    help="Softer LOWER: stop pushing once the gripped cube is within 3 mm of rest height.")
parser.add_argument("--controller", choices=("phase", "time_aware"), default="phase",
                    help="Scripted controller. phase: the v0.1 phase controllers (default, unchanged). "
                         "time_aware: pickplace -> hsrlab.controllers.time_aware_pickplace (planned, velocity-limit-"
                         "aware; EXPERIMENTAL, the internal DEV02-CTRL plan); reach / grasp -> "
                         "hsrlab.controllers.time_aware_reach / time_aware_grasp (DEV02-REFS, "
                         "the internal DEV02-REFS plan).")
parser.add_argument("--json", default=None, help="Write the full machine-readable report here.")
parser.add_argument("--diag_grip", choices=("none", "S/2", "S", "P"), default="none",
                    help="DIAGNOSTIC ONLY (DEV02-GRIP Stage B, the internal DEV02-GRIP plan, Amendment 1): cap the "
                         "gripper group's effort_limit_sim on hand_{l,r}_proximal_joint / hand_{l,r}_distal_joint at "
                         "S 1.8 / 0.5 N.m or P 3.6 / 1.0 N.m (hand_motor_joint and everything else unchanged). "
                         "HSR-{PickPlace,Grasp}-Physical-Play-v1.1 only; labelled DIAGNOSTIC. none (default) = no "
                         "override. S/2 (proximal / distal 0.9 / 0.25 N.m) exists only with --diag_hand.")
parser.add_argument("--diag_grip_caps", default=None, metavar="PROX,DIST",
                    help="DIAGNOSTIC ONLY, the pre-registered descriptive cap sweep: free proximal,distal caps in N.m "
                         "(level 'custom'). Not with --diag_grip S/P; refused on the held-out seeds 2024/7/4242.")
parser.add_argument("--diag_hand", choices=("none", "A", "B", "C"), default="none",
                    help="DIAGNOSTIC ONLY (DEV02-HAND, internal plan): hand load-path "
                         "condition A (spring k 5 N.m/rad + mimic_distal = -spring), B (proximal / distal coupled to the "
                         "motor, their drives removed, motor the only driven gripper joint) or C (A + B). The torque "
                         "level is --diag_grip: none = registered; A caps proximal / distal as Stage B (S/2 0.9 / 0.25, "
                         "S 1.8 / 0.5, P 3.6 / 1.0 N.m); B / C cap hand_motor_joint at 1.8 / 3.6 / 7.2 N.m (S/2 / S / P), "
                         "20 registered. HSR-{PickPlace,Grasp}-Physical-Play-v1.1 only; labelled DIAGNOSTIC. none "
                         "(default) = no override, no hand instrumentation.")
parser.add_argument("--diag_lift", action="store_true",
                    help="DIAGNOSTIC ONLY, reads only (DEV02-LIFT, internal plan): record the Grasp "
                         "lift margin per control step from the controller's close phase to episode end (object / palm "
                         "z, arm_lift target and q, torso q, pad midpoint distance and span, the three success "
                         "predicate terms, object in the palm frame, phase) and classify each failed scripted trial "
                         "(the DEV02-LIFT classifier, dev tooling). Grasp family with --controller time_aware only. "
                         "-> report.data['diag_lift'] + <json stem>_lift_trace.json. Off (default): output unchanged.")
AppLauncher.add_app_launcher_args(parser)
parser.set_defaults(headless=True)
args = parser.parse_args()


def _preapp_task_checks():
    """hsrlab.validation.task_checks is pure python: load it by path so a diagnostic request is refused before the
    simulator boots (the package import is for after the app has launched)."""
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab", "hsrlab", "validation",
                        "task_checks.py")
    spec = importlib.util.spec_from_file_location("_validate_task_preapp_checks", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _preapp_hand_structure():
    """hsrlab.validation.hand_structure is pure python at module level: loaded by path, like task_checks."""
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab", "hsrlab", "validation",
                        "hand_structure.py")
    spec = importlib.util.spec_from_file_location("_validate_task_preapp_hand", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _preapp_lift_classifier():
    """The DEV02-LIFT trial classifier (v0.2-dev tooling, pure python): loaded by path."""
    import importlib.util

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dev", "lift_margin_classify.py")
    if not os.path.isfile(path):
        parser.error("--diag_lift needs the DEV02-LIFT trial classifier, v0.2-dev tooling that the release "
                     "package does not ship; run this diagnostic from a development checkout")
    spec = importlib.util.spec_from_file_location("_validate_task_lift_classify", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


DIAG_HAND = None
if args.diag_hand == "none":
    DIAG_GRIP, _diag_refusal = _preapp_task_checks().diag_grip_request(args.diag_grip, args.diag_grip_caps, args.task,
                                                                       args.seed)
else:
    # DEV02-HAND: --diag_grip is the hand torque level; the hand override applies its own caps (no Stage B override)
    DIAG_GRIP, _diag_refusal = None, None
    if args.diag_grip_caps is not None:
        _diag_refusal = "--diag_grip_caps is the Stage B dev sweep; it cannot be combined with --diag_hand"
    else:
        _hs0 = _preapp_hand_structure()
        DIAG_HAND, _diag_refusal = _hs0.hand_request(args.diag_hand, _hs0.level_from_diag_grip(args.diag_grip),
                                                     args.task, args.seed)
if _diag_refusal:
    parser.error(_diag_refusal)
DIAG_LIFT = None
if args.diag_lift:
    if "Grasp" not in args.task or "PickPlace" in args.task or args.controller != "time_aware":
        parser.error("--diag_lift instruments the time-aware Grasp reference: a HSR-Grasp-* task with "
                     "--controller time_aware only")
    DIAG_LIFT = _preapp_lift_classifier()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.utils.math import quat_apply  # noqa: E402

import hsrlab  # noqa: E402, F401  -- registers every task
from hsrlab.robots import hsr as H  # noqa: E402
from hsrlab.validation import task_checks as tc  # noqa: E402
from hsrlab.validation import hand_structure as HS  # noqa: E402
from hsrlab.validation.task_checks import FAIL, INFO, PASS, WARN  # noqa: E402

S_STRUCT, S_OBS, S_ALIGN, S_SCRIPT, S_PHYS = (
    "STRUCTURAL", "OBSERVATIONS", "REWARD/SUCCESS ALIGNMENT", "SCRIPTED", "PHYSICAL")

LIGHT_RANDOMIZATION = {
    "mass_randomization": {"scale_range": [0.9, 1.1]},
    "friction_randomization": {"static_range": [1.05, 1.35], "dynamic_range": [0.875, 1.125]},
    "actuator_gain_randomization": {"scale_range": [0.9, 1.1]},
}
PHYSICAL_V1_VENDOR_VEL = {"arm_lift_joint": 0.2, "arm_flex_joint": 1.2, "arm_roll_joint": 2.0,
                          "wrist_flex_joint": 1.5, "wrist_roll_joint": 1.5}
"""Contract table (the internal v0.2-dev contract). Used ONLY as a reference column when neither the
provenance loader nor the env's own ``velocity_limit_sim`` supplies a limit."""

PP_STAGES = ["reach", "grasp", "lift", "transport", "place", "release", "retreat", "success"]
PP_STAGE_DEF = {
    "reach": "object centre within grasp_threshold of the pad midpoint (tracker.reached)",
    "grasp": "bilateral finger contact on the object with span < max (tracker.secure_now, ever)",
    "lift": "secure grasp held >= 2 cm up for 10 steps (tracker.secure_grasp latch)",
    "transport": "held object halved its distance to the target (tracker.transported)",
    "place": "transported and object within place tolerance of the target (held or not)",
    "release": "placed AND both finger forces < 0.5 N (tracker.released_in_target)",
    "retreat": "after release, pad midpoint > grasp_threshold from the object, fingers unloaded",
    "success": "the task's own success latch (30 settled steps on target, released)",
}


def _family(task: str) -> str:
    if "MobilePickPlace" in task:
        return "mobile_pickplace"
    for f in ("PickPlace", "Grasp", "Reach", "Navigation"):
        if f in task:
            return f.lower()
    return "other"


def _try_import(name: str):
    try:
        return importlib.import_module(name)
    except Exception as e:  # noqa: BLE001
        return e


def _fname(func) -> str:
    return getattr(func, "__name__", None) or type(func).__name__


# =================================================================================================
# Build
# =================================================================================================


def build_cfg(report: tc.Report, n: int):
    from isaaclab_tasks.utils import parse_env_cfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=n)
    env_cfg.seed = args.seed
    applied = []
    if args.episode_length_s is not None:
        env_cfg.episode_length_s = args.episode_length_s
        applied.append(f"DIAGNOSTIC episode_length_s={args.episode_length_s} (TASK MODIFIED, not a gate run)")
    if args.profile == "physical-v1":
        mod = _try_import("hsrlab.profiles.physical_v1")
        if isinstance(mod, Exception) or not hasattr(mod, "apply_physical_v1"):
            report.add(S_STRUCT, FAIL, "profile physical-v1", f"hsrlab.profiles.physical_v1 unavailable: {mod}")
        else:
            mod.apply_physical_v1(env_cfg)
            applied.append("physical-v1 profile")
    if args.randomize == "light":
        pert = _try_import("hsrlab.profiles.perturbations")
        spec = dict(LIGHT_RANDOMIZATION)
        has_object = getattr(env_cfg.scene, "object", None) is not None
        if not has_object:
            spec = {"actuator_gain_randomization": spec["actuator_gain_randomization"]}
        if isinstance(pert, Exception):
            report.add(S_STRUCT, FAIL, "randomize light", f"hsrlab.profiles.perturbations unavailable: {pert}")
        else:
            pert.apply_spec(env_cfg, spec)
            applied.append("light randomization " + json.dumps(spec))
    if DIAG_GRIP is not None:
        rec = tc.apply_diag_grip(env_cfg, DIAG_GRIP)
        DIAG_STATE["cfg"] = rec
        applied.append(f"DIAGNOSTIC grip caps level {DIAG_GRIP['level']} (TASK MODIFIED, not a gate run of the "
                       f"registered task): actuators['{rec['group']}'].effort_limit_sim {rec['before']!r} -> "
                       f"{rec['after']!r}")
    if DIAG_HAND is not None:
        HS.MIMIC_STATE["records"].clear()
        DIAG_STATE["hand_cfg"] = HS.apply_hand_condition(env_cfg, DIAG_HAND)
        applied.append(HS.label(DIAG_HAND))
    return env_cfg, applied


DIAG_STATE: dict = {"cfg": None}


# =================================================================================================
# State snapshots
# =================================================================================================


class Scene:
    def __init__(self, base):
        self.base = base
        self.n, self.dev, self.dt = base.num_envs, base.device, base.step_dt
        self.robot = base.scene["robot"]
        self.obj = base.scene["object"] if _has(base.scene, "object") else None
        names = self.robot.joint_names
        self.arm_names = [j for j in H.ARM_CHAIN_JOINTS if j in names]
        self.arm_ids = self.robot.find_joints(self.arm_names, preserve_order=True)[0] if self.arm_names else []
        self.grip_names = [j for j in H.GRIPPER_DRIVEN_JOINTS if j in names]
        self.grip_ids = self.robot.find_joints(self.grip_names, preserve_order=True)[0] if self.grip_names else []
        lim = self.robot.data.soft_joint_pos_limits.torch
        self.lo, self.hi = lim[0, :, 0].clone(), lim[0, :, 1].clone()
        self.prof_limits, self.prof_src, self.prov_limits = {}, {}, {}

    def vel_limits(self, names) -> torch.Tensor:
        """The limit each joint is judged against: the profile's velocity_limit_sim, else PhysX's (USD)."""
        sim = self.robot.data.joint_vel_limits.torch[0]
        jn = self.robot.joint_names
        return torch.tensor([self.prof_limits.get(nm, float(sim[jn.index(nm)])) for nm in names], device=self.dev)

    def state(self) -> dict[str, torch.Tensor]:
        """Per-env features that a fresh reset determines. All shape (n,)."""
        r, base = self.robot, self.base
        q, qd, tgt = r.data.joint_pos.torch, r.data.joint_vel.torch, r.data.joint_pos_target.torch
        f: dict[str, torch.Tensor] = {}
        for nm, j in zip(self.arm_names, self.arm_ids):
            f[f"q/{nm}"] = q[:, j]
            f[f"qd/{nm}"] = qd[:, j]
            f[f"target-q/{nm}"] = tgt[:, j] - q[:, j]
        for nm, j in zip(self.grip_names, self.grip_ids):
            f[f"q/{nm}"] = q[:, j]
            f[f"target-q/{nm}"] = tgt[:, j] - q[:, j]
        # every other joint (torso, head, base, passive hand links): not reset by most tasks' events,
        # so this is where cross-episode state hides
        for j, nm in enumerate(r.joint_names):
            if nm in self.arm_names or nm in self.grip_names:
                continue
            f[f"q/{nm}"] = q[:, j]
            f[f"qd/{nm}"] = qd[:, j]
            f[f"target-q/{nm}"] = tgt[:, j] - q[:, j]
        if self.obj is not None:
            p = self.obj.data.root_pos_w.torch - base.scene.env_origins
            f["object/x"], f["object/y"], f["object/z"] = p[:, 0], p[:, 1], p[:, 2]
            f["object/yaw"] = _yaw(self.obj.data.root_quat_w.torch)
            f["object/speed"] = torch.norm(self.obj.data.root_lin_vel_w.torch, dim=1)
        for name, cfg, term in _command_terms(base):
            if hasattr(term, "target_pos_e"):
                f[f"command/{name}/x"], f[f"command/{name}/y"] = term.target_pos_e[:, 0], term.target_pos_e[:, 1]
            elif hasattr(getattr(cfg, "ranges", None), "pos_x"):
                c = base.command_manager.get_command(name)
                for k, ax in enumerate("xyz"):
                    f[f"command/{name}/pos_{ax}"] = c[:, k]
        am = base.action_manager
        f["action/last_action_norm"] = torch.norm(am.action, dim=1)
        for name in am.active_terms:
            term = am.get_term(name)
            inner = getattr(term, "_inner", term)
            prev = getattr(term, "_prev_applied_actions", None)
            if isinstance(prev, torch.Tensor) and hasattr(term, "_joint_ids"):
                f[f"action/{name}/filter_state-q"] = (prev - q[:, term._joint_ids]).abs().amax(dim=1)
            for attr in ("_released", "_open_left"):
                v = getattr(term, attr, None)
                if isinstance(v, torch.Tensor) and v.shape[:1] == (self.n,):
                    f[f"action/{name}/{attr.strip('_')}"] = v.float()
            del inner
        return {k: v.detach().float().clone() for k, v in f.items()}

    def anchor(self) -> torch.Tensor:
        return self.robot.data.joint_pos.torch.clone()

    def hold_action(self, grip: float, q_anchor: torch.Tensor):
        """An action whose arm target is ``q_anchor`` (full joint vector, per env); gripper +1 open / -1 close.

        Anchored, not recomputed from the current q every step: a target that chases q has no
        restoring force and lets the arm sag freely under gravity."""
        am, n = self.base.action_manager, self.n
        parts = []
        q = q_anchor
        for name, dim in zip(am.active_terms, am.action_term_dim):
            term = am.get_term(name)
            cfg = term.cfg
            if "gripper" in name:
                parts.append(torch.full((n, dim), grip, device=self.dev))
            elif getattr(cfg, "rescale_to_limits", False) and hasattr(term, "_joint_ids"):
                ids = term._joint_ids
                lim = self.robot.data.soft_joint_pos_limits.torch[:, ids]
                lo, hi = lim[..., 0], lim[..., 1]
                parts.append((2.0 * (q[:, ids] - lo) / (hi - lo).clamp(min=1e-6) - 1.0) / float(getattr(cfg, "scale", 1.0)))
            else:
                parts.append(torch.zeros(n, dim, device=self.dev))
        return torch.cat(parts, dim=1)

    def driven_joints(self) -> set[str]:
        """Joints some action term writes a target to every step."""
        am, names = self.base.action_manager, self.robot.joint_names
        out = set()
        for name in am.active_terms:
            term = am.get_term(name)
            for t in (term, getattr(term, "_inner", None)):
                ids = getattr(t, "_joint_ids", None)
                if ids is None:
                    continue
                if isinstance(ids, slice):
                    out.update(names)
                else:
                    out.update(names[j] for j in list(ids))
        return out

    def probe_features(self, s0: dict, obj0: torch.Tensor | None) -> dict[str, torch.Tensor]:
        q = self.robot.data.joint_pos.torch
        f = {}
        if self.arm_ids:
            q0 = torch.stack([s0[f"q/{nm}"] for nm in self.arm_names], dim=1)
            d = (q[:, self.arm_ids] - q0).abs()
            f["probe/arm_drift_max_rad"] = d.amax(dim=1)
            for k, nm in enumerate(self.arm_names):
                f[f"probe/arm_drift/{nm}"] = d[:, k]
        if self.grip_ids:
            f["probe/gripper_motor_q_after_close"] = q[:, self.grip_ids[0]]
        if self.obj is not None and obj0 is not None:
            f["probe/object_displacement_m"] = torch.norm(self.obj.data.root_pos_w.torch - obj0, dim=1)
        return {k: v.detach().float().clone() for k, v in f.items()}


def _has(scene, key) -> bool:
    try:
        scene[key]
        return True
    except Exception:  # noqa: BLE001
        return False


def _yaw(qxyzw: torch.Tensor) -> torch.Tensor:
    x, y, z, w = qxyzw.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _command_terms(base):
    cm = getattr(base, "command_manager", None)
    if cm is None:
        return []
    out = []
    for name in cm.active_terms:
        term = cm.get_term(name)
        out.append((name, term.cfg, term))
    return out


# =================================================================================================
# Structural
# =================================================================================================


def expected_reset_ranges(sc: Scene):
    """{feature: (lo, hi, source)} from the reset events and command terms actually instantiated."""
    base, robot = sc.base, sc.robot
    out: dict[str, tuple[float, float, str]] = {}
    unchecked = []
    em = base.event_manager
    names = em.active_terms.get("reset", [])
    cfgs = em._mode_term_cfgs.get("reset", [])
    dq = robot.data.default_joint_pos.torch[0]
    dv = robot.data.default_joint_vel.torch[0]
    for name, cfg in zip(names, cfgs):
        fn = _fname(cfg.func)
        p = cfg.params or {}
        asset_cfg = p.get("asset_cfg")
        if fn in ("reset_joints_by_scale", "reset_joints_by_offset") and asset_cfg is not None and asset_cfg.name == "robot":
            jn = asset_cfg.joint_names
            ids, found = robot.find_joints(jn if jn is not None else ".*", preserve_order=True)
            for j, nm in zip(ids, found):
                if nm not in sc.arm_names and nm not in sc.grip_names:
                    continue
                lo, hi = float(sc.lo[j]), float(sc.hi[j])
                if fn == "reset_joints_by_scale":
                    r = tc.scaled_range(float(dq[j]), tuple(p["position_range"]), lo, hi)
                    v = tc.scaled_range(float(dv[j]), tuple(p["velocity_range"]))
                else:
                    a, b = tc.offset_range(float(dq[j]), tuple(p["position_range"]))
                    r = (max(a, lo), min(b, hi))
                    v = tc.offset_range(float(dv[j]), tuple(p["velocity_range"]))
                out[f"q/{nm}"] = (r[0], r[1], f"events.{name}")
                if nm in sc.arm_names:
                    out[f"qd/{nm}"] = (v[0], v[1], f"events.{name}")
        elif fn == "reset_root_state_uniform" and asset_cfg is not None and sc.obj is not None \
                and asset_cfg.name == "object":
            d = sc.obj.data.default_root_pose.torch[0]
            pr = p.get("pose_range", {})
            for k, ax in enumerate("xyz"):
                a, b = pr.get(ax, (0.0, 0.0))
                out[f"object/{ax}"] = (float(d[k]) + a, float(d[k]) + b, f"events.{name}")
            a, b = pr.get("yaw", (0.0, 0.0))
            d_yaw = float(_yaw(d[3:7][None])[0])
            if b - a >= 2 * math.pi - 0.01:
                out["object/yaw"] = (-math.pi, math.pi, f"events.{name} (full circle)")
            else:
                out["object/yaw"] = (d_yaw + a, d_yaw + b, f"events.{name}")
        elif fn == "reset_joint_targets_to_state":
            unchecked.append(f"{name} ({fn}: checked by the leakage test, target-q == 0)")
        else:
            unchecked.append(f"{name} ({fn})")
    for name, cfg, term in _command_terms(base):
        if hasattr(term, "target_pos_e") and hasattr(cfg, "x_range"):
            out[f"command/{name}/x"] = (cfg.x_range[0], cfg.x_range[1], f"commands.{name}.x_range")
            out[f"command/{name}/y"] = (cfg.y_range[0], cfg.y_range[1], f"commands.{name}.y_range")
        elif hasattr(getattr(cfg, "ranges", None), "pos_x"):
            for ax in "xyz":
                r = getattr(cfg.ranges, f"pos_{ax}")
                out[f"command/{name}/pos_{ax}"] = (r[0], r[1], f"commands.{name}.ranges.pos_{ax}")
    return out, unchecked


def cfg_noise(env_cfg) -> dict[str, dict[str, float | None]]:
    """Per group/term noise magnitude AS CONFIGURED. Read before the env is built: Isaac Lab's
    ObservationManager sets ``term.noise = None`` when the group's corruption is disabled (Play)."""
    out = {}
    for g, grp in vars(env_cfg.observations).items():
        if g.startswith("_") or grp is None:
            continue
        out[g] = {}
        for nm, term in vars(grp).items():
            noise = getattr(term, "noise", None) if not nm.startswith("_") else None
            if noise is None:
                continue
            if hasattr(noise, "n_max"):
                out[g][nm] = max(abs(float(noise.n_max)), abs(float(noise.n_min)))
            elif hasattr(noise, "std"):
                out[g][nm] = float(noise.std)
            else:
                out[g][nm] = float("nan")
    return out


CFG_NOISE: dict = {}


def obs_terms(base, env_cfg_groups_corruption: dict[str, bool]):
    om = base.observation_manager
    groups = {}
    for g, names in om.active_terms.items():
        cfgs = om._group_obs_term_cfgs[g]
        dims = om.group_obs_term_dim[g]
        infos = []
        for nm, cfg, dim in zip(names, cfgs, dims):
            params = cfg.params or {}
            asset = None
            for key in ("asset_cfg", "object_cfg"):
                if key in params and hasattr(params[key], "name"):
                    asset = params[key].name
            mag = CFG_NOISE.get(g, {}).get(nm)
            infos.append(tc.ObsTermInfo(name=nm, func=_fname(cfg.func), asset=asset, noise=mag,
                                        corruption_enabled=env_cfg_groups_corruption.get(g, False),
                                        dim=int(math.prod(dim))))
        groups[g] = infos
    return groups


args_state = {"episodes_run": 0}
"""Set to 1 once any episode has run in this process: the first scripted round is the only fresh start."""
#: Settled |torso - 0.5 x arm_lift target| samples (m) pooled over every recorded episode, per policy
#: (task_checks.TorsoCouplingAccumulator; the "torso coupling" physical check, DEV02-V11).
COUPLING_SAMPLES: dict[str, list[float]] = {"scripted": [], "random": []}


def fresh_baseline(env, sc: Scene):
    """Step-0 state and hold-probe behaviour of the very first reset, before any episode has run. The
    probe holds the arm at its reset pose with the gripper closed: nothing an episode could leak."""
    obs, _ = env.reset()
    finite = all(torch.isfinite(v).all().item() for v in obs.values() if isinstance(v, torch.Tensor))
    s = sc.state()
    fresh = {k: v.tolist() for k, v in s.items()}
    obj0 = sc.obj.data.root_pos_w.torch.clone() if sc.obj is not None else None
    probe_fresh = _run_probe(env, sc, s, obj0)
    return fresh, probe_fresh, finite


def run_structural(env, sc: Scene, report: tc.Report, fresh, probe_fresh, finite):
    base = env.unwrapped
    am, om = base.action_manager, base.observation_manager

    # ---- dims
    act_rows = [[name, dim, type(am.get_term(name)).__name__] for name, dim in zip(am.active_terms, am.action_term_dim)]
    report.add(S_STRUCT, INFO, "action dim", f"{am.total_action_dim}")
    report.block(S_STRUCT, tc.format_table(["action term", "dim", "class"], act_rows))
    gdims = {g: om.group_obs_dim[g] for g in om.active_terms}
    actor = "policy" if "policy" in gdims else next(iter(gdims))
    critic_groups = [g for g in gdims if g != actor]
    actor_dim = int(math.prod(gdims[actor]))
    critic_dim = actor_dim + sum(int(math.prod(gdims[g])) for g in critic_groups if g in ("privileged", "critic"))
    report.add(S_STRUCT, INFO, "observation dims",
               f"actor ({actor}) {actor_dim}; critic = {actor} + {'+'.join(critic_groups) or 'nothing'} = {critic_dim}; "
               + ", ".join(f"{g}={tuple(d)}" for g, d in gdims.items()))
    report.data["dims"] = {"action": am.total_action_dim, "groups": {g: list(d) for g, d in gdims.items()},
                           "actor": actor_dim, "critic": critic_dim}

    # ---- reset distribution: many plain resets; only the event-written features are range-checked
    pool: dict[str, list] = {k: list(v) for k, v in fresh.items()}
    rounds = max(1, math.ceil(args.reset_samples / sc.n))
    for _ in range(rounds):
        env.reset()
        for k, v in sc.state().items():
            pool.setdefault(k, []).extend(v.tolist())
    ranges, unchecked = expected_reset_ranges(sc)
    rows = []
    worst = PASS
    for feat, (lo, hi, src) in sorted(ranges.items()):
        if feat not in pool:
            continue
        xs = pool[feat]
        tol = 2e-3 if feat.startswith("object/yaw") else 1e-3
        st, msg, stt = tc.check_range(xs, lo, hi, tol=tol)
        rows.append([feat, lo, hi, stt.get("min"), stt.get("max"), st])
        if st != PASS:
            report.add(S_STRUCT, st, f"reset range {feat}", msg + f" [{src}]")
        worst = max(worst, st, key=lambda s: {PASS: 0, INFO: 0, WARN: 1, FAIL: 2}[s])
    report.add(S_STRUCT, worst if worst != INFO else PASS, "reset distribution",
               f"{len(pool[next(iter(pool))])} resets x {len(rows)} features vs configured event/command ranges")
    report.block(S_STRUCT, tc.format_table(["feature", "cfg lo", "cfg hi", "obs min", "obs max", "status"], rows))
    for u in unchecked:
        report.add(S_STRUCT, INFO, "reset event not range-checked", u)

    # ---- leakage: perturb (random arm, gripper toggled), reset, compare with the fresh baseline
    after: dict[str, list] = {}
    probe_after: dict[str, list] = {}
    for r in range(args.leak_rounds):
        steps = int(round(1.5 / sc.dt))
        for k in range(steps):
            a = torch.rand(sc.n, am.total_action_dim, device=sc.dev) * 2 - 1
            grip = -1.0 if k < steps * 2 // 3 else 1.0  # closed most of the time, then opened
            a = _set_gripper(base, a, grip)
            obs, *_ = env.step(a)
            finite &= all(torch.isfinite(v).all().item() for v in obs.values() if isinstance(v, torch.Tensor))
        args_state["episodes_run"] = 1
        obs, _ = env.reset()
        finite &= all(torch.isfinite(v).all().item() for v in obs.values() if isinstance(v, torch.Tensor))
        s = sc.state()
        for k2, v in s.items():
            after.setdefault(k2, []).extend(v.tolist())
        o0 = sc.obj.data.root_pos_w.torch.clone() if sc.obj is not None else None
        for k2, v in _run_probe(env, sc, s, o0).items():
            probe_after.setdefault(k2, []).extend(v)
    report.add(S_STRUCT, PASS if finite else FAIL, "resets + steps",
               f"observations finite through {args.reset_samples}+ resets and {args.leak_rounds} random-action episodes"
               if finite else "NON-FINITE observation after a reset or random steps")
    report.data["leakage_random"] = _judge_leakage(report, sc, fresh, after, probe_fresh, probe_after,
                                                   "after random-action episode")


def _set_gripper(base, a: torch.Tensor, grip: float) -> torch.Tensor:
    am = base.action_manager
    col = 0
    for name, dim in zip(am.active_terms, am.action_term_dim):
        if "gripper" in name:
            a[:, col:col + dim] = grip
        col += dim
    return a


def _gripper_close(base, a: torch.Tensor) -> torch.Tensor:
    """(n,) bool: the gripper action term's command this step is CLOSE (< 0; +1 open / -1 close)."""
    am = base.action_manager
    col = 0
    for name, dim in zip(am.active_terms, am.action_term_dim):
        if "gripper" in name:
            return (a[:, col:col + dim] < 0).any(dim=1)
        col += dim
    return torch.zeros(a.shape[0], dtype=torch.bool, device=a.device)


def _run_probe(env, sc: Scene, s0, obj0) -> dict[str, list]:
    q0 = sc.anchor()
    for _ in range(args.probe_steps):
        env.step(sc.hold_action(-1.0, q0))
    return {k: v.tolist() for k, v in sc.probe_features(s0, obj0).items()}


LEAK_TOL = {"q/hand": 0.01, "q/": 2e-3, "qd/": 1e-3, "target-q/": 0.01, "object/z": 2e-3, "object/speed": 1e-3,
            "object/yaw": 0.02, "object/": 2e-3, "command/": 2e-3, "action/": 1e-3,
            "probe/arm_drift": 0.01, "probe/gripper": 0.02, "probe/object": 0.003}
"""Effect tolerances (rad, m, m/s): a difference below these is not treated as leakage even when a
test can detect it. Hand joints get 0.01 rad: millirad differences in an open hand are contact noise."""


def _tol(feat: str) -> float:
    for k, v in LEAK_TOL.items():
        if feat.startswith(k):
            return v
    return 1e-3


def _joint_group(nm: str) -> str:
    if nm.startswith("torso"):
        return "torso"
    if nm.startswith("head"):
        return "head"
    if nm.startswith("odom") or nm == "base_roll_joint":
        return "planar base"
    if "wheel" in nm or "caster" in nm:
        return "wheels/casters (zero-stiffness, along for the ride)"
    if nm.startswith("hand"):
        return "passive hand links"
    return "other joints"


def _judge_leakage(report, sc: Scene, fresh, after, probe_fresh, probe_after, label) -> dict:
    """Step-0 STATE (what the next episode starts from and observes) and post-reset BEHAVIOUR (the
    hold-and-close probe) must match fresh resets -> FAIL otherwise. Joints outside the task's arm and
    gripper (torso, head, planar base, passive links) are aggregated per group as WARN: they are not
    observed, but they explain a behavioural failure. A stale joint TARGET is a diagnostic on a joint an
    action term drives (the first action overwrites it before any physics step), a WARN otherwise."""
    driven = sc.driven_joints()
    task_joints = set(sc.arm_names) | set(sc.grip_names)
    has_gripper = any("gripper" in t for t in sc.base.action_manager.active_terms)
    rows, bad, warn = [], 0, 0
    groups: dict[str, list] = {}
    # one judgement: the KS tests share a family-wise alpha of 1e-3 (Bonferroni, DEV02-RLEAK)
    judged, ks_alpha, n_ks = tc.compare_reset_features(fresh, after, _tol, family_alpha=1e-3)
    for feat in sorted(judged):
        st, msg, info = judged[feat]
        joint = feat.split("/", 1)[1] if feat.startswith(("q/", "target-q/", "qd/")) else None
        note = ""
        if joint is not None and (joint not in task_joints or (joint.startswith("hand") and not has_gripper)):
            rows.append([feat, st, msg, info])
            if st == FAIL:
                dev = info.get("max_dev", info.get("outside_envelope", info.get("median_shift", 0.0)))
                groups.setdefault(_joint_group(joint), []).append((feat, dev))
            continue
        if feat.startswith("target-q/") and joint in driven:
            if st == FAIL:
                st, note = INFO, " (stale target on an action-driven joint: overwritten by the first action)"
        elif feat.startswith("target-q/") and st == FAIL:
            st, note = WARN, " (stale target on a joint NO action term drives)"
        rows.append([feat, st, msg + note, info])
        if st in (FAIL, WARN):
            bad += st == FAIL
            warn += st == WARN
            report.add(S_STRUCT, st, f"reset leakage {feat}", f"{label}: {msg}{note}")
    for g, items in sorted(groups.items()):
        st = INFO if g.startswith("wheels") else WARN
        warn += st == WARN
        worst = sorted(items, key=lambda x: -abs(x[1]))[:4]
        report.add(S_STRUCT, st, f"not reset: {g}",
                   f"{label}: {len(items)} feature(s) differ from fresh resets, largest "
                   + ", ".join(f"{f} {d:.3g}" for f, d in worst)
                   + " -- outside the task's arm/gripper; no reset event restores them")
    for feat in sorted(probe_after):
        if feat not in probe_fresh:
            continue
        st, msg, info = tc.compare_probe(probe_fresh[feat], probe_after[feat], tol=_tol(feat))
        rows.append([feat, st, msg, info])
        if st == FAIL:
            bad += 1
            report.add(S_STRUCT, FAIL, f"reset leakage {feat}", f"{label}: {msg}")
    n_after = len(next(iter(after.values()))) if after else 0
    st = FAIL if bad else (WARN if warn else PASS)
    report.add(S_STRUCT, st, f"reset leakage ({label})",
               f"{len(rows)} step-0 state / probe features, {n_after} post-episode resets vs fresh: "
               + (f"{bad} task-relevant leak(s)" if bad else
                  "task start state and post-reset behaviour independent of the previous episode")
               + (f"; {warn} warning(s)" if warn else "")
               + f" [KS family-wise alpha 1e-3 over {n_ks} feature(s): per-feature {ks_alpha:.2g}]")
    return {"label": label, "rows": rows, "ks_family_alpha": 1e-3, "ks_features": n_ks, "ks_alpha": ks_alpha}


# =================================================================================================
# Observations
# =================================================================================================


def run_observations(base, report: tc.Report, registered_corruption, claims_dep: bool):
    groups = obs_terms(base, registered_corruption)
    actor = "policy" if "policy" in groups else next(iter(groups))
    report.add(S_OBS, INFO, "deployable-actor claim",
               f"{'YES' if claims_dep else 'no'} -- privileged actor terms are {'FAIL' if claims_dep else 'WARN'}")
    rows = []
    for t in groups[actor]:
        cat, why = tc.classify_obs_term(t)
        st = tc.actor_term_status(cat, claims_dep)
        rows.append([t.name, t.func, t.dim, cat, "-" if t.noise is None else f"{t.noise:g}"])
        report.add(S_OBS, st, f"actor term {t.name}", f"{cat}: {why}")
    report.block(S_OBS, tc.format_table(["actor term", "function", "dim", "class", "noise"], rows))
    for g, terms in groups.items():
        if g == actor:
            continue
        priv = [t for t in terms if tc.classify_obs_term(t)[0] == tc.PRIVILEGED]
        report.add(S_OBS, INFO, f"critic-only group '{g}'",
                   f"{len(terms)} terms; privileged (fine for an asymmetric critic): "
                   + (", ".join(f"{t.name} [{tc.classify_obs_term(t)[1]}]" for t in priv) or "none"))
    corr = registered_corruption.get(actor)
    report.add(S_OBS, INFO, "actor noise in this config", "ENABLED" if corr else
               "disabled (a Play config evaluates without the training noise)")
    report.data["observations"] = {g: [dict(t.__dict__, category=tc.classify_obs_term(t)[0]) for t in ts]
                                   for g, ts in groups.items()}


# =================================================================================================
# Episode runner (random actions or scripted), with metrics
# =================================================================================================


class Metrics:
    """Per-env accumulators for one round. Only envs still in their first episode are updated."""

    def __init__(self, sc: Scene, family: str, reward_names):
        n, dev = sc.n, sc.dev
        self.sc, self.family = sc, family
        self.reward_names = list(reward_names)
        self.returns = torch.zeros(n, len(self.reward_names), device=dev)
        self.steps = torch.zeros(n, dtype=torch.long, device=dev)
        J = len(sc.arm_ids) + len(sc.grip_ids)
        self.joint_names = sc.arm_names + sc.grip_names
        self.joint_ids = list(sc.arm_ids) + list(sc.grip_ids)
        self.peak_cmd = torch.zeros(n, J, device=dev)
        self.near = torch.zeros(n, J, device=dev)
        self.stage_t = {s: torch.full((n,), float("nan"), device=dev) for s in PP_STAGES}
        self.max_fl = torch.zeros(n, device=dev)
        self.max_fr = torch.zeros(n, device=dev)
        self.min_obj_z = torch.full((n,), float("inf"), device=dev)
        self.forbid_sums: dict[str, torch.Tensor] = {}
        self.forbid_steps: dict[str, int] = {}
        self.prev_tgt = sc.robot.data.joint_pos_target.torch[:, self.joint_ids].clone()
        self.vlim = sc.vel_limits(self.joint_names)  # (J,) the limit each joint is judged against
        # ACHIEVED = displacement speed |q[t] - q[t-1]| / step_dt (undefined at round start and across a reset);
        # PhysX joint_vel is tracked alongside as a diagnostic only (task_checks.FDVelocityAccumulator).
        self.vel = tc.FDVelocityAccumulator(n, self.vlim.tolist(), sc.dt, tol=0.05)
        self.phase = None  # controller phase index per env this step (set by the runner), or None
        self.over_by_phase = torch.zeros(n, 16, dtype=torch.long, device=dev)
        self.grip_force_sum = torch.zeros(n, device=dev)
        self.grip_force_steps = torch.zeros(n, device=dev)
        rn = list(sc.robot.joint_names)
        self.coupling = None  # torso coupling (N32 regression check), only on a robot with a torso_lift_joint
        if H.TORSO_LIFT_JOINT in rn and "arm_lift_joint" in rn:
            self.lift_j, self.torso_j = rn.index("arm_lift_joint"), rn.index(H.TORSO_LIFT_JOINT)
            self.coupling = tc.TorsoCouplingAccumulator(n, sc.dt, ratio=H.TORSO_LIFT_RATIO)
        # DEV02-GRIP grip diagnostics (read-only; every pickplace / grasp run, baseline included)
        self.close_cmd = None  # gripper close commanded this step, set by the runner before env.step
        self.grip = GripProbe(sc, family) if family in ("pickplace", "grasp") and sc.obj is not None else None
        # DEV02-HAND instrumentation (only with --diag_hand; reads only)
        self.hand = HandProbe(sc, self.grip) if DIAG_HAND is not None and self.grip is not None else None
        self.lift = None  # DEV02-LIFT recorder (only with --diag_lift, scripted Grasp rounds; set by run_episodes)

    def pre_step(self):
        self.prev_tgt = self.sc.robot.data.joint_pos_target.torch[:, self.joint_ids].clone()

    def update(self, active: torch.Tensor, dones: torch.Tensor):
        sc, base = self.sc, self.sc.base
        live = active & ~dones  # the done step's state is already the next episode's
        step_r = base.reward_manager._step_reward * sc.dt
        self.returns[active] += step_r[active]
        self.steps += active.long()
        r = sc.robot
        qd = r.data.joint_vel.torch[:, self.joint_ids].abs()
        cmd = (r.data.joint_pos_target.torch[:, self.joint_ids] - self.prev_tgt).abs() / sc.dt
        q = r.data.joint_pos.torch[:, self.joint_ids]
        lo, hi = sc.lo[self.joint_ids], sc.hi[self.joint_ids]
        w = (hi - lo).clamp(min=1e-6)
        near = ((q - lo) <= 0.02 * w) | ((hi - q) <= 0.02 * w)
        m = live[:, None]
        self.peak_cmd = torch.where(m, torch.maximum(self.peak_cmd, cmd), self.peak_cmd)
        self.near += (near & m).float()
        contact = None
        t_ = getattr(base, "_pickplace_tracker", None)
        if t_ is not None:
            from hsrlab.mdp.pickplace import ENV_CONTACT_FORCE

            cf = t_.c.contact_force
            contact = ((t_.force_l > cf) | (t_.force_r > cf) | (torch.maximum(t_.env_force_l, t_.env_force_r)
                                                                 > ENV_CONTACT_FORCE)).tolist()
        self.vel.update(q.tolist(), qd.tolist(), live.tolist(), contact, dones.tolist())
        if self.coupling is not None:
            self.coupling.update(r.data.joint_pos_target.torch[:, self.lift_j].tolist(),
                                 r.data.joint_pos.torch[:, self.torso_j].tolist(), live.tolist(), dones.tolist())
        over = torch.tensor(self.vel.last_over, dtype=torch.bool, device=sc.dev)  # FD over the limit + 5 %
        if self.phase is not None:
            n_arm = len(sc.arm_ids)
            any_arm = over[:, :n_arm].any(dim=1)
            self.over_by_phase[torch.arange(sc.n, device=sc.dev), self.phase.clamp(0, 15)] += any_arm.long()
        t = getattr(base, "_pickplace_tracker", None)
        if self.family == "pickplace" and t is not None:
            self._pickplace(t, live, step_r)
        if self.grip is not None and self.close_cmd is not None:
            self.grip.update(live, self.close_cmd)
            if self.hand is not None:
                self.hand.update(live)
        if self.lift is not None:
            self.lift.update(live)

    def _pickplace(self, t, live, step_r):
        sc, base = self.sc, self.sc.base
        from hsrlab.mdp.rewards import _pad_positions

        l, r_ = _pad_positions(base, None)
        mid = 0.5 * (l + r_)
        obj = sc.obj.data.root_pos_w.torch
        clear = (torch.norm(mid - obj, dim=1) > t.c.grasp_threshold) & t.released_now
        now = self.steps.float() * sc.dt
        flags = {
            "reach": t.reached, "grasp": t.secure_now, "lift": t.secure_grasp, "transport": t.transported,
            "place": t.transported & t.in_target, "release": t.released_in_target,
            "retreat": t.released_in_target & clear, "success": t.success,
        }
        for s, f in flags.items():
            first = live & f.bool() & torch.isnan(self.stage_t[s])
            self.stage_t[s] = torch.where(first, now, self.stage_t[s])
        self.max_fl = torch.where(live, torch.maximum(self.max_fl, t.force_l), self.max_fl)
        self.max_fr = torch.where(live, torch.maximum(self.max_fr, t.force_r), self.max_fr)
        self.min_obj_z = torch.where(live, torch.minimum(self.min_obj_z, t.obj_z), self.min_obj_z)
        held = live & t.secure_now.bool()
        self.grip_force_sum += torch.where(held, torch.maximum(t.force_l, t.force_r), torch.zeros_like(t.force_l))
        self.grip_force_steps += held.float()
        from hsrlab.mdp.pickplace import ENV_CONTACT_FORCE

        states = {
            "placed_released": t.transported & t.in_target & t.released_now,
            "holding_at_target": t.transported & t.in_target & ~t.released_now,
            "pressed_below_rest": t.obj_z < t.c.rest_z - 0.003,
            "finger_table_press": torch.maximum(t.env_force_l, t.env_force_r) > ENV_CONTACT_FORCE,
        }
        for k, msk in states.items():
            msk = msk.bool() & live
            if k not in self.forbid_sums:
                self.forbid_sums[k] = torch.zeros(len(self.reward_names), device=sc.dev)
                self.forbid_steps[k] = 0
            self.forbid_sums[k] += step_r[msk].sum(dim=0)
            self.forbid_steps[k] += int(msk.sum())


class GripProbe:
    """DEV02-GRIP Stage B diagnostics (the internal DEV02-GRIP plan, Amendment 1), read from the articulation,
    the PickPlace tracker and the object pose; judging and pooling in ``tc.GripDiagAccumulator`` /
    ``tc.grip_diag_summary``. Reads only -- it never writes to the sim.

    * hold predicate -- PickPlace: tracker.bilateral (both finger-object forces > contact_force); Grasp has no
      finger contact sensors, so the GEOMETRIC hold (close commanded, pad midpoint within GRASP_THRESHOLD of the
      object, pad span < GRASP_MAX_SPAN) stands in and forces are NOT MEASURABLE;
    * ``both`` (PickPlace; DEV02-CHAT rule at the control step): held AND (a finger's net - object force >
      ENV_CONTACT_FORCE, or the object's lowest corner <= 2 mm above the table top over the table);
    * applied effort = articulation ``applied_torque`` (Isaac Lab's implicit-actuator estimate, clip(Kp e + Kd ed)
      at the effort limit) against the articulation's ``joint_effort_limits``;
    * palm frame = ``EE_PARENT_BODY`` (wrist_roll_link) pose; the palm's fixed offset leaves displacement norms
      unchanged.
    """

    def __init__(self, sc: Scene, family: str):
        from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

        self.sc, self.family, self.G = sc, family, G
        r = sc.robot
        jn = list(r.joint_names)
        self.fj = [j for j in tc.DIAG_GRIP_FINGER_JOINTS + (H.GRIPPER_DRIVE_JOINT,) if j in jn]
        self.fj_ids = [jn.index(j) for j in self.fj]
        self.pj = [j for j in tc.DIAG_GRIP_PASSIVE if j in jn]
        self.pj_ids = [jn.index(j) for j in self.pj]
        caps = r.data.joint_effort_limits.torch[0, self.fj_ids].tolist()
        self.acc = tc.GripDiagAccumulator(sc.n, sc.dt, self.fj, caps, self.pj)
        self.palm = list(r.body_names).index(H.EE_PARENT_BODY)
        self.tracker = getattr(sc.base, "_pickplace_tracker", None) if family == "pickplace" else None
        self.forces = self.tracker is not None
        cx, cy, cz = G.TABLE_CENTRE
        sx, sy, sz = G.TABLE_SIZE
        self.table = (cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz + sz / 2)
        size = getattr(getattr(sc.base.cfg.scene.object, "spawn", None), "size", None)
        self.half = torch.tensor([float(v) / 2 for v in (size if size is not None else [G.OBJECT_SIZE] * 3)],
                                 device=sc.dev)

    def update(self, live: torch.Tensor, close: torch.Tensor) -> None:
        from isaaclab.utils.math import matrix_from_quat, quat_apply_inverse

        from hsrlab.mdp.rewards import _pad_positions

        sc, r, G = self.sc, self.sc.robot, self.G
        obj = sc.obj.data.root_pos_w.torch
        pp = r.data.body_link_pos_w.torch[:, self.palm]
        pq = r.data.body_link_quat_w.torch[:, self.palm]
        obj_palm = quat_apply_inverse(pq, obj - pp)
        eff = r.data.applied_torque.torch[:, self.fj_ids].abs()
        q = r.data.joint_pos.torch
        secure = force_l = force_r = both = None
        if self.tracker is not None:
            t = self.tracker
            from hsrlab.mdp.pickplace import ENV_CONTACT_FORCE

            held = t.bilateral.bool()
            secure = t.secure_now.bool().tolist()
            force_l, force_r = t.force_l.tolist(), t.force_r.tolist()
            loc = obj - sc.base.scene.env_origins
            x0, x1, y0, y1, top = self.table
            over = (loc[:, 0] >= x0) & (loc[:, 0] <= x1) & (loc[:, 1] >= y0) & (loc[:, 1] <= y1)
            R = matrix_from_quat(sc.obj.data.root_quat_w.torch)
            low = loc[:, 2] - (R[:, 2, :].abs() * self.half).sum(dim=1)
            table = (torch.maximum(t.env_force_l, t.env_force_r) > ENV_CONTACT_FORCE) | (over & (low - top <= 0.002))
            both = (held & table).tolist()
        else:
            left, right = _pad_positions(sc.base, None)
            held = (close.bool() & (torch.norm(obj - 0.5 * (left + right), dim=1) < G.GRASP_THRESHOLD)
                    & (torch.norm(left - right, dim=1) < G.GRASP_MAX_SPAN))
        self.acc.update(live.tolist(), close.bool().tolist(), held.tolist(), obj_palm.tolist(),
                        q[:, self.pj_ids].tolist(), eff.tolist(), secure=secure, force_l=force_l, force_r=force_r,
                        both=both)
        self.last_held, self.last_obj_palm, self.last_forces = held, obj_palm, (force_l, force_r)

    def row(self, i: int) -> dict:
        out = self.acc.row(i, forces_measurable=self.forces)
        out["hold_predicate"] = ("tracker.bilateral (finger-object force > contact_force on both fingers)"
                                 if self.forces else "geometric (close cmd, pad midpoint < GRASP_THRESHOLD, span < "
                                                     "GRASP_MAX_SPAN); forces NOT MEASURABLE (no finger sensors)")
        return out


class HandProbe:
    """DEV02-HAND instrumentation (the internal DEV02-HAND plan, H0), only with --diag_hand. Reads only.

    Per control step, over the GripProbe hold predicate's held steps: the 9 hand DOFs' q, Isaac Lab's applied-torque
    estimate and PhysX's projected joint force (``get_dof_projected_joint_forces``: drive + limit + mimic constraint
    reactions), joint-limit occupancy (|q - limit| <= 0.02 rad, spring_proximal or mimic_distal), F / F-hat with
    F-hat = tau_crank / r_vw(alpha) (``hand_structure.FHAT_VARIANTS``), slip; coupling error over every live step.
    Pooling in ``hand_structure.HandAccumulator`` / ``hand_summary``."""

    def __init__(self, sc: Scene, grip: GripProbe):
        self.sc, self.grip = sc, grip
        jn = list(sc.robot.joint_names)
        self.ids = [jn.index(j) for j in HS.HAND_JOINTS]
        self.acc = HS.HandAccumulator(sc.n, DIAG_HAND.get("spring_k"), HS.URDF_COUPLINGS)

    def update(self, live: torch.Tensor) -> None:
        r = self.sc.robot
        d = r.data
        proj = HS.projected_joint_forces(r)[:, self.ids].tolist()
        fl, fr = self.grip.last_forces
        self.acc.update(live.tolist(), self.grip.last_held.tolist(), d.joint_pos.torch[:, self.ids].tolist(),
                        d.applied_torque.torch[:, self.ids].tolist(), proj,
                        d.joint_effort_limits.torch[:, self.ids].tolist(), force_l=fl, force_r=fr,
                        obj_palm=self.grip.last_obj_palm.tolist())

    def row(self, i: int) -> dict:
        return self.acc.row(i)


class LiftProbe:
    """DEV02-LIFT instrumentation (the internal DEV02-LIFT plan), only with --diag_lift. Reads only -- it
    never writes to the sim. Per env, per live control step from the first step whose time-aware Grasp phase is
    ``close`` (or later) to the end of the episode: object z, palm (``EE_PARENT_BODY`` = wrist_roll_link) z, pad
    midpoint z, the processed arm_lift joint target (``joint_pos_target``: what the actuator tracks) and the achieved
    arm_lift q, torso q, pad midpoint to object distance, pad span (``hsrlab.mdp.rewards._pad_positions``, the
    success collector's geometry), the object centre in the palm frame and the controller phase. Per-finger contact
    force: not measurable on the Grasp scene (no finger contact sensors) -> None."""

    def __init__(self, sc: Scene, ctrl):
        from hsrlab.controllers import time_aware_pickplace as tap
        from hsrlab.controllers import time_aware_grasp as tg

        self.sc, self.ctrl = sc, ctrl
        r = sc.robot
        jn = list(r.joint_names)
        self.lift_j = jn.index("arm_lift_joint")
        self.torso_j = jn.index(H.TORSO_LIFT_JOINT) if H.TORSO_LIFT_JOINT in jn else None
        self.palm = list(r.body_names).index(H.EE_PARENT_BODY)
        self.close_idx, self.names = tap.CLOSE, tg.PHASE_NAMES
        self.started = [False] * sc.n
        self.step_ct = [0] * sc.n
        self.tr = [{k: [] for k in DIAG_LIFT.TRACE_FIELDS} for _ in range(sc.n)]

    def update(self, live: torch.Tensor) -> None:
        from isaaclab.utils.math import quat_apply_inverse

        from hsrlab.mdp.rewards import _pad_positions

        sc, r = self.sc, self.sc.robot
        d = r.data
        obj = sc.obj.data.root_pos_w.torch
        pp = d.body_link_pos_w.torch[:, self.palm]
        pq = d.body_link_quat_w.torch[:, self.palm]
        op = quat_apply_inverse(pq, obj - pp)
        left, right = _pad_positions(sc.base, None)
        mid = 0.5 * (left + right)
        torso = d.joint_pos.torch[:, self.torso_j] if self.torso_j is not None else torch.zeros_like(obj[:, 0])
        cols = torch.stack([obj[:, 2], pp[:, 2], mid[:, 2], d.joint_pos_target.torch[:, self.lift_j],
                            d.joint_pos.torch[:, self.lift_j], torso, torch.norm(obj - mid, dim=1),
                            torch.norm(left - right, dim=1), op[:, 0], op[:, 1], op[:, 2]], dim=1).tolist()
        ph = self.ctrl.ctrl.phase.tolist()
        lv = live.tolist()
        keys = ("obj_z", "palm_z", "padmid_z", "lift_cmd", "lift_q", "torso_q", "mid_dist", "span", "obj_palm_x",
                "obj_palm_y", "obj_palm_z")
        for i in range(sc.n):
            if not lv[i]:
                continue
            k = self.step_ct[i]
            self.step_ct[i] += 1
            if not self.started[i] and int(ph[i]) >= self.close_idx:
                self.started[i] = True
            if not self.started[i]:
                continue
            t = self.tr[i]
            t["step"].append(k)
            t["phase"].append(self.names[int(ph[i])])
            for nm, v in zip(keys, cols[i]):
                t[nm].append(round(v, 6))
            t["force_l"].append(None)
            t["force_r"].append(None)

    def trace(self, i: int) -> dict:
        return {"live_steps": self.step_ct[i], **self.tr[i]}


LIFT_STATE: dict = {"traces": {}}


def pp_row(base, i: int, met: Metrics, sc: Scene) -> dict:
    t = base._pickplace_tracker
    v = {k: x[i].item() for k, x in t.last_episode.items()}
    row = {s: not math.isnan(met.stage_t[s][i].item()) for s in PP_STAGES}
    # The latched flags in the snapshot are authoritative for the tracker's own stages.
    row["reach"] = bool(v["reached"]) or row["reach"]
    row["lift"] = bool(v["secure_grasp"])
    row["transport"] = bool(v["transported"])
    row["release"] = bool(v["released_in_target"])
    row["success"] = bool(v["success"])
    row.update({
        "times_s": {s: (None if math.isnan(met.stage_t[s][i].item()) else round(met.stage_t[s][i].item(), 3))
                    for s in PP_STAGES},
        "final_xy_error_m": round(v["final_xy_error"], 4),
        "final_object_z_m": round(v["final_z"], 4),
        "peak_object_height_m": round(v["peak_z"], 4),
        "min_object_z_m": round(met.min_obj_z[i].item(), 4),
        "drops": int(v["drops"]), "knocked": bool(v["knocked"]),
        "finger_object_force_peak_N": [round(met.max_fl[i].item(), 2), round(met.max_fr[i].item(), 2)],
        "finger_object_force_mean_while_held_N": (round(met.grip_force_sum[i].item() / met.grip_force_steps[i].item(), 2)
                                                  if met.grip_force_steps[i].item() > 0 else None),
        "finger_env_force_peak_N": round(v.get("peak_env_force", float("nan")), 2),
        "finger_env_force_mean_while_loaded_N": (round(v["env_force_sum"] / v["env_contact_steps"], 2)
                                                 if v.get("env_contact_steps", 0) > 0 else None),
        "finger_env_contact_steps": int(v.get("env_contact_steps", 0)),
    })
    return row


def run_episodes(env, sc: Scene, family: str, policy: str, trials: int, report: tc.Report,
                 leak_after: dict | None = None, probe_after: dict | None = None):
    """Run first episodes until ``trials`` are collected. policy: 'random' | 'scripted'."""
    base = env.unwrapped
    rows: list[dict] = []
    agg = None
    rounds = math.ceil(trials / sc.n)
    from hsrlab.evaluation.episode_stats import make_collector

    for rnd in range(rounds):
        want = min(sc.n, trials - len(rows))
        env.reset()
        ctrl = make_controller(base, sc, family) if policy == "scripted" else None
        met = Metrics(sc, family, base.reward_manager.active_terms)
        if DIAG_LIFT is not None and ctrl is not None and family == "grasp":
            met.lift = LiftProbe(sc, ctrl)
        coll = None
        if family in ("reach", "grasp"):
            coll = make_collector(args.task, num_envs=sc.n, target_episodes=10 ** 9, step_dt=sc.dt)
        finished = torch.zeros(sc.n, dtype=torch.bool, device=sc.dev)
        finished[want:] = True  # surplus envs idle (held, open) and are not scored
        probe_left = torch.full((sc.n,), -1, dtype=torch.long, device=sc.dev)
        s_post: dict[int, dict] = {}
        o_post: dict[int, torch.Tensor] = {}
        q_anchor = sc.anchor()
        fresh_start = [args_state["episodes_run"] == 0] * sc.n
        tj = sc.robot.joint_names.index("torso_lift_joint") if "torso_lift_joint" in sc.robot.joint_names else None
        torso0 = (sc.robot.data.joint_pos.torch[:, tj].tolist() if tj is not None else [None] * sc.n)
        torso0 = [None if v is None else round(v, 4) for v in torso0]
        phase_steps = torch.zeros(sc.n, 16, dtype=torch.long, device=sc.dev) if ctrl is not None else None
        max_steps = int(base.max_episode_length) + args.probe_steps + 5
        round_rows: dict[int, dict] = {}
        prev_ph = None
        ready_err: dict[int, dict] = {}
        for _ in range(max_steps):
            if ctrl is not None:
                a = ctrl.act()
            else:
                a = torch.rand(sc.n, base.action_manager.total_action_dim, device=sc.dev) * 2 - 1
            idle = finished
            probing = probe_left > 0
            hold = sc.hold_action(1.0, q_anchor)
            hold_close = sc.hold_action(-1.0, q_anchor)
            a = torch.where(idle[:, None], torch.where(probing[:, None], hold_close, hold), a)
            if ctrl is not None and phase_steps is not None:
                ph = ctrl.phase_index()
                if ph is not None:
                    ph = ph.clone()
                    phase_steps[torch.arange(sc.n, device=sc.dev), ph.clamp(0, 15)] += (~finished).long()
                    met.phase = ph
                    if prev_ph is not None and hasattr(ctrl.ctrl, "q_ready"):
                        left_ready = (prev_ph == 1) & (ph != 1) & ~finished
                        if left_ready.any():
                            err = (sc.robot.data.joint_pos.torch[:, sc.arm_ids] - ctrl.ctrl.q_ready).abs()
                            for i in left_ready.nonzero().flatten().tolist():
                                ready_err[i] = {nm: round(float(err[i, k]), 3) for k, nm in enumerate(sc.arm_names)}
                    prev_ph = ph
            met.pre_step()
            if met.grip is not None:
                met.close_cmd = _gripper_close(base, a)
            _, _, term, trunc, _ = env.step(a)
            dones = term | trunc
            active = ~finished
            met.update(active, dones)
            if coll is not None:
                coll.record(base, dones)
            # probes on envs that already finished
            probe_left = torch.where(probe_left > 0, probe_left - 1, probe_left)
            for i in (probe_left == 0).nonzero().flatten().tolist():
                pf = sc.probe_features(s_post[i], o_post.get(i))
                if probe_after is not None:
                    for k, v in pf.items():
                        probe_after.setdefault(k, []).append(v[i].item())
                probe_left[i] = -1
            for i in (dones & active).nonzero().flatten().tolist():
                if family == "pickplace":
                    row = pp_row(base, i, met, sc)
                elif coll is not None:
                    ep = [e for e in coll.episodes if e["env"] == i]
                    e = ep[-1] if ep else {}
                    row = _collector_row(family, e)
                else:
                    row = {"success": False}
                row.update({
                    "trial": len(rows) + len(round_rows), "round": rnd, "env": i,
                    "terminated_by": "timeout" if bool(trunc[i]) else "termination",
                    "episode_s": round(met.steps[i].item() * sc.dt, 3),
                    "return": round(met.returns[i].sum().item(), 3),
                    "return_terms": {nm: round(met.returns[i, k].item(), 3) for k, nm in enumerate(met.reward_names)},
                    "peak_cmd_rate": {nm: round(met.peak_cmd[i, k].item(), 4) for k, nm in enumerate(met.joint_names)},
                    "near_limit_frac": {nm: round(met.near[i, k].item() / max(1, met.steps[i].item()), 4)
                                        for k, nm in enumerate(met.joint_names)},
                    "achieved_velocity_fd": {
                        "peak_abs": {nm: round(met.vel.fd_peak[i][k], 4) for k, nm in enumerate(met.joint_names)},
                        "samples": {nm: met.vel.fd_samples[i][k] for k, nm in enumerate(met.joint_names)},
                        "over_limit_steps": {nm: met.vel.fd_over[i][k] for k, nm in enumerate(met.joint_names)},
                        "over_limit_steps_in_contact": {nm: met.vel.fd_over_contact[i][k]
                                                        for k, nm in enumerate(met.joint_names)},
                        "over_limit_longest_run": {nm: met.vel.fd_run_max[i][k]
                                                   for k, nm in enumerate(met.joint_names)},
                    },
                    "reported_velocity_physx": {
                        "peak_abs": {nm: round(met.vel.px_peak[i][k], 4) for k, nm in enumerate(met.joint_names)},
                        "over_limit_steps": {nm: met.vel.px_over[i][k] for k, nm in enumerate(met.joint_names)},
                        "over_limit_steps_in_contact": {nm: met.vel.px_over_contact[i][k]
                                                        for k, nm in enumerate(met.joint_names)},
                    },
                    "fresh_start": fresh_start[i],
                    "torso_at_start": torso0[i],
                })
                if met.grip is not None:
                    row["grip_diag"] = met.grip.row(i)
                if met.hand is not None:
                    row["hand_diag"] = met.hand.row(i)
                if met.lift is not None:
                    LIFT_STATE["traces"][(rnd, i)] = met.lift.trace(i)
                if met.coupling is not None:
                    cs = met.coupling.samples[i]
                    COUPLING_SAMPLES[policy].extend(cs)
                    sm = tc.summarize(cs)
                    row["torso_coupling"] = {"settled_steps": len(cs),
                                             "median_abs_err_m": None if sm["median"] is None else round(sm["median"], 5),
                                             "max_abs_err_m": None if sm["max"] is None else round(sm["max"], 5)}
                if ctrl is not None:
                    row.update(ctrl.describe(i, phase_steps[i] if phase_steps is not None else None, sc.dt))
                    row["ready_exit_abs_err"] = ready_err.get(i)
                    names_ = getattr(ctrl, "names", None)
                    if names_:
                        row["arm_over_vel_fd_steps_by_phase"] = {names_[k]: int(met.over_by_phase[i, k])
                                                              for k in range(len(names_)) if int(met.over_by_phase[i, k])}
                round_rows[i] = row
                finished[i] = True
                # the env auto-reset inside step(): this is step 0 of its next episode
                s = sc.state()
                if leak_after is not None:
                    for k, v in s.items():
                        leak_after.setdefault(k, []).append(v[i].item())
                s_post[i] = {k: v.clone() for k, v in s.items()}
                q_anchor[i] = sc.robot.data.joint_pos.torch[i]
                if sc.obj is not None:
                    o_post[i] = sc.obj.data.root_pos_w.torch.clone()
                probe_left[i] = args.probe_steps
            if finished.all() and not (probe_left > 0).any():
                break
        rows.extend(round_rows[i] for i in sorted(round_rows))
        args_state["episodes_run"] = 1
        if met.forbid_sums:
            if agg is None:
                agg = {"sums": {}, "steps": {}, "names": met.reward_names}
            for k, v in met.forbid_sums.items():
                agg["sums"][k] = agg["sums"].get(k, 0) + v.cpu()
                agg["steps"][k] = agg["steps"].get(k, 0) + met.forbid_steps[k]
    return rows, agg


def _collector_row(family: str, e: dict) -> dict:
    if family == "grasp":
        return {"reach": bool(e.get("stage_reached")), "grasp": bool(e.get("stage_grasped")),
                "lift": bool(e.get("stage_lifted")), "success": bool(e.get("success")),
                "times_s": {"grasp": e.get("time_to_grasp_s") or None}}
    if family == "reach":
        return {"reach": bool(e.get("success")), "success": bool(e.get("success")),
                "min_position_error_m": e.get("min_position_error_m"),
                "times_s": {"reach": e.get("time_to_success_s") or None}}
    return {"success": bool(e.get("success"))}


# =================================================================================================
# Controllers
# =================================================================================================


def make_controller(base, sc: Scene, family: str):
    if family == "pickplace":
        return PickPlaceDriver(base, sc)
    if family == "grasp":
        return TimeAwareGraspDriver(base, sc) if args.controller == "time_aware" else GraspDriver(base, sc)
    if family == "reach":
        return TimeAwareReachDriver(base, sc) if args.controller == "time_aware" else ReachDriver(base, sc)
    return None


class PickPlaceDriver:
    """ScriptedPickPlace (validated v0.1 constants). With the release controller installed, its
    ``ScriptedPickPlaceReleaseRetreat`` subclass: identical up to RELEASE, then the batched
    PLACE->OPEN->CONFIRM_RELEASE->RETREAT->CONFIRM_CLEARANCE->HOLD state machine owns the arm and gripper."""

    TIMEOUTS = {"ready": 2.5, "approach": 4.0, "descend": 3.0, "lift": 3.0, "transport": 5.0, "align": 2.5,
                "lower": 3.0}

    def __init__(self, base, sc: Scene):
        from hsrlab.validation.scripted_pickplace import PHASE_NAMES, ScriptedPickPlace

        self.base, self.sc = base, sc
        self.names = PHASE_NAMES
        rest_z = base.cfg.pickplace_criteria["rest_z"]
        self.rr_mod = None
        self.time_aware = args.controller == "time_aware"
        if self.time_aware:
            from hsrlab.controllers import release_retreat as rr_mod
            from hsrlab.controllers import time_aware_pickplace as ta

            self.ctrl = ta.TimeAwarePickPlace(base, rest_z)
            self.names = ta.PHASE_NAMES
            self.rr_mod = rr_mod
            RR_STATE["used"] = True
            self.target = base.command_manager.get_term("place_target")
            return
        if args.release_retreat != "off":
            mod = _try_import("hsrlab.controllers.release_retreat")
            if not isinstance(mod, Exception) and hasattr(mod, "ReleaseRetreatController"):
                self.ctrl = mod.ScriptedPickPlaceReleaseRetreat(
                    base, rest_z, ema_compensation=args.controller_shaping, command_rate_limit=args.command_rate_limit or args.controller_shaping,
                    lower_max_joint_step=args.lower_step, lower_hold_at_rest=args.lower_hold)
                self.rr_mod = mod
            elif args.release_retreat == "on":
                raise RuntimeError(f"--release_retreat on, but hsrlab.controllers.release_retreat is unavailable: {mod}")
        if self.rr_mod is None:
            self.ctrl = ScriptedPickPlace(base, rest_z)
        RR_STATE["used"] = self.rr_mod is not None
        self.target = base.command_manager.get_term("place_target")

    def act(self) -> torch.Tensor:
        arm, close = self.ctrl.step(self.target.target_pos_w)
        return torch.cat([arm, torch.where(close, -1.0, 1.0)[:, None]], dim=1)

    def phase_index(self):
        return self.ctrl.phase

    def describe(self, i: int, steps, dt: float) -> dict:
        out = {"last_phase": self.names[int(self.ctrl.phase[i])],
               "phases_reached": [self.names[k] for k in range(len(self.names)) if self.ctrl.phase_reached[i, k]]}
        if self.time_aware:
            out.update(self.ctrl.describe(i))
            if steps is not None:
                out["phase_time_s"] = {self.names[k]: round(int(steps[k]) * dt, 3) for k in range(len(self.names))
                                       if int(steps[k])}
        elif steps is not None:
            dur = {self.names[k]: round(int(steps[k]) * dt, 3) for k in range(len(self.names)) if int(steps[k])}
            out["phase_time_s"] = dur
            out["phase_timeouts"] = [p for p, lim in self.TIMEOUTS.items() if dur.get(p, 0.0) >= lim - 1.5 * dt]
        se = getattr(self.ctrl, "stall_exits", None)
        if se is not None:
            out["stall_exits"] = {self.names[k]: int(se[i, k]) for k in range(len(self.names)) if int(se[i, k])}
        if self.rr_mod is not None:
            m = self.ctrl.rr.metrics()

            def f(k):
                v = float(m[k][i])
                return None if math.isnan(v) else round(v, 4)

            out.update({
                "rr_engaged": bool(m["engaged"][i]),
                "rr_state": self.rr_mod.STATE_NAMES[int(m["state"][i])],
                "rr_failure": self.rr_mod.FAIL_NAMES[int(m["failure"][i])],
                "rr_released": bool(m["released"][i]), "rr_cleared": bool(m["cleared"][i]),
                "rr_success": bool(m["success"][i]),
                "rr_placement_error_at_release_m": f("placement_error_at_release"),
                "rr_object_displacement_after_release_m": f("object_displacement_after_release"),
                "rr_fingertip_contact_duration_s": f("fingertip_contact_duration_s"),
                "rr_fingertip_peak_force_N": f("fingertip_peak_force"),
            })
        return out


RR_STATE = {"used": False}




class GraspDriver(PickPlaceDriver):
    def __init__(self, base, sc: Scene):
        from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G
        from hsrlab.validation.scripted_pickplace import PHASE_NAMES, ScriptedPickPlace

        self.base, self.sc = base, sc
        self.names = PHASE_NAMES
        self.ctrl = ScriptedPickPlace(base, G.TABLE_HEIGHT + G.OBJECT_SIZE / 2, variant="lift_high")
        self.goal = sc.obj.data.root_pos_w.torch.clone()
        self.rr_mod = None
        self.time_aware = False  # PickPlaceDriver.describe() reads it (was unset: AttributeError since 7b941c4)

    def act(self) -> torch.Tensor:
        arm, close = self.ctrl.step(self.goal)
        return torch.cat([arm, torch.where(close, -1.0, 1.0)[:, None]], dim=1)


class TimeAwareGraspDriver(PickPlaceDriver):
    """DEV02-REFS: hsrlab.controllers.time_aware_grasp.TimeAwareGrasp (TimeAwarePickPlace through LIFT, then HOLD;
    lift to the old reference's lift_high height, clipped to reachability)."""

    def __init__(self, base, sc: Scene):
        from hsrlab.controllers import time_aware_grasp as tg
        from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

        self.base, self.sc, self.G = base, sc, G
        self.ctrl = tg.TimeAwareGrasp(base, G.TABLE_HEIGHT + G.OBJECT_SIZE / 2)
        self.names = tg.PHASE_NAMES
        self.rr_mod = None
        self.time_aware = True
        # time to success, by the GraspEpisodeCollector's own criterion (held: pad midpoint within GRASP_THRESHOLD
        # of the object and span < GRASP_MAX_SPAN, while the object is above LIFT_HEIGHT); the collector itself
        # records only the time to grasp
        self.t = 0
        self.t_success = torch.full((sc.n,), float("nan"), device=sc.dev)

    def act(self) -> torch.Tensor:
        from hsrlab.mdp.rewards import _pad_positions

        G = self.G
        left, right = _pad_positions(self.base, None)
        obj = self.sc.obj.data.root_pos_w.torch
        held = ((torch.norm(obj - 0.5 * (left + right), dim=1) < G.GRASP_THRESHOLD)
                & (torch.norm(left - right, dim=1) < G.GRASP_MAX_SPAN) & (obj[:, 2] > G.LIFT_HEIGHT))
        self.t_success = torch.where(held & torch.isnan(self.t_success),
                                     torch.full_like(self.t_success, self.t * self.sc.dt), self.t_success)
        self.t += 1
        arm, close = self.ctrl.step()
        return torch.cat([arm, torch.where(close, -1.0, 1.0)[:, None]], dim=1)

    def describe(self, i: int, steps, dt: float) -> dict:
        out = super().describe(i, steps, dt)
        v = float(self.t_success[i])
        out["time_to_success_s"] = None if math.isnan(v) else round(v, 3)
        return out


class TimeAwareReachDriver:
    """DEV02-REFS: hsrlab.controllers.time_aware_reach.TimeAwareReach (one planned synchronized trapezoid to the IK
    solution of the commanded ee_pose position, replanned on a new command, then hold)."""

    def __init__(self, base, sc: Scene):
        from hsrlab.controllers import time_aware_reach as tr

        self.base, self.sc = base, sc
        self.ctrl = tr.TimeAwareReach(base)
        self.names = tr.PHASE_NAMES

    def act(self) -> torch.Tensor:
        return self.ctrl.step()

    def phase_index(self):
        return self.ctrl.phase

    def describe(self, i, steps, dt) -> dict:
        out = self.ctrl.describe(i)
        if steps is not None:
            out["phase_time_s"] = {self.names[k]: round(int(steps[k]) * dt, 3) for k in range(len(self.names))
                                   if int(steps[k])}
        return out


class ReachDriver:
    """Damped-least-squares IK on the scored ee_frame point toward the commanded position."""

    def __init__(self, base, sc: Scene):
        from hsrlab.validation.scripted_pickplace import _ee_parent_body_from_scene

        self.base, self.sc = base, sc
        r = sc.robot
        self.ids = sc.arm_ids
        body = _ee_parent_body_from_scene(base)
        self.body_idx = r.find_bodies(body)[0][0]
        self.jac_idx = self.body_idx - 1 if r.is_fixed_base else self.body_idx
        self.cols = self.ids if r.is_fixed_base else [j + 6 for j in self.ids]
        self.lo, self.hi = sc.lo[self.ids], sc.hi[self.ids]
        self.name = base.action_manager.active_terms[0]

    def act(self) -> torch.Tensor:
        from hsrlab.validation.scripted_pickplace import _skew

        base, r = self.base, self.sc.robot
        cmd = base.command_manager.get_command("ee_pose")[:, :3]
        des = r.data.root_pos_w.torch + quat_apply(r.data.root_quat_w.torch, cmd)
        ee = base.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
        J = r.data.body_com_jacobian_w.torch[:, self.jac_idx][:, :, self.cols]
        com = r.data.body_com_pos_w.torch[:, self.body_idx]
        Jv = J[:, :3] - _skew(ee - com) @ J[:, 3:]
        dp = des - ee
        dp = dp * (0.05 / torch.norm(dp, dim=1, keepdim=True).clamp(min=0.05)) * 3.0
        Jt = Jv.transpose(1, 2)
        A = Jt @ Jv + (0.03 ** 2) * torch.eye(len(self.ids), device=self.sc.dev)
        dq = torch.linalg.solve(A, Jt @ dp[..., None])[..., 0].clamp(-0.06, 0.06)
        q = r.data.joint_pos.torch[:, self.ids]
        q_cmd = torch.maximum(torch.minimum(q + dq, self.hi), self.lo)
        return 2.0 * (q_cmd - self.lo) / (self.hi - self.lo) - 1.0

    def phase_index(self):
        return None

    def describe(self, i, steps, dt) -> dict:
        return {}


# =================================================================================================
# Reports for scripted / physical
# =================================================================================================


def report_alignment(report: tc.Report, rows_random, rows_script, agg, family, dt):
    st, msg, info = tc.reward_alignment([r["return"] for r in rows_random], [r["success"] for r in rows_random])
    report.add(S_ALIGN, st, "random actions", msg)
    if rows_script is not None:
        st, msg, info = tc.reward_alignment([r["return"] for r in rows_script], [r["success"] for r in rows_script])
        report.add(S_ALIGN, st, "scripted controller", msg)
        allr = rows_random + rows_script
        st, msg, info = tc.reward_alignment([r["return"] for r in allr], [r["success"] for r in allr])
        report.add(S_ALIGN, st, "pooled (random + scripted)", msg)
    if agg is None:
        report.add(S_ALIGN, INFO, "reward pays for forbidden states",
                   f"not measurable for family '{family}' (no task tracker exposes the forbidden states)")
        return
    names = agg["names"]
    sums = {k: {nm: float(v[j]) for j, nm in enumerate(names)} for k, v in agg["sums"].items()}
    expl = {"holding_at_target": "on target but fingers still loaded: success requires release",
            "pressed_below_rest": "object > 3 mm below its table rest height: pushed into the table",
            "finger_table_press": "a finger pressing > 5 N on something other than the object"}
    for st, name, msg, info in tc.forbidden_state_payment(
            sums, agg["steps"], "placed_released", ["holding_at_target", "pressed_below_rest", "finger_table_press"],
            dt, expl):
        report.add(S_ALIGN, st, f"forbidden state {name}", msg)
    report.data["forbidden_states"] = {"sums": sums, "steps": agg["steps"]}


def report_scripted(report: tc.Report, rows, family, base, section=S_SCRIPT, label="", detail=True):
    if not rows:
        report.add(section, FAIL, "scripted trials", "no episode completed")
        return
    stages = PP_STAGES if family == "pickplace" else (["reach", "grasp", "lift", "success"] if family == "grasp"
                                                     else ["reach", "success"])
    # success does not require retreat, so a failure is attributed along the success path only
    path = [s_ for s_ in stages if s_ != "retreat"]
    table = tc.stage_rates(rows, stages)
    report.block(section, f"      stage table{label} (n={len(rows)})\n" + tc.format_table(
        ["stage", "count", "n", "rate", "definition"],
        [[s_, k, n, r, PP_STAGE_DEF.get(s_, "") if family == "pickplace" else ""] for s_, k, n, r in table]))
    sr = table[-1][3]
    st = FAIL if sr < args.min_success else (WARN if sr < 0.90 else PASS)
    failed = [r for r in rows if not r["success"]]
    fb = tc.failure_breakdown(failed, path)
    report.add(section, st, f"scripted success{label}",
               f"{sr:.2f} ({table[-1][1]}/{len(rows)}); gate FAIL < {args.min_success:.2f}, WARN < 0.90; "
               f"failures by first failed stage: {fb or 'none'}")
    fresh = [r for r in rows if r.get("fresh_start")]
    post = [r for r in rows if not r.get("fresh_start")]
    if fresh and post:
        tf = [r.get("torso_at_start") for r in post if r.get("torso_at_start") is not None]
        report.add(section, INFO, f"fresh-start vs post-episode trials{label}",
                   f"success {tc.mean([float(r['success']) for r in fresh]):.2f} (n={len(fresh)}, first episode on an "
                   f"untouched robot) vs {tc.mean([float(r['success']) for r in post]):.2f} (n={len(post)}, after a "
                   f"previous episode" + (f"; torso_lift at start {min(tf):.3f}..{max(tf):.3f} m" if tf else "") + ")")
    if family == "pickplace" and rows and "rr_engaged" in rows[0]:
        eng = [r for r in rows if r["rr_engaged"]]
        if eng:
            fails = {}
            for r in eng:
                fails[r["rr_failure"]] = fails.get(r["rr_failure"], 0) + 1
            pe = tc.summarize(r["rr_placement_error_at_release_m"] for r in eng)
            dsp = tc.summarize(r["rr_object_displacement_after_release_m"] for r in eng)
            cd = tc.summarize(r["rr_fingertip_contact_duration_s"] for r in eng)
            pf = tc.summarize(r["rr_fingertip_peak_force_N"] for r in eng)
            report.add(section, INFO, f"ReleaseRetreatController{label}",
                       f"engaged {len(eng)}/{len(rows)}; released {sum(r['rr_released'] for r in eng)}, "
                       f"cleared {sum(r['rr_cleared'] for r in eng)}, rr-success {sum(r['rr_success'] for r in eng)}; "
                       f"end codes {fails}")
            report.block(section, f"      release/retreat metrics{label} (engaged trials)\n" + tc.format_table(
                ["metric", "n", "mean", "median", "max"],
                [["placement error at release, m", pe["n"], pe["mean"], pe["median"], pe["max"]],
                 ["object displacement after release, m", dsp["n"], dsp["mean"], dsp["median"], dsp["max"]],
                 ["fingertip contact duration (OPEN on), s", cd["n"], cd["mean"], cd["median"], cd["max"]],
                 ["fingertip peak force (OPEN on), N", pf["n"], pf["mean"], pf["median"], pf["max"]]]))
    if not detail:
        return
    for r in failed:
        first = tc.first_failed_stage(r, path)
        extra = ""
        if "last_phase" in r:
            extra = f"; controller last phase '{r['last_phase']}'"
            if r.get("phase_timeouts"):
                extra += f", phase time-outs hit: {r['phase_timeouts']}"
        if family == "pickplace":
            extra += (f"; drops {r['drops']}, peak object z {r['peak_object_height_m']} m, final xy err "
                      f"{r['final_xy_error_m']} m, knocked={r['knocked']}")
            if r.get("rr_engaged"):
                extra += f"; release-retreat end '{r['rr_state']}'/{r['rr_failure']}"
        extra += "" if r.get("fresh_start") else " [post-episode start]"
        report.add(section, INFO, f"failed trial {r['trial']}", f"first failed stage '{first}'{extra}")
    if family == "pickplace":
        gcfg = base.action_manager.get_term("gripper_action").cfg
        n_ret = sum(1 for r in rows if r.get("retreat"))
        if getattr(gcfg, "freeze_joint_names", None):
            report.add(section, INFO, "retreat stage",
                       f"{n_ret}/{len(rows)} cleared. The task's gripper action FREEZES the arm targets once the hand "
                       "opens after a grasp (freeze_joint_names set): no controller can retreat on this action "
                       "interface; any clearance comes from the open fingers alone")


def report_physical(report: tc.Report, rows, sc: Scene, env_cfg, family):
    if not rows:
        return
    base = sc.base
    names = sc.arm_names + sc.grip_names
    ids = list(sc.arm_ids) + list(sc.grip_ids)
    sim_lim = sc.robot.data.joint_vel_limits.torch[0, ids].tolist()
    prof, prof_src, prov_lim = sc.prof_limits, sc.prof_src, sc.prov_limits
    fd = [r["achieved_velocity_fd"] for r in rows]
    px = [r["reported_velocity_physx"] for r in rows]
    peak = {nm: max(f["peak_abs"][nm] for f in fd) for nm in names}           # ACHIEVED: displacement FD
    cmdp = {nm: max(r["peak_cmd_rate"][nm] for r in rows) for nm in names}
    near = {nm: tc.mean([r["near_limit_frac"][nm] for r in rows]) for nm in names}
    over_steps = {nm: sum(f["over_limit_steps"][nm] for f in fd) for nm in names}
    over_run = {nm: max(f["over_limit_longest_run"][nm] for f in fd) for nm in names}
    over_trials = {nm: sum(1 for f in fd if f["over_limit_steps"][nm]) for nm in names}
    over_cont = {nm: sum(f["over_limit_steps_in_contact"][nm] for f in fd) for nm in names}
    fd_samples = {nm: sum(f["samples"][nm] for f in fd) for nm in names}
    px_peak = {nm: max(p["peak_abs"][nm] for p in px) for nm in names}          # PhysX joint_vel: diagnostic
    px_over = {nm: sum(p["over_limit_steps"][nm] for p in px) for nm in names}
    px_cont = {nm: sum(p["over_limit_steps_in_contact"][nm] for p in px) for nm in names}
    vrows, verdicts = [], {}
    for nm, sl in zip(names, sim_lim):
        lim, src = prof.get(nm), prof_src.get(nm, "")
        profile_limit = lim is not None
        if not profile_limit:
            lim, src = sl, "USD/PhysX limit; this profile sets no velocity_limit_sim"
        st, msg, vinfo = tc.velocity_verdict(peak[nm], cmdp[nm] if profile_limit else None, lim, 0.05,
                                             over_steps[nm], over_cont[nm], profile_limit, limit_source=src,
                                             physx_peak=px_peak[nm], physx_over_steps=px_over[nm],
                                             physx_over_steps_in_contact=px_cont[nm])
        msg += (f"; achieved (FD) > limit+5 % on {over_steps[nm]} of {fd_samples[nm]} FD steps in "
                f"{over_trials[nm]}/{len(rows)} trials, longest run {over_run[nm]} step(s); PhysX joint_vel > "
                f"limit+5 % on {px_over[nm]} step(s), {px_cont[nm]} in contact (diagnostic)")
        verdicts[nm] = {"status": st, "diagnostic": vinfo["diagnostic"]}
        if nm in sc.arm_names or st != PASS:
            report.add(S_PHYS, st, f"velocity {nm}", msg)
        if vinfo["diagnostic"]:
            report.add(S_PHYS, INFO, f"velocity {nm} (PhysX joint_vel)", vinfo["diagnostic"])
        if profile_limit and nm in prov_lim and abs(prov_lim[nm] - lim) > 1e-9:
            report.add(S_PHYS, WARN, f"velocity limit provenance {nm}",
                       f"active {lim} != provenance {prov_lim[nm]} (configs/robot/hsr_physical_v1_provenance.yaml)")
        ref = prov_lim.get(nm, PHYSICAL_V1_VENDOR_VEL.get(nm))
        vrows.append([nm, cmdp[nm], peak[nm], px_peak[nm], lim, sl, ref, None if not lim else peak[nm] / lim,
                      None if not lim else px_peak[nm] / lim, over_steps[nm], over_cont[nm], over_run[nm],
                      px_over[nm], px_cont[nm], near[nm]])
        if ref is not None and not profile_limit and peak[nm] > ref * 1.05:
            report.add(S_PHYS, INFO, f"physical-v1 reference {nm}",
                       f"achieved (FD) peak {peak[nm]:.3f} would exceed the physical-v1 vendor limit {ref} "
                       f"({peak[nm] / ref:.0%}) -- expected on a profile that does not encode it")
    byp: dict[str, int] = {}
    for r in rows:
        for k, v in (r.get("arm_over_vel_fd_steps_by_phase") or {}).items():
            byp[k] = byp.get(k, 0) + v
    if byp:
        report.add(S_PHYS, INFO, "where arm velocity exceeds its limit",
                   "steps with any arm joint's achieved (FD) speed > limit+5 %, by scripted-controller phase: "
                   + ", ".join(f"{k} {v}" for k, v in sorted(byp.items(), key=lambda kv: -kv[1])))
    rerr = [r["ready_exit_abs_err"] for r in rows if r.get("ready_exit_abs_err")]
    if rerr:
        worst = {nm: max(e[nm] for e in rerr) for nm in rerr[0]}
        report.add(S_PHYS, INFO, "READY phase exit error",
                   "max |q - Q_READY| when READY ended (converged < 0.12 rad/m or 2.5 s time-out): "
                   + ", ".join(f"{k} {v:.3f}" for k, v in worst.items()))
    report.block(S_PHYS, "      joint velocity and limit utilisation (max over trials; ACHIEVED fd = displacement "
                 "|dq|/step_dt, the judged figure; PhysX qd = reported joint_vel, diagnostic only; over = steps > "
                 "limit+5 %; near = mean fraction of steps within 2 % of a position limit)\n" + tc.format_table(
                     ["joint", "COMMANDED", "ACHIEVED fd", "PhysX qd", "limit", "PhysX lim", "provenance", "fd/lim",
                      "PhysX/lim", "fd over", "fd in contact", "fd run", "PhysX over", "PhysX in contact",
                      "near-limit"], vrows))
    coupling = None
    if H.TORSO_LIFT_JOINT in sc.robot.joint_names:
        st, msg, coupling = tc.torso_coupling_verdict(COUPLING_SAMPLES["scripted"])
        report.add(S_PHYS, st, "torso coupling", msg + " (scripted episodes; settled = arm_lift target constant "
                   f"within {tc.TORSO_COUPLING_HOLD_TOL:g} m for {tc.TORSO_COUPLING_SETTLE_S:g} s)")
    for nm in sc.arm_names:
        st = tc.limit_utilisation_status(near[nm])
        if st == WARN:
            report.add(S_PHYS, WARN, f"joint-limit utilisation {nm}", f"{near[nm]:.0%} of steps within 2 % of a limit")
    report.add(S_PHYS, INFO, "joint-limit utilisation",
               ", ".join(f"{nm} {near[nm]:.1%}" for nm in sc.arm_names))
    if family == "pickplace":
        fo = [max(r["finger_object_force_peak_N"]) for r in rows]
        fe = [r["finger_env_force_peak_N"] for r in rows if r["finger_env_force_peak_N"] == r["finger_env_force_peak_N"]]
        fm = [r["finger_env_force_mean_while_loaded_N"] for r in rows if r["finger_env_force_mean_while_loaded_N"]]
        zmin = min(r["min_object_z_m"] for r in rows)
        rest = base.cfg.pickplace_criteria["rest_z"]
        so, se = tc.summarize(fo), tc.summarize(fe)
        sh = tc.summarize(r.get("finger_object_force_mean_while_held_N") for r in rows)
        report.add(S_PHYS, WARN, "contact load: fingertip-object force",
                   f"peak median {so['median']:.1f} N / max {so['max']:.1f} N (PhysX impulse spikes, N4); "
                   + (f"mean while held median {sh['median']:.1f} N / max {sh['max']:.1f} N" if sh["n"] else "never held")
                   + " -- grip force is NOT hardware calibrated (provenance: grip force UNKNOWN, encoded_in_sim false)")
        report.add(S_PHYS, INFO, "contact load: finger-table press",
                   (f"peak median {se['median']:.1f} N, max {se['max']:.1f} N; " if se["n"] else "never pressed; ")
                   + (f"mean while loaded {tc.mean(fm):.1f} N over {len(fm)} trials" if fm else "no loaded steps")
                   + f"; lowest object z {zmin:.4f} m vs rest {rest:.4f} m (table press {max(0.0, rest - zmin) * 1000:.1f} mm)")
        # timing per stage
        trows = []
        for s in PP_STAGES:
            sm = tc.summarize(r["times_s"].get(s) for r in rows)
            trows.append([s, sm["n"], sm["mean"], sm["median"], sm["max"]])
        report.block(S_PHYS, f"      time to stage, s (episode {base.cfg.episode_length_s:.1f} s)\n"
                     + tc.format_table(["stage", "n", "mean", "median", "max"], trows))
    if args.controller == "time_aware":
        report_time_budget(report, rows, family)
        prows = []
        phases = []
    else:
        prows = []
        phases = sorted({p for r in rows for p in r.get("phase_time_s", {})},
                        key=lambda p: PP_PHASE_ORDER.index(p) if p in PP_PHASE_ORDER else 99)
    for p in phases:
        sm = tc.summarize(r.get("phase_time_s", {}).get(p) for r in rows)
        hits = sum(1 for r in rows if p in r.get("phase_timeouts", []))
        lim = PickPlaceDriver.TIMEOUTS.get(p)
        prows.append([p, sm["n"], sm["mean"], sm["median"], sm["max"], lim, hits])
    if prows:
        report.block(S_PHYS, "      controller phase durations, s (time-out = the scripted controller's fallback)\n"
                     + tc.format_table(["phase", "n", "mean", "median", "max", "time-out", "hit"], prows))
        stalls: dict[str, int] = {}
        for r in rows:
            for k, v in (r.get("stall_exits") or {}).items():
                stalls[k] = stalls.get(k, 0) + v
        if stalls:
            report.add(S_PHYS, INFO, "controller stall exits",
                       f"{stalls} (phases ended early because their error had stopped improving near the goal)")
        hit_total = {p[0]: p[6] for p in prows if p[6]}
        if hit_total:
            report.add(S_PHYS, INFO, "controller phase time-outs", f"{hit_total} (trials hitting each fallback)")
    report.data["physical"] = {"achieved_velocity_fd": {"peak": peak, "over_steps": over_steps,
                                                        "over_steps_in_contact": over_cont, "samples": fd_samples,
                                                        "dt_control": sc.dt},
                               "reported_velocity_physx": {"peak": px_peak, "over_steps": px_over,
                                                           "over_steps_in_contact": px_cont},
                               "velocity_verdicts": verdicts,
                               "torso_coupling": coupling,
                               "peak_cmd_rate": cmdp, "near_limit": near,
                               "profile_limits": prof, "profile_limit_sources": prof_src,
                               "sim_limits": dict(zip(names, sim_lim))}


def report_time_budget(report: tc.Report, rows, family: str = "pickplace"):
    """The time-aware controller's own budget: planned (reset-time plan) vs actual time per phase."""
    if family == "reach":
        from hsrlab.controllers.time_aware_reach import TIMED_PHASES
    elif family == "grasp":
        from hsrlab.controllers.time_aware_grasp import TIMED_PHASES
    else:
        from hsrlab.controllers.time_aware_pickplace import TIMED_PHASES

    brows = tc.phase_budget_rows(rows, TIMED_PHASES)
    report.block(S_PHYS, "      time-aware controller: planned (reset-time plan) vs actual time per phase, s "
                 "(time-out = 1.5 x plan at entry)\n" + tc.format_table(
                     ["phase", "n", "planned med", "actual med", "act/plan med", "actual max", "timed out"], brows))
    tot = tc.summarize(r.get("planned_total_s") for r in rows)
    succ_key = {"reach": "reach"}.get(family, "success")
    succ_t = tc.summarize((r.get("time_to_success_s") if family == "grasp" else r["times_s"].get(succ_key))
                          for r in rows if r.get("success"))
    corr = {}
    for r in rows:
        for k, v in (r.get("corrections") or {}).items():
            corr[k] = corr.get(k, 0) + v
    cl = [r["approach_line_clearance_m"] for r in rows if r.get("approach_line_clearance_m") is not None]
    report.add(S_PHYS, INFO, "time budget",
               f"planned episode total median {tot['median']:.2f} s (max {tot['max']:.2f}) vs episode "
               f"{report.meta.get('episode_length_s')} s; time to success median "
               + (f"{succ_t['median']:.2f} s (max {succ_t['max']:.2f})" if succ_t["n"] else "n/a")
               + f"; corrections {corr or 'none'}; approach via points {sum(1 for r in rows if r.get('approach_via_point'))}"
               + (f"; approach line clearance (FK, above {'the ground' if family == 'reach' else 'table/cube'} + margin) "
                  f"min {min(cl):.3f} m" if cl else ""))
    fk = tc.summarize(r.get("fk_model_err_max_m") for r in rows)
    clips = sum(r.get("rate_guard_clips", 0) for r in rows)
    report.add(S_PHYS, INFO, "time-aware model checks",
               f"FK model vs ee_frame grasp point: max {fk['max']} m; rate-guard clips {clips} steps "
               f"(applied target held to <= 95 % of each limit); servo tau {rows[0].get('tau_s')} s")
    report.data["time_budget"] = {"rows": brows, "planned_total": tot, "time_to_success": succ_t}
    if family in ("reach", "grasp"):
        report_reference_validity(report, rows, family)


def report_reference_validity(report: tc.Report, rows, family: str):
    """DEV02-REFS "controller-valid" inputs not covered by the velocity checks: the controller's FK clearance
    acceptances below its margin, and finger-table contact outside the grasp phases
    (the internal DEV02-REFS plan)."""
    viol = sum(r.get("clearance_violations", 0) for r in rows)
    bad = sum(1 for r in rows if r.get("clearance_violations", 0))
    cl = [r["approach_line_clearance_m"] for r in rows if r.get("approach_line_clearance_m") is not None]
    obst = rows[0].get("clearance_obstacle", "table + cube (approach), table (lift)")
    report.add(S_PHYS, PASS if viol == 0 else FAIL, "reference FK clearance",
               f"{viol} planned segment(s) executed with FK clearance below the margin, in {bad}/{len(rows)} trials "
               f"(obstacle: {obst}); min planned approach clearance {min(cl):.3f} m" if cl else
               f"{viol} planned segment(s) executed with FK clearance below the margin")
    if family == "grasp":
        steps = sum(r.get("table_contact_steps", 0) for r in rows)
        trials = sum(1 for r in rows if r.get("table_contact_steps", 0))
        pm = [r["table_proximity_min_m"] for r in rows if r.get("table_proximity_min_m") is not None]
        report.add(S_PHYS, PASS if steps == 0 else FAIL, "finger-table contact outside grasp phases",
                   f"{steps} step(s) in {trials}/{len(rows)} trials with the FK hand points (measured joints, link "
                   f"radii) inside the table top, outside descend/close; min hand height above the table "
                   + (f"{min(pm):.3f} m" if pm else "n/a")
                   + " (geometric proxy: the Grasp scene has no finger contact sensors)")
    else:
        report.add(S_PHYS, INFO, "finger-table contact outside grasp phases",
                   "n/a: the Reach scene has no table (ground plane only; FK clearance above covers it)")
    if family == "grasp":
        inf = sum(1 for r in rows if r.get("reference_infeasible"))
        three = sum(1 for r in rows if r.get("approach_three_leg"))
        report.add(S_PHYS, INFO, "reference approach plans",
                   f"three-leg approach (lift up, move, lift down) in {three}/{len(rows)} trials; infeasible for the "
                   f"reference (no approach clears the FK margin: held, nothing executed, counted as a failure) in "
                   f"{inf}/{len(rows)} trials")
    lr = [r["lift_raise_m"] for r in rows if r.get("lift_raise_m") is not None]
    if lr:
        lw = [r["lift_raise_wanted_m"] for r in rows if r.get("lift_raise_wanted_m") is not None]
        report.add(S_PHYS, INFO, "grasp lift height",
                   f"grasp-point raise median {sorted(lr)[len(lr) // 2]:.3f} m (min {min(lr):.3f}, max {max(lr):.3f}) "
                   f"of the lift_high {max(lw):.3f} m (cube to z 1.20 m), clipped to reachability")
    gains = sorted({tuple(r.get("gain") or []) for r in rows})
    coupled = sorted({r.get("torso_target_coupled") for r in rows})
    report.add(S_PHYS, INFO, "reference servo model",
               f"gain {gains}, torso_target_coupled {coupled} (arm_lift 0.889 on v1, 1.0 on v1.1)")


PP_PHASE_ORDER = ["wait", "ready", "approach", "descend", "close", "lift", "carry", "transport", "align", "lower",
                  "release", "retreat"]


S_GRIP = "GRIP DIAGNOSTIC"


def grip_caps_in_effect(sc: Scene, joints) -> dict[str, dict[str, list[float]]]:
    """Per source, per joint, per env: the effort cap the built articulation actually carries."""
    r = sc.robot
    jn = list(r.joint_names)
    ids = [jn.index(j) for j in joints]
    out: dict[str, dict[str, list[float]]] = {}
    act = r.actuators.get(tc.DIAG_GRIP_GROUP)
    if act is not None:
        el = act.effort_limit_sim
        el = el if isinstance(el, torch.Tensor) else torch.full((sc.n, len(act.joint_names)), float(el))
        out[f"actuators['{tc.DIAG_GRIP_GROUP}'].effort_limit_sim"] = {
            j: el[:, list(act.joint_names).index(j)].tolist() for j in joints if j in act.joint_names}
    lim = r.data.joint_effort_limits.torch
    out["data.joint_effort_limits"] = {j: lim[:, k].tolist() for j, k in zip(joints, ids)}
    try:
        import warp as wp

        mf = r.root_view.get_dof_max_forces()
        mf = wp.to_torch(mf) if not isinstance(mf, torch.Tensor) else mf
        out["PhysX get_dof_max_forces"] = {j: mf[:, k].tolist() for j, k in zip(joints, ids)}
    except Exception as e:  # noqa: BLE001
        out["PhysX get_dof_max_forces"] = {}
        DIAG_STATE["physx_read_error"] = f"{type(e).__name__}: {e}"
    return out


def report_grip_caps(report: tc.Report, sc: Scene):
    """The gripper caps in effect, from the built articulation (every pickplace / grasp run); with --diag_grip,
    PASS / FAIL against the request. -> report.data['diag_grip']."""
    if DIAG_HAND is not None:
        return report_hand_caps(report, sc)
    joints = [j for j in (H.GRIPPER_DRIVE_JOINT,) + tc.DIAG_GRIP_FINGER_JOINTS if j in sc.robot.joint_names]
    eff = grip_caps_in_effect(sc, joints)
    first = {src: {j: (v[0] if v else None) for j, v in per.items()} for src, per in eff.items()}
    shown = first.get("data.joint_effort_limits", {})
    txt = ", ".join(f"{j} {v:g}" for j, v in shown.items() if v is not None)
    if DIAG_GRIP is None:
        report.add(S_STRUCT, INFO, "gripper effort caps in effect", f"{txt} N.m (no --diag_grip override)")
    else:
        exp = tc.diag_grip_joint_caps(DIAG_GRIP)
        exp[H.GRIPPER_DRIVE_JOINT] = float(DIAG_STATE["cfg"]["before"]) if not isinstance(
            DIAG_STATE["cfg"]["before"], dict) else tc._resolve_joint_value(DIAG_STATE["cfg"]["before"],
                                                                            H.GRIPPER_DRIVE_JOINT)
        checked = {src: per for src, per in eff.items() if per}
        st, msg = tc.diag_grip_verify(exp, checked)
        if "physx_read_error" in DIAG_STATE:
            msg += f" (PhysX view not read: {DIAG_STATE['physx_read_error']})"
        report.add(S_STRUCT, st, "DIAGNOSTIC grip caps in effect", msg)
    report.data["diag_grip"] = {
        "diagnostic": DIAG_GRIP is not None,
        "level": "none" if DIAG_GRIP is None else DIAG_GRIP["level"],
        "caps": None if DIAG_GRIP is None else dict(DIAG_GRIP["caps"]),
        "cfg_override": DIAG_STATE["cfg"],
        "caps_in_effect_env0": first,
        "physx_read_error": DIAG_STATE.get("physx_read_error"),
        "plan": "the internal DEV02-GRIP plan, Amendment 1",
    }


S_HAND = "HAND DIAGNOSTIC"


def report_hand_caps(report: tc.Report, sc: Scene):
    """--diag_hand: the drive parameters and mimic constraints in effect, PASS / FAIL against the condition's plan
    (Isaac Lab data + PhysX view, every env; the in-memory stage of every env). -> report.data['diag_hand']."""
    rec = DIAG_STATE["hand_cfg"]
    eff = HS.drive_params_in_effect(sc.robot)
    ok, bad = HS.verify_drive_params(rec["plan"], eff)
    shown = ", ".join(f"{j} K {rec['plan'][j]['stiffness']:g} D {rec['plan'][j]['damping']:g} "
                      f"cap {rec['plan'][j]['effort_limit']:g}" for j in HS.HAND_JOINTS)
    report.add(S_STRUCT, PASS if ok else FAIL, "DIAGNOSTIC hand drive params in effect",
               (shown + " (data + PhysX, all envs)") if ok else "MISMATCH " + "; ".join(bad[:12]))
    roots_re = sc.base.cfg.scene.robot.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_.*")
    stage_state = HS.mimic_state_on_stage(roots_re)
    want = rec["spawn_hook"]["required"]
    mbad = []
    for f, w in want.items():
        st = stage_state["states"].get(f, [])
        good = (len(st) == 1 and st[0].get("enabled") is True and st[0].get("leader") == [w["leader"]]
                and abs(float(st[0].get("coef1", float("nan"))) - w["coef1"]) < 1e-5
                and abs(float(st[0].get("coef0", float("nan"))) - w["coef0_authored"]) < 1e-4)
        if not good:
            mbad.append(f"{f}: {st}")
    if want:
        report.add(S_STRUCT, PASS if not mbad else FAIL, "DIAGNOSTIC hand mimic constraints on stage",
                   (f"{len(want)} followers as required on {stage_state['roots']} env roots: "
                    + ", ".join(f"{f} = {w['coef0_rad']:+g} rad {w['coef1']:+g} x {w['leader']}" for f, w in want.items())
                    + " (NewtonMimicAPI, coef0 authored in deg)") if not mbad else "MISMATCH " + "; ".join(mbad))
    report.add(S_STRUCT, INFO, "DIAGNOSTIC hand condition", HS.label(DIAG_HAND))
    report.data["diag_grip"] = {"diagnostic": True, "superseded_by": "diag_hand", "level": DIAG_HAND["level"]}
    report.data["diag_hand"] = {
        "diagnostic": True, "condition": DIAG_HAND["condition"], "level": DIAG_HAND["level"], "spec": DIAG_HAND,
        "label": HS.label(DIAG_HAND), "cfg_override": rec, "drive_params_in_effect": eff,
        "drive_params_match_plan": ok, "drive_param_mismatches": bad, "mimic_on_stage": stage_state,
        "mimic_spawn_records": HS.mimic_summary(HS.MIMIC_STATE["records"]), "plan": HS.PLAN,
    }


def report_hand_diag(report: tc.Report, rows):
    """--diag_hand instrumentation table over the scripted trials (held steps = the grip hold predicate)."""
    dr = [r.get("hand_diag") for r in rows]
    prim = HS.PRIMARY_FHAT[DIAG_HAND["condition"]]
    sm = HS.hand_summary(dr, prim)
    lab = f" [{DIAG_HAND['condition']} / {DIAG_HAND['level']}]"
    report.add(S_HAND, INFO, "definitions" + lab,
               "over held steps (the GRIP DIAGNOSTIC hold predicate): limit occupancy = fraction of steps with "
               f"spring_proximal OR mimic_distal within {HS.LIMIT_TOL} rad of a limit (per finger; 'any' = either "
               "finger); F = finger-object force median over held steps; F-hat = tau_crank / r_vw(alpha), r_vw = "
               "0.070 cos(alpha + 0.087), alpha = q(proximal) + q(spring); tau_crank variants: spring = k q_spring, "
               "motor_half = |applied motor| / 2, prox_drive = |applied proximal|, spring_proj = |PhysX projected "
               "spring force|; eq ratio per trial = mean over fingers of median F / median F-hat; projected = PhysX "
               "get_dof_projected_joint_forces (drive + limit + mimic reactions); applied = Isaac Lab estimate; "
               f"coupling error = |q_f - (c0 + c1 q_leader)| vs the URDF mimics, max over live steps; primary F-hat "
               f"= {prim}")
    trows = []

    def add(name, d, scale=1.0, unit=""):
        f = (lambda v: None if v is None else v * scale)
        trows.append([name + (f" ({unit})" if unit else ""), d["n"], f(d["median"]), f(d["min"]), f(d["max"])])

    add("limit occupancy, either finger", sm["limit_occupancy_any"])
    add("limit occupancy, left", sm["limit_occupancy_l"])
    add("limit occupancy, right", sm["limit_occupancy_r"])
    add("force per finger (median over held)", sm["force_per_finger_N"], unit="N")
    for v in HS.FHAT_VARIANTS:
        add(f"F-hat per finger [{v}]", sm["fhat_per_finger_N"][v], unit="N")
        add(f"F / F-hat [{v}]" + (" PRIMARY" if v == prim else ""), sm["eq_ratio"][v])
    for j in HS.HAND_JOINTS:
        add(f"projected {j}", sm["projected_median_Nm"][j], unit="N.m")
    for j in HS.HAND_JOINTS:
        add(f"applied {j}", sm["applied_median_Nm"][j], unit="N.m")
    for j in HS.HAND_JOINTS:
        add(f"saturation frac {j}", sm["saturation_frac"][j])
    for f, d in sm["coupling_error_max_rad"].items():
        add(f"coupling error max {f}", d, unit="rad")
    add("slip, palm frame (max over held)", sm["slip_max_m"], 1000.0, "mm")
    report.block(S_HAND, "      hand-structure diagnostics over trials (median / min / max of per-trial values)" + lab
                 + "\n" + tc.format_table(["metric", "n", "median", "min", "max"], trows))
    req = list(HS.couplings_for(DIAG_HAND["condition"]))
    worst = max((sm["coupling_error_max_rad"][f]["max"] or 0.0 for f in req), default=None)
    report.add(S_HAND, INFO, "coupling error (required couplings)",
               "none required" if not req else f"worst max over trials {worst:.5f} rad (H0 rule tol "
               f"{HS.COUPLING_TOL} rad; descriptive here)")
    report.data.setdefault("diag_hand", {})["summary"] = sm


S_LIFT = "LIFT DIAGNOSTIC"


def report_lift_diag(report: tc.Report, rows, sc: Scene):
    """--diag_lift: per-trial lift-margin summaries and the pre-registered classification of every failed scripted
    trial (the DEV02-LIFT classifier, dev tooling) -> report.data['diag_lift']; per-step traces -> sidecar JSON."""
    from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

    LM = DIAG_LIFT
    trials, traces = [], {}
    for k, row in enumerate(rows):
        tr = LIFT_STATE["traces"].get((row["round"], row["env"]), {})
        s = LM.summarize(tr, G.LIFT_HEIGHT, G.GRASP_THRESHOLD, G.GRASP_MAX_SPAN, sc.dt,
                         episode_steps=tr.get("live_steps"))
        s["controller_lift_raise_m"] = row.get("lift_raise_m")
        s["controller_lift_raise_wanted_m"] = row.get("lift_raise_wanted_m")
        c = LM.classify(s) if not row["success"] else {"class": None, "sub_label": None, "flags": None}
        trials.append({"trial": k, "row_trial": row.get("trial"), "round": row["round"], "env": row["env"],
                       "success": bool(row["success"]), "summary": s, "classification": c})
        traces[str(k)] = tr
    failed = [t for t in trials if not t["success"]]
    labs = [LM.label(t["classification"]) for t in failed]
    dist: dict[str, int] = {}
    for x in labs:
        dist[x] = dist.get(x, 0) + 1
    report.add(S_LIFT, INFO, "definitions",
               f"trace from the first close-phase step to episode end; margin = object z - LIFT_HEIGHT "
               f"({G.LIFT_HEIGHT:.3f} m); terms: midpoint < {G.GRASP_THRESHOLD} m, span < {G.GRASP_MAX_SPAN} m, "
               f"height > LIFT_HEIGHT; lift rise = max - close-start value of the processed arm_lift target / q; "
               f"grasp-height offset = object z - pad-midpoint z at the first lift step; slip = max |palm-frame "
               f"object z - its lift-start value|; ctrl raise = TimeAwareGrasp's planned grasp-point raise (lift_dz); "
               f"obj rise = peak - close-start object z; rules: the internal DEV02-LIFT plan (first match)")
    trows = []
    for t in failed:
        s, c = t["summary"], t["classification"]
        mm = (lambda v: None if v is None else round(v * 1000.0, 1))  # noqa: E731
        trows.append([t["trial"], LM.label(c), mm(s.get("peak_margin_m")), mm(s.get("cmd_lift_rise_m")),
                      mm(s.get("ach_lift_rise_m")), mm(s.get("controller_lift_raise_m")),
                      mm(s.get("object_rise_from_close_m")), mm(s.get("grasp_height_offset_m")),
                      mm(s.get("h_cmd_required_rise_m")), mm(s.get("slip_palm_z_m")),
                      ",".join(s.get("predicate_terms_false_at_peak") or []) or "-",
                      s.get("t_lift_start_s"), s.get("t_lift_end_s"), s.get("t_episode_end_s"), s.get("last_phase")])
    report.block(S_LIFT, "      failed scripted trials (mm; s)\n" + tc.format_table(
        ["trial", "class", "peak margin", "cmd rise", "ach rise", "ctrl raise", "obj rise", "offset", "H-cmd req", "slip z", "false@peak",
         "lift start", "lift end", "ep end", "last phase"], trows))
    report.add(S_LIFT, INFO, "class distribution",
               f"{len(failed)} failed of {len(trials)}: " + (", ".join(f"{k} {v}" for k, v in sorted(dist.items()))
                                                           or "none"))
    side = None
    if args.json:
        side = os.path.splitext(args.json)[0] + "_lift_trace.json"
        os.makedirs(os.path.dirname(os.path.abspath(side)) or ".", exist_ok=True)
        with open(side, "w") as f:
            json.dump({"plan": "the internal DEV02-LIFT plan", "dt_s": sc.dt, "fields": list(LM.TRACE_FIELDS),
                       "lift_height_m": G.LIFT_HEIGHT, "traces": traces}, f)
    report.data["diag_lift"] = {
        "diagnostic": True, "plan": "the internal DEV02-LIFT plan",
        "constants": {"LIFT_HEIGHT": G.LIFT_HEIGHT, "GRASP_THRESHOLD": G.GRASP_THRESHOLD,
                      "GRASP_MAX_SPAN": G.GRASP_MAX_SPAN, "LIFT_CLEARANCE_M": LM.LIFT_CLEARANCE_M,
                      "DROP_M": LM.DROP_M, "RISE_RATE_MPS": LM.RISE_RATE_MPS,
                      "RATE_WINDOW_STEPS": LM.RATE_WINDOW_STEPS, "SAG_M": LM.SAG_M, "SLIP_M": LM.SLIP_M,
                      "dt_s": sc.dt},
        "forces": "per-finger contact force NOT MEASURABLE on the Grasp scene (no finger contact sensors)",
        "trace_file": None if side is None else os.path.basename(side),
        "success_string": "".join("1" if t["success"] else "0" for t in trials),
        "distribution": dist, "trials": trials,
    }


def report_grip_diag(report: tc.Report, rows, family: str):
    """DEV02-GRIP Stage B diagnostics table (every pickplace / grasp scripted run, baseline included)."""
    dr = [r.get("grip_diag") for r in rows]
    forces = family == "pickplace"
    sm = tc.grip_diag_summary(dr, forces)
    lab = "" if DIAG_GRIP is None else f" [DIAGNOSTIC level {DIAG_GRIP['level']}]"
    if DIAG_HAND is not None:
        lab = f" [DIAGNOSTIC hand {DIAG_HAND['condition']} level {DIAG_HAND['level']}]"
    pred = next((d["hold_predicate"] for d in dr if d), "n/a")
    report.add(S_GRIP, INFO, "definitions" + lab,
               f"held = {pred}; per-finger held mean = per trial (L + R) / 2 over held steps; 'both' = held AND "
               "finger-table contact (net - object finger force > ENV_CONTACT_FORCE, or object lowest corner <= 2 mm "
               "above the table top; DEV02-CHAT); saturation = |applied_torque| >= "
               f"{tc.DIAG_GRIP_SAT_FRAC} x the articulation's effort limit, fraction of held steps (applied_torque is "
               "Isaac Lab's implicit-actuator estimate); slip = max palm-frame object displacement from the start of "
               "each held segment; time to close = first close command -> first held (secure) step")
    trows = []

    def add(name, d, scale=1.0, unit=""):
        f = (lambda v: None if v is None else v * scale)
        trows.append([name + (f" ({unit})" if unit else ""), d["n"], f(d["median"]), f(d["p95"]), f(d["max"])])

    if forces:
        add("held-mean force per finger", sm["held_mean_force_per_finger_N"], unit="N")
        add("held-mean force left", sm["held_mean_force_left_N"], unit="N")
        add("held-mean force right", sm["held_mean_force_right_N"], unit="N")
        add("'both'-state mean force per finger", sm["both_mean_force_per_finger_N"], unit="N")
        add("'both'-state peak force (max finger)", sm["both_peak_force_max_finger_N"], unit="N")
    for j, d in sm["saturation_frac_held"].items():
        add(f"saturation frac held {j}", d)
    for j, d in sm["passive_q_median_held_rad"].items():
        add(f"q while held {j}", d, unit="rad")
    add("time to close (cmd -> held)", sm["time_to_close_s"], unit="s")
    if forces:
        add("time to secure (cmd -> secure_now)", sm["time_to_secure_s"], unit="s")
    add("slip, palm frame (max per trial)", sm["slip_max_m"], 1000.0, "mm")
    report.block(S_GRIP, "      grip diagnostics over trials (median / p95 / max of per-trial values)" + lab + "\n"
                 + tc.format_table(["metric", "n", "median", "p95", "max"], trows))
    if forces:
        m = sm["held_mean_force_per_finger_N"]["median"]
        lo, hi = tc.DIAG_GRIP_C1_RANGE_N
        report.add(S_GRIP, INFO, "held-mean force vs Stage A range",
                   ("never held" if m is None else
                    f"median over trials of the per-finger held-mean force {m:.1f} N; Stage A union [{lo}, {hi}] N "
                    f"-> {'inside' if lo <= m <= hi else 'outside'} (descriptive here; C1 is judged on the "
                    "registered Stage B runs only)"))
        drops = [int(r.get("drops", 0)) for r in rows]
        rel = sum(1 for r in rows if r.get("release"))
        rrs = [r for r in rows if "rr_success" in r]
        report.add(S_GRIP, INFO, "drops / release",
                   f"drops {sum(drops)} over {sum(1 for d in drops if d)}/{len(rows)} trials; release stage "
                   f"{rel}/{len(rows)}" + (f"; ReleaseRetreat success {sum(1 for r in rrs if r['rr_success'])}/"
                                           f"{len(rrs)}" if rrs else ""))
    else:
        report.add(S_GRIP, INFO, "forces", "finger-object force NOT MEASURABLE on this task (no finger contact "
                   "sensors); drops / release not defined for Grasp (no release phase)")
    phys = report.data.get("physical") or {}
    ver = phys.get("velocity_verdicts") or {}
    pxo = (phys.get("reported_velocity_physx") or {}).get("over_steps") or {}
    fdo = (phys.get("achieved_velocity_fd") or {}).get("over_steps") or {}
    fj = [j for j in tc.DIAG_GRIP_FINGER_JOINTS if j in ver or j in pxo]
    if fj:
        report.add(S_GRIP, INFO, "finger velocity (PHYSICAL section)",
                   "; ".join(f"{j}: {ver.get(j, {}).get('status', '?')} (FD over {fdo.get(j, 0)}, PhysX over "
                             f"{pxo.get(j, 0)})" for j in fj))
        sm["finger_velocity"] = {j: {"status": ver.get(j, {}).get("status"), "fd_over_steps": fdo.get(j),
                                     "physx_over_steps": pxo.get(j)} for j in fj}
    else:
        report.add(S_GRIP, INFO, "finger velocity", "PHYSICAL section not run (use --mode physical)")
    sm["release_stage"] = (sum(1 for r in rows if r.get("release")), len(rows)) if forces else None
    sm["drops_total"] = sum(int(r.get("drops", 0)) for r in rows) if forces else None
    report.data["grip_diagnostics"] = sm
    if DIAG_HAND is not None:
        report_hand_diag(report, rows)


def profile_velocity_limits(env_cfg, names):
    """Per-joint ACTIVE profile limit: the actuators' ``velocity_limit_sim`` (what the plant is told to
    respect). Returns (limits, sources, provenance) -- provenance values (configs/robot/
    hsr_physical_v1_provenance.yaml, ``arm.velocity_limit.<joint>``) are reported beside them."""
    import re

    out, src, prov_vals = {}, {}, {}
    for aname, act in env_cfg.scene.robot.actuators.items():
        v = getattr(act, "velocity_limit_sim", None)
        if v is None:
            continue
        for nm in names:
            if not any(re.fullmatch(e, nm) for e in act.joint_names_expr):
                continue
            if isinstance(v, dict):
                for k, val in v.items():
                    if re.fullmatch(k, nm):
                        out[nm], src[nm] = float(val), f"actuators['{aname}'].velocity_limit_sim"
            else:
                out[nm], src[nm] = float(v), f"actuators['{aname}'].velocity_limit_sim"
    prov = _try_import("hsrlab.profiles.provenance")
    if not isinstance(prov, Exception):
        for nm in names:
            try:
                prov_vals[nm] = float(prov.get(f"arm.velocity_limit.{nm}").value)
            except Exception:  # noqa: BLE001
                pass
    return out, src, prov_vals


# =================================================================================================
# main
# =================================================================================================


def main() -> int:
    family = _family(args.task)
    n = args.num_envs or min(16, max(1, args.trials))
    if n > 16:
        n = 16
    meta = {}
    if DIAG_HAND is not None:
        meta["DIAGNOSTIC"] = "--diag_hand: " + HS.label(DIAG_HAND)
    if DIAG_LIFT is not None:
        meta["DIAGNOSTIC_LIFT"] = ("--diag_lift: DEV02-LIFT lift-margin instrumentation, reads only "
                                   "(the internal DEV02-LIFT plan) -- DIAGNOSTIC ONLY")
    if DIAG_GRIP is not None:
        meta["DIAGNOSTIC"] = (f"--diag_grip level {DIAG_GRIP['level']}: gripper proximal / distal effort caps "
                              f"{DIAG_GRIP['caps']['proximal']:g} / {DIAG_GRIP['caps']['distal']:g} N.m (DEV02-GRIP "
                              "Stage B, the internal DEV02-GRIP plan, Amendment 1) -- TASK MODIFIED, NOT A GATE RUN "
                              "OF THE REGISTERED TASK")
    meta.update({"family": family, "num_envs": n, "trials": args.trials, "seed": args.seed,
                 "randomize": args.randomize, "profile": args.profile})
    meta["controller"] = args.controller
    meta["controller_shaping"] = args.controller_shaping + (
        f" (command_rate_limit {args.command_rate_limit})" if args.command_rate_limit else "")
    if args.lower_step is not None or args.lower_hold:
        meta["lower_softening"] = f"step={args.lower_step} hold_at_rest={args.lower_hold}"
    report = tc.Report(args.task, args.mode, meta)
    t0 = time.time()

    registered = args.task in gym.registry
    report.add(S_STRUCT, PASS if registered else FAIL, "registered",
               f"{args.task} {'is' if registered else 'is NOT'} in gym.registry")
    if not registered:
        return finish(report, None)
    try:
        env_cfg, applied = build_cfg(report, n)
        corr = {g: bool(getattr(getattr(env_cfg.observations, g), "enable_corruption", False))
                for g in vars(env_cfg.observations) if not g.startswith("_")
                and getattr(env_cfg.observations, g) is not None}
        CFG_NOISE.update(cfg_noise(env_cfg))
        env = gym.make(args.task, cfg=env_cfg)
    except Exception as e:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        report.add(S_STRUCT, FAIL, "env loads", f"{type(e).__name__}: {e}")
        return finish(report, None)
    base = env.unwrapped
    report.meta["episode_length_s"] = base.cfg.episode_length_s
    report.meta["control_dt_s"] = round(base.step_dt, 5)
    for k in ("robot_profile", "fidelity", "hsrlab_profile"):
        if getattr(base.cfg, k, None) is not None:
            report.meta[k] = getattr(base.cfg, k)
    if applied:
        report.meta["applied"] = "; ".join(applied)
    report.add(S_STRUCT, PASS, "env loads", f"{type(base).__name__}, {n} envs, dt {base.step_dt:.4f} s, "
               f"episode {base.cfg.episode_length_s} s = {int(base.max_episode_length)} steps")
    sc = Scene(base)
    sc.prof_limits, sc.prof_src, sc.prov_limits = profile_velocity_limits(env_cfg, sc.arm_names + sc.grip_names)
    if family in ("pickplace", "grasp"):
        report_grip_caps(report, sc)
    claims = tc.claims_deployable_actor(args.task, getattr(base.cfg, "claims_deployable_actor", None))

    fresh, probe_fresh, finite = fresh_baseline(env, sc)
    rows_script, agg_s = None, None
    leak_after, probe_after = {}, {}
    if args.mode in ("scripted", "physical") and family in ("pickplace", "grasp", "reach"):
        # first, so its first round starts from a robot no episode has touched
        rows_script, agg_s = run_episodes(env, sc, family, "scripted", args.trials, report, leak_after, probe_after)
    run_structural(env, sc, report, fresh, probe_fresh, finite)
    run_observations(base, report, corr, claims)

    rows_random, agg_r = run_episodes(env, sc, family, "random", n * args.random_rounds, report)
    agg = agg_r
    if args.mode in ("scripted", "physical"):
        if family not in ("pickplace", "grasp", "reach"):
            report.add(S_SCRIPT, INFO, "scripted controller", f"none exists for family '{family}'")
        else:
            if agg_s is not None:
                agg = {"names": agg_s["names"], "steps": dict(agg_s["steps"]), "sums": dict(agg_s["sums"])}
                if agg_r is not None:
                    for k in agg_r["sums"]:
                        agg["sums"][k] = agg["sums"].get(k, 0) + agg_r["sums"][k]
                        agg["steps"][k] = agg["steps"].get(k, 0) + agg_r["steps"][k]
            report.data["leakage_scripted"] = _judge_leakage(report, sc, fresh, leak_after, probe_fresh, probe_after,
                                                             "after scripted episode")
            rr = ("hsrlab.controllers.release_retreat.ScriptedPickPlaceReleaseRetreat (ReleaseRetreatController "
                  "from RELEASE on)") if RR_STATE["used"] else "ScriptedPickPlace's own release/retreat phases"
            pp_ctrl = (f"ScriptedPickPlace (validated v0.1 constants); release: {rr}" if args.controller == "phase" else
                       "TimeAwarePickPlace (hsrlab.controllers.time_aware_pickplace: planned, synchronized, "
                       "lag-compensated joint motions; ReleaseRetreatController for release/retreat)")
            report.add(S_SCRIPT, INFO, "controller",
                       {"pickplace": pp_ctrl,
                        "grasp": ("ScriptedPickPlace variant lift_high (approach, descend, close, lift, hold)"
                                  if args.controller == "phase" else
                                  "TimeAwareGrasp (hsrlab.controllers.time_aware_grasp: TimeAwarePickPlace through "
                                  "LIFT, then HOLD; DEV02-REFS)"),
                        "reach": ("damped-least-squares IK on the ee_frame point" if args.controller == "phase" else
                                  "TimeAwareReach (hsrlab.controllers.time_aware_reach: one planned synchronized "
                                  "trapezoid to the IK solution, replan on a new command, hold; DEV02-REFS)")}[family])
            report_scripted(report, rows_script, family, base)
            report.data["scripted_trials"] = rows_script
    report_alignment(report, rows_random, rows_script, agg, family, sc.dt)
    report.data["random_trials"] = rows_random
    if args.mode == "physical":
        if rows_script:
            prof = report.meta.get("robot_profile") or ("physical-v1" if ("-Physical-" in args.task
                                                                         or args.profile == "physical-v1")
                                                       else "benchmark-v0")
            report.add(S_PHYS, INFO, "profile", f"{prof}; stage table below is under this profile")
            report_scripted(report, rows_script, family, base, section=S_PHYS, label=f" [{prof}]", detail=False)
            report_physical(report, rows_script, sc, env_cfg, family)
        else:
            report.add(S_PHYS, INFO, "physical metrics", "no scripted run for this family")
    if rows_script and family in ("pickplace", "grasp"):
        report_grip_diag(report, rows_script, family)
    if DIAG_LIFT is not None and rows_script:
        report_lift_diag(report, rows_script, sc)
    report.meta["wall_time_s"] = round(time.time() - t0, 1)
    env.close()
    return finish(report, base)


def finish(report: tc.Report, base) -> int:
    text = report.render()
    print("\n" + text, flush=True)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(report.to_dict(), f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        with open(os.path.splitext(args.json)[0] + ".txt", "w") as f:
            f.write(text + "\n")
        print(f"report -> {args.json}", flush=True)
    return 1 if report.failed else 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        import traceback

        traceback.print_exc()
        code = 1
    simulation_app.close(exit_code=code)
    sys.exit(code)
