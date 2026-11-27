# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Policy compatibility: can this checkpoint be evaluated on that task, and what kind of result is it?

Everything here works on PLAIN DICTS -- an env cfg's ``to_dict()`` or the ``params/env.yaml`` rsl_rl
writes next to every checkpoint -- so training-side and evaluation-side are summarised by the same
code, and the comparison/verdict functions are unit-testable without Isaac
(``tests/test_policy_compatibility.py``).

Two questions, answered separately:

* STRUCTURE -- can the network run at all: action dim, actor observation dim and term layout, the
  joints each action term drives, observation-normaliser presence.
* DYNAMICS -- is it the same plant and control loop the policy was trained on: robot asset/plant,
  the arm velocity tables (and the asset's own prismatic limits when no table is set), actuator gains,
  action processing (EMA / delay), control rate, observation corruption added at evaluation.

Verdict: ``rules.classify_verdict`` -> ``same-profile evaluation`` | ``TRANSFER / PHYSICAL-FIDELITY
EVALUATION — NOT A BASELINE`` | ``INCOMPATIBLE`` (exit 2).
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping

from . import rules as R

# ---------------------------------------------------------------------------------------------
# YAML (rsl_rl dumps python tags such as !!python/object/apply:builtins.slice)
# ---------------------------------------------------------------------------------------------


def load_yaml(path: str):
    import yaml

    class _L(yaml.SafeLoader):
        pass

    def _python(loader, suffix, node):
        if isinstance(node, yaml.SequenceNode):
            return f"<{suffix} {loader.construct_sequence(node, deep=True)}>"
        if isinstance(node, yaml.MappingNode):
            return f"<{suffix} {loader.construct_mapping(node, deep=True)}>"
        return f"<{suffix} {loader.construct_scalar(node)}>"

    _L.add_multi_constructor("tag:yaml.org,2002:python/", _python)
    with open(path) as fh:
        return yaml.load(fh, Loader=_L)  # noqa: S506 - SafeLoader subclass, python tags become strings


# ---------------------------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------------------------
def checkpoint_info(state: Mapping) -> dict:
    """Shapes from an rsl_rl checkpoint dict (``torch.load`` output). Supports the 3.x layout
    (``actor_state_dict`` with ``mlp.N``) and the 2.x layout (``model_state_dict`` with ``actor.N``)."""
    info = {"format": None, "actor_in": None, "actor_out": None, "std_dim": None,
            "actor_normalizer": False, "critic_in": None, "iter": state.get("iter")}

    def layers(sd, prefix):
        ws = [(k, v) for k, v in sd.items() if k.startswith(prefix) and k.endswith(".weight") and len(v.shape) == 2]
        ws.sort(key=lambda kv: int(re.findall(r"\d+", kv[0][len(prefix):])[0]))
        return ws

    if "actor_state_dict" in state:
        info["format"] = "rsl_rl>=3 (actor_state_dict)"
        a = state["actor_state_dict"]
        ws = layers(a, "mlp.")
        info["actor_normalizer"] = any(k.startswith("obs_normalizer.") for k in a)
        std = a.get("distribution.std_param", a.get("std"))
        c = state.get("critic_state_dict", {})
        cws = layers(c, "mlp.")
        info["critic_in"] = int(cws[0][1].shape[1]) if cws else None
    elif "model_state_dict" in state:
        info["format"] = "rsl_rl<3 (model_state_dict)"
        a = state["model_state_dict"]
        ws = layers(a, "actor.")
        cws = layers(a, "critic.")
        info["critic_in"] = int(cws[0][1].shape[1]) if cws else None
        std = a.get("std", a.get("log_std"))
        info["actor_normalizer"] = any(k.startswith(("actor_obs_normalizer", "obs_normalizer")) for k in a) or \
            ("obs_norm_state_dict" in state)
    else:
        raise ValueError(f"unrecognised checkpoint layout: keys {sorted(state)[:8]}")
    if not ws:
        raise ValueError("no actor MLP layers found in checkpoint")
    info["actor_in"] = int(ws[0][1].shape[1])
    info["actor_out"] = int(ws[-1][1].shape[0])
    info["std_dim"] = int(std.shape[0]) if std is not None and hasattr(std, "shape") and len(std.shape) else None
    return info


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_params(checkpoint: str) -> tuple[str | None, str | None]:
    d = os.path.join(os.path.dirname(os.path.abspath(checkpoint)), "params")
    env, agent = os.path.join(d, "env.yaml"), os.path.join(d, "agent.yaml")
    return (env if os.path.isfile(env) else None), (agent if os.path.isfile(agent) else None)


# ---------------------------------------------------------------------------------------------
# asset prismatic limits without a simulator
# ---------------------------------------------------------------------------------------------
def asset_max_velocities(usd_path: str) -> dict[str, float]:
    """``physxJoint:maxJointVelocity`` per joint, parsed from the generated asset's physx layer text.

    Raw USD values: deg/s for revolute joints, and -- the N45 defect -- the same rad->deg-converted
    number for prismatic joints (arm_lift 11.459156). Empty if the layer is not found."""
    p = os.path.join(os.path.dirname(os.path.abspath(str(usd_path))), "payloads", "Physics", "physx.usda")
    if not os.path.isfile(p):
        return {}
    out, cur = {}, None
    with open(p) as fh:
        for line in fh:
            m = re.match(r'\s*over "([A-Za-z0-9_]+_joint)"', line)
            if m:
                cur = m.group(1)
                continue
            m = re.search(r"physxJoint:maxJointVelocity = ([0-9.eE+-]+)", line)
            if m and cur:
                out[cur] = float(m.group(1))
    return out


# ---------------------------------------------------------------------------------------------
# summaries (same code for env.yaml and cfg.to_dict())
# ---------------------------------------------------------------------------------------------
TERM_DIMS = {"object_position_b": 3, "object_position_base": 3, "object_ee_offset": 3, "object_ee_offset_base": 3,
             "object_target_offset": 3, "object_target_offset_after_grasp": 3, "target_position_b": 3,
             "target_position_b_after_grasp": 3, "target_position_base": 3, "fingertip_span": 1,
             "base_velocity_b": 3, "base_velocity_base": 3, "ee_pose_b": 7}
JOINT_TERMS = ("joint_pos_rel", "joint_vel_rel", "joint_pos", "joint_vel", "joint_pos_limit_normalized")


def _fn(x) -> str:
    return str(x).rsplit(":", 1)[-1] if x is not None else ""


def _inner(t: Mapping) -> Mapping:
    while isinstance(t, Mapping) and isinstance(t.get("wrapped"), Mapping):
        t = t["wrapped"]
    return t


#: Action terms that take no policy input (``action_dim`` 0): the Physical-v1.1 torso coupling (DEV02-V11,
#: ``hsrlab.tasks.manager_based.physical.torso_coupling``), identified by its class name.
ZERO_DIM_ACTION_TERMS = ("TorsoLiftCouplingAction",)


def action_term_dim(t: Mapping) -> int | None:
    t0 = t
    t = _inner(t)
    cls = _fn(t.get("class_type"))
    if cls in ZERO_DIM_ACTION_TERMS:
        return 0
    if "Binary" in cls:
        return 1
    if any(s in cls for s in ("PlanarBase", "BaseVelocity")):
        return 3
    jn = t.get("joint_names") or (t.get("planar") or {}).get("joint_names")
    if jn and all(re.fullmatch(r"[A-Za-z0-9_]+", j) for j in jn):
        return len(jn)
    del t0
    return None


def summarize_env(d: Mapping) -> dict:
    """Comparable summary of an env cfg dict."""
    robot = d["scene"]["robot"]
    usd = (robot.get("spawn") or {}).get("usd_path")
    acts = {}
    for name, t in (d.get("actions") or {}).items():
        if not isinstance(t, Mapping) or "class_type" not in t:
            continue
        inner = _inner(t)
        acts[name] = {
            "class_type": _fn(inner.get("class_type")),
            "joint_names": list(inner.get("joint_names") or (inner.get("planar") or {}).get("joint_names") or []),
            "delay_steps": t.get("delay_steps") if "wrapped" in t else None,
            "alpha": inner.get("alpha"),
            "scale": inner.get("scale"),
            "dim": action_term_dim(t),
        }
    action_dim = sum(a["dim"] for a in acts.values()) if all(a["dim"] is not None for a in acts.values()) else None
    pol = (d.get("observations") or {}).get("policy") or {}
    terms, obs_dim = [], 0
    for k, t in pol.items():
        if not isinstance(t, Mapping) or "func" not in t:
            continue
        fn = _fn(t["func"])
        jn = (((t.get("params") or {}).get("asset_cfg") or {}) or {}).get("joint_names")
        if fn in JOINT_TERMS and jn:
            dim = len(jn)
        elif fn == "last_action":
            dim = action_dim
        elif fn == "generated_commands":
            dim = 7  # pose command (pos + quat)
        else:
            dim = TERM_DIMS.get(fn)
        h = t.get("history_length") or pol.get("history_length") or 0
        if dim is not None and h:
            dim *= h
        obs_dim = None if (obs_dim is None or dim is None) else obs_dim + dim
        terms.append({"name": k, "func": fn, "joint_names": list(jn) if jn else None, "dim": dim,
                      "noise": t.get("noise"), "history_length": h})
    actuators = {}
    for g, a in (robot.get("actuators") or {}).items():
        actuators[g] = {k: a.get(k) for k in ("joint_names_expr", "stiffness", "damping", "effort_limit_sim",
                                               "velocity_limit_sim", "armature")}
    sim = d.get("sim") or {}
    dt, dec = sim.get("dt"), d.get("decimation")
    critic = {g: [k for k, t in grp.items() if isinstance(t, Mapping) and "func" in t]
              for g, grp in (d.get("observations") or {}).items() if g != "policy" and isinstance(grp, Mapping)}
    return {
        "usd_path": usd, "plant": _plant(usd), "actuators": actuators, "actions": acts, "action_dim": action_dim,
        "actor_terms": terms, "actor_obs_dim": obs_dim, "actor_corruption": bool(pol.get("enable_corruption")),
        "dt": dt, "decimation": dec, "control_hz": (1.0 / (dt * dec)) if dt and dec else None,
        "episode_length_s": d.get("episode_length_s"), "robot_profile": d.get("robot_profile"),
        "critic_groups": critic, "perturbations": d.get("hsrlab_perturbations"),
    }


def _plant(usd) -> str:
    b = os.path.basename(str(usd or ""))
    for p in ("hsrc_v2", "hsrc1s", "hyb_bbody_chand", "hyb_cbody_bhand", "hyb_c_bhandinertia", "hsrb4s"):
        if b.startswith(p):
            return p
    return "unknown"


PLANT_LABEL = {"hsrb4s": "HSR-B (hsrb4s)", "hsrc1s": "HSR-C-v1 (hsrc1s)", "hsrc_v2": "HSR-C-v2 (hsrc_v2)"}


def profile_of_summary(s: Mapping, asset_limits: Mapping[str, float] | None = None) -> str:
    if s.get("robot_profile"):
        return str(s["robot_profile"])
    table = (s["actuators"].get("arm") or {}).get("velocity_limit_sim")
    lift = (asset_limits or {}).get("arm_lift_joint")
    return R.arm_profile(table, lift)


def arm_table_text(s: Mapping, asset_limits: Mapping[str, float] | None = None) -> str:
    table = (s["actuators"].get("arm") or {}).get("velocity_limit_sim")
    asset = None
    if table is None and asset_limits:
        # asset layer is raw USD: revolute in deg/s, prismatic carries the converted number as-is
        asset = {}
        for j in R.PHYSICAL_V1_ARM_TABLE:
            if j in asset_limits:
                v = asset_limits[j]
                asset[j] = v if j == "arm_lift_joint" else v / R.RAD2DEG
    return R.describe_arm_table(table, asset)


def effective_arm_limits(s: Mapping, asset_limits: Mapping[str, float] | None) -> dict[str, float | None] | None:
    """Per-joint arm speed ceiling PhysX will hold (m/s for arm_lift, rad/s otherwise); None if the
    table is unset and the asset's limits are unknown."""
    table = (s["actuators"].get("arm") or {}).get("velocity_limit_sim")
    joints = list(R.PHYSICAL_V1_ARM_TABLE)
    if table is not None:
        return R.resolve_table(joints, table)
    if not asset_limits:
        return None
    return {j: (asset_limits[j] if j == "arm_lift_joint" else asset_limits[j] / R.RAD2DEG) if j in asset_limits else None
            for j in joints}


# ---------------------------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------------------------
def _eq(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)), abs(float(b)))
        except (TypeError, ValueError):
            return False
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    return a == b


def compare_structure(ckpt: Mapping, train: Mapping | None, target: Mapping,
                      target_dims: Mapping | None = None, target_normalizer: bool | None = None) -> list[dict]:
    """Rows ``{check, ok, detail}``. ``ok`` None = could not be decided (reported, not failing)."""
    rows = []
    tdims = target_dims or {}
    t_act = tdims.get("action_dim", target["action_dim"])
    t_obs = tdims.get("actor_obs_dim", target["actor_obs_dim"])
    src = "built env" if tdims else "cfg (static)"
    rows.append({"check": "action dim", "ok": (ckpt["actor_out"] == t_act) if t_act is not None else None,
                 "detail": f"checkpoint actor output {ckpt['actor_out']} vs target {t_act} ({src})"})
    rows.append({"check": "actor observation dim", "ok": (ckpt["actor_in"] == t_obs) if t_obs is not None else None,
                 "detail": f"checkpoint first actor layer {ckpt['actor_in']} vs target `policy` group {t_obs} ({src})"})
    if train is not None:
        lay = lambda s: [(t["name"], t["func"], tuple(t["joint_names"] or ())) for t in s["actor_terms"]]  # noqa: E731
        a, b = lay(train), lay(target)
        rows.append({"check": "actor observation layout", "ok": a == b,
                     "detail": "identical terms, order and joint lists" if a == b else
                     f"train {[x[0] + ':' + x[1] for x in a]} vs target {[x[0] + ':' + x[1] for x in b]}"})
        ja = {k: v["joint_names"] for k, v in train["actions"].items()}
        jb = {k: v["joint_names"] for k, v in target["actions"].items()}
        rows.append({"check": "action terms and joint names", "ok": ja == jb,
                     "detail": "identical: " + "; ".join(f"{k}={len(v)} joints" for k, v in ja.items()) if ja == jb
                     else f"train {ja} vs target {jb}"})
        if train["action_dim"] is not None:
            rows.append({"check": "train action dim == checkpoint", "ok": train["action_dim"] == ckpt["actor_out"],
                         "detail": f"train cfg {train['action_dim']} vs checkpoint {ckpt['actor_out']}"})
        if train["actor_obs_dim"] is not None:
            rows.append({"check": "train actor obs dim == checkpoint", "ok": train["actor_obs_dim"] == ckpt["actor_in"],
                         "detail": f"train cfg {train['actor_obs_dim']} vs checkpoint {ckpt['actor_in']}"})
    if target_normalizer is not None:
        rows.append({"check": "observation normaliser", "ok": target_normalizer == ckpt["actor_normalizer"],
                     "detail": f"checkpoint {'has' if ckpt['actor_normalizer'] else 'has no'} actor obs normaliser; "
                               f"target agent obs_normalization={target_normalizer}"})
    else:
        rows.append({"check": "observation normaliser", "ok": None,
                     "detail": f"checkpoint {'has' if ckpt['actor_normalizer'] else 'has no'} actor obs normaliser; "
                               "target agent setting unknown"})
    return rows


def compare_dynamics(train: Mapping, target: Mapping, train_asset: Mapping | None = None,
                     target_asset: Mapping | None = None) -> list[dict]:
    """Rows ``{check, ok, train, target, detail}``; ``ok`` False = a dynamics difference."""
    rows = []

    def row(check, ok, a, b, detail=""):
        rows.append({"check": check, "ok": ok, "train": a, "target": b, "detail": detail})

    row("robot plant", train["plant"] == target["plant"], PLANT_LABEL.get(train["plant"], train["plant"]),
        PLANT_LABEL.get(target["plant"], target["plant"]))
    same_usd = os.path.basename(str(train["usd_path"])) == os.path.basename(str(target["usd_path"]))
    row("robot asset", same_usd, os.path.basename(str(train["usd_path"])), os.path.basename(str(target["usd_path"])))
    ta, tb = arm_table_text(train, train_asset), arm_table_text(target, target_asset)
    ea, eb = effective_arm_limits(train, train_asset), effective_arm_limits(target, target_asset)
    if ea is None or eb is None:
        same_tab = _eq((train["actuators"].get("arm") or {}).get("velocity_limit_sim"),
                       (target["actuators"].get("arm") or {}).get("velocity_limit_sim")) and same_usd
    else:
        same_tab = set(ea) == set(eb) and all(
            ea[j] is not None and eb[j] is not None and abs(ea[j] - eb[j]) <= 1e-3 * max(1.0, abs(ea[j])) for j in ea)
    row("arm velocity limits", same_tab, ta, tb)
    for g in sorted(set(train["actuators"]) | set(target["actuators"])):
        a, b = train["actuators"].get(g), target["actuators"].get(g)
        if g == "arm" and a and b:
            a = {k: v for k, v in a.items() if k != "velocity_limit_sim"}
            b = {k: v for k, v in b.items() if k != "velocity_limit_sim"}
        if not _eq(a, b):
            diff = [k for k in sorted(set(a or {}) | set(b or {})) if not _eq((a or {}).get(k), (b or {}).get(k))]
            row(f"actuator `{g}`", False, {k: (a or {}).get(k) for k in diff}, {k: (b or {}).get(k) for k in diff})
    if all(_eq(train["actuators"].get(g), target["actuators"].get(g)) or g == "arm" for g in train["actuators"]):
        row("other actuator gains/efforts/limits", True, "identical", "identical")
    for name in sorted(set(train["actions"]) | set(target["actions"])):
        a, b = train["actions"].get(name) or {}, target["actions"].get(name) or {}
        keys = ("class_type", "alpha", "scale")
        if any(not _eq(a.get(k), b.get(k)) for k in keys):
            row(f"action processing `{name}`", False, {k: a.get(k) for k in keys}, {k: b.get(k) for k in keys})
        da, db = a.get("delay_steps"), b.get("delay_steps")
        row(f"action delay `{name}`", _eq(da, db), f"{da or 0} steps", f"{db or 0} steps")
    row("control rate", _eq(train["control_hz"], target["control_hz"]),
        f"{train['control_hz']:.1f} Hz (dt {train['dt']:.6g} x {train['decimation']})" if train["control_hz"] else None,
        f"{target['control_hz']:.1f} Hz (dt {target['dt']:.6g} x {target['decimation']})" if target["control_hz"] else None)
    # Observation corruption: evaluation that REMOVES training noise is the standard Play protocol;
    # evaluation that ADDS noise the policy never saw is a perturbation.
    na = {t["name"]: t["noise"] for t in train["actor_terms"] if train["actor_corruption"] and t["noise"]}
    nb = {t["name"]: t["noise"] for t in target["actor_terms"] if target["actor_corruption"] and t["noise"]}
    added = {k: v for k, v in nb.items() if k not in na or not _eq(na[k], v)}
    row("actor observation corruption", not added,
        f"enable_corruption={train['actor_corruption']} ({len(na)} noised terms)",
        f"enable_corruption={target['actor_corruption']} ({len(nb)} noised terms)",
        ("evaluation adds/changes noise on " + ", ".join(sorted(added))) if added else
        ("evaluation disables training noise (standard Play protocol, not a dynamics change)" if na and not nb else ""))
    if target.get("perturbations"):
        row("stress perturbations", False, None, target["perturbations"])
    return rows


def verdict(structure_rows: list[dict], dynamics_rows: list[dict]) -> dict:
    s_ok = all(r["ok"] is not False for r in structure_rows)
    d_ok = all(r["ok"] is not False for r in dynamics_rows)
    cls, code = R.classify_verdict(s_ok, d_ok)
    return {"structural": s_ok, "dynamics": d_ok, "result_class": cls, "exit_code": code}


REGISTRY_CLASS = {
    R.RESULT_SAME: "quote under the checkpoint's registered class (canonical / ablation / historical, "
                   "configs/frozen_baselines.yaml `classification:`)",
    R.RESULT_TRANSFER: "physical-fidelity-only (v0.1 frozen policy on a corrected model) or experimental-v0.2-dev; "
                       "never in place of a canonical trained baseline (an internal record §3)",
    R.RESULT_INCOMPATIBLE: "no result: the policy cannot be run on this task",
}
