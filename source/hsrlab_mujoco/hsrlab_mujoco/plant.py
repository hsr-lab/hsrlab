# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""MuJoCo plant parameters for the HSR-B arm and the model loader.

A plant is, per DOF joint, a :class:`JointDrive`:
- ``kp``: position-actuator stiffness (N/m or N*m/rad). In MuJoCo a ``position`` actuator gives
  ``f = kp (u - q) - kv qdot``, the same law as the PhysX implicit drive in Isaac (``k (q* - q) + d (0 - qdot)``);
- ``kv``: actuator damping (N*s/m or N*m*s/rad), integrated implicitly (``implicitfast``);
- ``vmax``: velocity ceiling (m/s or rad/s). PhysX enforces ``velocity_limit_sim`` inside its solver; MuJoCo has no
  joint velocity limit, so the replay clamps ``qvel`` to +-vmax after every MuJoCo step (:func:`clamp_velocity`);
- ``delay``: servo delay (s), applied to the reference stream (target at t = reference at t - delay), as the Isaac
  replay does;
- ``armature`` (kg*m^2 or kg) and ``frictionloss`` (N or N*m): MuJoCo joint terms. Isaac uses 0 for both on the arm.
- ``gravity_ff`` (arm_lift only; default False): a constant feed-forward force equal to the static gravity load on the
  lift (computed at the trial's initial state), so the drive holds without sag, the analogue of the accepted Isaac
  B1-a gravity hold (``2026-11-16-hsrb-friction-model2``). Added for the arm_lift v2 study; False reproduces the Phase A
  plant exactly.

The two reference plants:
- :func:`isaac_copy`: the released Isaac numbers (``hsrb-calibrated-arm-v1``) copied NAIVELY. A BASELINE, not the
  MuJoCo profile: the same numbers mean a different plant here (continuous-time drive at a 1/4800 s step vs PhysX's
  implicit drive at 1/120 s);
- :func:`physical_v1_1`: the uncalibrated Physical-v1.1 analogue (Physical-v1.1 damping, vendor velocity limits, no
  servo delay).

The torso is not calibrated in either simulator: kp 5000, kv 1000, vmax 0.1 m/s (``robots/hsr.py`` torso group,
Physical-v1 torso velocity limit), target 0.5 x the arm_lift target.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import os
import sys

from hsrlab_mujoco import ARM_JOINTS, ROOT, TORSO_JOINT

ISAAC_PROFILE_MODULE = os.path.join("source", "hsrlab", "hsrlab", "profiles", "hsrb_calibrated_arm_v1.py")
TIMESTEP = 1.0 / 4800.0


@dataclasses.dataclass(frozen=True)
class JointDrive:
    kp: float
    kv: float
    vmax: float
    delay: float = 0.0
    armature: float = 0.0
    frictionloss: float = 0.0
    gravity_ff: bool = False


@dataclasses.dataclass(frozen=True)
class Plant:
    label: str
    drives: dict          # joint -> JointDrive, for the five arm joints and the torso
    timestep: float = TIMESTEP

    def replace(self, label: str, **joint_drives) -> "Plant":
        d = dict(self.drives)
        for j, jd in joint_drives.items():
            if j not in d:
                raise KeyError(j)
            d[j] = jd
        return Plant(label=label, drives=d, timestep=self.timestep)

    def to_json(self) -> dict:
        return {"label": self.label, "timestep": self.timestep,
                "drives": {j: dataclasses.asdict(v) for j, v in self.drives.items()}}

    @staticmethod
    def from_json(doc: dict) -> "Plant":
        return Plant(label=doc["label"], timestep=float(doc.get("timestep", TIMESTEP)),
                     drives={j: JointDrive(**v) for j, v in doc["drives"].items()})


TORSO_DRIVE = JointDrive(kp=5.0e3, kv=1.0e3, vmax=0.1)


def isaac_profile():
    """The released Isaac profile module (pure Python at import), loaded by path. Read-only use of its constants."""
    name = "hsrlab_mujoco_isaac_calarm_v1"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, ISAAC_PROFILE_MODULE))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def isaac_copy() -> Plant:
    """BASELINE: the released Isaac card values copied into MuJoCo unchanged."""
    V1 = isaac_profile()
    d = {j: JointDrive(kp=float(V1.STIFFNESS[j]), kv=float(V1.DAMPING[j]), vmax=float(V1.VELOCITY_LIMIT_SIM[j]),
                       delay=float(V1.SERVO_DELAY_S.get(j, 0.0))) for j in ARM_JOINTS}
    d[TORSO_JOINT] = TORSO_DRIVE
    return Plant(label="isaac-copy", drives=d)


def physical_v1_1() -> Plant:
    """BASELINE: the uncalibrated Physical-v1.1 analogue (its damping, the vendor velocity limits, no delay)."""
    V1 = isaac_profile()
    d = {j: JointDrive(kp=float(V1.STIFFNESS[j]), kv=float(V1.PHYSICAL_V1_1_DAMPING[j]),
                       vmax=float(V1.VENDOR_VELOCITY_LIMITS[j]), delay=0.0) for j in ARM_JOINTS}
    d[TORSO_JOINT] = TORSO_DRIVE
    return Plant(label="physical-v1.1-analogue", drives=d)


def load_model(plant: Plant, mjcf_path: str | None = None):
    """MjModel of the generated MJCF with ``plant`` written into actuators and joints. Returns (model, index)."""
    import mujoco  # noqa: PLC0415

    from hsrlab_mujoco import build_model as B  # noqa: PLC0415

    path = mjcf_path or B.ensure_built()
    m = mujoco.MjModel.from_xml_path(path)
    m.opt.timestep = plant.timestep
    idx = {}
    for j, jd in plant.drives.items():
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{j}")
        if jid < 0 or aid < 0:
            raise KeyError(f"{j}: joint {jid} actuator {aid}")
        dof = int(m.jnt_dofadr[jid])
        qadr = int(m.jnt_qposadr[jid])
        # position actuator: force = gain*ctrl + b0 + b1*q + b2*qdot; gain = kp, b1 = -kp, b2 = -kv
        m.actuator_gainprm[aid, 0] = jd.kp
        m.actuator_biasprm[aid, 0:3] = (0.0, -jd.kp, -jd.kv)
        m.dof_armature[dof] = jd.armature
        m.dof_frictionloss[dof] = jd.frictionloss
        m.dof_damping[dof] = 0.0
        idx[j] = {"jid": jid, "aid": aid, "dof": dof, "qadr": qadr}
    missing = set(ARM_JOINTS + (TORSO_JOINT,)) - set(idx)
    if missing:
        raise KeyError(f"plant {plant.label} lacks {sorted(missing)}")
    return m, idx


def clamp_velocity(data, idx: dict, plant: Plant) -> None:
    """The velocity ceiling: clip each DOF's qvel to +-vmax (the PhysX ``velocity_limit_sim`` analogue)."""
    for j, jd in plant.drives.items():
        k = idx[j]["dof"]
        v = data.qvel[k]
        if v > jd.vmax:
            data.qvel[k] = jd.vmax
        elif v < -jd.vmax:
            data.qvel[k] = -jd.vmax


def dumps(plant: Plant) -> str:
    return json.dumps(plant.to_json(), sort_keys=True)


__all__ = ["JointDrive", "Plant", "TIMESTEP", "TORSO_DRIVE", "clamp_velocity", "dumps", "isaac_copy",
           "isaac_profile", "load_model", "physical_v1_1"]
