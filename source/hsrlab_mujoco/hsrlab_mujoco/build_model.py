#!/usr/bin/env python3
# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Build the MuJoCo HSR-B arm model (MJCF) from the locally generated HSR-B URDF.

    <isaac-env python> -m hsrlab_mujoco.build_model [--urdf PATH] [--record]

(run with ``PYTHONPATH=source/hsrlab_mujoco``). Writes ``generated/hsrb_arm.xml`` (gitignored by
``**/generated/*``). The model is derived from Toyota's HSR description, (c) Toyota, CC BY-NC-ND 4.0, and it is
NEVER committed. What is committed is this script and ``model_record.json``: the sha256 of the input URDF and of the
output MJCF, and the MuJoCo version. A rebuild that does not reproduce the recorded output sha256 FAILS (``--record``
rewrites the record; only when the build itself is intentionally changed, in a commit that says so).

**What the model is.** It mirrors the Isaac articulation the release replay uses (``robots/hsr.py``,
internal file calarm_replay.py (not released)) where that matters for a joint-space replay of the arm:
- the URDF's own links, masses, inertias and joint frames, unchanged;
- 6 degrees of freedom: the five arm joints and ``torso_lift_joint`` (which Isaac drives at 0.5 x the arm_lift target);
- every other joint WELDED at the Isaac home pose (``robots/hsr.py`` ``HOME_JOINT_POS``): the planar base (fixed
  root in the replay), wheels and casters, head (driven to 0 in Isaac), and the gripper at its open targets
  (motor 1.10, the URDF mimic relations, spring sub-loop 0). The welded angle is folded into the joint origin, so
  the mass distribution is the home pose's;
- NO geometry (visuals and colliders are dropped): the arm replay has no contacts and Isaac runs it with
  self-collisions disabled. So no mesh, Toyota-derived or not, is read or written;
- NO passive joint damping or friction: the URDF ``<dynamics>`` tags are dropped. In Isaac the drive damping is the
  only damping and joint friction is zero (``configs/robot/hsrb_calibrated_arm_v1.yaml`` ``not_calibrated``);
- position actuators on the 6 DOFs with the Isaac effort limits as force ranges. Their gains here are placeholders:
  :mod:`hsrlab_mujoco.plant` writes kp / kv / armature / frictionloss for each run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from hsrlab_mujoco import ARM_JOINTS, GENERATED_DIR, MUJOCO_VERSION_REQUIRED, ROOT, TORSO_JOINT  # noqa: E402

URDF_REL = os.path.join("source", "hsrlab", "hsrlab", "assets", "hsr", "generated", "hsrb4s_hsrlab_mipj.urdf")
URDF_DEFAULT = os.path.join(ROOT, URDF_REL)
MJCF_NAME = "hsrb_arm.xml"
RECORD = os.path.join(HERE, "model_record.json")

#: DOFs kept. Order = the MuJoCo qpos / actuator order.
DOF_JOINTS = (TORSO_JOINT,) + ARM_JOINTS
#: Isaac effort limits (robots/hsr.py ``_ARM_EFFORT``; torso group ``effort_limit_sim`` 1.0e3).
EFFORT_LIMIT = {"torso_lift_joint": 1.0e3, "arm_lift_joint": 1.5e3, "arm_flex_joint": 8.0e2, "arm_roll_joint": 4.0e2,
                "wrist_flex_joint": 2.0e2, "wrist_roll_joint": 1.5e2}
#: Isaac home values that are not 0 for welded joints: the gripper's open targets (robots/hsr.py
#: ``GRIPPER_OPEN_MOTOR`` = 1.10 through ``gripper_targets``: the URDF mimic relations, clipped to the joint limits).
GRIPPER_MOTOR_HOME = 1.10
GRIPPER_PASSIVE_HOME_ZERO = ("hand_l_spring_proximal_joint", "hand_r_spring_proximal_joint",
                             "hand_l_mimic_distal_joint", "hand_r_mimic_distal_joint")
#: placeholder drive written into the MJCF (overwritten by plant.load_model): kp, kv
PLACEHOLDER_KP_KV = (1.0, 0.0)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# --- rotations ---------------------------------------------------------------------------------------------

def _rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _R_to_rpy(R):
    p = math.atan2(-R[2, 0], math.hypot(R[0, 0], R[1, 0]))
    if abs(math.cos(p)) < 1e-12:
        return 0.0, p, math.atan2(-R[0, 1], R[1, 1])
    return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])


def _axis_angle(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


def _fmt(x: float) -> str:
    return repr(float(round(x, 15)))


# --- URDF preprocessing --------------------------------------------------------------------------------------

def home_values(robot: ET.Element) -> dict[str, float]:
    """Isaac home value of every non-DOF joint: 0, except the gripper's open targets (from the URDF mimic tags)."""
    joints = {j.get("name"): j for j in robot.findall("joint")}
    out = {n: 0.0 for n, j in joints.items() if j.get("type") != "fixed" and n not in DOF_JOINTS}

    def clip(n, v):
        lim = joints[n].find("limit")
        return min(max(v, float(lim.get("lower"))), float(lim.get("upper")))

    out["hand_motor_joint"] = clip("hand_motor_joint", GRIPPER_MOTOR_HOME)
    for n, j in joints.items():
        m = j.find("mimic")
        if m is None or n in DOF_JOINTS or n in GRIPPER_PASSIVE_HOME_ZERO:
            continue
        if m.get("joint") != "hand_motor_joint":
            continue
        out[n] = clip(n, float(m.get("multiplier", "1.0")) * out["hand_motor_joint"] + float(m.get("offset", "0.0")))
    for n in GRIPPER_PASSIVE_HOME_ZERO:
        out[n] = 0.0
    return out


def preprocess_urdf(text: str) -> tuple[str, dict]:
    """The URDF the MJCF compiler reads: no geometry, no <dynamics>, no mimic, non-DOF joints welded at home."""
    robot = ET.fromstring(text)
    for link in robot.findall("link"):
        for tag in ("visual", "collision"):
            for e in link.findall(tag):
                link.remove(e)
    for tag in ("gazebo", "transmission", "material"):
        for e in robot.findall(tag):
            robot.remove(e)
    home = home_values(robot)
    welded = {}
    for j in robot.findall("joint"):
        name = j.get("name")
        for tag in ("dynamics", "mimic", "safety_controller", "calibration"):
            for e in j.findall(tag):
                j.remove(e)
        if j.get("type") == "fixed" or name in DOF_JOINTS:
            continue
        q = home[name]
        o = j.find("origin")
        if o is None:
            o = ET.SubElement(j, "origin", {"xyz": "0 0 0", "rpy": "0 0 0"})
        xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()])
        rpy = [float(v) for v in o.get("rpy", "0 0 0").split()]
        ax = j.find("axis")
        axis = [float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()]
        R = _rpy_to_R(*rpy)
        if j.get("type") == "prismatic":
            xyz = xyz + R @ (np.asarray(axis) / np.linalg.norm(axis)) * q
        else:                                         # revolute / continuous: child frame rotated about the axis
            R = R @ _axis_angle(axis, q)
        o.set("xyz", " ".join(_fmt(v) for v in xyz))
        o.set("rpy", " ".join(_fmt(v) for v in _R_to_rpy(R)))
        for tag in ("axis", "limit"):
            for e in j.findall(tag):
                j.remove(e)
        welded[name] = {"type": j.get("type"), "home": q}
        j.set("type", "fixed")
    mj = ET.SubElement(robot, "mujoco")
    ET.SubElement(mj, "compiler", {"discardvisual": "true", "fusestatic": "false", "inertiafromgeom": "false",
                                   "balanceinertia": "false", "angle": "radian"})
    return ET.tostring(robot, encoding="unicode"), welded


def _R_to_quat(R) -> tuple[float, float, float, float]:
    """Rotation matrix -> unit quaternion (w, x, y, z), w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = (0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s)
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        v = [0.0, 0.0, 0.0]
        v[i] = 0.25 * s
        v[j] = (R[j, i] + R[i, j]) / s
        v[k] = (R[k, i] + R[i, k]) / s
        q = ((R[k, j] - R[j, k]) / s, *v)
    q = np.array(q) / np.linalg.norm(q)
    return tuple(q if q[0] >= 0 else -q)


def _origin(e) -> tuple[np.ndarray, np.ndarray]:
    o = e.find("origin") if e is not None else None
    if o is None:
        return np.zeros(3), np.eye(3)
    return (np.array([float(v) for v in o.get("xyz", "0 0 0").split()]),
            _rpy_to_R(*[float(v) for v in o.get("rpy", "0 0 0").split()]))


def urdf_to_mjcf(pre_text: str, timestep: float) -> str:
    """Write the MJCF directly from the preprocessed URDF tree, at full float precision.

    (MuJoCo's own writers, ``mj_saveLastXML`` and ``MjSpec.to_xml``, round numbers to ~6 significant digits, e.g. a
    11.017971 kg link becomes 11.018 kg, so they are not used for the model itself.) Bodies follow the URDF joint
    origins; each link's inertia tensor is rotated from its inertial frame into the body frame and given as
    ``fullinertia``; the 6 DOF joints carry the URDF axis and limits and zero passive terms; then the 6 position
    actuators (placeholder gains, Isaac effort limits)."""
    robot = ET.fromstring(pre_text)
    links = {l.get("name"): l for l in robot.findall("link")}
    joints = robot.findall("joint")
    children = {}
    child_of = set()
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j)
        child_of.add(j.find("child").get("link"))
    roots = [n for n in links if n not in child_of]
    if len(roots) != 1:
        raise SystemExit(f"URDF has roots {roots}")
    root = ET.Element("mujoco", {"model": "hsrb_arm_mujoco"})
    ET.SubElement(root, "compiler", {"angle": "radian", "inertiafromgeom": "false", "balanceinertia": "false",
                                     "boundmass": "0", "boundinertia": "0", "autolimits": "true"})
    ET.SubElement(root, "option", {"timestep": _fmt(timestep), "integrator": "implicitfast", "gravity": "0 0 -9.81"})
    world = ET.SubElement(root, "worldbody")
    dof_seen = []

    def add_link(parent_el, name, pos, R, joint):
        b = ET.SubElement(parent_el, "body", {"name": name, "pos": " ".join(_fmt(v) for v in pos),
                                              "quat": " ".join(_fmt(v) for v in _R_to_quat(R))})
        inert = links[name].find("inertial")
        if inert is not None:
            ip, iR = _origin(inert)
            I = inert.find("inertia")
            Ii = np.array([[float(I.get("ixx")), float(I.get("ixy")), float(I.get("ixz"))],
                           [float(I.get("ixy")), float(I.get("iyy")), float(I.get("iyz"))],
                           [float(I.get("ixz")), float(I.get("iyz")), float(I.get("izz"))]])
            Ib = iR @ Ii @ iR.T
            ET.SubElement(b, "inertial", {"pos": " ".join(_fmt(v) for v in ip),
                                          "mass": _fmt(float(inert.find("mass").get("value"))),
                                          "fullinertia": " ".join(_fmt(v) for v in (Ib[0, 0], Ib[1, 1], Ib[2, 2],
                                                                                   Ib[0, 1], Ib[0, 2], Ib[1, 2]))})
        if joint is not None and joint.get("type") != "fixed":
            n = joint.get("name")
            if n not in DOF_JOINTS:
                raise SystemExit(f"unexpected DOF joint {n}")
            ax = np.array([float(v) for v in joint.find("axis").get("xyz").split()])
            lim = joint.find("limit")
            ET.SubElement(b, "joint", {"name": n, "type": "slide" if joint.get("type") == "prismatic" else "hinge",
                                       "axis": " ".join(_fmt(v) for v in ax / np.linalg.norm(ax)),
                                       "range": f"{_fmt(float(lim.get('lower')))} {_fmt(float(lim.get('upper')))}",
                                       "limited": "true", "damping": "0", "frictionloss": "0", "armature": "0",
                                       "stiffness": "0"})
            dof_seen.append(n)
        for cj in children.get(name, []):
            p, Rj = _origin(cj)
            add_link(b, cj.find("child").get("link"), p, Rj, cj)

    add_link(world, roots[0], np.zeros(3), np.eye(3), None)
    if sorted(dof_seen) != sorted(DOF_JOINTS):
        raise SystemExit(f"MJCF DOF joints {dof_seen} != {DOF_JOINTS}")
    act = ET.SubElement(root, "actuator")
    kp, kv = PLACEHOLDER_KP_KV
    for n in DOF_JOINTS:
        ET.SubElement(act, "position", {"name": f"act_{n}", "joint": n, "kp": _fmt(kp), "kv": _fmt(kv),
                                        "forcelimited": "true",
                                        "forcerange": f"{_fmt(-EFFORT_LIMIT[n])} {_fmt(EFFORT_LIMIT[n])}",
                                        "ctrllimited": "false"})
    ET.indent(root, space=" ")
    return ET.tostring(root, encoding="unicode") + "\n"


def build(urdf_path: str = URDF_DEFAULT, out_dir: str = GENERATED_DIR, timestep: float = 1.0 / 4800.0) -> dict:
    import mujoco  # noqa: PLC0415

    if mujoco.__version__ != MUJOCO_VERSION_REQUIRED:
        raise SystemExit(f"mujoco {mujoco.__version__} != required {MUJOCO_VERSION_REQUIRED}")
    text = open(urdf_path).read()
    urdf_sha = sha256_text(text)
    pre, welded = preprocess_urdf(text)
    mjcf = urdf_to_mjcf(pre, timestep)
    m2 = mujoco.MjModel.from_xml_string(mjcf)                 # must compile
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, MJCF_NAME)
    with open(out, "w") as fh:
        fh.write(mjcf)
    return {"urdf": os.path.relpath(os.path.abspath(urdf_path), ROOT) if os.path.abspath(urdf_path).startswith(ROOT)
            else os.path.basename(urdf_path),
            "urdf_sha256": urdf_sha, "mjcf": os.path.relpath(out, ROOT), "mjcf_sha256": sha256_file(out),
            "mujoco_version": mujoco.__version__, "timestep": timestep, "nq": int(m2.nq), "nu": int(m2.nu),
            "nbody": int(m2.nbody), "total_mass": float(sum(m2.body_mass)),
            "dof_joints": list(DOF_JOINTS), "welded": welded}


def load_record() -> dict:
    return json.load(open(RECORD))


def ensure_built(urdf_path: str = URDF_DEFAULT) -> str:
    """Path of the MJCF, (re)built if absent, and checked against the committed record. Raises on mismatch."""
    rec = load_record()
    out = os.path.join(GENERATED_DIR, MJCF_NAME)
    if not os.path.isfile(out) or sha256_file(out) != rec["mjcf_sha256"]:
        got = build(urdf_path)
        for k in ("urdf_sha256", "mjcf_sha256", "mujoco_version"):
            if got[k] != rec[k]:
                raise RuntimeError(f"MJCF build: {k} {got[k]} != recorded {rec[k]} (model_record.json)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--urdf", default=URDF_DEFAULT)
    ap.add_argument("--record", action="store_true", help="rewrite model_record.json (intentional build change only)")
    a = ap.parse_args(argv)
    got = build(a.urdf)
    if a.record:
        with open(RECORD, "w") as fh:
            json.dump(got, fh, indent=1)
            fh.write("\n")
        print(json.dumps(got, indent=1))
        return 0
    rec = load_record()
    bad = [k for k in ("urdf_sha256", "mjcf_sha256", "mujoco_version") if got[k] != rec[k]]
    print(json.dumps({k: got[k] for k in ("mjcf", "urdf_sha256", "mjcf_sha256", "mujoco_version")}, indent=1))
    if bad:
        print(f"MISMATCH vs model_record.json: {bad}", file=sys.stderr)
        return 1
    print("OK: output matches model_record.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
