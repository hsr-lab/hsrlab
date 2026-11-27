# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Spawn one HSR and report exactly what the articulation turned out to be.

    ./hsrlab.sh -p scripts/inspect_hsr.py                   # HSR-B (hsrb4s), the default
    ./hsrlab.sh -p scripts/inspect_hsr.py --robot hsrc1s    # HSR-C

Prints, and writes to ``outputs/hsr_dof_report.json``:

- every DOF, in PhysX's own ordering, with type, limits and default position;
- every rigid body, with mass;
- which of HSRLab's expected joint groups resolved, and which did not.

This exists because the URDF is *not* the articulation. Fixed-joint merging
removes bodies, the importer renames and re-frames joints, and joint limits
arrive in degrees. Guessing any of that and hard-coding it into an
``ArticulationCfg`` is how you get a config that loads fine and moves wrong, so
HSRLab derives its constants from this report instead.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--usd", default=None, help="Override the HSR USD path.")
parser.add_argument(
    "--robot", default="hsrb4s", choices=("hsrb4s", "hsrc1s"),
    help="Which robot to inspect. Selects the asset AND the articulation config, because the two "
         "must agree: HSR-C's expected bodies differ from HSR-B's (see EXPECTED_BODIES_BY_ROBOT).",
)
parser.add_argument("--out", default=None,
                    help="Where to write the JSON report. Defaults to a per-robot path so that "
                         "inspecting one robot cannot overwrite the other's report.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

from hsrlab.assets.hsr_usd import default_usd_path  # noqa: E402
from hsrlab.robots.hsr import hsr_articulation_cfg  # noqa: E402
from hsrlab.robots.hsr_c import hsr_c_articulation_cfg  # noqa: E402

# Joint groups HSRLab expects to find. Reported as present/missing rather than
# asserted, so a mismatch produces a diagnosis instead of a stack trace.
EXPECTED_GROUPS = {
    "base": ["odom_x_joint", "odom_y_joint", "odom_t_joint"],
    "torso": ["torso_lift_joint"],
    "arm": ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint"],
    "wrist": ["wrist_flex_joint", "wrist_roll_joint"],
    "head": ["head_pan_joint", "head_tilt_joint"],
    "gripper": ["hand_motor_joint", "hand_l_proximal_joint", "hand_r_proximal_joint"],
}

#: Bodies HSRLab expects, PER ROBOT. This cannot be one list: fixed-joint merging keeps different
#: wrist bodies on the two robots. HSR-B keeps ``wrist_roll_link``; on HSR-C the
#: ``wrist_ft_sensor_mount_link`` that sits between the roll joint and the palm absorbs it, so the
#: generated asset has no ``wrist_roll_link`` body at all (only the ``wrist_roll`` joint and its
#: geometry prims). Verified on the built assets, not inferred from the URDFs -- both URDFs declare
#: ``wrist_roll_link``, so this difference is invisible before conversion. ``hsr_c.EE_PARENT_BODY``
#: encodes the same fact for the task configs.
#:
#: Also note ``hand_palm_link`` is absent from BOTH: it is a fixed-joint child that merges away on
#: either robot. It is listed so the report says so, rather than leaving the reader to wonder.
EXPECTED_BODIES_BY_ROBOT = {
    "hsrb4s": [
        "base_link", "torso_lift_link", "head_tilt_link", "arm_lift_link",
        "wrist_roll_link", "hand_palm_link", "hand_l_distal_link", "hand_r_distal_link",
    ],
    "hsrc1s": [
        "base_link", "torso_lift_link", "head_tilt_link", "arm_lift_link",
        "wrist_ft_sensor_mount_link", "hand_palm_link", "hand_l_distal_link", "hand_r_distal_link",
    ],
}

EXPECTED_BODIES = EXPECTED_BODIES_BY_ROBOT[args.robot]

#: Articulation factory per robot. HSR-C's delegates to HSR-B's with the ``hsrc1s`` asset, so the
#: actuator groups and PhysX schemas are identical by construction -- which is what makes an
#: HSR-B -> HSR-C comparison change the robot and nothing else.
ARTICULATION_CFG_BY_ROBOT = {
    "hsrb4s": hsr_articulation_cfg,
    "hsrc1s": hsr_c_articulation_cfg,
}


def main() -> int:
    # Absolutised deliberately. A RELATIVE --usd passes the os.path.isfile check below (it resolves
    # against the shell's cwd) and then spawns an EMPTY prim, because USD resolves the asset against
    # its own base rather than the cwd. The failure arrives far from the cause, as
    # `ValueError: No contact sensors added to the prim: '/World/Robot'. This means that no rigid
    # bodies are present under this prim` out of activate_contact_sensors -- which reads like a
    # defect in the robot. Measured 2026-10-30: the same asset that failed with a relative path
    # inspected cleanly with an absolute one, and `Usd.Stage.Open` found 30 rigid bodies and an
    # articulation root in it either way.
    usd_path = os.path.abspath(args.usd) if args.usd else default_usd_path(robot=args.robot)
    if not os.path.isfile(usd_path):
        print(f"HSR USD not found at {usd_path}\n"
              f"Run: ./hsrlab.sh -p scripts/setup_hsr_assets.py --robot {args.robot}",
              file=sys.stderr)
        return 1
    print(f"\nInspecting: {usd_path}  (robot {args.robot})\n")

    sim = SimulationContext(SimulationCfg(dt=1.0 / 120.0, device=args.device))
    sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2000.0).func("/World/light", sim_utils.DomeLightCfg(intensity=2000.0))

    # Use the real HSR_CFG rather than a bare spawn, so this also checks that
    # every actuator group's joint regex resolves and that no joint is left
    # unconfigured.
    cfg = ARTICULATION_CFG_BY_ROBOT[args.robot](usd_path=usd_path, prim_path="/World/Robot")
    robot = Articulation(cfg)
    sim.reset()

    data = robot.data
    names = list(data.joint_names)
    bodies = list(data.body_names)

    # `.data.*` returns a ProxyArray in Isaac Lab 3.0, not a torch.Tensor --
    # `.torch` is required. This is one of the 3.0 breaking changes.
    limits = data.joint_pos_limits.torch[0].cpu().numpy()
    defaults = data.default_joint_pos.torch[0].cpu().numpy()
    masses = data.default_mass.torch[0].cpu().numpy()

    print(f"{'#':>3}  {'joint name':<34} {'lower':>10} {'upper':>10} {'default':>10}")
    print("-" * 74)
    joints_report = []
    for i, n in enumerate(names):
        lo, hi = float(limits[i][0]), float(limits[i][1])
        d = float(defaults[i])
        print(f"{i:>3}  {n:<34} {lo:>10.4f} {hi:>10.4f} {d:>10.4f}")
        joints_report.append({"index": i, "name": n, "lower": lo, "upper": hi, "default": d})

    print(f"\n{len(bodies)} rigid bodies, total mass {float(masses.sum()):.4f} kg")
    print(f"{'#':>3}  {'body name':<38} {'mass (kg)':>10}")
    print("-" * 54)
    bodies_report = []
    for i, b in enumerate(bodies):
        m = float(masses[i])
        print(f"{i:>3}  {b:<38} {m:>10.5f}")
        bodies_report.append({"index": i, "name": b, "mass": m})

    print("\nActuator groups (resolved by Isaac Lab):")
    actuator_report = {}
    covered = set()
    for name, act in robot.actuators.items():
        jn = list(act.joint_names)
        actuator_report[name] = jn
        covered.update(jn)
        print(f"  {name:<16} {len(jn):>2} joints: {jn}")
    uncovered = [n for n in names if n not in covered]
    print(f"  {'UNCONFIGURED':<16} {len(uncovered):>2} joints: {uncovered}")

    print("\nExpected joint groups:")
    groups_report = {}
    all_ok = True
    for group, expected in EXPECTED_GROUPS.items():
        present = [j for j in expected if j in names]
        missing = [j for j in expected if j not in names]
        groups_report[group] = {"present": present, "missing": missing}
        status = "ok " if not missing else "MISSING"
        print(f"  {status} {group:<9} present={present} missing={missing}")
        if missing:
            all_ok = False

    print("\nExpected bodies (fixed-joint merging removes some -- that is expected, not a failure):")
    for b in EXPECTED_BODIES:
        print(f"  {'ok ' if b in bodies else 'absent':<7} {b}")

    report = {
        "usd_path": usd_path,
        "num_dofs": len(names),
        "num_bodies": len(bodies),
        "total_mass_kg": float(masses.sum()),
        "joints": joints_report,
        "bodies": bodies_report,
        "expected_groups": groups_report,
        "expected_bodies_present": {b: (b in bodies) for b in EXPECTED_BODIES},
        "actuator_groups": actuator_report,
        "unconfigured_joints": uncovered,
        # Recorded so a report cannot be read against the wrong robot's expectations. Before
        # --robot existed this script always loaded HSR-B's asset and HSR-B's body list, so a
        # report produced for HSR-C would have named `wrist_roll_link` missing -- a false alarm
        # against a body that correctly does not exist on that robot.
        "robot": args.robot,
        "usd_path": usd_path,
    }
    out = os.path.abspath(
        args.out or ("outputs/hsr_dof_report.json" if args.robot == "hsrb4s"
                     else f"outputs/hsr_dof_report_{args.robot}.json")
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nreport -> {out}")
    if uncovered:
        all_ok = False
    return 0 if all_ok else 2


if __name__ == "__main__":
    # See validate_robot.py: fast shutdown discards the exit status unless it is
    # handed to close() explicitly.
    try:
        code = main()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    simulation_app.close(exit_code=code)
    sys.exit(code)
