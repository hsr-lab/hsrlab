# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Measure the HSR's reachable end-effector workspace by sampling forward kinematics.

    ./hsrlab.sh -p scripts/measure_workspace.py --samples 4000
    ./hsrlab.sh -p scripts/measure_workspace.py --robot hsrc1s --samples 4000

Writes ``outputs/workspace.json`` (``_hsrc1s.json`` for HSR-C). HSR-Reach-v0's command sampling box is
derived from this rather than guessed, because a task whose targets lie outside
the arm's real envelope cannot be solved and will look like an RL failure. The
predecessor project spent considerable effort on exactly this class of problem:
its grasp pose was hand-calibrated to a single point with ~2.9 cm of margin, and
its own notes record that any different target "needs its own FK-scan
recalibration rather than being assumed to just work".

The sweep is over the five arm/wrist joints, with the torso coupled to the arm
lift as on hardware, and the base held at the origin. Positions are reported in
the robot's base frame.

Per-robot since 2026-10-30 (benchmark phase B2a)
-----------------------------------------------
``--robot`` selects the plant, and the joint limits come from the converted asset rather than from
a constant, so HSR-C's narrowed ``arm_roll`` window (5.59 rad against HSR-B's 5.93, pulled in
0.17 rad at each end) is picked up without being retyped here.

The reason this had to become per-robot: ``HSR-Reach-HSRC-Play-v0`` evaluates HSR-B's frozen
checkpoints against HSR-B's **committed command box**, deliberately -- changing the target
distribution at the same time as the robot would measure two things. But
:mod:`hsrlab.robots.hsr_c` also declines to re-export ``REACH_COMMAND_RANGES``, because HSR-B's box
came from a measured envelope and HSR-C's hand sits ~24 mm further out. Both are right, and
together they leave a confound: if part of HSR-B's box is unreachable for HSR-C, some of the gap
figure is unreachable targets rather than degraded control.

``--check_command_box`` separates them without the robot and without a GPU. It samples the
committed command box and reports, for each target, the distance to the nearest point in the
measured FK cloud. A target whose nearest reachable sample exceeds Reach's own **50 mm** success
threshold cannot be scored a success from any sampled configuration.

That distance is an **over**-estimate of unreachability -- the cloud is a finite sample, so even a
perfectly reachable target sits some distance from the nearest drawn point. Which is why the number
to read is the **difference between the two robots** run at the same sample count and seed, not
either figure alone. HSR-B is the control, and the control is the point.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--samples", type=int, default=4000, help="Number of random arm configurations.")
parser.add_argument("--settle", type=int, default=6, help="Physics steps per sample.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--robot", default="hsrb4s", choices=("hsrb4s", "hsrc1s"),
                    help="Which plant to measure. HSR-C's joint limits come from its own asset.")
parser.add_argument("--check_command_box", action="store_true",
                    help="Also report how much of HSR-Reach's committed command box is reachable.")
parser.add_argument("--box_samples", type=int, default=4000,
                    help="Command targets drawn for --check_command_box.")
parser.add_argument("--out", default=None,
                    help="Report path. Defaults to outputs/workspace.json, per robot.")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402
from isaaclab.sensors import FrameTransformer, FrameTransformerCfg  # noqa: E402
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

from hsrlab.robots import hsr as H  # noqa: E402
from hsrlab.robots import hsr_c as C  # noqa: E402

DT = 1.0 / 120.0

#: Per-robot plant module. Each supplies the end-effector body and palm offset for its own asset;
#: everything else in the sweep (the joint groups, the torso mimic ratio) is shared by both robots
#: and re-exported by `hsr_c` from `hsr` rather than retyped.
PLANT_BY_ROBOT = {"hsrb4s": H, "hsrc1s": C}

#: Articulation factory per robot. HSR-C's differs from HSR-B's in the asset alone.
ARTICULATION_CFG_BY_ROBOT = {
    "hsrb4s": H.hsr_articulation_cfg,
    "hsrc1s": C.hsr_c_articulation_cfg,
}

#: Reach's own success threshold. A target whose nearest reachable sample is farther than this
#: cannot be scored a success, whatever the policy does.
REACH_SUCCESS_THRESHOLD_M = 0.05


def default_out_path(robot: str) -> str:
    """Per-robot report path, so one robot's sweep cannot overwrite the other's."""
    return "outputs/workspace.json" if robot == "hsrb4s" else f"outputs/workspace_{robot}.json"


def _check_command_box(cloud, rng) -> dict:
    """How much of HSR-Reach's committed command box is within reach of the measured cloud.

    ``cloud`` is the FK sweep's end-effector positions in the base frame; targets are drawn
    uniformly from :data:`hsrlab.robots.hsr.REACH_COMMAND_RANGES`, which is the box the frozen
    checkpoints were trained against and the box the HSR-C evaluation variant deliberately keeps.

    Reported as a nearest-neighbour distance per target rather than a yes/no, because a finite
    cloud cannot answer yes/no: the distance is an upper bound on how close the arm can get, and
    it shrinks as ``--samples`` grows. Run both robots at the same ``--samples`` and ``--seed``
    and read the difference.
    """
    r = H.REACH_COMMAND_RANGES
    lo = np.array([r["pos_x"][0], r["pos_y"][0], r["pos_z"][0]])
    hi = np.array([r["pos_x"][1], r["pos_y"][1], r["pos_z"][1]])
    targets = rng.uniform(lo, hi, size=(args.box_samples, 3))
    # Chunked so a 4000 x 4000 x 3 difference tensor is never materialised at once.
    nearest = np.empty(len(targets))
    for i in range(0, len(targets), 256):
        chunk = targets[i:i + 256]
        d = np.linalg.norm(chunk[:, None, :] - cloud[None, :, :], axis=2)
        nearest[i:i + 256] = d.min(axis=1)
    beyond = float((nearest > REACH_SUCCESS_THRESHOLD_M).mean())
    report = {
        "command_box_base_frame": {"pos_x": list(r["pos_x"]), "pos_y": list(r["pos_y"]),
                                    "pos_z": list(r["pos_z"])},
        "source": "hsrlab.robots.hsr.REACH_COMMAND_RANGES (HSR-B's committed box)",
        "num_targets": int(len(targets)),
        "fk_cloud_samples": int(len(cloud)),
        "success_threshold_m": REACH_SUCCESS_THRESHOLD_M,
        "nearest_reachable_distance_m": {
            "median": float(np.median(nearest)),
            "p90": float(np.percentile(nearest, 90)),
            "max": float(nearest.max()),
        },
        "fraction_beyond_success_threshold": beyond,
        "caveat": (
            "Nearest-neighbour distance to a FINITE FK sample over-estimates unreachability. "
            "Compare the two robots at equal --samples and --seed; neither figure is absolute."
        ),
    }
    print("\nHSR-Reach command box, reachability on this plant:")
    print(f"  targets drawn:        {report['num_targets']} from {r['pos_x']}, {r['pos_y']}, {r['pos_z']}")
    nd = report["nearest_reachable_distance_m"]
    print(f"  nearest FK sample:    median {nd['median'] * 1000:.1f} mm   "
          f"p90 {nd['p90'] * 1000:.1f} mm   max {nd['max'] * 1000:.1f} mm")
    print(f"  beyond the 50 mm success threshold: {beyond * 100:.1f} % of the box")
    return report


def main() -> int:
    torch.manual_seed(args.seed)
    sim = SimulationContext(SimulationCfg(dt=DT, device=args.device))
    g = sim_utils.GroundPlaneCfg(); g.func("/World/ground", g)

    P_ = PLANT_BY_ROBOT[args.robot]
    robot_cfg = ARTICULATION_CFG_BY_ROBOT[args.robot](prim_path="/World/Robot")
    # Checked here rather than left to Isaac. A missing asset surfaces 40 frames deep as a bare
    # `FileNotFoundError` from `_spawn_from_usd_file`, followed by an unrelated `AttributeError`
    # from `AssetBase.__del__` -- which reads like a broken script, not an unbuilt robot. HSR-C is
    # not built on every machine (it is on both Slurm nodes), so this is the common case.
    asset = str(robot_cfg.spawn.usd_path)
    if not os.path.isfile(asset):
        print(f"\nERROR: the {args.robot} asset is not built on this machine.\n"
              f"  expected: {asset}\n"
              f"  build it: ./hsrlab.sh -p scripts/setup_hsr_assets.py --robot {args.robot}\n",
              file=sys.stderr)
        return 1
    robot = Articulation(robot_cfg)
    stage = sim.stage
    frames = FrameTransformer(FrameTransformerCfg(
        prim_path=H.resolve_body_prim_path(stage, "/World/Robot", "base_link"),
        debug_vis=False,
        target_frames=[FrameTransformerCfg.FrameCfg(
            prim_path=H.resolve_body_prim_path(stage, "/World/Robot", P_.EE_PARENT_BODY),
            name="end_effector",
            offset=OffsetCfg(pos=P_.EE_OFFSET_POS, rot=P_.EE_OFFSET_ROT),
        )],
    ))
    sim.reset()

    names = list(robot.data.joint_names)
    idx = {n: i for i, n in enumerate(names)}
    limits = robot.data.joint_pos_limits.torch[0].cpu().numpy()
    arm = P_.ARM_CHAIN_JOINTS
    lo = np.array([limits[idx[j]][0] for j in arm])
    hi = np.array([limits[idx[j]][1] for j in arm])

    rng = np.random.default_rng(args.seed)
    target = robot.data.default_joint_pos.torch.clone()
    pts = []

    print(f"\nSampling {args.samples} arm configurations on {args.robot} over:")
    for j, a, b in zip(arm, lo, hi):
        print(f"  {j:<20} [{a:+.4f}, {b:+.4f}]")

    for k in range(args.samples):
        q = rng.uniform(lo, hi)
        for j, v in zip(arm, q):
            target[:, idx[j]] = float(v)
        # Torso follows the arm lift, as on hardware.
        target[:, idx[P_.TORSO_LIFT_JOINT]] = H.torso_target(float(q[0]))
        # Teleport rather than servo: this is a kinematics measurement, and
        # waiting for a PD controller to settle 4000 times would take hours
        # while adding only tracking error to the answer.
        robot.write_joint_state_to_sim(target, torch.zeros_like(target))
        for _ in range(args.settle):
            robot.write_data_to_sim(); sim.step(); robot.update(DT); frames.update(DT)
        base = robot.data.body_pos_w.torch[0, robot.data.body_names.index("base_link")].cpu().numpy()
        ee = frames.data.target_pos_w.torch[0, 0].cpu().numpy()
        pts.append(ee - base)
        if (k + 1) % 500 == 0:
            print(f"  ... {k + 1}/{args.samples}", flush=True)

    P = np.array(pts)
    radius = np.linalg.norm(P[:, :2], axis=1)
    stats = {
        "robot": args.robot,
        "usd_path": str(robot.cfg.spawn.usd_path),
        "num_samples": int(len(P)),
        "frame": "base_link",
        "x": {"min": float(P[:, 0].min()), "max": float(P[:, 0].max())},
        "y": {"min": float(P[:, 1].min()), "max": float(P[:, 1].max())},
        "z": {"min": float(P[:, 2].min()), "max": float(P[:, 2].max())},
        "horizontal_radius": {"min": float(radius.min()), "max": float(radius.max())},
    }
    # A conservative interior box: the 10th-90th percentile per axis. Sampling
    # joint space uniformly concentrates points near the middle of the envelope,
    # so the extremes are reachable only from a handful of configurations. Using
    # percentiles rather than min/max gives a command range that is densely
    # reachable, which is what an RL curriculum wants.
    for name, arr in (("x", P[:, 0]), ("y", P[:, 1]), ("z", P[:, 2])):
        stats[name]["p10"] = float(np.percentile(arr, 10))
        stats[name]["p90"] = float(np.percentile(arr, 90))
    stats["suggested_command_ranges_base_frame"] = {
        "pos_x": [round(stats["x"]["p10"], 3), round(stats["x"]["p90"], 3)],
        "pos_y": [round(stats["y"]["p10"], 3), round(stats["y"]["p90"], 3)],
        "pos_z": [round(stats["z"]["p10"], 3), round(stats["z"]["p90"], 3)],
    }

    print("\nReachable end-effector workspace (base_link frame):")
    for ax in ("x", "y", "z"):
        s = stats[ax]
        print(f"  {ax}: full [{s['min']:+.3f}, {s['max']:+.3f}]   p10-p90 [{s['p10']:+.3f}, {s['p90']:+.3f}]")
    print(f"  horizontal radius: [{stats['horizontal_radius']['min']:.3f}, "
          f"{stats['horizontal_radius']['max']:.3f}] m")
    print(f"\n  suggested command ranges: {stats['suggested_command_ranges_base_frame']}")

    if args.check_command_box:
        stats["command_box_reachability"] = _check_command_box(P, rng)

    out = os.path.abspath(args.out or default_out_path(args.robot))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    simulation_app.close(exit_code=code)
    sys.exit(code)
