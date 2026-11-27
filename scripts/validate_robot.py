# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Phase-1 acceptance gate: does the HSR articulation actually move correctly?

    ./hsrlab.sh -p scripts/validate_robot.py --enable_cameras

Commands every major DOF group in a deterministic scene, measures what the robot
actually did, and asserts against a tolerance. Writes screenshots to
``outputs/validation/`` and a machine-readable record to
``outputs/validation/validation_report.json``. Exits non-zero if any check fails.

The screenshots are not decoration: several classes of error here (a mirrored
gripper frame, a torso that does not follow the arm, a camera pointing into the
robot's own head) produce perfectly plausible numbers and are obvious on sight.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--out", default="outputs/validation", help="Output directory for screenshots and report.")
parser.add_argument("--settle", type=int, default=240, help="Physics steps to wait for a commanded motion to settle.")
parser.add_argument("--no-screenshots", action="store_true", help="Skip rendering (checks still run).")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

# Cameras are needed both for the head-camera check and for the screenshots.
if not args.no_screenshots:
    args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg  # noqa: E402
from isaaclab.markers.config import FRAME_MARKER_CFG  # noqa: E402
from isaaclab.sensors import Camera, CameraCfg, FrameTransformer, FrameTransformerCfg  # noqa: E402
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg  # noqa: E402
from isaaclab.sim import SimulationCfg, SimulationContext  # noqa: E402

from hsrlab.evaluation.robot_validation import CheckLog  # noqa: E402
from hsrlab.robots import hsr as H  # noqa: E402

OUT = os.path.abspath(args.out)
os.makedirs(OUT, exist_ok=True)
DT = 1.0 / 120.0


# ============================================================================
# Scene
# ============================================================================
def build_scene():
    """Deterministic validation scene: ground, light, HSR, one table, one cube."""
    sim = SimulationContext(SimulationCfg(dt=DT, device=args.device))

    cfg = sim_utils.GroundPlaneCfg()
    cfg.func("/World/ground", cfg)
    light = sim_utils.DomeLightCfg(intensity=2500.0, color=(0.9, 0.9, 0.95))
    light.func("/World/light", light)
    key = sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0)
    key.func("/World/key_light", key, orientation=(0.0, 0.0, 0.0, 1.0))

    robot = Articulation(H.hsr_articulation_cfg(prim_path="/World/Robot"))

    # A static table in front of the robot, plus a cube on it. Used by the
    # object-collision check and to give the head camera something to look at.
    table = RigidObject(RigidObjectCfg(
        prim_path="/World/Table",
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 0.8, 0.04),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=20.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.62, 0.47, 0.32)),
        ),
        # Placed at 1.35 m, NOT the more natural 0.75 m. The base checks drive
        # +/-0.75 m in x and y, and the HSR's base is ~0.23 m in radius, so a
        # table at 0.75 m sits squarely in the forward path: the first run of
        # this suite measured 0.29 m of forward travel instead of 0.75 m and
        # 0.031 m of lateral drift, because the robot correctly drove into it.
        # Correct physics, badly designed test.
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.35, 0.0, 0.70), rot=(0.0, 0.0, 0.0, 1.0)),
    ))
    cube = RigidObject(RigidObjectCfg(
        prim_path="/World/Cube",
        spawn=sim_utils.CuboidCfg(
            size=(0.05, 0.05, 0.05),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False),
            mass_props=sim_utils.MassPropertiesCfg(mass=0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.15, 0.10)),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.9, dynamic_friction=0.9),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.30, 0.0, 0.80), rot=(0.0, 0.0, 0.0, 1.0)),
    ))

    # A saturated-red landmark parked straight ahead at head height. It exists
    # purely so the camera checks can assert on rendered CONTENT: the camera's
    # own pose readback is unreliable in this build, so "is it aimed correctly?"
    # has to be answered by looking at the picture.
    landmark = RigidObject(RigidObjectCfg(
        prim_path="/World/Landmark",
        spawn=sim_utils.CuboidCfg(
            size=(0.8, 0.8, 0.8),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.05, 0.05)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(2.4, 0.0, 0.95), rot=(0.0, 0.0, 0.0, 1.0)),
    ))

    # FrameTransformer rather than hand-rolled quaternion math. hand_palm_link
    # and both fingertip frames were absorbed by fixed-joint merging, so their
    # poses must be reconstructed from offsets -- and Isaac Lab 3.0 switched
    # quaternions from WXYZ to XYZW, which makes hand-rolled reconstruction a
    # good way to introduce a silent mirroring bug. Letting the sensor do it
    # removes that whole failure mode.
    # Resolve real prim paths: the importer nests bodies under a "Geometry"
    # scope and mirrors the kinematic tree, so /World/Robot/base_link does not
    # exist -- the body is several levels down. Resolved from the stage rather
    # than hard-coded, so this survives an importer layout change.
    stage = sim.stage
    P = {n: H.resolve_body_prim_path(stage, "/World/Robot", n) for n in (
        "base_link", H.EE_PARENT_BODY, H.LEFT_FINGER_BODY, H.RIGHT_FINGER_BODY,
        H.HEAD_CAMERA_PARENT_BODY,
    )}

    marker = FRAME_MARKER_CFG.copy()
    marker.markers["frame"].scale = (0.06, 0.06, 0.06)
    marker.prim_path = "/Visuals/Frames"
    frames = FrameTransformer(FrameTransformerCfg(
        prim_path=P["base_link"],
        debug_vis=False,
        visualizer_cfg=marker,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path=P[H.EE_PARENT_BODY], name="end_effector",
                offset=OffsetCfg(pos=H.EE_OFFSET_POS, rot=H.EE_OFFSET_ROT),
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path=P[H.LEFT_FINGER_BODY], name="left_fingertip",
                offset=OffsetCfg(pos=H.LEFT_FINGER_TIP_OFFSET),
            ),
            FrameTransformerCfg.FrameCfg(
                prim_path=P[H.RIGHT_FINGER_BODY], name="right_fingertip",
                offset=OffsetCfg(pos=H.RIGHT_FINGER_TIP_OFFSET),
            ),
        ],
    ))

    cams = {}
    if not args.no_screenshots:
        # Head RGB-D, mounted where head_rgbd_sensor_link used to be. The "ros"
        # convention is what the real HSR publishes, so a policy trained on this
        # image sees the same axes as one deployed on hardware.
        cams["head"] = Camera(CameraCfg(
            prim_path=f'{P[H.HEAD_CAMERA_PARENT_BODY]}/hsrlab_head_camera',
            update_period=0.0, height=480, width=640,
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=18.0, focus_distance=400.0, horizontal_aperture=20.955,
                clipping_range=H.HEAD_CAMERA_CLIPPING,
            ),
            offset=CameraCfg.OffsetCfg(pos=H.HEAD_CAMERA_OFFSET_POS, rot=H.HEAD_CAMERA_OFFSET_ROT,
                                       convention=H.HEAD_CAMERA_CONVENTION),
        ))
        # Two fixed observer cameras for the screenshots.
        cams["front"] = Camera(CameraCfg(
            prim_path="/World/obs_front", update_period=0.0, height=720, width=960,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.1, 50.0)),
        ))
        cams["side"] = Camera(CameraCfg(
            prim_path="/World/obs_side", update_period=0.0, height=720, width=960,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.1, 50.0)),
        ))

    sim.reset()
    if cams:
        cams["front"].set_world_poses_from_view(
            torch.tensor([[2.4, -1.8, 1.5]], device=sim.device),
            torch.tensor([[0.0, 0.0, 0.6]], device=sim.device),
        )
        cams["side"].set_world_poses_from_view(
            torch.tensor([[0.05, -2.6, 1.2]], device=sim.device),
            torch.tensor([[0.05, 0.0, 0.7]], device=sim.device),
        )
    return sim, robot, table, cube, landmark, frames, cams


# ============================================================================
# Simulation helpers
# ============================================================================
class Rig:
    """Thin driver around the articulation: command, step, measure."""

    def __init__(self, sim, robot, table, cube, landmark, frames, cams):
        self.sim, self.robot, self.table, self.cube = sim, robot, table, cube
        self.landmark = landmark
        self.frames, self.cams = frames, cams
        self.jidx = {n: i for i, n in enumerate(robot.data.joint_names)}
        self._pos_target = robot.data.default_joint_pos.torch.clone()
        self._vel_target = torch.zeros_like(self._pos_target)

    # -- commanding --------------------------------------------------------
    def set_pos(self, targets: dict[str, float]) -> None:
        for name, value in targets.items():
            self._pos_target[:, self.jidx[name]] = value

    def set_vel(self, targets: dict[str, float]) -> None:
        for name, value in targets.items():
            self._vel_target[:, self.jidx[name]] = value

    def set_arm(self, targets: dict[str, float]) -> None:
        """Command arm joints, keeping the torso's URDF mimic coupling intact.

        On hardware ``torso_lift_joint`` is mechanically tied to
        ``arm_lift_joint`` at half its travel. PhysX drops URDF mimics, so if
        this coupling is not written explicitly the torso -- and the head and
        head camera bolted to it -- simply never moves.
        """
        self.set_pos(targets)
        if H.ARM_LIFT_JOINT in targets:
            self.set_pos({H.TORSO_LIFT_JOINT: H.torso_target(targets[H.ARM_LIFT_JOINT])})

    def stop_base(self) -> None:
        self.set_vel({j: 0.0 for j in H.BASE_JOINTS})

    # -- stepping ----------------------------------------------------------
    def step(self, n: int) -> None:
        for _ in range(n):
            self.robot.set_joint_position_target(self._pos_target)
            self.robot.set_joint_velocity_target(self._vel_target)
            self.robot.write_data_to_sim()
            self.sim.step()
            self.robot.update(DT)
            self.frames.update(DT)
            self.table.update(DT)
            self.cube.update(DT)
            self.landmark.update(DT)

    def settle(self) -> None:
        self.step(args.settle)

    # -- measuring ---------------------------------------------------------
    def q(self, name: str) -> float:
        return float(self.robot.data.joint_pos.torch[0, self.jidx[name]])

    def qd(self, name: str) -> float:
        return float(self.robot.data.joint_vel.torch[0, self.jidx[name]])

    def base_pose(self) -> tuple[float, float, float]:
        """Base pose read straight off the planar joints -- exact, no odometry."""
        return self.q("odom_x_joint"), self.q("odom_y_joint"), self.q("odom_t_joint")

    def frame_pos(self, name: str) -> np.ndarray:
        idx = self.frames.data.target_frame_names.index(name)
        return self.frames.data.target_pos_w.torch[0, idx].cpu().numpy()

    def body_pos(self, name: str) -> np.ndarray:
        i = self.robot.data.body_names.index(name)
        return self.robot.data.body_pos_w.torch[0, i].cpu().numpy()

    def fingertip_span(self) -> float:
        return float(np.linalg.norm(self.frame_pos("left_fingertip") - self.frame_pos("right_fingertip")))

    def home(self) -> None:
        """Hard-reset the articulation to its home state, then settle.

        This writes joint STATE, not just targets. Commanding targets is not
        enough for the base: `odom_x/y/t` are velocity-controlled (stiffness 0),
        so a position target for them is ignored by construction, and zeroing
        their velocity merely stops the robot wherever it happens to be.

        That distinction was not academic. Without the state write, every check
        after the base tests ran with the robot parked ~0.75 m away and yawed
        ~1.33 rad from where the scene was built -- which is why the head camera
        appeared to see nothing at all: it was aimed correctly, at empty floor,
        76 degrees away from the table and the landmark.
        """
        default_pos = self.robot.data.default_joint_pos.torch.clone()
        default_vel = self.robot.data.default_joint_vel.torch.clone()
        self.robot.write_joint_state_to_sim(default_pos, default_vel)
        self._pos_target = default_pos.clone()
        self._vel_target = torch.zeros_like(default_vel)
        self.step(args.settle)

    # -- rendering ---------------------------------------------------------
    def shoot(self, cam_key: str, filename: str) -> str | None:
        """Render one camera to a PNG. Returns the path, or None if disabled."""
        if not self.cams:
            return None
        cam = self.cams[cam_key]
        for _ in range(3):  # let the RTX renderer converge
            self.sim.render()
            cam.update(DT, force_recompute=True)
        rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
        path = os.path.join(OUT, filename)
        _write_png(path, rgb)
        return path


def _write_png(path: str, rgb: np.ndarray) -> None:
    """Write an RGB uint8 array to PNG without adding a dependency."""
    import zlib
    import struct

    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 6))
           + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


# ============================================================================
# Checks
# ============================================================================
def check_base(rig: Rig, log: CheckLog) -> None:
    """Base translation in x and y, and yaw rotation.

    Lateral motion is the one that matters most. HSR's real base is a
    differential drive on a steerable turntable, so a naive port cannot strafe
    at all; the whole point of the injected planar joints is that it can. A
    non-holonomic action term would silently pin vy to zero here.
    """
    SPEED, DRIVE = 0.30, 300  # m/s, steps -> ~0.75 m at 120 Hz

    for axis, joint, sign, label in [
        ("x", "odom_x_joint", +1.0, "forward"),
        ("x", "odom_x_joint", -1.0, "backward"),
        ("y", "odom_y_joint", +1.0, "left"),
        ("y", "odom_y_joint", -1.0, "right"),
    ]:
        rig.home()
        x0, y0, _ = rig.base_pose()
        rig.set_vel({joint: sign * SPEED})
        rig.step(DRIVE)
        rig.stop_base()
        rig.step(60)
        x1, y1, _ = rig.base_pose()

        moved = (x1 - x0) if axis == "x" else (y1 - y0)
        cross = (y1 - y0) if axis == "x" else (x1 - x0)
        expected = sign * SPEED * DRIVE * DT
        # 25% tolerance: the drive ramps up over the first steps and the wheels
        # scrub against the ground, so exact kinematic distance is not expected.
        log.close_to(f"base_{label}", "base", moved, expected, abs(expected) * 0.25, " m")
        log.add(
            f"base_{label}_no_cross_coupling", "base", abs(cross) < 0.02,
            f"orthogonal drift={cross:+.4f} m (tol 0.0200)", {"drift": float(cross)}, 0.02,
        )

    rig.home()
    _, _, t0 = rig.base_pose()
    rig.set_vel({"odom_t_joint": 0.8})
    rig.step(200)
    rig.stop_base()
    rig.step(60)
    _, _, t1 = rig.base_pose()
    log.close_to("base_rotate_yaw", "base", t1 - t0, 0.8 * 200 * DT, 0.8 * 200 * DT * 0.25, " rad")


def check_torso_and_arm(rig: Rig, log: CheckLog) -> None:
    """Arm joints reach their targets, and the torso follows the arm lift."""
    rig.home()

    # Torso coupling. This is the check that would have caught the gap in the
    # predecessor project, where torso_lift_joint was left undriven and
    # described as "cosmetic" -- while actually carrying the head and cameras.
    LIFT = 0.40
    head_z0 = rig.body_pos("head_tilt_link")[2]
    rig.set_arm({"arm_lift_joint": LIFT})
    rig.settle()
    log.close_to("arm_lift_reaches_target", "torso", rig.q("arm_lift_joint"), LIFT, 0.02, " m",
                 note="steady-state droop: this prismatic joint holds the whole arm against gravity")
    log.close_to("torso_follows_arm_lift", "torso", rig.q("torso_lift_joint"),
                 H.torso_target(LIFT), 0.02, " m", note="URDF mimic ratio 0.5")
    head_z1 = rig.body_pos("head_tilt_link")[2]
    log.at_least("head_rises_with_torso", "torso", head_z1 - head_z0, H.torso_target(LIFT) * 0.8,
                 " m", note="head is mounted on the torso column")

    # Each arm/wrist joint individually, at an interior point of its own range.
    rig.home()
    limits = rig.robot.data.joint_pos_limits.torch[0].cpu().numpy()
    for joint in H.ARM_CHAIN_JOINTS:
        rig.home()
        lo, hi = limits[rig.jidx[joint]]
        target = float(lo + 0.6 * (hi - lo))
        rig.set_arm({joint: target})
        rig.settle()
        # 0.03 rad / 0.03 m, not tighter. These are proportional position
        # drives holding a limb against gravity, so a steady-state offset of
        # roughly mg/k is expected and correct -- measured 0.010-0.026 across
        # the chain. Demanding zero error would be demanding an integrator the
        # real robot's controller does not have either.
        log.close_to(f"joint_{joint}", "arm", rig.q(joint), target, 0.03,
                     note=f"range [{lo:.3f}, {hi:.3f}]")


def check_reach(rig: Rig, log: CheckLog) -> None:
    """Measure the end-effector's actual reach envelope by forward kinematics.

    The number matters downstream: HSR-Reach-v0's command sampling box must sit
    inside what the arm can really do, and a guessed workspace is how a task
    ends up with targets the robot physically cannot touch.
    """
    rig.home()
    base = rig.body_pos("base_link")
    ee_home = rig.frame_pos("end_effector")

    # Extend forward and down: arm_flex towards its negative limit swings the
    # upper arm forward, arm_lift raises the shoulder.
    rig.set_arm({"arm_lift_joint": 0.69, "arm_flex_joint": -1.9, "arm_roll_joint": 0.0,
                 "wrist_flex_joint": -1.0, "wrist_roll_joint": 0.0})
    rig.settle()
    ee_out = rig.frame_pos("end_effector")
    horiz = float(np.linalg.norm((ee_out - base)[:2]))
    travel = float(np.linalg.norm(ee_out - ee_home))

    # HSR's published horizontal reach is a little under 0.8 m; the URDF's own
    # link offsets (0.141 + 0.345 + 0.1405) plus the palm-to-fingertip distance
    # put the fingertip at roughly 0.71 m. Anything above 0.45 m proves the
    # chain is articulating rather than folded up.
    log.at_least("ee_horizontal_reach", "reach", horiz, 0.45, " m",
                 note="fingertip distance from base_link axis")
    log.at_least("ee_travel_from_home", "reach", travel, 0.30, " m")
    log.at_least("ee_above_ground", "reach", float(ee_out[2]), 0.15, " m")
    return ee_out


def check_gripper(rig: Rig, log: CheckLog) -> None:
    """Open/close the coupled gripper and measure the fingertip separation."""
    rig.home()
    rig.set_pos(H.GRIPPER_OPEN_TARGETS)
    rig.settle()
    span_open = rig.fingertip_span()
    motor_open = rig.q("hand_motor_joint")

    rig.set_pos(H.GRIPPER_CLOSED_TARGETS)
    rig.settle()
    span_closed = rig.fingertip_span()
    motor_closed = rig.q("hand_motor_joint")

    # Absolute spans are compared against hsr_sim's runtime-FK measurements
    # (~0.141 m open, ~0.087 m closed) with a generous tolerance: the coupled
    # linkage is driven by nine independent soft drives here, not one rigid
    # mechanism, so a couple of centimetres of steady-state droop is expected
    # rather than a defect.
    log.close_to("gripper_span_open", "gripper", span_open, H.GRIPPER_FINGERTIP_SPAN_OPEN, 0.02, " m")
    # Bounded rather than pinned to a single number. Once the fingers reach
    # each other the final separation is decided by pad-on-pad contact, which is
    # sensitive to contact stiffness and settle time in a way the open pose is
    # not. What matters is that the gripper genuinely closes.
    log.add("gripper_closes", "gripper", span_closed < 0.075,
            f"closed span={span_closed:.4f} m (required < 0.0750; reference {H.GRIPPER_FINGERTIP_SPAN_CLOSED:.4f})",
            {"span_closed": float(span_closed)}, 0.075)
    log.at_least("gripper_open_wider_than_closed", "gripper", span_open - span_closed, 0.03, " m",
                 note="the linkage actually opens and closes")
    # The drive joint must move in the commanded direction, which is what tells
    # open from closed apart when the linkage droops.
    log.at_least("gripper_motor_travel", "gripper", motor_open - motor_closed, 1.5, " rad")


def check_head(rig: Rig, log: CheckLog) -> None:
    """Head pan and tilt -- never actuated at all in the predecessor project."""
    for joint, target, name in [
        ("head_pan_joint", 1.0, "head_pan_left"),
        ("head_pan_joint", -1.0, "head_pan_right"),
        ("head_tilt_joint", -1.0, "head_tilt_down"),
        ("head_tilt_joint", 0.4, "head_tilt_up"),
    ]:
        rig.home()
        rig.set_pos({joint: target})
        rig.settle()
        log.close_to(name, "head", rig.q(joint), target, 0.05, " rad")

    # Panning must actually swing the head, not just spin a massless frame.
    rig.home()
    p0 = rig.body_pos("head_tilt_link")
    rig.set_pos({"head_pan_joint": 1.2})
    rig.settle()
    p1 = rig.body_pos("head_tilt_link")
    log.at_least("head_pan_moves_head_body", "head", float(np.linalg.norm(p1 - p0)), 0.02, " m")


def check_camera(rig: Rig, log: CheckLog) -> None:
    """The head RGB-D camera renders a real, varied image of the scene."""
    if not rig.cams:
        log.add("head_camera_render", "sensor", False, "skipped (--no-screenshots)")
        return

    # Aim the head down at the table so there is something in frame.
    rig.home()
    rig.set_pos({"head_tilt_joint": -0.35})
    rig.settle()
    cam = rig.cams["head"]
    for _ in range(4):
        rig.sim.render()
        cam.update(DT, force_recompute=True)

    rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
    depth = cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()

    log.add("head_camera_shape", "sensor", rgb.shape == (480, 640, 3),
            f"rgb shape={rgb.shape} expected=(480, 640, 3)")

    # Where is it actually looking? Asserted from RENDERED CONTENT, not from
    # cam.data.quat_w_world -- that readback is stale in this build and reports
    # the spawn pose forever. A landmark of known colour is parked ahead of the
    # robot at head height; it must be visible and roughly centred with the head
    # level, and must leave frame when the head turns away. That is the property
    # active perception actually depends on.
    def landmark_stats():
        for _ in range(4):
            rig.sim.render()
            cam.update(DT, force_recompute=True)
        f = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(float)
        mask = (f[..., 0] > 150) & ((f[..., 0] - f[..., 1]) > 40) & ((f[..., 0] - f[..., 2]) > 40)
        if not mask.any():
            return 0.0, float("nan"), float("nan")
        idx = np.argwhere(mask)
        return float(mask.mean()), float(idx[:, 0].mean()) / f.shape[0], float(idx[:, 1].mean()) / f.shape[1]

    rig.home()
    rig.settle()
    frac_level, row_level, col_level = landmark_stats()
    log.at_least("head_camera_sees_landmark", "sensor", frac_level, 0.02,
                 note="red landmark 2.4 m ahead at head height must be in frame with the head level")
    log.close_to("head_camera_landmark_centred", "sensor", col_level, 0.5, 0.2,
                 note="landmark horizontal position in the image (0=left, 1=right)")

    rig.set_pos({"head_tilt_joint": -1.0})
    rig.settle()
    frac_down, _, _ = landmark_stats()
    log.add("head_camera_tracks_tilt", "sensor", frac_down < frac_level * 0.25,
            f"landmark fraction {frac_level:.3f} level -> {frac_down:.3f} tilted down 1.0 rad",
            {"level": frac_level, "tilted": frac_down})

    rig.home()
    rig.set_pos({"head_pan_joint": 1.2})
    rig.settle()
    frac_pan, _, _ = landmark_stats()
    log.add("head_camera_tracks_pan", "sensor", frac_pan < frac_level * 0.25,
            f"landmark fraction {frac_level:.3f} centred -> {frac_pan:.3f} panned 1.2 rad",
            {"centred": frac_level, "panned": frac_pan})

    rig.home()
    rig.set_pos({"head_tilt_joint": -0.35})
    rig.settle()
    for _ in range(4):
        rig.sim.render()
        cam.update(DT, force_recompute=True)
    rgb = cam.data.output["rgb"][0, ..., :3].detach().cpu().numpy().astype(np.uint8)
    depth = cam.data.output["distance_to_image_plane"][0].detach().cpu().numpy()

    log.at_least("head_camera_not_blank", "sensor", float(rgb.std()), 5.0,
                 note="per-pixel std of the RGB image")
    finite = depth[np.isfinite(depth)]
    valid = finite[(finite > 0.05) & (finite < 20.0)]
    log.at_least("head_camera_depth_valid_fraction", "sensor",
                 float(valid.size) / float(depth.size), 0.30,
                 note="fraction of depth pixels within the clipping range")


def check_object_collision(rig: Rig, log: CheckLog) -> None:
    """The cube rests on the table instead of falling through it.

    Also an indirect check that the table's collider and the physics scene are
    configured at all -- if collision were broken, the cube would tunnel.
    """
    rig.home()
    rig.step(300)
    pos = rig.cube.data.root_pos_w.torch[0].cpu().numpy()
    vel = float(torch.linalg.norm(rig.cube.data.root_lin_vel_w.torch[0]))
    table_top = 0.70 + 0.02
    log.close_to("cube_rests_on_table", "collision", float(pos[2]), table_top + 0.025, 0.02, " m")
    log.add("cube_at_rest", "collision", vel < 0.05,
            f"|v|={vel:.4f} m/s (tol 0.0500)", {"speed": vel}, 0.05)


def check_torso_collider(rig: Rig, log: CheckLog) -> None:
    """The torso column has a collision mesh at all.

    Upstream declares it as ``torso_v0/torso.std`` -- a typo for ``.stl`` for a
    file that does not exist -- so an unpatched import silently produces a torso
    with no collider. Verified against the USD stage rather than the URDF,
    because the URDF is not what physics sees.
    """
    from pxr import Usd, UsdPhysics

    stage = rig.sim.stage
    torso_path = H.resolve_body_prim_path(stage, "/World/Robot", "torso_lift_link")
    torso = stage.GetPrimAtPath(torso_path)

    # Usd.TraverseInstanceProxies() is required, not optional. The asset is
    # converted with make_instanceable=True so that N environments share one
    # copy of the meshes, which puts every collider inside an instance master.
    # A default PrimRange walks straight past them and reports zero colliders on
    # a robot that is fully collided -- a false negative that looks exactly like
    # a genuinely missing collider.
    def count_colliders(root) -> int:
        return sum(1 for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
                   if p.HasAPI(UsdPhysics.CollisionAPI))

    log.at_least("torso_has_collider", "collision", float(count_colliders(torso)), 1.0,
                 note="colliders under torso_lift_link; 0 means the upstream torso.std typo is unpatched")

    # The whole robot, as a regression guard on the asset pipeline: the URDF
    # declares 21 collision elements (16 mesh + 5 primitive).
    total = count_colliders(stage.GetPrimAtPath("/World/Robot"))
    log.close_to("robot_collider_count", "collision", float(total), 21.0, 0.0,
                 note="16 mesh + 5 primitive collisions declared in the URDF")


def check_self_collision(rig: Rig, log: CheckLog) -> None:
    """Folding the arm inward stays stable and does not explode the solver.

    Self-collision is disabled in HSR_CFG (see the comment there), so the
    meaningful assertion is not "the arm is blocked" but "commanding a
    self-intersecting pose does not destabilise the articulation" -- which is
    exactly the failure mode hsr_sim hit when its solver iteration counts were
    too low: joint values reaching 1e7-1e13 within ~130 steps.
    """
    rig.home()
    rig.set_arm({"arm_lift_joint": 0.0, "arm_flex_joint": -2.5, "arm_roll_joint": 0.0,
                 "wrist_flex_joint": 1.2, "wrist_roll_joint": 0.0})
    rig.settle()
    q = rig.robot.data.joint_pos.torch[0].cpu().numpy()
    qd = rig.robot.data.joint_vel.torch[0].cpu().numpy()
    log.add("self_collision_pose_finite", "stability", bool(np.all(np.isfinite(q))),
            f"max|q|={float(np.abs(q).max()):.4f}", {"max_abs_q": float(np.abs(q).max())})
    log.at_least("self_collision_pose_bounded", "stability", 1.0e3 - float(np.abs(q).max()), 0.0,
                 note="no runaway joint values")
    log.add("self_collision_settles", "stability", float(np.abs(qd).max()) < 1.0,
            f"max|qd|={float(np.abs(qd).max()):.4f} rad/s (tol 1.0000)",
            {"max_abs_qd": float(np.abs(qd).max())}, 1.0)


# ============================================================================
# Screenshots
# ============================================================================
def take_screenshots(rig: Rig, log: CheckLog) -> list[str]:
    """Render the visual evidence set. Each pose is set up, then photographed."""
    if not rig.cams:
        return []
    shots: list[str] = []

    rig.home()
    shots += [p for p in (rig.shoot("front", "01_hsr_front.png"),
                          rig.shoot("side", "02_hsr_side.png")) if p]

    rig.set_arm({"arm_lift_joint": 0.69, "arm_flex_joint": -1.9, "wrist_flex_joint": -1.0})
    rig.settle()
    shots += [p for p in (rig.shoot("front", "03_hsr_arm_extended.png"),
                          rig.shoot("side", "04_hsr_arm_extended_side.png")) if p]

    # Gripper open vs closed, arm posed over the table.
    rig.home()
    rig.set_arm({"arm_lift_joint": 0.35, "arm_flex_joint": -1.2, "wrist_flex_joint": -0.7})
    rig.set_pos(H.GRIPPER_OPEN_TARGETS)
    rig.settle()
    shots += [p for p in (rig.shoot("side", "05_hsr_gripper_open.png"),) if p]
    rig.set_pos(H.GRIPPER_CLOSED_TARGETS)
    rig.settle()
    shots += [p for p in (rig.shoot("side", "06_hsr_gripper_closed.png"),) if p]

    # What the robot itself sees, looking down at the table.
    rig.home()
    rig.set_pos({"head_tilt_joint": -0.35})
    rig.settle()
    shots += [p for p in (rig.shoot("head", "07_hsr_head_camera_view.png"),) if p]

    # Head panned, to show pan actually swings the camera.
    rig.set_pos({"head_pan_joint": 1.0})
    rig.settle()
    shots += [p for p in (rig.shoot("head", "08_hsr_head_camera_panned.png"),) if p]

    # Base driven diagonally: proof of holonomic motion in one image.
    rig.home()
    rig.set_vel({"odom_x_joint": 0.3, "odom_y_joint": -0.3, "odom_t_joint": 0.4})
    rig.step(300)
    rig.stop_base()
    rig.step(60)
    shots += [p for p in (rig.shoot("front", "09_hsr_navigation_test.png"),) if p]

    for p in shots:
        size = os.path.getsize(p)
        log.add(f"screenshot_{os.path.basename(p)}", "render", size > 5000,
                f"{size/1024:.1f} KiB", {"bytes": float(size)})
    return shots


# ============================================================================
# Main
# ============================================================================
def main() -> int:
    log = CheckLog()
    sim, robot, table, cube, landmark, frames, cams = build_scene()
    rig = Rig(sim, robot, table, cube, landmark, frames, cams)

    print(f"\nHSR validation -- {len(robot.data.joint_names)} DOFs, "
          f"{len(robot.data.body_names)} bodies, device={sim.device}\n")

    check_torso_collider(rig, log)
    check_base(rig, log)
    check_torso_and_arm(rig, log)
    check_reach(rig, log)
    check_gripper(rig, log)
    check_head(rig, log)
    check_camera(rig, log)
    check_object_collision(rig, log)
    check_self_collision(rig, log)
    shots = take_screenshots(rig, log)

    print(log.summary())
    if shots:
        print(f"\nscreenshots ({len(shots)}):")
        for p in shots:
            print(f"  {p}")

    report = log.to_dict()
    report["screenshots"] = shots
    report["num_dofs"] = len(robot.data.joint_names)
    report["num_bodies"] = len(robot.data.body_names)
    out = os.path.join(OUT, "validation_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nreport -> {out}")
    return 0 if not log.failed else 1


if __name__ == "__main__":
    # Isaac Sim runs with /app/fastShutdown enabled, which os._exit()s the
    # process during teardown -- BEFORE sys.exit(code) would take effect. An
    # uncaught exception here therefore exits 0 and looks like a pass. Passing
    # exit_code through close() is the supported way to preserve it.
    try:
        code = main()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    simulation_app.close(exit_code=code)
    sys.exit(code)
