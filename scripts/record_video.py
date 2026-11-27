# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Record a smooth, frame-exact video of a trained HSRLab policy.

    ./hsrlab.sh -p scripts/record_video.py --headless \
        --task HSR-Reach-Demo-v0 \
        --checkpoint logs/rsl_rl/hsr_reach/<run>/model_150.pt \
        --steps 1440 --out videos/reach.mp4

Why not ``play.py --video``: Isaac Lab's recorder reads the Replicator RGB
annotator right after a single ``app.update()``. The annotator is asynchronous,
so on some steps it still holds the previous frame. The saved video then
repeats a frame and jumps two -- measured on the recordings made that way, the
per-frame difference alternates 0.05 / 0.80 / 0.04 / 1.44 through whole
stretches, which reads as judder at 60 fps. It also pumps that update with
``/app/player/playSimulations`` left on.

This script owns the capture instead. After every environment step it syncs
physics to Fabric, pumps the Kit loop with simulation playback disabled, and
re-pumps until the annotator returns a frame that differs from the last one
whenever the scene actually moved. Any frame still stale after the retry budget
is counted and reported, so "smooth" is a measured property of the output, not
an assumption.

Episode resets are joined by a short fade through black rather than a hard cut,
because a reset teleports the robot and reads as a glitch.

Alongside the video it writes ``<out>.json`` with per-step measurements (end
effector error for Reach; object height and grasp geometry for Grasp) and the
capture statistics. A video is illustrative, not an evaluation: it uses one
environment, so it samples a different episode set from the pinned protocol in
an internal record.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--task", default="HSR-Reach-Demo-v0", help="Environment to render.")
parser.add_argument(
    "--agent_task", default=None,
    help="Task whose rsl_rl agent config builds the runner. Defaults to --task. Needed "
         "for checkpoints from a diagnostic config whose network differs from the "
         "shipped one (e.g. HSR-Reach-CriticObsNorm-v0).",
)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--steps", type=int, default=1440, help="Environment steps to record (60 per second).")
parser.add_argument("--seed", type=int, default=7)
parser.add_argument("--out", required=True, help="Output .mp4 path.")
parser.add_argument(
    "--goal_resample_s", type=float, default=None,
    help="Reach only: resample the goal every N seconds inside an episode, as training "
         "does (4 s), instead of the Play config's one goal per episode.",
)
parser.add_argument("--episode_length_s", type=float, default=None)
parser.add_argument("--eye", type=float, nargs=3, default=None, help="Override the task's camera position.")
parser.add_argument("--lookat", type=float, nargs=3, default=None, help="Override the task's camera target.")
parser.add_argument("--extra_updates", type=int, default=2, help="Kit updates pumped before every capture.")
parser.add_argument("--max_retries", type=int, default=6, help="Further updates allowed for a stale frame.")
parser.add_argument("--fade_frames", type=int, default=15)
parser.add_argument(
    "--stochastic_gripper", action="store_true",
    help="Discrete-gripper policies: SAMPLE the open/close decision (arm stays deterministic), as in training and "
         "as scripts/evaluate.py --stochastic_gripper does. One-way release makes a sampled open final, and these "
         "policies score about twice as high this way (0.35 vs 0.16), so a deterministic video misrepresents them.",
)
parser.add_argument("--crf", type=int, default=18)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.video = True
args.enable_cameras = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

from importlib.metadata import version  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import omni.kit.app  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg  # noqa: E402

import hsrlab  # noqa: E402, F401  -- registers the tasks
from hsrlab.evaluation.video import _ffmpeg  # noqa: E402


class FadingWriter:
    """Stream RGB frames to ffmpeg, fading through black across episode resets."""

    def __init__(self, path: str, width: int, height: int, fps: int, fade: int, crf: int):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self._proc = subprocess.Popen(
            [_ffmpeg(), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
             "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
            stdin=subprocess.PIPE,
        )
        self._fade = fade
        self._held: collections.deque[np.ndarray] = collections.deque()
        self._fade_in_left = 0
        self.frames = 0

    def add(self, frame: np.ndarray) -> None:
        if self._fade_in_left > 0:
            k = self._fade - self._fade_in_left + 1
            frame = (frame.astype(np.float32) * (k / self._fade)).astype(np.uint8)
            self._fade_in_left -= 1
        # Hold the last `fade` frames back so they can still be faded out if the
        # episode turns out to have ended.
        self._held.append(frame)
        while len(self._held) > self._fade:
            self._write(self._held.popleft())

    def episode_boundary(self) -> None:
        n = len(self._held)
        for j, frame in enumerate(self._held):
            self._write((frame.astype(np.float32) * (1.0 - (j + 1) / n)).astype(np.uint8))
        self._held.clear()
        self._fade_in_left = self._fade

    def close(self) -> int:
        while self._held:
            self._write(self._held.popleft())
        assert self._proc.stdin is not None
        self._proc.stdin.close()
        return self._proc.wait()

    def _write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frames += 1


def pump(sim, n: int) -> None:
    """Advance the Kit render loop n times without letting it step physics.

    Debug markers (the Reach goal region and the scored palm point) are dispatched
    here explicitly. Isaac Lab 3.0 only dispatches marker callbacks from inside a
    marker-capable visualizer's step, and a headless render has no visualizer, so
    without this the goal is simply absent from the video.
    """
    sim.vis_marker_registry.dispatch_callbacks()
    sim.physics_manager.forward()
    sim.set_setting("/app/player/playSimulations", False)
    app = omni.kit.app.get_app()
    for _ in range(n):
        app.update()
    sim.set_setting("/app/player/playSimulations", True)


def main() -> int:
    if not os.path.isfile(args.checkpoint):
        print(f"No checkpoint at {args.checkpoint}", file=sys.stderr)
        return 1
    is_reach = "Reach" in args.task

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    env_cfg.seed = args.seed
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.curriculum = None
    if args.episode_length_s is not None:
        env_cfg.episode_length_s = args.episode_length_s
    if args.eye is not None:
        env_cfg.viewer.eye = tuple(args.eye)
    if args.lookat is not None:
        env_cfg.viewer.lookat = tuple(args.lookat)
    if is_reach and args.goal_resample_s is not None:
        env_cfg.commands.ee_pose.resampling_time_range = (args.goal_resample_s, args.goal_resample_s)

    agent_cfg = load_cfg_from_registry(args.agent_task or args.task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))

    env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
    base = env.unwrapped
    sim = base.sim
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=args.device)
    if args.stochastic_gripper and not hasattr(getattr(policy, "distribution", None), "_logit"):
        raise SystemExit("--stochastic_gripper needs a discrete-gripper (GaussianBernoulli) policy.")

    recorder = base.video_recorder
    if recorder is None:
        raise RuntimeError("Environment has no video recorder; render_mode='rgb_array' did not take.")
    w, h = recorder.cfg.window_width, recorder.cfg.window_height
    fps = round(1.0 / base.step_dt)

    base.render()  # creates the render product and attaches the annotator
    capture = recorder._capture
    annotator = capture._rgb_annotator

    def grab() -> np.ndarray | None:
        data = annotator.get_data()
        if isinstance(data, dict):
            data = data.get("data")
        data = np.asarray(data, dtype=np.uint8)
        if data.size == 0:
            return None
        return data.reshape(h, w, -1)[:, :, :3].copy()

    # Warm up until the renderer returns a non-blank frame of the loaded scene.
    frame = None
    for _ in range(600):
        pump(sim, 1)
        frame = grab()
        if frame is not None and frame.mean() > 5.0:
            break
    pump(sim, 30)  # let temporal anti-aliasing settle before the first kept frame
    frame = grab()
    if frame is None:
        raise RuntimeError("Renderer never produced a frame.")

    robot = base.scene["robot"]

    def state_signature() -> torch.Tensor:
        parts = [robot.data.joint_pos.torch[0]]
        if "object" in base.scene.keys():
            parts.append(base.scene["object"].data.root_pos_w.torch[0])
        return torch.cat(parts).clone()

    writer = FadingWriter(args.out, w, h, fps, args.fade_frames, args.crf)
    writer.add(frame)
    prev_frame, prev_state = frame, state_signature()
    retries_total, stale_moving, episodes = 0, 0, 0
    log: dict[str, list] = collections.defaultdict(list)

    obs = env.get_observations()
    with torch.inference_mode():
        for step in range(args.steps):
            actions = policy(obs)
            if args.stochastic_gripper:
                policy(obs, stochastic_output=True)  # updates the distribution; sample discarded
                actions = actions.clone()
                actions[:, -1] = torch.bernoulli(torch.sigmoid(policy.distribution._logit)) * 2.0 - 1.0
            obs, _, dones, _ = env.step(actions)
            done = bool(dones[0])
            log["action"].append([round(float(a), 4) for a in actions[0]])

            pump(sim, args.extra_updates)
            frame = grab()
            state = state_signature()
            moved = bool(torch.max(torch.abs(state - prev_state)) > 1e-5)
            tries = 0
            while moved and np.array_equal(frame, prev_frame) and tries < args.max_retries:
                pump(sim, 1)
                frame = grab()
                tries += 1
            retries_total += tries
            if moved and np.array_equal(frame, prev_frame):
                stale_moving += 1

            if done:
                writer.episode_boundary()
                episodes += 1
                log["episode_end_step"].append(step)
            writer.add(frame)
            prev_frame, prev_state = frame, state

            _log_measurements(base, is_reach, log)

    rc = writer.close()
    env.close()

    stats = {
        "task": args.task,
        "agent_task": args.agent_task or args.task,
        "checkpoint": os.path.abspath(args.checkpoint),
        "seed": args.seed,
        "steps": args.steps,
        "fps": fps,
        "frames_written": writer.frames,
        "episodes_completed": episodes,
        "goal_resample_s": args.goal_resample_s,
        "gripper_decision": "sampled" if args.stochastic_gripper else "deterministic",
        "episode_length_s": env_cfg.episode_length_s,
        "capture": {
            "extra_updates": args.extra_updates,
            "retries_total": retries_total,
            "stale_frames_while_moving": stale_moving,
        },
        "log": dict(log),
    }
    with open(os.path.splitext(args.out)[0] + ".json", "w") as f:
        json.dump(stats, f)
    print(f"\n[record_video] {writer.frames} frames @ {fps} fps -> {args.out}")
    print(f"[record_video] episodes completed: {episodes}; retries: {retries_total}; "
          f"stale frames while moving: {stale_moving}")
    return rc


def _log_measurements(env, is_reach: bool, log: dict[str, list]) -> None:
    if is_reach:
        # Same geometry as ReachEpisodeCollector: the end-effector frame, not the
        # command manager's wrist_roll_link error.
        from isaaclab.utils.math import combine_frame_transforms

        robot, ee = env.scene["robot"], env.scene["ee_frame"]
        cmd = env.command_manager.get_command("ee_pose")
        des, _ = combine_frame_transforms(
            robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, cmd[:, :3], cmd[:, 3:7]
        )
        palm = ee.data.target_pos_w.torch[..., 0, :]
        err = torch.norm(des - palm, dim=1)
        log["ee_error_m"].append(round(float(err[0]), 5))
        log["goal_b"].append([round(float(x), 4) for x in cmd[0, :3]])
        # Diagnostics: where the other candidate "end effector" points are.
        from hsrlab.mdp.rewards import _pad_positions
        from hsrlab.robots import hsr as H

        wrist = robot.data.body_link_pose_w.torch[:, robot.data.body_names.index(H.EE_PARENT_BODY), :3]
        left, right = _pad_positions(env, None)
        pads = 0.5 * (left + right)
        r = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
        log["goal_w"].append(r(des[0]))
        log["palm_w"].append(r(palm[0]))
        log["wrist_w"].append(r(wrist[0]))
        log["pad_mid_w"].append(r(pads[0]))
        joint_ids = [robot.data.joint_names.index(n) for n in H.ARM_CHAIN_JOINTS]
        log["arm_joint_pos"].append(r(robot.data.joint_pos.torch[0, joint_ids]))
        from isaaclab.utils.math import quat_error_magnitude
        _, des_quat = combine_frame_transforms(
            robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, cmd[:, :3], cmd[:, 3:7]
        )
        log["palm_goal_angle_rad"].append(round(float(quat_error_magnitude(ee.data.target_quat_w.torch[:, 0, :], des_quat)[0]), 3))
    elif "object" not in env.scene.keys():
        # Navigation: base pose from the odom joints.
        from hsrlab.robots import hsr as H

        robot = env.scene["robot"]
        ids = [robot.data.joint_names.index(n) for n in H.BASE_JOINTS]
        log["base_pose"].append([round(float(x), 4) for x in robot.data.joint_pos.torch[0, ids]])
    else:
        from hsrlab.mdp.rewards import _pad_positions

        obj = env.scene["object"].data.root_pos_w.torch
        left, right = _pad_positions(env, None)
        log["object_height_m"].append(round(float(obj[0, 2]), 4))
        log["pad_to_object_m"].append(round(float(torch.norm(obj - 0.5 * (left + right), dim=1)[0]), 4))
        log["pad_span_m"].append(round(float(torch.norm(left - right, dim=1)[0]), 4))
        if hasattr(env.cfg, "pickplace_criteria"):
            # The task's own stage flags, so the video can be labelled with what the success detector saw.
            from hsrlab.mdp.pickplace import tracker

            t = tracker(env)
            log["pp_dxy_m"].append(round(float(t.dxy[0]), 4))
            log["pp_obj_z_minus_rest_m"].append(round(float(t.obj_z[0] - t.c.rest_z), 4))
            log["pp_stages"].append([int(bool(getattr(t, n)[0])) for n in
                                     ("secure_now", "transported", "in_target", "released_in_target", "success")])


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        import traceback
        traceback.print_exc()
        code = 1
    simulation_app.close(exit_code=code)
    sys.exit(code)
