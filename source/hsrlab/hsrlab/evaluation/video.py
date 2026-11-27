# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Frame-exact video capture for any HSRLab script, not only policy playback.

The capture rules are the ones scripts/record_video.py established and measured
(0 repeated frames against 47-69 per clip from ``play.py --video``): sync physics
to Fabric, pump Kit with simulation playback disabled, and re-pump while the
annotator still returns the previous frame although the scene moved.

This module owns its own render product and camera placement, so a script with
many parallel environments can film any one of them. Requires the app to have
been launched with cameras enabled.
"""

from __future__ import annotations

import collections
import os
import subprocess

import numpy as np


def _ffmpeg() -> str:
    """System ffmpeg, else the binary bundled with imageio-ffmpeg (present in the Isaac Lab venv)."""
    import shutil

    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class FadingWriter:
    """Stream RGB frames to ffmpeg, fading through black across episode resets."""

    def __init__(self, path: str, width: int, height: int, fps: int, fade: int = 15, crf: int = 20):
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
        self._held.append(frame)
        while len(self._held) > self._fade:
            self._write(self._held.popleft())

    def episode_boundary(self) -> None:
        n = len(self._held)
        for j, frame in enumerate(self._held):
            self._write((frame.astype(np.float32) * (1.0 - (j + 1) / max(n, 1))).astype(np.uint8))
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


class KitFrameGrabber:
    """A perspective render product with stale-frame protection."""

    def __init__(self, sim, eye, lookat, width: int = 1280, height: int = 720,
                 camera: str = "/OmniverseKit_Persp", extra_updates: int = 2, max_retries: int = 6):
        import omni.replicator.core as rep
        from isaacsim.core.rendering_manager import ViewportManager

        self.sim, self.w, self.h = sim, width, height
        self.extra_updates, self.max_retries = extra_updates, max_retries
        ViewportManager.set_camera_view(camera, eye=[float(x) for x in eye], target=[float(x) for x in lookat])
        self._rp = rep.create.render_product(camera, (width, height))
        self._annot = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        self._annot.attach([self._rp])
        self._prev: np.ndarray | None = None
        self.stale_frames = 0
        self.retries = 0

    def pump(self, n: int) -> None:
        import omni.kit.app

        self.sim.vis_marker_registry.dispatch_callbacks()
        self.sim.physics_manager.forward()
        self.sim.set_setting("/app/player/playSimulations", False)
        app = omni.kit.app.get_app()
        for _ in range(n):
            app.update()
        self.sim.set_setting("/app/player/playSimulations", True)

    def _read(self) -> np.ndarray | None:
        data = self._annot.get_data()
        if isinstance(data, dict):
            data = data.get("data")
        data = np.asarray(data, dtype=np.uint8)
        if data.size == 0:
            return None
        return data.reshape(self.h, self.w, -1)[:, :, :3].copy()

    def warmup(self) -> None:
        for _ in range(600):
            self.pump(1)
            f = self._read()
            if f is not None and f.mean() > 5.0:
                break
        self.pump(30)
        self._prev = self._read()

    def grab(self, moved: bool = True) -> np.ndarray:
        self.pump(self.extra_updates)
        frame = self._read()
        tries = 0
        while moved and frame is not None and self._prev is not None and np.array_equal(frame, self._prev) \
                and tries < self.max_retries:
            self.pump(1)
            frame = self._read()
            tries += 1
        self.retries += tries
        if moved and self._prev is not None and frame is not None and np.array_equal(frame, self._prev):
            self.stale_frames += 1
        if frame is None:
            frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        self._prev = frame
        return frame
