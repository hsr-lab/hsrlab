# Visual assets and licences

Class **A**: project-owned and redistributable. No image rendered from Toyota's HSR model is included (the model is
CC BY-NC-ND 4.0 and is never in git). Videos are not in the repository.

## Images in `docs/assets/img/`

Every real-robot frame was checked frame by frame for people, faces, screens with text, badges and lab signage: none
is visible (the source clips were already cropped to the robot). Real-robot images are HSRLab's own footage.

| file | px | bytes | class | source | frame time | content | sha256 |
|---|---|---|---|---|---|---|---|
| `hsrb_real_photo.jpg` | 480×540 | 35 985 | A (real) | project video of the 2026-11-24 supervised learned-Reach session | t = 5.0 s | real HSR-B holding after a learned Reach episode, 2026-11-24 | `56102e5b0e35…` |
| `hsrb_reach_s44_strip.jpg` | 960×270 | 43 660 | A (real) | project video of the 2026-11-24 supervised learned-Reach session | t = 0, 1, 2, 5 s | 4-frame strip of the same episode | `a31a190f8cb0…` |
| `hsrb_reach_s44.gif` | 320×360 | 1 536 184 | A (real) | project video of the 2026-11-24 supervised learned-Reach session | 0–5.6 s, 10 fps, real time | learned Reach policy CR s44 (unmodified), approach and hold | `43f5893818a1…` |
| `hsrb_arm_calibration.png` | 1400×688 | 75 857 | A (chart) | project chart | — | no robot imagery | `33e1291bd649…` |
| `nominal_vs_acceptable.png` | 1400×701 | 69 782 | A (chart) | project chart | — | no robot imagery | `a2518281ef0e…` |

Frames were extracted with ffmpeg; resizing, cropping and GIF encoding used Pillow. Full
videos are not in the repository: video on request (the project website, <https://hsr-lab.github.io/>, hosts a short
clip of the scripted Reach controller on the robot).

**HSR-C.** No photo of the HSR-C is used: none exists among the release-safe evidence.

**Renders.** None. Renders of Toyota's HSR model are not part of this repository.

## Elsewhere

| material | class | where | decision |
|---|---|---|---|
| HSR URDF and xacro (`hsr_description`) | B | fetched into `third_party/` by `scripts/setup_hsr_assets.py` | Clear BSD; never committed |
| HSR meshes (`hsr_meshes`) | B | fetched into `third_party/` | CC BY-NC-ND 4.0; never committed |
| generated URDF / USD / MJCF | B | `.../assets/hsr/generated/`, `source/hsrlab_mujoco/hsrlab_mujoco/generated/` | git-ignored |
| HSR-C description (`hsrc_description`) | B | read from the lab robot | not published by Toyota; never committed |
