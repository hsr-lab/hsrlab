# Install HSRLab

Three levels, each a superset of the previous one. Versions that were actually used are in the
[README](../../README.md#version-compatibility); anything else is UNVERIFIED.

## 1. Minimal: no simulator

Enough for `bin/hsrlab list`, `bin/hsrlab validate-result`, every `--dry-run`, and the pure-Python tests.

```bash
git clone https://github.com/hsr-lab/hsrlab.git HSRLab && cd HSRLab
python3 -m pip install pyyaml pytest
bin/hsrlab list
python3 -m pytest -q tests/test_public_registry.py tests/test_cli.py
```

`bin/hsrlab` runs under plain `python3` when PyYAML is importable; otherwise it falls back to the Isaac Lab Python
through `./hsrlab.sh`.

## 2. Isaac Lab backend (training, evaluation, rendering)

1. Install **Isaac Sim 6.0** and **Isaac Lab 3.0.0-beta2** with NVIDIA's own instructions. HSRLab was run with
   Isaac Lab's virtual environment (`env_isaaclab/`), PyTorch 2.10 and rsl-rl-lib 5.0.1.
2. Point HSRLab at the Isaac Lab checkout that **owns the virtual environment** (the directory that contains
   `env_isaaclab/`):

   ```bash
   export ISAACLAB_PATH=/path/to/IsaacLab
   ./hsrlab.sh -p -m pip install -e source/hsrlab     # optional: hsrlab.sh already sets PYTHONPATH
   ```

   `./hsrlab.sh -p <script>` runs a script with that Python. It also preloads `libgomp`, which aarch64 hosts need.
   On a headless or batch machine also set `OMNI_KIT_ACCEPT_EULA=yes`, otherwise Isaac Sim waits for an interactive
   EULA prompt.
3. Fetch and convert the Toyota assets (next section), then check the robot:

   ```bash
   ./hsrlab.sh -p scripts/validate_robot.py          # robot assertions + screenshots under outputs/validation/
   bin/hsrlab audit --robot benchmark                # audit the standard-track robot profile
   ```

## 3. Toyota HSR assets

HSRLab never contains, hosts or links a copy of Toyota's robot model. The setup script fetches the **public**
upstream repositories of Toyota Research Institute into a git-ignored `third_party/`, patches the URDF and converts it
to USD on your machine:

```bash
./hsrlab.sh -p scripts/setup_hsr_assets.py
```

| upstream | licence | what HSRLab does with it |
|---|---|---|
| `ToyotaResearchInstitute/hsr_description` | Clear BSD, © 2017 Toyota Motor Corporation | patched locally (`hsrlab.assets.urdf_patch`) |
| `ToyotaResearchInstitute/hsr_meshes` | CC BY-NC-ND 4.0 | converted locally to USD; never redistributed |

Read [`docs/assets_and_licenses.md`](../assets_and_licenses.md) before sharing anything generated from the meshes
(renders, USD, videos). Commercial use needs Toyota's permission.

**HSR-C.** `hsrc_description` is not published. HSR-C environments need the description file from your own HSR-C
(see [`docs/robots/hsr_c.md`](../robots/hsr_c.md)).

## 4. MuJoCo backend (experimental)

The MuJoCo HSR-B arm model is built from the URDF generated in step 3. It was run with MuJoCo 3.8.0 from the Isaac
Lab Python; it imports no Isaac module.

```bash
PY=$ISAACLAB_PATH/env_isaaclab/bin/python
PYTHONPATH=source/hsrlab_mujoco $PY -B -m hsrlab_mujoco.build_model   # builds and checks against model_record.json
$PY -B -m pytest -q tests/mujoco
```

The generated MJCF stays in `source/hsrlab_mujoco/hsrlab_mujoco/generated/` (git-ignored, derived from Toyota's
model). See [`docs/backends/mujoco.md`](../backends/mujoco.md).

## Docker

No Docker image or Dockerfile is provided in this release.
