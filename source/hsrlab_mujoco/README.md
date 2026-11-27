# hsrlab_mujoco

An Isaac-free MuJoCo model of the HSR-B arm, for the second-simulator calibration study. It is
EXPERIMENTAL and not part of HSRLab v0.2.0. The record is internal note mujoco_profile.

    PY=<Isaac env python, which ships MuJoCo 3.8.0>
    PYTHONPATH=source/hsrlab_mujoco $PY -B -m hsrlab_mujoco.build_model        # build + check vs model_record.json
    $PY -B -m pytest -q tests/mujoco

The model is built from the locally generated HSR-B URDF (`source/hsrlab/hsrlab/assets/hsr/generated/`, created by
`scripts/setup_hsr_assets.py`) into `hsrlab_mujoco/generated/`. Toyota's description is CC BY-NC-ND 4.0, so the
generated MJCF is never committed. Only the build script and the sha256 record (`model_record.json`) are.
