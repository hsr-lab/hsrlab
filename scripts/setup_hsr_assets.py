# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Fetch, patch and convert the Toyota HSR asset. Run this once before anything else.

    isaaclab.sh -p scripts/setup_hsr_assets.py [--force]

Three stages, each independently re-runnable:

1. **Fetch** ``hsr_description`` (Clear BSD) and ``hsr_meshes`` (CC BY-NC-ND
   4.0) into a gitignored ``third_party/``. Nothing is redistributed.
2. **Patch** the URDF -- see :mod:`hsrlab.assets.urdf_patch` for what and why.
3. **Convert** to USD via Isaac Lab's stock ``UrdfConverter``.

Stage 1 and 2 need no Isaac Sim; stage 3 does, which is why the whole script
runs under ``AppLauncher``.
"""

from __future__ import annotations

import argparse
import os
import sys

# Make the extension importable when running from a source checkout without
# `pip install -e`, so that a fresh clone can bootstrap itself.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "source", "hsrlab"))

from isaaclab.app import AppLauncher  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--force", action="store_true", help="Re-clone, re-patch and re-convert from scratch.")
parser.add_argument("--force-convert", action="store_true", help="Re-run only the USD conversion.")
parser.add_argument(
    "--no-merge-fixed-joints",
    action="store_true",
    help="Keep every fixed-joint frame as its own rigid body. Slower and reintroduces the "
         "missing-inertia warnings; useful only for debugging frame placement.",
)
parser.add_argument("--keep-fake-base-mass", action="store_true",
                    help="Keep base_link at the upstream 50 kg Gazebo hack instead of the real 11.018 kg.")
parser.add_argument(
    "--robot", default="hsrb4s", choices=("hsrb4s", "hsrc1s"),
    help="Which robot to build. hsrb4s (HSR-B 4S) is the default and is what every published "
         "HSRLab result used; its asset and its path are unchanged by the existence of this flag. "
         "hsrc1s (HSR-C) is the lab's actual deployment target (the lab hardware record, N22) and "
         "builds into its own subdirectory, so it cannot disturb hsrb4s -- see "
         "hsr_usd.generated_dir_for() for why that isolation is load-bearing.",
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# --- everything below runs with Kit up ---------------------------------------
from hsrlab.assets import vendor  # noqa: E402
from hsrlab.assets.hsr_usd import (  # noqa: E402
    PATCHED_URDF_NAME,
    convert_hsr_urdf_to_usd,
    generated_dir_for,
    usd_filename,
)
from hsrlab.assets.urdf_patch import patch_urdf  # noqa: E402


def main() -> int:
    robot = args.robot
    print(f"\n=== [1/3] locating upstream assets for {robot} ===")
    # For hsrb4s this clones; for hsrc1s it only verifies the local drop, because HSR-C is not
    # published upstream and came off the lab robot.
    _, meshes_dir = vendor.ensure_vendor_repos(force=args.force, robot=robot)
    source = vendor.ROBOT_SOURCES[robot]

    print("\n=== [2/3] patching URDF ===")
    merge = not args.no_merge_fixed_joints
    real_mass = not args.keep_fake_base_mass
    # fix_base is part of the stem: UrdfConverter names its output from this file's stem, so the
    # patched URDF's name is what keeps a floating-base build from overwriting the fixed-base asset.
    fix_base = True
    stem = usd_filename(
        use_real_base_mass=real_mass,
        fix_inertias=True,
        add_planar_base=True,
        merge_fixed_joints=merge,
        fix_base=fix_base,
        robot=robot,
    )
    # The patched URDF's basename decides the converter's output stem, and it lives beside the
    # asset it produces so the two cannot be matched up wrongly later.
    patched = os.path.join(
        generated_dir_for(robot), PATCHED_URDF_NAME.replace("hsrb4s_hsrlab", stem)
    )
    report = patch_urdf(
        source["urdf"],
        patched,
        meshes_dir,
        use_real_base_mass=real_mass,
        fix_inertias=True,
        add_planar_base=True,
        mesh_packages=source["mesh_packages"],
        mesh_substitutions=vendor.MESH_SUBSTITUTIONS,
    )
    print(report.summary())

    print("\n=== [3/3] converting URDF -> USD ===")
    usd_path = convert_hsr_urdf_to_usd(
        patched,
        merge_fixed_joints=merge,
        fix_base=fix_base,
        force=args.force or args.force_convert,
        robot=robot,
    )
    if not os.path.isfile(usd_path):
        print(f"\nFAILED: converter reported {usd_path} but no such file exists.", file=sys.stderr)
        return 1
    # The converter emits a LAYERED asset: a small root .usda that payloads in
    # geometries/materials/physics sublayers. Reporting only the root file's
    # size says "0.00 MB" for a perfectly good 1.6 MB asset, so measure the
    # whole directory. The payload arcs are relative, which is also why the USD
    # must be referenced where it was written rather than copied elsewhere.
    asset_dir = os.path.dirname(usd_path)
    total = sum(
        os.path.getsize(os.path.join(dirpath, f))
        for dirpath, _, files in os.walk(asset_dir)
        for f in files
    )
    print(f"\nUSD written: {usd_path}")
    print(f"  layered asset directory: {asset_dir}  ({total / 1e6:.2f} MB total)")
    print("\nHSR asset ready. Next: isaaclab.sh -p scripts/inspect_hsr.py")
    return 0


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
