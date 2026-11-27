# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Fetch the upstream Toyota HSR description and meshes on demand.

Two separate upstream repositories, with two *different* licenses -- the
distinction drives HSRLab's whole asset story, so it is spelled out here rather
than only in the docs:

- ``ToyotaResearchInstitute/hsr_description`` -- URDF + xacro sources, **The
  Clear BSD License**. Permissive: HSRLab may read, modify and redistribute it
  with the notice retained. This is what makes :mod:`hsrlab.assets.urdf_patch`
  legitimate -- the patched URDF is a derivative of a permissively-licensed
  file.
- ``ToyotaResearchInstitute/hsr_meshes`` -- DAE/STL/OBJ geometry + textures,
  **CC BY-NC-ND 4.0**. NonCommercial *and* NoDerivatives. These are Toyota's
  own copyrighted robot meshes. HSRLab only ever *references* them from a local
  clone; it never redistributes them, and never commits anything (patched URDF,
  converted USD, simplified colliders) that embeds them.

Pure ``git clone`` -- no Isaac Sim or ``pxr`` import -- so this module runs
under a plain interpreter and can be called before ``SimulationApp`` starts.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess

# ``third_party/`` sits at the repository root (five levels up from this file:
# assets -> hsrlab -> hsrlab -> source -> <repo root>) and is gitignored.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
THIRD_PARTY_DIR = os.path.join(_REPO_ROOT, "third_party")

REPOS = {
    "hsr_description": "https://github.com/ToyotaResearchInstitute/hsr_description.git",
    "hsr_meshes": "https://github.com/ToyotaResearchInstitute/hsr_meshes.git",
}

HSR_DESCRIPTION_DIR = os.path.join(THIRD_PARTY_DIR, "hsr_description")
HSR_MESHES_DIR = os.path.join(THIRD_PARTY_DIR, "hsr_meshes")
HSRB_URDF_PATH = os.path.join(HSR_DESCRIPTION_DIR, "robots", "hsrb4s.urdf")

# The ROS package name the URDF's ``package://`` mesh URIs refer to.
HSR_MESHES_PACKAGE = "hsr_meshes"

# ----------------------------------------------------------------------------
# HSR-C (hsrc1s), the lab's actual deployment target.
#
# This one CANNOT be cloned. `hsrc_description` is not published on GitHub -- it
# was read off the lab robot on 2026-10-09, where `ROBOT_VERSION=HSRC-PHASE1`
# and `hsrb_bringup` loads `hsrc1s.urdf.xacro` (the lab hardware record §1, N22).
# So HSR-C is a "locate", not a "fetch": the files are a local drop under
# third_party/, and if they are absent the only remedy is robot access.
#
# The build input is the FULLY EXPANDED URDF as `robot_state_publisher`
# published it, not the xacro. That is deliberate -- it is what the running
# robot actually loaded, with every macro resolved, so it cannot disagree with
# the hardware over a parameter substitution. It also means no xacro step.
# ----------------------------------------------------------------------------
HSRC_DESCRIPTION_DIR = os.path.join(THIRD_PARTY_DIR, "hsrc_description")
HSRC_URDF_PATH = os.path.join(THIRD_PARTY_DIR, "hsrc1s_robot_description.urdf")

#: Where each robot's URDF lives, and how to resolve its ``package://`` mesh URIs.
#:
#: HSR-B refers to exactly one mesh package. HSR-C refers to two: its own
#: ``hsrc_description`` (30 refs) and the shared ``hsrb_parts_description`` (6 refs, the
#: sensor meshes), which is itself not vendored -- its files live in the ``hsr_meshes``
#: clone. A single hard-coded prefix therefore cannot serve both robots.
ROBOT_SOURCES = {
    "hsrb4s": {
        "urdf": HSRB_URDF_PATH,
        "mesh_packages": {HSR_MESHES_PACKAGE: HSR_MESHES_DIR},
        "clonable": True,
    },
    "hsrc1s": {
        "urdf": HSRC_URDF_PATH,
        "mesh_packages": {
            "hsrc_description": HSRC_DESCRIPTION_DIR,
            # Not a typo: HSR-C's URDF references the shared hsrb_parts_description for its
            # sensor meshes, and those files sit in the hsr_meshes clone.
            "hsrb_parts_description": HSR_MESHES_DIR,
        },
        "clonable": False,
    },
}

#: Meshes referenced by a URDF that are genuinely absent locally, and what to use instead.
#:
#: HSR-C's ``head_rgbd_sensor_link`` references ``xtion.dae``/``xtion.stl`` from
#: ``hsrb_parts_description``, which is not vendored and which the robot is no longer available
#: to copy from. Two substitutions from ``hsr_meshes`` stand in.
#:
#: This is defensible rather than merely convenient, for two reasons. The link is a fixed-joint
#: child, so ``merge_fixed_joints`` collapses it into its parent and its geometry never reaches
#: the articulation. And the real robot does not carry an Xtion any more: its head RGBD is a
#: retrofitted RealSense (``HEAD_RGBD_SENSOR_TYPE=realsense``, the lab hardware record §5), so the
#: Xtion mesh is the wrong shape for this hardware either way. Recorded as a DEVIATION.
MESH_SUBSTITUTIONS = {
    "hsrb_parts_description/meshes/sensors/xtion.dae": "meshes/sensors/rgbd_light.dae",
    "hsrb_parts_description/meshes/sensors/xtion.stl": "meshes/sensors/rgbd.stl",
}


def _clone(name: str, url: str, dest: str, force: bool) -> None:
    if os.path.isdir(dest):
        if not force:
            print(f"[hsrlab.assets] {name} already present at {dest} (use --force to re-clone)")
            return
        print(f"[hsrlab.assets] --force: removing existing {dest}")
        shutil.rmtree(dest)

    os.makedirs(THIRD_PARTY_DIR, exist_ok=True)
    print(f"[hsrlab.assets] cloning {name} from {url} ...")
    subprocess.run(["git", "clone", "--depth", "1", url, dest], check=True)


def ensure_vendor_repos(force: bool = False, robot: str = "hsrb4s") -> tuple[str, str]:
    """Make ``robot``'s source URDF and meshes available under ``third_party/``.

    For ``hsrb4s`` this clones the two upstream repositories, exactly as it always has -- the
    signature and return value are unchanged, so existing callers are unaffected.

    For ``hsrc1s`` there is nothing to clone: ``hsrc_description`` is not published, and the
    expanded URDF came off the lab robot. This function then only *verifies* the local drop and
    raises an actionable error if it is missing, because the remedy is robot access rather than a
    network fetch. The ``hsr_meshes`` clone is still required, because HSR-C's sensor meshes
    resolve into it (see :data:`ROBOT_SOURCES`).

    Returns:
        ``(description_dir, meshes_dir)`` for the requested robot.
    """
    if robot not in ROBOT_SOURCES:
        raise ValueError(f"robot must be one of {tuple(ROBOT_SOURCES)}, not {robot!r}.")

    # hsr_meshes is needed by BOTH robots, so it is always fetched.
    _clone("hsr_meshes", REPOS["hsr_meshes"], HSR_MESHES_DIR, force)
    if ROBOT_SOURCES[robot]["clonable"]:
        _clone("hsr_description", REPOS["hsr_description"], HSR_DESCRIPTION_DIR, force)

    urdf = ROBOT_SOURCES[robot]["urdf"]
    if not os.path.isfile(urdf):
        if ROBOT_SOURCES[robot]["clonable"]:
            raise FileNotFoundError(
                f"Expected URDF not found at {urdf} after cloning hsr_description -- "
                "the upstream repository layout may have changed."
            )
        needed = "\n".join(
            f"  package://{pkg}/...  ->  {directory}"
            for pkg, directory in ROBOT_SOURCES[robot]["mesh_packages"].items()
        )
        raise FileNotFoundError(
            f"{robot}'s URDF is not present at {urdf}, and it cannot be fetched.\n"
            f"{robot} is not published upstream -- that file is the expanded URDF read off the "
            "lab robot (the lab hardware record §11.3), so the only remedy is robot access.\n"
            "To restore it, with the robot's control stack up:\n"
            "  1. subscribe to /robot_description with transient_local, reliable QoS\n"
            "     (a plain `ros2 topic echo` truncates it; CYCLONEDDS_URI must be set)\n"
            f"  2. save the payload to {urdf}\n"
            "  3. copy the description package so these resolve:\n"
            f"{needed}"
        )

    meshes_root = os.path.join(HSR_MESHES_DIR, "meshes")
    if not os.path.isdir(meshes_root):
        raise FileNotFoundError(
            f"Expected mesh directory not found at {meshes_root} after cloning hsr_meshes -- "
            "the upstream repository layout may have changed."
        )

    # Every mesh package the robot's URDF names must resolve to a directory on disk, or the
    # converter fails late and obscurely on the first unresolvable mesh.
    for pkg, directory in ROBOT_SOURCES[robot]["mesh_packages"].items():
        if not os.path.isdir(directory):
            raise FileNotFoundError(
                f"{robot}'s URDF references package://{pkg}/..., which maps to {directory}, "
                "and that directory is absent."
            )

    description_dir = HSR_DESCRIPTION_DIR if robot == "hsrb4s" else HSRC_DESCRIPTION_DIR
    return description_dir, HSR_MESHES_DIR


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-clone even if already present.")
    args = parser.parse_args()
    ensure_vendor_repos(force=args.force)
    print("[hsrlab.assets] done.")
