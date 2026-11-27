# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the URDF patcher.

These need no Isaac Sim: the patcher is deliberately plain XML processing, which
is most of the reason it lives upstream of the USD conversion. They assert on
BEHAVIOUR (the file that comes out) rather than on the patcher's internals.
"""

from __future__ import annotations

import importlib.util
import math
import os
import xml.etree.ElementTree as ET

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ASSETS = os.path.join(_HERE, "..", "source", "hsrlab", "hsrlab", "assets")


def _load(name, filename):
    """Load an assets module standalone, without importing the hsrlab package.

    Keeps these tests runnable under a plain interpreter with no Isaac Lab
    present -- the patcher is pure XML processing and should be testable as
    such. The sys.modules registration is required, not incidental: `@dataclass`
    resolves type annotations through `sys.modules[cls.__module__]`, and without
    it PatchReport fails to build with a bare AttributeError.
    """
    import sys as _sys

    spec = importlib.util.spec_from_file_location(name, os.path.join(_ASSETS, filename))
    mod = importlib.util.module_from_spec(spec)
    _sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


vendor = _load("_v", "vendor.py")
urdf_patch = _load("_up", "urdf_patch.py")


@pytest.fixture(scope="module")
def patched(tmp_path_factory):
    if not os.path.isfile(vendor.HSRB_URDF_PATH):
        pytest.skip("Upstream HSR assets not fetched. Run scripts/setup_hsr_assets.py.")
    out = str(tmp_path_factory.mktemp("urdf") / "hsrb4s_test.urdf")
    report = urdf_patch.patch_urdf(vendor.HSRB_URDF_PATH, out, vendor.HSR_MESHES_DIR)
    return out, report


def test_upstream_is_not_modified(patched):
    """The vendored clone must stay pristine: it is read-only upstream."""
    src = ET.parse(vendor.HSRB_URDF_PATH).getroot()
    assert any(l.get("name") == "base_footprint" for l in src.findall("link"))
    assert not any(j.get("name") == "odom_x_joint" for j in src.findall("joint"))


def test_torso_collision_typo_is_fixed(patched):
    out, report = patched
    assert report.mesh_filenames_fixed, "the torso.std -> torso.stl fix did not fire"
    root = ET.parse(out).getroot()
    torso = next(l for l in root.findall("link") if l.get("name") == "torso_lift_link")
    mesh = torso.find("collision/geometry/mesh").get("filename")
    assert mesh.endswith(".stl")
    assert os.path.isfile(mesh), "torso collision mesh must resolve to a real file"


def test_every_mesh_resolves(patched):
    out, _ = patched
    missing = [m.get("filename") for m in ET.parse(out).getroot().iter("mesh")
               if not os.path.isfile(m.get("filename"))]
    assert missing == []


def test_base_mass_is_the_real_value(patched):
    out, report = patched
    assert report.base_mass_changed == (50.0, 11.017971)
    root = ET.parse(out).getroot()
    base = next(l for l in root.findall("link") if l.get("name") == "base_link")
    assert float(base.find("inertial/mass").get("value")) == pytest.approx(11.017971)


def test_no_placeholder_inertias_remain(patched):
    out, report = patched
    assert len(report.inertias_fixed) == 17
    root = ET.parse(out).getroot()
    bad = [l.get("name") for l in root.findall("link")
           if l.find("inertial/inertia") is not None
           and abs(float(l.find("inertial/inertia").get("ixx")) - 0.015) < 1e-12]
    assert bad == []


def test_planar_base_chain_is_a_valid_tree(patched):
    out, _ = patched
    root = ET.parse(out).getroot()
    links = {l.get("name") for l in root.findall("link")}
    joints = root.findall("joint")
    children = [j.find("child").get("link") for j in joints]

    # Single root, and it is the virtual one.
    assert links - set(children) == {"odom_root_link"}
    # No link has two parents (i.e. no kinematic loop).
    assert len(children) == len(set(children))
    # base_link must hang off a MOVABLE joint. If it were a fixed-joint child,
    # fixed-joint merging would fold it into its parent and the name would
    # vanish from the articulation.
    odom_t = next(j for j in joints if j.get("name") == "odom_t_joint")
    assert odom_t.get("type") == "revolute"
    assert odom_t.find("child").get("link") == "base_link"
    assert "base_footprint" not in links


def test_odom_t_is_bounded_at_pi_which_is_a_known_defect(patched):
    """Pins N33 so the yaw bound cannot change without a decision in either direction.

    `_add_planar_base` chooses a BOUNDED revolute over a continuous one, to keep the
    joint-position observation well defined and avoid unwrapping logic in the MDP. The
    consequence, measured 2026-10-17 with internal file record_base_motion.py (not released) --schedule yawlimit`:
    a sustained +0.6 rad/s yaw command stops dead at +pi and **383.3 deg of commanded rotation
    is silently refused** over 669 control steps, with no error and no observation that says why.
    The real `base_roll_joint` is continuous and the real base spins in place without limit.

    This test asserts the defect, not the fix. Widening the bound or going continuous changes the
    base plant for Navigation and MobilePickPlace at once and invalidates every mobile figure
    trained against it -- and V1's asset may not be regenerated at all -- so it belongs in a new
    variant with a pre-registered question. If this test fails, that decision was taken somewhere
    and internal note known_issues N33 needs closing to match.
    """
    out, _ = patched
    root = ET.parse(out).getroot()
    odom_t = next(j for j in root.findall("joint") if j.get("name") == "odom_t_joint")
    limit = odom_t.find("limit")
    assert float(limit.get("lower")) == pytest.approx(-math.pi, abs=1e-9)
    assert float(limit.get("upper")) == pytest.approx(math.pi, abs=1e-9)

    # The two prismatic joints are generously bounded by comparison, which is why the yaw bound
    # is the one that bites: +-10 m of travel is far more than any task's arena.
    for name in ("odom_x_joint", "odom_y_joint"):
        j = next(k for k in root.findall("joint") if k.get("name") == name)
        assert float(j.find("limit").get("upper")) >= 10.0


def test_patch_flags_are_honoured(tmp_path):
    if not os.path.isfile(vendor.HSRB_URDF_PATH):
        pytest.skip("Upstream HSR assets not fetched.")
    out = str(tmp_path / "unpatched.urdf")
    report = urdf_patch.patch_urdf(
        vendor.HSRB_URDF_PATH, out, vendor.HSR_MESHES_DIR,
        use_real_base_mass=False, fix_inertias=False, add_planar_base=False,
    )
    assert report.base_mass_changed is None
    assert report.inertias_fixed == []
    assert report.planar_base_added is False
    root = ET.parse(out).getroot()
    assert any(l.get("name") == "base_footprint" for l in root.findall("link"))


def test_fingerprint_distinguishes_configurations():
    a = urdf_patch.urdf_fingerprint(use_real_base_mass=True, fix_inertias=True, add_planar_base=True)
    b = urdf_patch.urdf_fingerprint(use_real_base_mass=False, fix_inertias=True, add_planar_base=True)
    assert a != b, "a stale USD would be reused when a patch flag changes"
