"""HSR-C-v2 must differ from HSR-C-v1 in the hand's 14 inertials and in nothing else.

Written 2026-10-30 for N44 / benchmark B2e (the internal benchmark plan). v1 is preserved for
reproducibility, so v2 is a separate asset; a v2 that quietly carried a second difference would
assign it to the inertials, and a v2 config that drifted from the v1 config would do the same.
"""

from __future__ import annotations

import importlib.util
import pathlib
import xml.etree.ElementTree as ET

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN = ROOT / "source" / "hsrlab" / "hsrlab" / "assets" / "hsr" / "generated"
V1_URDF = GEN / "hsrc1s" / "hsrc1s_hsrlab_mipj.urdf"
V2_URDF = GEN / "hsrc_v2" / "hsrc_v2_hsrlab_mipj.urdf"


def _v2():
    spec = importlib.util.spec_from_file_location("_hsrc_v2", ROOT / "source/hsrlab/hsrlab/assets/hsrc_v2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _need_v1():
    if not V1_URDF.exists():
        pytest.skip("HSR-C-v1 patched URDF not built here")


def test_the_table_covers_fourteen_hand_links_and_is_physical():
    v2 = _v2()
    table = v2.N44_HAND_INERTIALS
    assert len(table) == 14
    assert "hand_palm_link" not in table, "the palm already gets HSR-B's urdf_patch treatment"
    for name, v in table.items():
        assert name.startswith("hand_"), name
        assert v["mass"] > 0.005, f"{name}: {v['mass']} kg is still a placeholder"
        rg = v2.radius_of_gyration(v)
        assert rg <= 0.05, f"{name}: radius of gyration {rg:.3f} m"
        # a positive-definite tensor satisfying the triangle inequality on principal moments
        import numpy as np

        t = np.array([[v["ixx"], v["ixy"], v["ixz"]], [v["ixy"], v["iyy"], v["iyz"]], [v["ixz"], v["iyz"], v["izz"]]])
        p = np.sort(np.linalg.eigvalsh(t))
        assert p[0] > 0 and p[0] + p[1] >= p[2] * (1 - 1e-6), f"{name}: unphysical tensor {p}"


def test_v2_differs_from_v1_only_in_the_tabled_inertials():
    _need_v1()
    v2 = _v2()
    v1 = ET.parse(V1_URDF).getroot()
    out = v2.apply_n44(str(V1_URDF)).getroot()
    assert len(v1) == len(out)
    changed = set()
    for a, b in zip(v1, out):
        if ET.tostring(a) == ET.tostring(b):
            continue
        assert a.tag == "link", f"non-link element changed: {a.tag} {a.get('name')}"
        changed.add(a.get("name"))
        a2, b2 = map(lambda e: __import__("copy").deepcopy(e), (a, b))
        for e in (a2, b2):
            for i in e.findall("inertial"):
                e.remove(i)
        assert ET.tostring(a2) == ET.tostring(b2), f"{a.get('name')}: more than the inertial changed"
        oa, ob = a.find("inertial/origin"), b.find("inertial/origin")
        assert (oa is None and ob is None) or oa.attrib == ob.attrib, \
            f"{a.get('name')}: the COM moved; v2 keeps the vendor origin"
    assert changed == set(v2.N44_HAND_INERTIALS)


def test_the_hand_mass_is_the_preregistered_figure():
    _need_v1()
    out = _v2().apply_n44(str(V1_URDF)).getroot()
    hand = sum(float(l.find("inertial/mass").get("value")) for l in out.findall("link")
               if l.get("name").startswith("hand_") and l.find("inertial") is not None)
    assert hand == pytest.approx(0.390132, abs=1e-6)


def test_applying_twice_refuses():
    """A second application finds no placeholder; it must raise, not silently re-write."""
    _need_v1()
    import tempfile

    v2 = _v2()
    with tempfile.NamedTemporaryFile(suffix=".urdf") as f:
        v2.apply_n44(str(V1_URDF)).write(f.name)
        with pytest.raises(ValueError, match="placeholder"):
            v2.apply_n44(f.name)


def test_built_v2_urdf_matches_the_table_when_present():
    if not (V1_URDF.exists() and V2_URDF.exists()):
        pytest.skip("HSR-C-v2 not built here")
    assert ET.tostring(_v2().apply_n44(str(V1_URDF)).getroot()) == ET.tostring(ET.parse(V2_URDF).getroot())


def test_v2_and_v1_grasp_configs_differ_only_in_the_asset():
    pytest.importorskip("isaaclab")
    from hsrlab.assets.hsr_usd import default_usd_path
    from hsrlab.tasks.manager_based.grasp.hsrc_variants import (
        HSRGraspSmoothLateHSRCEnvCfg_PLAY,
        HSRGraspSmoothLateHSRCv2EnvCfg_PLAY,
    )

    a, b = HSRGraspSmoothLateHSRCEnvCfg_PLAY().to_dict(), HSRGraspSmoothLateHSRCv2EnvCfg_PLAY().to_dict()
    assert b["scene"]["robot"]["spawn"]["usd_path"] == default_usd_path(robot="hsrc_v2")
    a["scene"]["robot"]["spawn"]["usd_path"] = b["scene"]["robot"]["spawn"]["usd_path"] = None
    assert a == b


def test_the_v2_key_cannot_route_into_v1s_slot():
    from hsrlab.assets.hsr_usd import generated_dir_for, usd_filename

    assert generated_dir_for("hsrc_v2") != generated_dir_for("hsrc1s")
    stem = usd_filename(use_real_base_mass=True, fix_inertias=True, add_planar_base=True,
                        merge_fixed_joints=True, robot="hsrc_v2")
    assert not stem.startswith("hsrc1s_")
