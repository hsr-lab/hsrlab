"""B2d's hybrid assets and configs must change exactly what their names say.

Written 2026-10-30 for benchmark phase B2d (the internal benchmark plan). The hybrids split
B2c's "links" effect into body and hand, and isolate the hand's inertials (N44). A hybrid that
quietly carries a second difference would assign it to the wrong factor, and nothing downstream
could tell.
"""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import xml.etree.ElementTree as ET

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN = ROOT / "source" / "hsrlab" / "hsrlab" / "assets" / "hsr" / "generated"
B_URDF = GEN / "hsrb4s_hsrlab_mipj.urdf"
C_URDF = GEN / "hsrc1s" / "hsrc1s_hsrlab_mipj.urdf"


def _hybrid():
    spec = importlib.util.spec_from_file_location("_hybrid", ROOT / "source/hsrlab/hsrlab/assets/hybrid.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _need_urdfs():
    if not (B_URDF.exists() and C_URDF.exists()):
        pytest.skip("patched URDFs not built here")


def _elements(root, names, tag):
    return {e.get("name"): ET.tostring(e) for e in root.findall(tag) if e.get("name") in names}


def _split(root):
    h = _hybrid()
    hj, hl = h.hand_subtree(root)
    all_j = {e.get("name") for e in root.findall("joint")}
    all_l = {e.get("name") for e in root.findall("link")}
    return (_elements(root, all_j - set(hj), "joint") | _elements(root, all_l - set(hl), "link"),
            _elements(root, set(hj), "joint") | _elements(root, set(hl), "link"))


@pytest.mark.parametrize("body,hand", [("B", "C"), ("C", "B")])
def test_a_graft_is_one_robots_body_and_the_others_hand_exactly(body, hand):
    _need_urdfs()
    src = {"B": str(B_URDF), "C": str(C_URDF)}
    out = _hybrid().graft_hand(src[body], src[hand]).getroot()
    got_body, got_hand = _split(out)
    assert got_body == _split(ET.parse(src[body]).getroot())[0]
    assert got_hand == _split(ET.parse(src[hand]).getroot())[1]


def test_the_inertia_cell_differs_from_hsrc_only_in_the_hands_inertials():
    _need_urdfs()
    h = _hybrid()
    out = h.swap_hand_inertials(str(C_URDF), str(B_URDF)).getroot()
    c = ET.parse(C_URDF).getroot()
    b = ET.parse(B_URDF).getroot()
    assert _split(out)[0] == _split(c)[0], "the body must be HSR-C's, untouched"
    _, links = h.hand_subtree(c)

    def strip(root, name):
        e = __import__("copy").deepcopy(root.find(f"link[@name='{name}']"))
        for i in e.findall("inertial"):
            e.remove(i)
        return ET.tostring(e)

    for name in links:
        assert strip(out, name) == strip(c, name), f"{name}: geometry changed"
        got = out.find(f"link[@name='{name}']/inertial")
        want = b.find(f"link[@name='{name}']/inertial")
        assert (got is None) == (want is None)
        if want is not None:
            assert ET.tostring(got) == ET.tostring(want), f"{name}: inertial is not HSR-B's"
    joints = {e.get("name"): ET.tostring(e) for e in out.findall("joint")}
    assert joints == {e.get("name"): ET.tostring(e) for e in c.findall("joint")}


def test_the_mass_of_each_hybrid_is_the_arithmetic_of_its_graft():
    _need_urdfs()
    h = _hybrid()
    b, c = ET.parse(B_URDF).getroot(), ET.parse(C_URDF).getroot()
    hb, hc = h.total_mass(b, h.hand_subtree(b)[1]), h.total_mass(c, h.hand_subtree(c)[1])
    assert h.total_mass(h.graft_hand(str(B_URDF), str(C_URDF)).getroot()) == pytest.approx(h.total_mass(b) - hb + hc, abs=1e-6)
    assert h.total_mass(h.graft_hand(str(C_URDF), str(B_URDF)).getroot()) == pytest.approx(h.total_mass(c) - hc + hb, abs=1e-6)
    assert h.total_mass(h.swap_hand_inertials(str(C_URDF), str(B_URDF)).getroot()) == pytest.approx(h.total_mass(c) - hc + hb, abs=1e-6)


def test_no_hybrid_key_can_be_mistaken_for_hsrb4s():
    """``convert_hsr_urdf_to_usd`` checks the stem by prefix; ``hsrb4s_*`` would reach V1's slot."""
    pytest.importorskip("isaaclab")
    from hsrlab.assets.hsr_usd import KNOWN_ROBOT_MODELS, default_usd_path, generated_dir_for

    hybrids = [k for k in KNOWN_ROBOT_MODELS if k.startswith("hyb_")]
    assert len(hybrids) == 3
    for k in hybrids:
        assert not k.startswith(("hsrb4s", "hsrc1s"))
        assert generated_dir_for(k) not in (generated_dir_for("hsrb4s"), generated_dir_for("hsrc1s"))
        assert default_usd_path(robot=k) != default_usd_path()


def _cfgs():
    pytest.importorskip("gymnasium")
    base = importlib.import_module("hsrlab.tasks.manager_based.grasp.grasp_env_cfg")
    var = importlib.import_module("hsrlab.tasks.manager_based.grasp.hsrc_variants")
    return base, var


def _without(d: dict, *paths):
    import copy
    d = copy.deepcopy(d)
    for path in paths:
        node = d
        *head, last = path
        for k in head:
            node = node[k] if not isinstance(node, list) else node[int(k)]
        node.pop(last)
    return d


USD = ("scene", "robot", "spawn", "usd_path")
OFFSET = ("scene", "ee_frame", "target_frames", 0, "offset")


@pytest.mark.parametrize("cell,sibling,also", [
    ("HSRGraspSmoothLateBBodyCHandEnvCfg_PLAY", "B", (OFFSET,)),
    ("HSRGraspSmoothLateCBodyBHandEnvCfg_PLAY", "C", (OFFSET,)),
    ("HSRGraspSmoothLateCBHandInertiaEnvCfg_PLAY", "C", ()),
])
def test_each_hybrid_config_differs_from_its_body_sibling_only_by_asset_and_palm(cell, sibling, also):
    from hsrlab.assets.hsr_usd import default_usd_path
    from hsrlab.robots import hsr as B
    from hsrlab.robots import hsr_c as C

    base, var = _cfgs()
    sib = (base.HSRGraspSmoothLateEnvCfg_PLAY if sibling == "B" else var.HSRGraspSmoothLateHSRCEnvCfg_PLAY)()
    cfg = getattr(var, cell)()
    key = {"HSRGraspSmoothLateBBodyCHandEnvCfg_PLAY": "hyb_bbody_chand",
           "HSRGraspSmoothLateCBodyBHandEnvCfg_PLAY": "hyb_cbody_bhand",
           "HSRGraspSmoothLateCBHandInertiaEnvCfg_PLAY": "hyb_c_bhandinertia"}[cell]
    assert cfg.scene.robot.spawn.usd_path == default_usd_path(robot=key)
    hand_c = key in ("hyb_bbody_chand", "hyb_c_bhandinertia")
    assert tuple(cfg.scene.ee_frame.target_frames[0].offset.pos) == tuple((C if hand_c else B).EE_OFFSET_POS)
    assert _without(cfg.to_dict(), USD, *also) == _without(sib.to_dict(), USD, *also)


@pytest.mark.parametrize("task_id", [
    "HSR-Grasp-G5-BBodyCHand-Play-v0",
    "HSR-Grasp-G5-CBodyBHand-Play-v0",
    "HSR-Grasp-G5-CBHandInertia-Play-v0",
])
def test_the_b2d_task_ids_are_registered(task_id):
    gym = pytest.importorskip("gymnasium")
    import hsrlab.tasks  # noqa: F401

    assert task_id in gym.registry
