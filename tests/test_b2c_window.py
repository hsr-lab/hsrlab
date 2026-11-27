"""B2c's off-diagonal cells must change exactly one factor each.

Written 2026-10-30 for benchmark phase B2c (the internal benchmark plan). B2a measured the
frozen HSR-B Grasp policies on HSR-B and on HSR-C -- the diagonal of a links x joint-window 2 x 2.
The two configs here are the off-diagonal: one plant's links under the other's window. If either
silently changes a second thing, the decomposition attributes that thing to the wrong factor and
nothing downstream can tell.
"""

from __future__ import annotations

import importlib
import pathlib
import xml.etree.ElementTree as ET

import pytest

pytest.importorskip("gymnasium")

PLANT = "hsrlab.tasks.manager_based.hsrc_plant"
GRASP = "hsrlab.tasks.manager_based.grasp"
ROOT = pathlib.Path(__file__).resolve().parents[1]
GEN = ROOT / "source" / "hsrlab" / "hsrlab" / "assets" / "hsr" / "generated"
URDFS = {"B": GEN / "hsrb4s_hsrlab_mipj.urdf", "C": GEN / "hsrc1s" / "hsrc1s_hsrlab_mipj.urdf"}


def _cfgs():
    plant = importlib.import_module(PLANT)
    base = importlib.import_module(f"{GRASP}.grasp_env_cfg")
    var = importlib.import_module(f"{GRASP}.hsrc_variants")
    return plant, {
        ("B", "B"): base.HSRGraspSmoothLateEnvCfg_PLAY,
        ("C", "C"): var.HSRGraspSmoothLateHSRCEnvCfg_PLAY,
        ("B", "C"): var.HSRGraspSmoothLateBGeomCWindowEnvCfg_PLAY,
        ("C", "B"): var.HSRGraspSmoothLateCGeomBWindowEnvCfg_PLAY,
    }


def _limits(path):
    out = {}
    for j in ET.parse(path).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None and j.get("type") in ("revolute", "prismatic"):
            out[j.get("name")] = (float(lim.get("lower", 0)), float(lim.get("upper", 0)))
    return out


def test_the_windows_are_the_only_limit_difference_between_the_urdfs():
    """The constants claim to be the WHOLE difference. Re-derived from the patched URDFs."""
    missing = [str(p) for p in URDFS.values() if not p.exists()]
    if missing:
        pytest.skip(f"patched URDFs not built here: {missing}")
    plant = importlib.import_module(PLANT)
    b, c = _limits(URDFS["B"]), _limits(URDFS["C"])
    differ = {n for n in b.keys() | c.keys() if b.get(n) != c.get(n)}
    assert differ == set(plant.ARM_WINDOW_B) == set(plant.ARM_WINDOW_C)
    for name in differ:
        assert plant.ARM_WINDOW_B[name] == b[name], name
        assert plant.ARM_WINDOW_C[name] == c[name], name


@pytest.mark.parametrize("links,window", [("B", "B"), ("C", "C"), ("B", "C"), ("C", "B")])
def test_each_cell_has_the_links_and_window_it_names(links, window):
    plant, cells = _cfgs()
    cfg = cells[(links, window)]()
    usd = str(cfg.scene.robot.spawn.usd_path)
    assert ("hsrc1s" in usd) == (links == "C"), f"links {links} but spawns {usd}"
    ev = getattr(cfg.events, plant.ARM_WINDOW_EVENT, None)
    if links == window:
        # The diagonal runs each asset under its own limits -- no override, so B2a's cells are unchanged.
        assert ev is None
        return
    assert ev.mode == "startup"
    want = plant.ARM_WINDOW_B if window == "B" else plant.ARM_WINDOW_C
    assert ev.params["limits"] == want


@pytest.mark.parametrize("off", [("B", "C"), ("C", "B")])
def test_an_off_diagonal_cell_differs_from_its_links_parent_only_by_the_window(off):
    """Same config as the diagonal cell with the same links, minus the one event term."""
    plant, cells = _cfgs()
    cell = cells[off]().to_dict()
    same_links = cells[(off[0], off[0])]().to_dict()
    assert cell["events"].pop(plant.ARM_WINDOW_EVENT) is not None
    assert cell == same_links


def test_the_window_override_refuses_to_apply_twice():
    plant, cells = _cfgs()
    cfg = cells[("B", "C")]()
    with pytest.raises(AssertionError, match="ran twice"):
        plant.use_arm_window(cfg, plant.ARM_WINDOW_C)


@pytest.mark.parametrize("task_id", [
    "HSR-Grasp-G5-BGeomCWindow-Play-v0",
    "HSR-Grasp-G5-CGeomBWindow-Play-v0",
])
def test_the_b2c_task_ids_are_registered(task_id):
    import gymnasium as gym

    import hsrlab.tasks  # noqa: F401

    assert task_id in gym.registry, task_id
