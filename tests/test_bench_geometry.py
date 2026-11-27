"""V2 clearance on collider SURFACES (spec §6.2 amendment 3.2): sampling resolution and the vertex-only overstatement."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

_p = pathlib.Path(__file__).with_name("test_bench_fixtures.py")
_s = importlib.util.spec_from_file_location("test_bench_fixtures", _p)
F = importlib.util.module_from_spec(_s)
sys.modules.setdefault("test_bench_fixtures", F)
_s.loader.exec_module(F)
G = F.load("geometry")

RES = 0.002


def test_triangle_sampling_spacing_and_vertices():
    V = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.03, 0]], float)
    P = G.sample_triangles(V, np.array([[0, 1, 2]]), RES)
    for v in V:
        assert np.isclose(np.linalg.norm(P - v, axis=1).min(), 0)
    rng = np.random.default_rng(0)
    u, w = rng.random(500), rng.random(500)
    keep = u + w <= 1
    Q = V[0] + u[keep, None] * (V[1] - V[0]) + w[keep, None] * (V[2] - V[0])
    d = np.linalg.norm(Q[:, None] - P[None], axis=-1).min(axis=1)
    assert d.max() <= RES                                     # every surface point within res of a sample


def test_sliver_is_not_oversampled():
    V = np.array([[0, 0, 0], [0.3, 0, 0], [0.15, 0.001, 0]], float)
    assert len(G.sample_triangles(V, np.array([[0, 1, 2]]), RES)) < 400


def test_vertices_overstate_clearance_where_an_edge_passes_the_slab():
    lo, hi = np.zeros(3), np.ones(3)
    V = np.array([[-1.0, 0.5, 1.05], [2.0, 0.5, 1.05], [0.5, 0.5, 3.0]])
    vert = G.signed_distance_to_box(V, lo, hi).min()
    surf = G.signed_distance_to_box(G.sample_triangles(V, np.array([[0, 1, 2]]), RES), lo, hi).min()
    assert vert > 0.9 and surf == pytest.approx(0.05, abs=RES)


def test_box_and_cylinder_surfaces_are_sampled_finely():
    B = G.box_surface(np.array([0.02, 0.03, 0.01]), RES)
    assert np.abs(B).max(axis=0) == pytest.approx([0.02, 0.03, 0.01])
    Cy = G.cylinder_surface(0.04, 0.1, 2, RES)
    r = np.linalg.norm(Cy[:, :2], axis=1)
    assert r.max() == pytest.approx(0.04) and np.abs(Cy[:, 2]).max() == pytest.approx(0.05)
    side = Cy[np.isclose(r, 0.04)]
    ang = np.sort(np.arctan2(side[:, 1], side[:, 0]))
    assert (np.diff(np.unique(np.round(ang, 9))) * 0.04).max() <= RES + 1e-9


def test_signed_distance_inside_is_negative():
    assert G.signed_distance_to_box(np.array([[0.5, 0.5, 0.9]]), np.zeros(3), np.ones(3))[0] == pytest.approx(-0.1)


def test_fan_triangulation():
    assert G.triangulate([4, 3], [0, 1, 2, 3, 4, 5, 6]).tolist() == [[0, 1, 2], [0, 2, 3], [4, 5, 6]]
