# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Collider SURFACE sampling for the V2 clearance (docs/benchmark/specification.md §6.2, amendment 3.2).

Pure numpy. The signed distance of a convex collider to the table slab box is attained on the collider's
surface; sampling only the vertices overstates the clearance wherever a slab edge meets a collider face or edge.
Every surface is sampled at a spacing of at most ``res`` metres (vertices always included); every surface point
lies within ``res`` of a sample, so the sampled minimum exceeds the true one by at most ``res`` (the signed
distance is 1-Lipschitz) and, at the 2 mm resolution, typically by well under 1 mm.

* convex-hull meshes (PhysX ``convexHull`` approximation): the hull of the vertices is triangulated (scipy when
  available, otherwise the mesh's own faces, which for these assets ARE the hull: V vertices, 2V - 4 triangles)
  and every triangle is sampled on a grid with steps <= ``res`` (see :func:`sample_triangles`);
* cylinders, capsules, spheres, cubes: their analytic surfaces are sampled on regular grids.
"""

from __future__ import annotations

import math

import numpy as np


def triangulate(counts, indices) -> np.ndarray:
    """Fan-triangulate polygons (USD faceVertexCounts / faceVertexIndices) -> (F, 3) vertex indices."""
    tris, k = [], 0
    for c in counts:
        poly = indices[k:k + c]
        for j in range(1, c - 1):
            tris.append((poly[0], poly[j], poly[j + 1]))
        k += c
    return np.asarray(tris, dtype=np.int64).reshape(-1, 3)


def hull_triangles(V: np.ndarray, faces: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Triangles of the convex hull of ``V``: scipy's hull if importable, else ``faces``."""
    try:
        from scipy.spatial import ConvexHull

        return ConvexHull(V).simplices.astype(np.int64), "scipy ConvexHull of the collider vertices"
    except ImportError:
        if faces is None:
            raise
        return faces, "the mesh's own triangles (the stored mesh is the hull)"


def sample_triangles(V: np.ndarray, T: np.ndarray, res: float) -> np.ndarray:
    """Points on the triangles (V, T) such that every surface point lies within ``res`` of a sample.

    Per triangle: rows parallel to the longest edge, spaced <= ``res`` from that edge to the opposite vertex, each
    row sampled at <= ``res`` between the two other edges. Any point is then within half a cell diagonal (<= res)
    of a sample, and the count scales with the triangle's area plus its perimeter (slivers are not over-sampled)."""
    V = np.asarray(V, float)
    out = [V]
    for t in T:
        P3 = V[list(t)]
        e = [np.linalg.norm(P3[(i + 1) % 3] - P3[(i + 2) % 3]) for i in range(3)]   # edge opposite vertex i
        ia = int(np.argmax(e))
        A, B, Cc = P3[ia], P3[(ia + 1) % 3], P3[(ia + 2) % 3]                     # BC: the longest edge
        d = Cc - B
        foot = B + d * np.dot(A - B, d) / max(np.dot(d, d), 1e-30)
        h = np.linalg.norm(A - foot)
        m = max(1, int(np.ceil(h / res)))
        for k in range(m + 1):
            f = k / m                                   # 0: the edge BC, 1: the apex A
            L, R = B + f * (A - B), Cc + f * (A - Cc)
            n = max(1, int(np.ceil(np.linalg.norm(R - L) / res)))
            w = np.linspace(0.0, 1.0, n + 1)[:, None]
            out.append(L + w * (R - L))
    return np.unique(np.round(np.concatenate(out), 9), axis=0)


def cylinder_surface(r: float, h: float, axis: int, res: float, capsule: bool = False) -> np.ndarray:
    """Side + caps (cylinder) or side + hemispheres (capsule), spacing <= res."""
    n_ang = max(8, int(math.ceil(2 * math.pi * r / res)))
    ang = np.linspace(0, 2 * math.pi, n_ang, endpoint=False)
    zs = np.linspace(-h / 2, h / 2, max(2, int(math.ceil(h / res)) + 1))
    o = [j for j in range(3) if j != axis]
    pts = []
    A, Z = np.meshgrid(ang, zs, indexing="ij")
    side = np.zeros((A.size, 3))
    side[:, o[0]], side[:, o[1]], side[:, axis] = r * np.cos(A).ravel(), r * np.sin(A).ravel(), Z.ravel()
    pts.append(side)
    if capsule:
        for sgn in (-1, 1):
            hemi = sphere_surface(r, res)
            hemi = hemi[sgn * hemi[:, axis] >= 0]
            hemi[:, axis] += sgn * h / 2
            pts.append(hemi)
    else:
        for sgn in (-1, 1):
            for rr in np.linspace(0, r, max(2, int(math.ceil(r / res)) + 1)):
                na = max(1, int(math.ceil(2 * math.pi * rr / res)))
                a2 = np.linspace(0, 2 * math.pi, na, endpoint=False)
                cap = np.zeros((na, 3))
                cap[:, o[0]], cap[:, o[1]], cap[:, axis] = rr * np.cos(a2), rr * np.sin(a2), sgn * h / 2
                pts.append(cap)
    return np.concatenate(pts)


def sphere_surface(r: float, res: float) -> np.ndarray:
    n = max(32, int(math.ceil(4 * math.pi * r * r / (res * res) * 1.5)))
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    tt = np.pi * (1 + 5 ** 0.5) * i
    return r * np.stack([np.cos(tt) * np.sin(phi), np.sin(tt) * np.sin(phi), np.cos(phi)], 1)


def box_surface(half: np.ndarray, res: float) -> np.ndarray:
    V = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float) * half
    T = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return sample_triangles(V, T, res)


def signed_distance_to_box(P: np.ndarray, lo, hi) -> np.ndarray:
    """Signed distance of points to an axis-aligned box (outside: Euclidean; inside: -depth)."""
    d = np.maximum(np.asarray(lo) - P, P - np.asarray(hi))
    outside = np.linalg.norm(np.clip(d, 0, None), axis=-1)
    return np.where((d > 0).any(-1), outside, d.max(-1))
