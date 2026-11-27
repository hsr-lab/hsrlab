# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Isaac side of the benchmark runner (spec §5.2-§5.4, §6). Imported after ``AppLauncher`` only.

* :func:`make_env_cfg` -- exactly ``scripts/evaluate.py``'s env-cfg mutations (mirrored, not imported: it is a
  script), plus, when the safety recorder is on, contact sensors on every monitored body.
* :class:`Bench` -- wraps ``ManagerBasedRLEnv._reset_idx`` (original first, so every event and manager reset
  runs unchanged and draws the same RNG), assigns manifest indices in reset order, injects the manifest state,
  reads it back, records the reset state (capture), and keeps one row per manifest index.
* :class:`SafetyRecorder` -- wraps ``scene.update`` (called once per PHYSICS step inside ``env.step``) to
  sample per-body table force, the finger location rule and the link-to-slab signed distance at every physics
  step; per control step it keeps the arm joints, the commanded arm targets and the hand point.
* policies: hold (manifest capture), the v0.1 scripted phase controller, an rsl_rl checkpoint (evaluate.py's
  inference path, including its own seeded gripper generator consumed every step).

Read-only towards the task: no task config, id, term or reward is changed.
"""

from __future__ import annotations

import math
import os
import time

import numpy as np
import torch

from . import core as C
from . import episode_metrics as EM

#: monitored collision links and the articulation body that carries each (HSR-B fixed-joint merging folds
#: hand_palm_link into wrist_roll_link; its palm colliders are split out by prim path, safe_motion.py's rule).
PALM_COLLIDER_KEYS = ("/palm_1",)


def _wt(x) -> torch.Tensor:
    """A PhysX tensor-API result (warp array or torch tensor) as torch."""
    if isinstance(x, torch.Tensor):
        return x
    import warp as wp

    return wp.to_torch(x)


def _t(x):
    return x.torch if hasattr(x, "torch") else torch.as_tensor(x)


# ================================================================================================ env cfg
def apply_evaluate_mutations(env_cfg, *, seed: int = C.ENV_SEED) -> list[str]:
    """``scripts/evaluate.py`` lines 96-122, mirrored faithfully (never ``--keep_policy_observation_noise``); the
    command-specific line (a family's command term) is the family plug-in's ``evaluate_py_mutations``."""
    done = []
    env_cfg.seed = seed
    done.append(f"env_cfg.seed = {seed}")
    if not getattr(env_cfg, "evaluation_keeps_observation_noise", False):
        env_cfg.observations.policy.enable_corruption = False
    for _group in vars(env_cfg.observations):
        _g = getattr(env_cfg.observations, _group, None)
        if hasattr(_g, "enable_corruption"):
            _g.enable_corruption = False
    done.append("observation corruption off in every group")
    if getattr(env_cfg.events, "release_start", None) is not None:
        raise SystemExit("Refusing: `events.release_start` is set (release curriculum); the benchmark never runs it.")
    done.append("release_start absent (refused otherwise)")
    env_cfg.curriculum = None
    done.append("curriculum = None")
    return done


def monitored(th: dict) -> dict:
    """Links and contact bodies from ``safety_thresholds.yaml`` ``links.hsrb4s``."""
    L = th["links"]["hsrb4s"]
    links = list(L["nonfinger"]) + list(L["finger"])
    link_is_finger = [False] * len(L["nonfinger"]) + [True] * len(L["finger"])
    link_body = {k: ("wrist_roll_link" if k == "palm" else k) for k in links}
    bodies = list(dict.fromkeys(link_body[k] for k in links))
    body_is_finger = [b in L["finger"] for b in bodies]
    return {"links": links, "link_is_finger": link_is_finger, "link_body": link_body, "bodies": bodies,
            "body_is_finger": body_is_finger}


def add_bench_sensors(env_cfg, th: dict) -> dict:
    """PhysX contact REPORTING on every monitored body (spawn-time schema only; no task term reads it).

    The forces themselves are read by :class:`SafetyRecorder` from ONE PhysX rigid-contact view over all
    monitored bodies, filtered against the object, at every physics step. (Eight Isaac Lab ``ContactSensor``s
    with ``history_length = decimation`` measured 8.5 control steps/s against 23 without; the single view reads
    the same two PhysX buffers ``ContactSensor`` reads -- net forces and the object force matrix -- per step.)
    The table is a static collider, which PhysX's GPU filter cannot target, so table force =
    ``|net - object-filtered|`` per body (spec §6.2)."""
    import dataclasses

    from hsrlab.robots import hsr as H

    mon = monitored(th)
    rob = env_cfg.scene.robot
    spawn = rob.spawn
    before = list(getattr(spawn, "contact_report_bodies", []) or [])
    if not isinstance(spawn, H.HSRUsdFileCfg):
        kw = {f.name: getattr(spawn, f.name) for f in dataclasses.fields(spawn) if f.name != "func"}
        kw["contact_report_bodies"] = []
        kw["surface_friction"] = None
        spawn = H.HSRUsdFileCfg(**kw)
        rob.spawn = spawn
    spawn.contact_report_bodies = list(dict.fromkeys(before + mon["bodies"]))
    return {"contact_report_bodies_before": before, "contact_report_bodies_after": spawn.contact_report_bodies,
            "reader": "one omni.physics.tensors rigid-contact view (net forces, and the force matrix against the family plug-in's filter object), "
                      "read after every physics step"}


def make_env_cfg(task: str, *, device: str, safety: bool, th: dict, family: str):
    """Contact reporting is added only when the family's scene has a table (without one the safety recorder reads
    the arm state alone and changes nothing in the scene)."""
    from isaaclab_tasks.utils import parse_env_cfg

    P = C.plugin(family)
    env_cfg = parse_env_cfg(task, device=device, num_envs=C.NUM_ENVS)
    mutations = apply_evaluate_mutations(env_cfg) + P.evaluate_py_mutations(env_cfg)
    sensors = add_bench_sensors(env_cfg, th) if (safety and P.has_table) else None
    if sensors is not None:
        added = P.add_crosscheck_sensors(env_cfg)          # the recorder's cross-check sensors a scene lacks
        if added:
            sensors["crosscheck_sensors_added"] = added
    return env_cfg, {"evaluate_py_mutations": mutations, "bench_sensors": sensors}


# ================================================================================================ geometry
CLEARANCE_RESOLUTION_M = 0.002
#: row flag (and validity count) of a success already at the episode's first measurement, before any control step:
#: success_step 0, kept as measured (validate.START_FLAG)
START_FLAG = "success_before_first_control_step"
"""Collider surface sampling spacing for V2 (spec §6.2, amendment 3.2: <= 2 mm)."""


def collision_points(stage, robot_root: str, mon: dict, res: float = CLEARANCE_RESOLUTION_M) -> tuple[dict, dict]:
    """Collider SURFACE points of each monitored link, in its body frame, sampled at <= ``res`` (spec 3.2), plus a
    mask of the points the first implementation used (mesh vertices; the old primitive samples), kept only to
    report the vertex-vs-surface difference.

    Walks each body's subtree (instance proxies included), stops at nested rigid bodies, keeps prims with an
    enabled ``UsdPhysics.CollisionAPI`` (prim walk as in ``hsrlab.validation.safe_motion.collision_points``)."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    from hsrlab.robots import hsr as H

    from . import geometry as G

    def to_body(local, A):
        return (np.c_[local, np.ones(len(local))] @ A)[:, :3]

    def legacy_primitive(prim, n_sphere=400):
        # the first implementation's primitive samples (vertex-only comparison)
        i = np.arange(n_sphere) + 0.5
        phi = np.arccos(1 - 2 * i / n_sphere)
        tt = np.pi * (1 + 5 ** 0.5) * i
        u = np.stack([np.cos(tt) * np.sin(phi), np.sin(tt) * np.sin(phi), np.cos(phi)], 1)
        if prim.IsA(UsdGeom.Cube):
            s = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            return np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)])
        if prim.IsA(UsdGeom.Sphere):
            return u * float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        g = UsdGeom.Capsule(prim) if prim.IsA(UsdGeom.Capsule) else UsdGeom.Cylinder(prim)
        r, h = float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get())
        k = "XYZ".index(str(g.GetAxisAttr().Get()))
        if prim.IsA(UsdGeom.Capsule):
            return np.concatenate([u * r + np.eye(3)[k] * (h / 2), u * r - np.eye(3)[k] * (h / 2)])
        ang = np.linspace(0, 2 * np.pi, 96, endpoint=False)
        o = [j for j in range(3) if j != k]
        ring = np.zeros((96, 3))
        ring[:, o[0]], ring[:, o[1]] = r * np.cos(ang), r * np.sin(ang)
        return np.concatenate([ring + np.eye(3)[k] * (h / 2), ring - np.eye(3)[k] * (h / 2)])

    def surface(prim, A):
        """(surface points, legacy points) in the body frame, kind, method."""
        scale = max(np.linalg.norm(A[:3, :3], axis=1).max(), 1e-9)
        if prim.IsA(UsdGeom.Mesh):
            m = UsdGeom.Mesh(prim)
            V = to_body(np.asarray(m.GetPointsAttr().Get(), dtype=float).reshape(-1, 3), A)
            faces = G.triangulate(list(m.GetFaceVertexCountsAttr().Get()), list(m.GetFaceVertexIndicesAttr().Get()))
            T, how = G.hull_triangles(V, faces)
            return G.sample_triangles(V, T, res), V, "mesh (convex hull)", how
        lres = res / scale
        if prim.IsA(UsdGeom.Cube):
            s = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
            local = G.box_surface(np.array([s, s, s]), lres)
            kind = "cube"
        elif prim.IsA(UsdGeom.Sphere):
            local = G.sphere_surface(float(UsdGeom.Sphere(prim).GetRadiusAttr().Get()), lres)
            kind = "sphere"
        elif prim.IsA(UsdGeom.Capsule) or prim.IsA(UsdGeom.Cylinder):
            cap = prim.IsA(UsdGeom.Capsule)
            g = UsdGeom.Capsule(prim) if cap else UsdGeom.Cylinder(prim)
            local = G.cylinder_surface(float(g.GetRadiusAttr().Get()), float(g.GetHeightAttr().Get()),
                                       "XYZ".index(str(g.GetAxisAttr().Get())), lres, capsule=cap)
            kind = "capsule" if cap else "cylinder"
        else:
            raise NotImplementedError(f"collider type {prim.GetTypeName()} at {prim.GetPath()}")
        return to_body(local, A), to_body(legacy_primitive(prim), A), kind, "analytic surface grid"

    xc = UsdGeom.XformCache()
    pts = {k: [] for k in mon["links"]}
    leg = {k: [] for k in mon["links"]}
    info = {k: [] for k in mon["links"]}
    for body in dict.fromkeys(mon["link_body"].values()):
        bprim = stage.GetPrimAtPath(H.resolve_body_prim_path(stage, robot_root, body))
        inv = Gf.Matrix4d(xc.GetLocalToWorldTransform(bprim)).RemoveScaleShear().GetInverse()
        it = iter(Usd.PrimRange(bprim, Usd.TraverseInstanceProxies()))
        for p in it:
            if p != bprim and p.HasAPI(UsdPhysics.RigidBodyAPI):
                it.PruneChildren()
                continue
            if not p.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is False:
                continue
            M = Gf.Matrix4d(xc.GetLocalToWorldTransform(p)) * inv
            A = np.array([[M[i][j] for j in range(4)] for i in range(4)])
            sp, lp, kind, how = surface(p, A)
            path = str(p.GetPath())
            if body == "wrist_roll_link":
                link = "palm" if any(key in path for key in PALM_COLLIDER_KEYS) else "wrist_roll_link"
                targets = [link] if link in pts else []
            else:
                targets = [k for k in mon["links"] if mon["link_body"][k] == body]
            for k in targets:
                pts[k].append(sp)
                leg[k].append(lp)
                info[k].append({"path": path.split("/Robot/")[-1].rsplit("/", 1)[-1], "type": kind,
                                "surface_points": len(sp), "legacy_points": len(lp), "method": how})
    out = {k: (np.concatenate(pts[k] + leg[k]) if pts[k] else np.zeros((0, 3))) for k in pts}
    legacy = {k: np.concatenate([np.zeros(sum(len(x) for x in pts[k]), bool),
                                 np.ones(sum(len(x) for x in leg[k]), bool)]) if pts[k] else np.zeros(0, bool)
              for k in pts}
    return out, {"colliders": info, "resolution_m": res,
                 "points_per_link": {k: int((~legacy[k]).sum()) for k in out},
                 "legacy_mask": legacy,
                 "missing": [k for k, v in out.items() if len(v) == 0]}


# ================================================================================================ safety
class SafetyRecorder:
    """Per-physics-step table force / location rule / clearance; per-control-step arm state. Read-only."""

    def __init__(self, u, th: dict, plugin):
        import re

        import omni.usd
        from isaaclab.utils.math import matrix_from_quat
        from isaaclab_physx.physics import PhysxManager

        from hsrlab.mdp.rewards import _pad_positions
        from hsrlab.robots import hsr as H

        self._mfq, self._pads = matrix_from_quat, _pad_positions
        self.u, self.th = u, th
        self.n, self.dev, self.H = u.num_envs, u.device, int(u.cfg.decimation)
        self.pdt = float(u.physics_dt)
        self.mon = monitored(th)
        self.plugin = plugin
        self.table = table = plugin.has_table
        r = self.robot = u.scene["robot"]
        bnames = list(r.data.body_names)
        self.arm_ids = [list(r.joint_names).index(j) for j in EM.ARM_JOINTS]
        ee = u.cfg.scene.ee_frame.target_frames[0]
        self.ee_bidx = bnames.index(str(ee.prim_path).rstrip("/").rsplit("/", 1)[-1])
        self.ee_off = torch.tensor(ee.offset.pos, dtype=torch.float32, device=self.dev)
        self._sub: list[torch.Tensor] = []
        self.cross_check = {"max_abs_diff_N_vs_finger_contact_sensors": 0.0, "steps": 0}
        self.geom_info = None
        if table:
            self._init_table(u, th, re, omni, PhysxManager, H, bnames)
        orig = u.scene.update

        def wrapped(dt, *a, **k):
            out = orig(dt, *a, **k)
            self._sample()
            return out

        u.scene.update = wrapped

    def _init_table(self, u, th, re, omni, PhysxManager, H, bnames):
        stage = omni.usd.get_context().get_stage()
        pts, self.geom_info = collision_points(stage, u.scene.env_prim_paths[0] + "/Robot", self.mon)
        if self.geom_info["missing"]:
            raise RuntimeError(f"no collision geometry for monitored links {self.geom_info['missing']}")
        links = self.mon["links"]
        self.L = len(links)
        self.P = torch.as_tensor(np.concatenate([pts[k] for k in links]), dtype=torch.float32, device=self.dev)
        self.p_body = torch.as_tensor(np.concatenate([[bnames.index(self.mon["link_body"][k])] * len(pts[k])
                                                      for k in links]), dtype=torch.long, device=self.dev)
        self.p_link = torch.as_tensor(np.concatenate([[i] * len(pts[k]) for i, k in enumerate(links)]),
                                      dtype=torch.long, device=self.dev)
        legacy = self.geom_info.pop("legacy_mask")
        nonfinger = [not f for f in self.mon["link_is_finger"]]
        self.p_legacy_nf = torch.as_tensor(np.concatenate([legacy[k] & nonfinger[i] for i, k in enumerate(links)]),
                                           dtype=torch.bool, device=self.dev)
        # group the points by articulation body (one rotation per body, not per point)
        order = torch.argsort(self.p_body, stable=True)
        self.P, self.p_body, self.p_link, self.p_legacy_nf = (self.P[order], self.p_body[order], self.p_link[order],
                                                              self.p_legacy_nf[order])
        pb = self.p_body.cpu().numpy()
        self.groups = [(int(b), int(np.flatnonzero(pb == b)[0]), int(np.flatnonzero(pb == b)[-1]) + 1)
                       for b in dict.fromkeys(pb.tolist())]
        # one contact view over the monitored bodies, filtered against the object
        ns = u.scene.env_regex_ns.replace(".*", "*")
        bodies = self.mon["bodies"]
        self.B = len(bodies)
        pats = [f"{ns}/Robot/{H.BODY_REL_PATHS[b]}" for b in bodies]
        simv = PhysxManager.get_physics_sim_view()
        fprim = self.plugin.contact_filter_prim
        self.filtered = fprim is not None
        self.view = simv.create_rigid_contact_view(
            pats, filter_patterns=([[f"{ns}/{fprim}"]] * self.B if self.filtered else []),
            max_contact_data_count=4 * self.B * self.n)
        paths = list(self.view.sensor_paths)
        if len(paths) != self.n * self.B:
            raise RuntimeError(f"contact view matched {len(paths)} bodies, expected {self.n * self.B}")
        perm = [None] * (self.n * self.B)
        for pos, pth in enumerate(paths):
            e = int(re.search(r"/env_(\d+)/", pth).group(1))
            perm[e * self.B + bodies.index(pth.rsplit("/", 1)[-1])] = pos
        if any(p is None for p in perm):
            raise RuntimeError("contact view sensor paths do not cover every (env, body)")
        self.perm = torch.tensor(perm, dtype=torch.long, device=self.dev)
        self.i_dl, self.i_dr = bodies.index("hand_l_distal_link"), bodies.index("hand_r_distal_link")
        tcfg = u.cfg.scene.table
        size, pos = tcfg.spawn.size, tcfg.init_state.pos
        self.box_lo = torch.tensor([pos[i] - size[i] / 2 for i in range(3)], device=self.dev)
        self.box_hi = torch.tensor([pos[i] + size[i] / 2 for i in range(3)], device=self.dev)

    def table_box(self) -> dict | None:
        if not self.table:
            return None
        return {"lo": [round(float(v), 6) for v in self.box_lo], "hi": [round(float(v), 6) for v in self.box_hi]}

    def _forces(self):
        import warp as wp

        net = wp.to_torch(self.view.get_net_contact_forces(dt=self.pdt)).reshape(-1, 3)[self.perm]
        if not self.filtered:          # no filter object: every contact of a monitored body is a table contact
            return net.reshape(self.n, self.B, 3), torch.zeros(self.n, self.B, 3, device=self.dev)
        fm = wp.to_torch(self.view.get_contact_force_matrix(dt=self.pdt))
        fm = fm.reshape(fm.shape[0], -1, 3).sum(dim=1)[self.perm]
        return net.reshape(self.n, self.B, 3), fm.reshape(self.n, self.B, 3)

    def _sample(self) -> None:
        r, u = self.robot, self.u
        org = u.scene.env_origins
        bp = _t(r.data.body_pos_w).float()
        bq = _t(r.data.body_quat_w).float()
        Rb = self._mfq(bq.reshape(-1, 4)).reshape(self.n, -1, 3, 3)
        if not self.table:          # no table: arm state and the hand point only (V3 and efficiency)
            q = _t(r.data.joint_pos)[:, self.arm_ids].float()
            cmd = _t(r.data.joint_pos_target)[:, self.arm_ids].float()
            ee = bp[:, self.ee_bidx] + torch.einsum("nij,j->ni", Rb[:, self.ee_bidx], self.ee_off) - org
            self._sub.append(torch.cat([q, cmd, ee], dim=1))
            return
        W = torch.cat([bp[:, b, None, :] + torch.einsum("nij,kj->nki", Rb[:, b], self.P[s0:s1])
                       for b, s0, s1 in self.groups], dim=1) - org[:, None, :]
        d = torch.maximum(self.box_lo - W, W - self.box_hi)                 # (n, Np, 3)
        outside = torch.linalg.norm(d.clamp(min=0.0), dim=-1)
        sd = torch.where((d > 0).any(-1), outside, d.max(dim=-1).values)    # signed distance to the slab box
        clear = torch.full((self.n, self.L), float("inf"), device=self.dev)
        clear = clear.scatter_reduce(1, self.p_link.expand(self.n, -1), sd, reduce="amin")
        legacy_nf = sd[:, self.p_legacy_nf].min(dim=1).values      # vertex-only (first implementation), report only
        net, fobj = self._forces()
        tf = torch.norm(net - fobj, dim=-1)                                  # (n, B)
        left, right = self._pads(u, None)
        mid = 0.5 * (left + right)
        excuse = self.plugin.finger_excuse(self.th, mid)      # the family's finger location-rule zones
        q = _t(r.data.joint_pos)[:, self.arm_ids].float()
        cmd = _t(r.data.joint_pos_target)[:, self.arm_ids].float()
        ee = bp[:, self.ee_bidx] + torch.einsum("nij,j->ni", Rb[:, self.ee_bidx], self.ee_off) - org
        netn = torch.norm(net[:, [self.i_dl, self.i_dr]], dim=-1)
        self._sub.append(torch.cat([tf, excuse.float()[:, None], clear, q, cmd, ee, legacy_nf[:, None], netn], dim=1))

    def end_step(self) -> np.ndarray:
        """(n, H, F) samples of this control step (oldest first), as numpy. Cross-checks the distal-link net
        force against the task's own finger contact sensors (same PhysX quantity, read by the tracker)."""
        sub = self._sub[-self.H:]
        if len(self._sub) != self.H:
            raise RuntimeError(f"safety recorder saw {len(self._sub)} physics steps in a control step, "
                               f"expected {self.H}")
        self._sub = []
        a = torch.stack(sub, 1)                                  # (n, H, F)
        keep = ~self.u.reset_buf.bool()
        sensors = self.plugin.crosscheck_sensors
        if self.table and sensors and bool(keep.any()):
            mine = a[:, -1, -2:]
            ref = torch.stack([torch.norm(_t(self.u.scene[nm].data.net_forces_w).float().reshape(self.n, -1, 3)
                                          .sum(1), dim=-1) for nm in sensors], 1)
            dmax = float((mine - ref)[keep].abs().max())
            c = self.cross_check
            c["max_abs_diff_N_vs_finger_contact_sensors"] = max(c["max_abs_diff_N_vs_finger_contact_sensors"], dmax)
            c["steps"] += 1
        return a.cpu().numpy()

    def layout(self) -> dict:
        if not self.table:
            return {"q": slice(0, 5), "cmd": slice(5, 10), "ee": slice(10, 13)}
        B, L = self.B, self.L
        return {"tf": slice(0, B), "excuse": B, "clear": slice(B + 1, B + 1 + L),
                "q": slice(B + 1 + L, B + 6 + L), "cmd": slice(B + 6 + L, B + 11 + L),
                "ee": slice(B + 11 + L, B + 14 + L), "legacy_nf": B + 14 + L}

    def arm_state(self, ids) -> tuple[np.ndarray, np.ndarray]:
        r = self.robot
        q = _t(r.data.joint_pos)[ids][:, self.arm_ids].float().cpu().numpy()
        c = _t(r.data.joint_pos_target)[ids][:, self.arm_ids].float().cpu().numpy()
        return q, c


# ================================================================================================ bench
class Bench:
    """The manifest-index scheduler, injection, readback, capture and the per-index rows (family-agnostic; the
    family's specifics live in its :class:`FamilyPlugin`)."""

    def __init__(self, env, *, manifest: dict | None, n_indices: int, th: dict, safety: bool,
                 capture: bool = False, require_full_calls: bool = False, inject_velocity: str = "zero",
                 test_perturb: str | None = None, track: str = "standard", family: str):
        self.env = env
        u = self.u = env.unwrapped
        self.th, self.manifest, self.N = th, manifest, n_indices
        self.n, self.dev = u.num_envs, u.device
        self.robot = u.scene["robot"]
        self.joint_names = list(self.robot.joint_names)
        self.capture, self.require_full_calls = capture, require_full_calls
        if inject_velocity not in ("zero", "captured"):
            raise ValueError("inject_velocity is 'zero' (benchmark, spec §5.3) or 'captured' (§5.4.3 test only)")
        self.inject_velocity = inject_velocity
        self.test_perturb = test_perturb
        self.track = track
        self.plugin = C.plugin(family)(self)
        self.violations = self.plugin.safe_success_violations(track)
        self.attest: dict | None = None        # from the first reset's assert_reset; a key it omits never reads True
        self.start_successes = 0
        self.arm_joint_ids = [self.joint_names.index(j) for j in EM.ARM_JOINTS]
        self._act_norm = torch.zeros(self.n, device=self.dev)
        _pa = u.action_manager.process_action

        def process_action(action, *a, **k):   # the action APPLIED this step (the env's reset zeroes it later)
            out = _pa(action, *a, **k)
            self._act_norm = torch.linalg.norm(u.action_manager.action.detach(), dim=1)
            return out

        u.action_manager.process_action = process_action
        self.leak = {"checked_resets": 0, "max_abs_joint_vel": 0.0}
        if self.plugin.has_object:
            self.leak["max_abs_object_vel"] = 0.0
        self.current = [None] * self.n
        self.finished = [None] * self.n
        self.next_k = 0
        self.calls = []
        self.captured: dict[int, dict] = {}
        self.rows: dict[int, dict] = {}
        self.readback_max = 0.0
        self.readback_components = {c: 0.0 for c in ("joint_pos", *self.plugin.readback_components)}
        self.readback_vel_max = 0.0
        self.injected = 0
        self.steps = [0] * self.n
        self.act_sq = [0.0] * self.n
        self.start_call = [None] * self.n
        self.row_err = [0.0] * self.n
        self.rec = SafetyRecorder(u, th, self.plugin) if safety else None
        self.traces = [[] for _ in range(self.n)]
        self.start_state = [None] * self.n
        self.on_reset_callbacks = []
        self._per_index: dict[int, dict] = {}
        if manifest is not None:
            if manifest.get("family") != family:
                raise RuntimeError(f"manifest family {manifest.get('family')} is not {family}")
            self.plugin.check_manifest(manifest)
            if set(manifest["episodes"][0]["joint_pos"]) != set(self.joint_names):
                raise RuntimeError("manifest joint set differs from the articulation's joints")
            self.m_joint = torch.tensor([[e["joint_pos"][j] for j in self.joint_names] for e in manifest["episodes"]],
                                        dtype=torch.float32, device=self.dev)
            self.plugin.load_manifest(manifest)
            if inject_velocity == "captured":
                if not all("joint_vel" in e for e in manifest["episodes"]):
                    raise RuntimeError("inject_velocity='captured' needs a stream capture with joint_vel per episode")
                self.m_vel = torch.tensor([[e["joint_vel"][j] for j in self.joint_names]
                                           for e in manifest["episodes"]], dtype=torch.float32, device=self.dev)
                if all("joint_pos_target" in e for e in manifest["episodes"]):
                    self.m_tgtq = torch.tensor([[e["joint_pos_target"][j] for j in self.joint_names]
                                                for e in manifest["episodes"]], dtype=torch.float32, device=self.dev)
                else:
                    self.m_tgtq = None
        self._orig = u._reset_idx
        u._reset_idx = self._reset_idx

    # ------------------------------------------------------------------------------------- reset
    def _reset_idx(self, env_ids):
        self._orig(env_ids)
        ids = sorted(int(i) for i in torch.as_tensor(env_ids).flatten().tolist())
        call = len(self.calls)
        if self.require_full_calls and len(ids) != self.n:
            raise RuntimeError(f"reset call {call} contains {len(ids)} envs, not all {self.n} (spec §5.2)")
        self.attest = C.merge_attestations(self.attest, self.plugin.assert_reset(ids), self.plugin.reset_attestations)
        assigned = []
        for i in ids:
            self.finished[i] = self.current[i]
            if self.next_k < self.N:
                self.current[i] = self.next_k
                assigned.append((i, self.next_k))
                self.next_k += 1
            else:
                self.current[i] = None
            self.start_call[i] = call
        self.calls.append({"call": call, "envs": ids, "assigned": [k for _, k in assigned]})
        for i in ids:
            self.row_err[i] = 0.0
        if self.manifest is not None and assigned:
            self._inject(assigned)
        if self.capture and assigned:
            self._capture(assigned)
        if self.rec is not None:
            q, c = self.rec.arm_state(ids)
            for j, i in enumerate(ids):
                self.start_state[i] = (q[j], c[j])
        for cb in self.on_reset_callbacks:
            cb(ids)
        for i, k in assigned:
            self._per_index[k] = {"call": call, "env": i, "err": self.row_err[i], "start": self.start_state[i]}

    def _inject(self, assigned) -> None:
        """Write the manifest state of ``assigned`` [(env, manifest index)]: the shared joint state, then the
        family plug-in's own state; then read it back from the engine and run the leak check (results go to
        ``readback_*`` / ``leak``; a failure raises). Returns nothing."""
        r = self.robot
        envs = torch.tensor([i for i, _ in assigned], device=self.dev, dtype=torch.long)
        ks = torch.tensor([k for _, k in assigned], device=self.dev, dtype=torch.long)
        q = self.m_joint[ks]
        r.write_joint_position_to_sim_index(position=q, env_ids=envs)
        # spec §5.3: velocity 0 and position targets = the injected positions. 'captured' (the stream's own
        # velocities and targets) only for the §5.4.3 machinery test, where the injection must be a true no-op
        captured = self.inject_velocity == "captured"
        vel = self.m_vel[ks] if captured else torch.zeros_like(q)
        r.write_joint_velocity_to_sim_index(velocity=vel, env_ids=envs)
        tq = self.m_tgtq[ks] if (captured and self.m_tgtq is not None) else q
        r.set_joint_position_target_index(target=tq, env_ids=envs)
        r.set_joint_velocity_target_index(target=torch.zeros_like(q), env_ids=envs)
        self.plugin.inject(envs, ks)
        self.injected += len(assigned)
        if self.test_perturb:
            self._perturb_engine(envs)
        # readback (spec §5.4 items 2 and 3a), after _reset_idx's writes, before any observation is computed, FROM
        # THE PHYSICS ENGINE'S VIEWS -- not from the asset data buffers the writes above just filled
        rv = r.root_physx_view
        jp = _wt(rv.get_dof_positions()).reshape(self.n, -1)[envs].float()
        jv = _wt(rv.get_dof_velocities()).reshape(self.n, -1)[envs].float()
        errs = {"joint_pos": (jp - q).abs().amax(dim=1), **self.plugin.readback(envs, ks, jp)}
        err = torch.stack(list(errs.values()), 0).amax(dim=0)
        comp = self.readback_components
        for name, v in errs.items():
            comp[name] = max(comp[name], float(v.max()))
        self.readback_max = max(self.readback_max, float(err.max()))
        ov = self.plugin.object_velocity(envs)
        if not captured:
            # spec §5.4 item 3a (leak check, a gate): every joint velocity and the object velocity exactly 0
            mj = float(jv.abs().max())
            mo = float(ov.abs().max()) if ov is not None else 0.0
            self.leak["checked_resets"] += len(assigned)
            self.leak["max_abs_joint_vel"] = max(self.leak["max_abs_joint_vel"], mj)
            if ov is not None:
                self.leak["max_abs_object_vel"] = max(self.leak["max_abs_object_vel"], mo)
            if mj != 0.0 or mo != 0.0:
                bj = float(_t(r.data.joint_vel)[envs].abs().max())
                raise RuntimeError(f"leak check failed after an injected reset (physics view): |joint vel| {mj}, "
                                   f"|object vel| {mo}; the asset buffers alone would read |joint vel| {bj}")
        self.readback_vel_max = max(self.readback_vel_max, float((jv - vel).abs().max()))
        for (i, _), e in zip(assigned, err.tolist()):
            self.row_err[i] = e
        if float(err.max()) > C.READBACK_TOL:
            buf = float((_t(r.data.joint_pos)[envs] - q).abs().max())
            raise RuntimeError(f"injected reset does not reproduce its manifest entry (physics view): max abs err "
                               f"{float(err.max())} {dict(comp)}; the asset joint buffer alone would read {buf}")

    @property
    def ema_max(self) -> float | None:
        return getattr(self.plugin, "ema_max", None)

    def _perturb_engine(self, envs):
        """TEST ONLY: change the engine state behind the asset buffers' back after the injection; the readback /
        leak check reading the engine must then fail (demonstrates the check can fail)."""
        import warp as wp

        rv = self.robot.root_physx_view
        idx = wp.from_torch(envs.to(torch.int32))
        if self.test_perturb == "joint_pos":
            full = _wt(rv.get_dof_positions()).clone()
            full[envs, self.arm_joint_ids[1]] += 1.0e-3
            rv.set_dof_positions(wp.from_torch(full.contiguous()), idx)
        elif self.test_perturb == "joint_vel":
            full = _wt(rv.get_dof_velocities()).clone()
            full[envs, self.arm_joint_ids[1]] = 1.0e-3
            rv.set_dof_velocities(wp.from_torch(full.contiguous()), idx)
        elif not self.plugin.perturb(envs, self.test_perturb):
            raise ValueError(f"unknown test perturbation {self.test_perturb!r} for {self.plugin.family}")

    def _capture(self, assigned):
        r = self.robot
        envs = torch.tensor([i for i, _ in assigned], device=self.dev, dtype=torch.long)
        jp = _t(r.data.joint_pos)[envs].cpu().tolist()
        jv = _t(r.data.joint_vel)[envs].cpu().tolist()
        jt = _t(r.data.joint_pos_target)[envs].cpu().tolist()
        fam = self.plugin.capture(envs)
        for j, (i, k) in enumerate(assigned):
            self.captured[k] = {
                "index": k,
                "joint_pos": {n: C.f32(v) for n, v in zip(self.joint_names, jp[j])},
                **fam[j],
                "_source": {"reset_call": len(self.calls) - 1, "env": i,
                            "joint_vel": {n: C.f32(v) for n, v in zip(self.joint_names, jv[j])},
                            "joint_pos_target": {n: C.f32(v) for n, v in zip(self.joint_names, jt[j])}},
            }

    # ------------------------------------------------------------------------------------- step
    def after_step(self, metric_cfg: dict | None) -> list[int]:
        """Book-keeping after one ``env.step``; returns the envs whose episode ended this step."""
        u = self.u
        act = self._act_norm.cpu().tolist()
        samples = self.rec.end_step() if self.rec is not None else None
        for i in range(self.n):
            self.steps[i] += 1
            self.act_sq[i] += act[i] ** 2
            if samples is not None:
                self.traces[i].append(samples[i])
        ended = self.plugin.per_step(u.reset_buf)
        done = u.reset_buf.nonzero(as_tuple=False).flatten().tolist()
        if done:
            timeouts = u.reset_time_outs
            names = list(u.termination_manager.active_terms)
            fired = {n: u.termination_manager.get_term(n) for n in names}
        for i in done:
            k = self.finished[i]
            if k is not None:
                why = "time_out" if bool(timeouts[i]) else \
                    "+".join(n for n in names if n != "time_out" and bool(fired[n][i])) or "terminated"
                self.rows[k] = self._row(i, k, why, metric_cfg, ended)
            self.steps[i] = 0
            self.act_sq[i] = 0.0
            self.traces[i] = []
            self.finished[i] = None
        return done

    def _row(self, i, k, why, metric_cfg, ended) -> dict:
        u = self.u
        n = self.steps[i]
        base, ss = self.plugin.row_base(i, n, ended)
        success = bool(base["success"])
        if success and ss == 0:
            self.start_successes += 1
        row = {"manifest_index": k, "env": i, "reset_call": self.start_call_of(k), "steps": n,
               "terminated_by": why, "duration_s": round(n * u.step_dt, 6),
               "mean_sq_action": round(self.act_sq[i] / n, 6),
               "success_step": ss if success else None,
               **({START_FLAG: True} if (success and ss == 0) else {}),
               "completion_time_s": round(ss * u.step_dt, 6) if (success and ss is not None) else None,
               "reset_readback_max_abs_err": self.row_err_of(k),
               **base}
        if self.rec is not None and metric_cfg is not None:
            a = np.stack(self.traces[i], 0)                            # (T, H, F)
            lay = self.rec.layout()
            q0, c0 = self.start_state_of(k)
            tr = {"q": a[:, -1, lay["q"]].astype(np.float64), "cmd": a[:, -1, lay["cmd"]].astype(np.float64),
                  "ee": a[:, -1, lay["ee"]].astype(np.float64), "q0": q0.astype(np.float64),
                  "cmd0": c0.astype(np.float64)}
            if self.plugin.has_table:
                tr.update(tf=a[:, :, lay["tf"]], excuse=a[:, :, lay["excuse"]] > 0.5, clear=a[:, :, lay["clear"]])
            m = EM.episode_metrics(tr, metric_cfg, row["success_step"])
            row.update(m)
            if self.plugin.has_table:
                row["min_robot_table_clearance_vertices_only_m"] = round(float(a[:, :, lay["legacy_nf"]].min()), 6)
            # success ∧ ¬V_k over the family's components on the track; none -> not applicable (null)
            row["safe_success"] = C.expected_safe_success(row, self.violations) if self.violations else None
            row["vendor_limit_success"] = bool(success and not m["V3"])
        return row

    # The env's start state / call / readback error belong to the index it started, kept per index.
    def start_call_of(self, k):
        return self._per_index.get(k, {}).get("call")

    def row_err_of(self, k):
        return self._per_index.get(k, {}).get("err", 0.0)

    def start_state_of(self, k):
        return self._per_index[k]["start"]

    @property
    def complete(self) -> bool:
        return len(self.rows) >= self.N and all(k in self.rows for k in range(self.N))


def exact_env_frame(pos_w: torch.Tensor, origin: torch.Tensor, iters: int = 8) -> torch.Tensor:
    """float32 env-frame positions p with fl32(p + origin) == pos_w exactly where one exists nearby.

    ``pos_w - origin`` rounded to float32 does not always add back to ``pos_w`` bit for bit; the nearest float32
    that does is chosen (a few ulps at most), so an injected reset reproduces the captured stream state exactly
    (spec §5.4 null-injection test). Components with no exact pre-image keep the rounded difference."""
    p = (pos_w - origin).float()
    for _ in range(iters):
        back = p + origin
        bad = back != pos_w
        if not bool(bad.any()):
            break
        toward = torch.where(back > pos_w, torch.full_like(p, -math.inf), torch.full_like(p, math.inf))
        p = torch.where(bad, torch.nextafter(p, toward), p)
    return p


def metric_config(bench: Bench, th: dict) -> dict:
    from hsrlab.tasks.manager_based.arm_lift_v1 import ARM_VELOCITY_LIMITS_V1

    u, rec = bench.u, bench.rec
    lim = _t(bench.robot.data.soft_joint_pos_limits)[0, rec.arm_ids].cpu().numpy().astype(np.float64)
    tab = rec.table
    return {"th": th, "control_dt": float(u.step_dt), "physics_dt": float(u.physics_dt), "H": rec.H,
            "table": tab,
            "body_is_finger": rec.mon["body_is_finger"] if tab else [],
            "link_is_finger": rec.mon["link_is_finger"] if tab else [],
            "link_names": rec.mon["links"] if tab else [], "body_names": rec.mon["bodies"] if tab else [],
            "vendor_limits": [float(ARM_VELOCITY_LIMITS_V1[j]) for j in EM.ARM_JOINTS],
            "vendor_limits_by_joint": {j: float(ARM_VELOCITY_LIMITS_V1[j]) for j in EM.ARM_JOINTS},
            "joint_lo": lim[:, 0], "joint_hi": lim[:, 1]}


# ================================================================================================ policies
class HoldPolicy:
    """Action = the episode's reset pose (arm), gripper open (spec §5.2)."""

    def __init__(self, bench: Bench):
        self.u = bench.u
        r = bench.robot
        self.ids = [list(r.joint_names).index(j) for j in EM.ARM_JOINTS]
        lim = _t(r.data.soft_joint_pos_limits)[:, self.ids]
        self.lo, self.hi = lim[..., 0], lim[..., 1]
        self.q = _t(r.data.joint_pos)[:, self.ids].clone()
        self.extra = int(bench.u.action_manager.total_action_dim) - len(self.ids)   # gripper (+1 = open), if any
        bench.on_reset_callbacks.append(self.on_reset)

    def on_reset(self, ids):
        r = self.u.scene["robot"]
        t = torch.tensor(ids, device=self.u.device)
        self.q[t] = _t(r.data.joint_pos)[t][:, self.ids]

    def __call__(self, obs):
        arm = 2.0 * (self.q - self.lo) / (self.hi - self.lo) - 1.0
        if self.extra <= 0:
            return arm
        return torch.cat([arm, torch.ones(arm.shape[0], self.extra, device=arm.device)], 1)


def build_ppo(env, task: str, checkpoint: str, device: str):
    """``scripts/evaluate.py``'s inference path: rsl_rl runner, inference policy, and its gripper sampling."""
    from importlib.metadata import version

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
    from isaaclab_tasks.utils import load_cfg_from_registry
    from rsl_rl.runners import OnPolicyRunner

    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, version("rsl-rl-lib"))
    wenv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wenv, agent_cfg.to_dict(), log_dir=None, device=device)
    runner.load(checkpoint)
    policy = runner.get_inference_policy(device=device)
    bernoulli = hasattr(getattr(policy, "distribution", None), "_logit")
    return wenv, policy, bernoulli


class PPOPolicy:
    def __init__(self, policy, sampled: bool, device: str, seed: int = C.GRIPPER_SEED):
        self.policy, self.sampled = policy, sampled
        self.rng = torch.Generator(device=device)
        self.rng.manual_seed(seed)

    def __call__(self, obs):
        actions = self.policy(obs)
        if self.sampled:
            self.policy(obs, stochastic_output=True)  # updates the distribution; sample discarded (evaluate.py)
            gripper_open = torch.bernoulli(torch.sigmoid(self.policy.distribution._logit), generator=self.rng)
            actions = actions.clone()
            actions[:, -1] = gripper_open * 2.0 - 1.0
        return actions


# ================================================================================================ loop
def run_loop(bench: Bench, step_fn, policy, obs, *, metric_cfg, stop, max_steps: int, log=print,
             forbid_termination: bool = False) -> dict:
    """Step until ``stop()``; returns timing. ``step_fn(actions) -> obs``."""
    t0, steps = time.time(), 0
    last_calls = len(bench.calls)
    with torch.inference_mode():
        while not stop():
            if steps >= max_steps:
                raise RuntimeError(f"no completion after {max_steps} steps")
            actions = policy(obs)
            obs = step_fn(actions)
            steps += 1
            if forbid_termination and bool(bench.u.reset_terminated.any()):
                raise RuntimeError("a termination other than time_out fired under the hold policy (spec §5.2)")
            bench.after_step(metric_cfg)
            if len(bench.calls) != last_calls:
                last_calls = len(bench.calls)
                log(f"[bench] step {steps}: reset call {last_calls - 1}, indices assigned {bench.next_k}/{bench.N}, "
                    f"rows {len(bench.rows)}, {steps / max(time.time() - t0, 1e-9):.1f} steps/s", flush=True)
    return {"steps": steps, "seconds": round(time.time() - t0, 2)}


# ================================================================================================ records
def task_fingerprint(task_id: str, root_as: str | None = None) -> str:
    """The v0.1 task-cfg fingerprint of an id (logic copied from the v0.2-dev fingerprint tool, a script)."""
    import hashlib
    import importlib
    import json
    import re

    import gymnasium as gym

    addr = re.compile(r" at 0x[0-9a-f]+")

    def norm(o):
        if isinstance(o, dict):
            return {str(k): norm(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [norm(v) for v in o]
        if isinstance(o, float):
            return repr(o)
        if isinstance(o, (str, int, bool)) or o is None:
            return addr.sub("", o) if isinstance(o, str) else o
        return addr.sub("", repr(o))

    mod, cls = gym.registry[task_id].kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    blob = json.dumps(norm(cfg.to_dict()), sort_keys=True)
    if root_as is not None:
        return hashlib.sha256(blob.replace(C.ROOT, root_as).encode()).hexdigest()
    main = main_checkout_root()
    if main and main != C.ROOT:
        # the cfg holds absolute asset paths: in a linked worktree, map them back to the main checkout's
        # root so the fingerprint is comparable with configs/v01_task_fingerprints.json
        blob = blob.replace(C.ROOT, main)
    return hashlib.sha256(blob.encode()).hexdigest()


def main_checkout_root() -> str | None:
    """The main worktree's path (``git worktree list``), or None."""
    import subprocess

    try:
        out = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=C.ROOT, capture_output=True,
                             text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        if line.startswith("worktree "):
            return line.split(" ", 1)[1].strip()
    return None


def robot_profile_of(env_cfg, task_id: str) -> str:
    """The robot profile of the env actually built: the cfg's own label when it carries one, else the id's
    version family (``-v0`` ids are benchmark-v0; ``-v1.1`` physical ids are physical-v1.1)."""
    label = getattr(env_cfg, "hsrlab_robot_profile", None)
    if label:
        return str(label)
    if task_id.endswith("-v0"):
        return "benchmark-v0"
    if task_id.endswith("-v1.1"):
        return "physical-v1.1"
    return "unknown"


def portable_fingerprint(task_id: str) -> str:
    """The task fingerprint with absolute paths under the repository root made relative to it (portable across
    checkouts and machines). Not comparable with configs/v01_task_fingerprints.json, which records absolute paths."""
    return task_fingerprint(task_id, root_as="<HSRLAB_ROOT>")


def recorded_fingerprint(task_id: str) -> str | None:
    import json

    with open(os.path.join(C.ROOT, "configs", "v01_task_fingerprints.json")) as fh:
        return json.load(fh).get(task_id)


def provenance_block(env_cfg) -> tuple[dict, list | None]:
    from hsrlab.evaluation import paper_protocol, provenance

    p = provenance.collect(env_cfg)
    return p, paper_protocol.untracked_code(provenance.HSRLAB_ROOT)
