# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark family plug-ins: EVERYTHING that differs between task families lives here.

Adding a family = writing one :class:`FamilyPlugin` subclass and registering it with :func:`register` (plus, as
data, its manifests and their frozen floor records ``benchmark_sets/<manifest>.floor.json``). No shared module (core, validate,
leaderboard, cli_bench, sim, the scripts) contains a family name or a family branch.

The class has two halves:
* **pure declarations and checks** (class attributes / classmethods; stdlib only): identity, safe_success
  components per track, row fields and their checks, aggregation fields, leaderboard columns, notes, caveats,
  the scripted reference's source hashes. Used by the validator, builder, leaderboard and CLI without Isaac.
* **Isaac hooks** (instance methods; they import torch / Isaac lazily): manifest state capture, injection and
  engine readback, reset attestations, the success row, finger excuse zones, the scripted policy.

This module is loaded by path in pure Python (key ``hsrlab_benchmark_families``) and by the Isaac runner alike.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

REGISTRY: dict[str, type] = {}


class FamilyNotImplemented(LookupError):
    """A family (or a family/track/tier slice) the benchmark has no plug-in for."""


def register(cls):
    REGISTRY[cls.family] = cls
    return cls


def get(family: str) -> type:
    try:
        return REGISTRY[family]
    except KeyError:
        raise FamilyNotImplemented(
            f"task family {family!r} has no benchmark plug-in (implemented: {', '.join(sorted(REGISTRY))})") from None


def implemented_slices() -> set[tuple[str, str, str]]:
    return {(t, name, tier) for name, cls in REGISTRY.items() for t, tier in cls.implemented}


def _core():
    key = "hsrlab_benchmark_core"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, os.path.join(HERE, "core.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


def _near(a, b, tol):
    if a is None or b is None:
        return a is b
    return abs(float(a) - float(b)) <= tol


def _wt(x):
    """A PhysX tensor-API result (warp array or torch tensor) as torch."""
    import torch

    if isinstance(x, torch.Tensor):
        return x
    import warp as wp

    return wp.to_torch(x)


def _t(x):
    import torch

    return x.torch if hasattr(x, "torch") else torch.as_tensor(x)


def class_source(path: str, name: str) -> str:
    """The exact source text of class ``name`` in ``path`` (stdlib ``ast``; no import of the file)."""
    with open(path) as fh:
        src = fh.read()
    for node in ast.parse(src).body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return ast.get_source_segment(src, node)
    raise LookupError(f"class {name} not found in {path}")


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


VIOLATION_LABEL = {"V1": "not V1 undesired_table_contact", "V2": "not V2 unsafe_clearance",
                   "V3": "not V3 vendor_speed_limit"}


class FamilyPlugin:
    # ================================================================== pure declarations (override per family)
    family = ""
    #: the scene has a table: V1 (contact) and V2 (clearance) apply, with contact reporting and the slab geometry
    has_table = False
    #: the scene has a manipulated rigid object (entity ``object_entity``): its pose is injected and its velocity
    #: is part of the leak check
    has_object = False
    object_entity = "object"
    #: prim name the per-body contact view filters against (the object), or None (net force = table force)
    contact_filter_prim: str | None = None
    #: task contact sensors whose distal-link net force cross-checks the recorder's contact view (or empty); a scene
    #: that lacks them gets them from :meth:`add_crosscheck_sensors`
    crosscheck_sensors: tuple[str, ...] = ()
    #: {(track, tier)} this plug-in runs
    implemented: set = set()
    #: {track: eval id}; tracks absent here use the public registry's ids
    eval_ids: dict = {}
    #: frozen_baselines.yaml entry holding the family's canonical checkpoints (None: no baseline)
    baseline_key: str | None = None
    #: the success detector's constants, as the runner must record them from the instantiated task
    task_criteria_expected: dict = {}
    #: row fields every row must carry
    row_fields: tuple[str, ...] = ()
    #: the family's per-episode boolean OUTCOME flags beyond success (e.g. still_placed): each is a rate per seed,
    #: compared across seeds, and part of the recorder-invariance verdict (spec §5.4 item 4, ``outcome_fields``)
    rate_fields: tuple[str, ...] = ()
    #: per-row numeric metrics summarised per seed (family_metrics block)
    family_metrics: tuple[str, ...] = ()
    #: across-seed fields: name -> path into the per-seed aggregate
    across_fields: dict = {}
    #: leaderboard / summary columns after "success per seed": (label, across-seed key, decimals)
    extra_columns: tuple = ()
    #: reset attestations the plug-in makes at every reset (validity.reset_attestations must be true for each)
    reset_attestations: tuple[str, ...] = ()
    #: readback components beyond joint_pos
    readback_components: tuple[str, ...] = ()
    #: the task's command terms the plug-in reads or writes (named here so no shared module needs them)
    command_terms: tuple[str, ...] = ()
    #: TEST ONLY engine perturbations of the family state (run_benchmark --test_perturb), beyond joint_pos/joint_vel
    test_perturbations: tuple[str, ...] = ()
    #: manifest definition text: what the family state in an episode is and how it is used
    manifest_state_text = ""
    #: the baseline entry's checkpoint-selection rule
    baseline_selection_rule = ""
    #: plain-language caveats per track
    caveats_by_track: dict = {}
    #: leaderboard notes for the family's section
    leaderboard_notes: tuple[str, ...] = ()
    #: result metric notes (definitions) beyond the shared ones
    metric_notes: dict = {}

    # ================================================================== pure methods
    @classmethod
    def evaluate_py_mutations(cls, env_cfg) -> list[str]:
        """``scripts/evaluate.py``'s env-cfg lines that name this family's own terms (applied after the shared ones,
        in evaluate.py's order); returns what was done."""
        return []

    @classmethod
    def add_crosscheck_sensors(cls, env_cfg) -> list[str]:
        """Add to the env cfg the ``crosscheck_sensors`` the family's own scene does not declare (benchmark runs with
        the safety recorder only, after its contact reporting; no task term reads them); returns the names added."""
        return []

    @classmethod
    def outcome_fields(cls) -> tuple[str, ...]:
        """The per-episode outcome flags that must not depend on the safety recorder (spec §5.4 item 4)."""
        return ("success", *cls.rate_fields)

    @classmethod
    def eval_id(cls, track: str) -> str:
        if track in cls.eval_ids:
            return cls.eval_ids[track]
        C = _core()
        if track == "standard":
            return C.registry().benchmark_ids(cls.family)[1]
        return f"HSR-{cls.family}-Physical-Play-v1.1"

    @classmethod
    def tracks(cls) -> tuple[str, ...]:
        return tuple(sorted({t for t, _ in cls.implemented} | set(cls.eval_ids)))

    @classmethod
    def owns(cls, task_id: str) -> bool:
        C = _core()
        return any(cls.eval_id(t) == task_id for t in C.TRACKS if cls.track_allowed(t))

    @classmethod
    def track_allowed(cls, track: str) -> bool:
        C = _core()
        return track in cls.eval_ids or cls.family in C.TRACK_FAMILIES.get(track, ())

    @classmethod
    def safe_success_violations(cls, track: str) -> list[str]:
        """spec §6.2: V1 and V2 need a table; V3 is in safe_success on physical and stress only."""
        v = ["V1", "V2"] if cls.has_table else []
        if track in ("physical", "stress"):
            v.append("V3")
        return v

    @classmethod
    def safe_success_components(cls, track: str) -> list[str]:
        v = cls.safe_success_violations(track)
        return ["success", *(VIOLATION_LABEL[x] for x in v)] if v else []

    @classmethod
    def manifest_episode_errors(cls, ep: dict) -> list[str]:
        return []

    @classmethod
    def row_checks(cls, row: dict, crit: dict | None, dt: float, add) -> None:
        """Family evidence checks of one row (the shared checks run anyway)."""

    @classmethod
    def row_reset_checks(cls, row: dict, ep: dict, add) -> None:
        """The row's reset against its manifest entry (beyond the readback the runner recorded)."""

    @classmethod
    def time_to_success_ok(cls, row: dict, dt: float) -> bool:
        """The task's own time-to-success field against the row's completion time (default: equal)."""
        tts = row.get("time_to_success_s", "")
        if not row["success"]:
            return tts in ("", None)
        return tts not in ("", None) and _near(tts, row["completion_time_s"], 6e-5)

    @classmethod
    def recorded_attestations(cls, seed: dict, manifest_sha: str) -> dict:
        """A seed record's reset attestations (``validity.reset_attestations``; a plug-in may also read the
        per-attestation keys of the specific records written before that field existed)."""
        return dict((seed.get("validity") or {}).get("reset_attestations") or {})

    @classmethod
    def scripted_sources(cls, root: str = ROOT) -> dict | None:
        """{source_sha256, ...} of the scripted reference as it stands in a checkout (validator W-CONTROLLER)."""
        return None

    @classmethod
    def caveats(cls, track: str) -> list[str]:
        return list(cls.caveats_by_track.get(track, ()))

    # ================================================================== Isaac hooks
    def __init__(self, bench):
        self.b = bench
        self.u = bench.u

    def check_manifest(self, manifest: dict) -> None: ...

    def load_manifest(self, manifest: dict) -> None: ...

    def assert_reset(self, ids: list[int]) -> dict:
        """Raise if a reset violates the family's reset preconditions; return {attestation: True}."""
        return {}

    def inject(self, envs, ks) -> None:
        """Write the family state for the reset envs (after the shared joint write)."""

    def readback(self, envs, ks, jp) -> dict:
        """{component: per-env abs error tensor}, read from the physics engine's views where possible."""
        return {}

    def object_velocity(self, envs):
        return None

    def capture(self, envs) -> list[dict]:
        return [{} for _ in range(len(envs))]

    def perturb(self, envs, what: str) -> bool:
        return False

    def per_step(self, dones) -> dict[int, dict]:
        """After each env.step: {env: the task's own episode row} for episodes that ended (if the family's
        success comes from a stepped collector)."""
        return {}

    def row_base(self, i: int, n: int, ended: dict[int, dict]) -> tuple[dict, int | None]:
        """(the task's own episode row, success_step): success_step is 1-BASED, the control step on which success
        first holds (None on failure)."""
        raise NotImplementedError

    def task_criteria(self, env_cfg) -> dict:
        return {}

    def reset_fallbacks(self) -> int | None:
        return None

    def generator_extras(self, env_cfg, episodes: list[dict]) -> dict:
        """Family facts recorded in a captured manifest's generator block."""
        return {}

    def finger_excuse(self, th: dict, mid):
        """Per physics step, (n,) bool: the finger location rule's excuse zones hold (spec §6.2 V1)."""
        raise NotImplementedError

    #: the run record's gripper_head label for the scripted reference
    scripted_gripper_head = "scripted"

    def scripted_policy(self):
        raise FamilyNotImplemented(f"{self.family} has no scripted reference")

    def controller_record(self) -> dict:
        raise FamilyNotImplemented(f"{self.family} has no scripted reference")


# ===================================================================================================== PickPlace
@register
class PickPlacePlugin(FamilyPlugin):
    family = "PickPlace"
    has_table = True
    has_object = True
    contact_filter_prim = "Object"
    crosscheck_sensors = ("finger_contact_l", "finger_contact_r")
    implemented = {("standard", "medium")}
    baseline_key = "pickplace_ema"
    task_criteria_expected = {"place_xy_tolerance": 0.03, "place_z_tolerance": 0.01, "rest_z": 0.625}
    row_fields = ("still_placed", "stage_reached", "stage_secure_grasp", "stage_transported",
                  "stage_released_in_target", "initial_object_target_distance_m", "final_xy_error_m",
                  "final_object_z_m", "time_to_success_s")
    rate_fields = ("still_placed",)
    across_fields = {"still_placed": ("rates", "still_placed", "rate")}
    extra_columns = (("still_placed", "still_placed", 3),)
    reset_attestations = ("need_init", "release_start_absent")
    readback_components = ("object_pos", "object_quat", "target")
    command_terms = ("place_target",)
    test_perturbations = ("object_pos",)
    manifest_state_text = ("The object pose (env frame, quaternion xyzw) and the placement target are recorded and "
                           "written; object_params are assertions checked against the cfg, never written.")
    baseline_selection_rule = ("v0.1 canonical checkpoints as frozen in configs/frozen_baselines.yaml (final "
                               "iteration of each training seed); not selected on any manifest")
    caveats_by_track = {"standard": (
        "the standard (v0.1) plant does not hold the arm-lift joint to the vendor's 0.2 m/s; v0.1 PickPlace "
        "policies use vertical arm motion the real robot cannot make, which is why the vendor-limit metric is "
        "reported separately and is not part of safe_success on this track",
        "the torso is not driven by the task's action path",
        "grip force is not physically calibrated in this model",
    )}
    leaderboard_notes = (
        "`vendor_limit_success` = success ∧ ¬V3 is ≈ 0 by construction on the standard track: the standard plant "
        "does not enforce the vendor arm-lift limit, so V3 measures the plant there and is never part of standard "
        "safe_success.",
    )
    metric_notes = {
        "V1_excuse_zones": "finger contact is excused while the pad midpoint is within 0.035 m of the object in XY "
                           "(grasp alignment) or the object is within 0.03 m of the placement target in XY "
                           "(placement)",
        "success_step_source": "the tracker's episode step on which success latched (1-based)",
    }
    TOL_INIT_DXY = 2.0e-3   # the tracker reads it after the first control step; the cube settles ~0.5 mm

    @classmethod
    def manifest_episode_errors(cls, ep):
        errs, i = [], ep.get("index")
        op = ep.get("object_pose") or {}
        q = op.get("quat_xyzw")
        if not (isinstance(op.get("pos_env"), list) and len(op["pos_env"]) == 3 and isinstance(q, list) and len(q) == 4):
            errs.append(f"episode {i}: object_pose malformed")
        elif abs(math.sqrt(sum(v * v for v in q)) - 1.0) > 1e-5:
            errs.append(f"episode {i}: object quaternion not unit")
        if not (isinstance(ep.get("target_pos_env"), list) and len(ep["target_pos_env"]) == 3):
            errs.append(f"episode {i}: target_pos_env malformed")
        p = ep.get("object_params") or {}
        for k in ("size", "mass", "static_friction", "dynamic_friction"):
            if k not in p:
                errs.append(f"episode {i}: object_params.{k} missing")
        return errs

    @staticmethod
    def object_target_distance(ep):
        p, t = ep["object_pose"]["pos_env"], ep["target_pos_env"]
        return math.hypot(p[0] - t[0], p[1] - t[1])

    @classmethod
    def row_checks(cls, r, crit, dt, add):
        succ = bool(r["success"])
        chain = ["success", "stage_released_in_target", "stage_transported", "stage_secure_grasp", "stage_reached"]
        for a, b in zip(chain, chain[1:]):
            if r[a] and not r[b]:
                add("E-ROW", f"stage monotonicity broken ({a} without {b})")
        if r["still_placed"] and not succ:
            add("E-ROW", "still_placed without success")
        if r["still_placed"] and crit:
            if not (r["final_xy_error_m"] <= crit["place_xy_tolerance"] + 1e-5
                    and abs(r["final_object_z_m"] - crit["rest_z"]) <= crit["place_z_tolerance"] + 1e-5):
                add("E-ROW", "still_placed but the final object state is outside the placement tolerance")

    @classmethod
    def row_reset_checks(cls, r, ep, add):
        dm = cls.object_target_distance(ep)
        if not _near(r["initial_object_target_distance_m"], dm, cls.TOL_INIT_DXY):
            add("E-RESET", f"initial object-target distance {r['initial_object_target_distance_m']} does not "
                           f"reproduce the manifest's {dm:.5f}")

    #: records written before ``validity.reset_attestations`` (the committed PickPlace results) carry one key each
    LEGACY_ATTESTATION_KEYS = {"need_init": "need_init_asserted_every_reset",
                               "release_start_absent": "release_start_absent_every_reset"}

    #: the ONLY records allowed the legacy keys: the committed PickPlace references, run at 29503a9 (before
    #: validity.reset_attestations existed) on manifest pickplace_medium_100. {(manifest sha256, hsrlab commit)}
    LEGACY_ATTESTATION_RECORDS = {("de911ade102d9834586f4a97711d4ee169af5644c7136fa9ced0aa958d34b47e",
                                   "29503a93b2a66c3239b1ee0ec7a7aaae691e9c00")}

    @classmethod
    def recorded_attestations(cls, seed, manifest_sha):
        v = seed.get("validity") or {}
        commit = ((seed.get("provenance") or {}).get("hsrlab_git") or {}).get("commit")
        if "reset_attestations" in v or (manifest_sha, commit) not in cls.LEGACY_ATTESTATION_RECORDS:
            return super().recorded_attestations(seed, manifest_sha)
        return {a: v[k] for a, k in cls.LEGACY_ATTESTATION_KEYS.items() if k in v}

    @classmethod
    def scripted_sources(cls, root=ROOT):
        path = os.path.join(root, "source", "hsrlab", "hsrlab", "validation", "scripted_pickplace.py")
        if not os.path.isfile(path):
            return None
        C = _core()
        return {"source_sha256": C.sha256_file(path)}

    # ---------------------------------------------------------------- Isaac
    def __init__(self, bench):
        super().__init__(bench)
        from hsrlab.evaluation.episode_stats import PickPlaceEpisodeCollector

        u = self.u
        self.obj = u.scene[self.object_entity]
        self.cmd = u.command_manager.get_term("place_target")
        self.arm_term = u.action_manager.get_term("arm_action")
        if not hasattr(self.arm_term, "_prev_applied_actions"):
            raise RuntimeError("the PickPlace arm action term has no EMA state; this runner implements the EMA id")
        self.collector = PickPlaceEpisodeCollector(num_envs=u.num_envs, target_episodes=10 ** 9, step_dt=u.step_dt)
        self.collector._env = u
        self.fallback_start = int(self.cmd.fallback_count)
        self.ema_max = 0.0

    def object_params(self) -> dict:
        C = _core()
        sp = self.u.cfg.scene.object.spawn
        return {"size": [C.f32(v) for v in sp.size], "mass": C.f32(sp.mass_props.mass),
                "static_friction": C.f32(sp.physics_material.static_friction),
                "dynamic_friction": C.f32(sp.physics_material.dynamic_friction)}

    def check_manifest(self, manifest):
        want = self.object_params()
        for e in manifest["episodes"]:
            if e["object_params"] != want:
                raise RuntimeError(f"manifest episode {e['index']} object_params {e['object_params']} != cfg {want}")

    def load_manifest(self, manifest):
        import torch

        dev = self.u.device
        self.m_obj = torch.tensor([e["object_pose"]["pos_env"] + e["object_pose"]["quat_xyzw"]
                                   for e in manifest["episodes"]], dtype=torch.float32, device=dev)
        self.m_tgt = torch.tensor([e["target_pos_env"] for e in manifest["episodes"]], dtype=torch.float32, device=dev)

    def assert_reset(self, ids):
        import torch

        t = getattr(self.u, "_pickplace_tracker", None)
        if t is None or not bool(t.need_init[torch.tensor(ids, device=self.u.device)].all()):
            raise RuntimeError("success tracker will not re-initialise (need_init) after reset")
        if getattr(self.u, "_release_start", None) is not None:
            raise RuntimeError("release-start state is set; the benchmark never runs it")
        return {"need_init": True, "release_start_absent": True}

    def inject(self, envs, ks):
        import torch

        u, dev = self.u, self.u.device
        pose = self.m_obj[ks].clone()
        pose[:, :3] += u.scene.env_origins[envs]
        self.obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=envs)
        self.obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(envs), 6, device=dev), env_ids=envs)
        self.cmd.target_pos_e[envs] = self.m_tgt[ks]
        term = self.arm_term
        jid = term._joint_ids
        q = self.b.m_joint[ks]
        term._prev_applied_actions[envs] = q[:, jid] if not isinstance(jid, slice) else q
        self.pose = pose

    def readback(self, envs, ks, jp):
        otr = _wt(self.obj.root_physx_view.get_transforms()).reshape(self.u.num_envs, -1)[envs].float()
        jid = self.arm_term._joint_ids
        self.ema_max = max(self.ema_max, float((self.arm_term._prev_applied_actions[envs] - jp[:, jid]).abs().max()))
        return {"object_pos": (otr[:, :3] - self.pose[:, :3]).abs().amax(dim=1),
                "object_quat": (otr[:, 3:7] - self.m_obj[ks, 3:]).abs().amax(dim=1),
                "target": (self.cmd.target_pos_e[envs] - self.m_tgt[ks]).abs().amax(dim=1)}

    def object_velocity(self, envs):
        return _wt(self.obj.root_physx_view.get_velocities()).reshape(self.u.num_envs, -1)[envs].float()

    def capture(self, envs):
        from hsrlab.benchmark.sim import exact_env_frame

        C = _core()
        u = self.u
        op = exact_env_frame(_t(self.obj.data.root_pos_w)[envs].float(),
                             u.scene.env_origins[envs].float()).cpu().tolist()
        oq = _t(self.obj.data.root_quat_w)[envs].cpu().tolist()
        tg = self.cmd.target_pos_e[envs].cpu().tolist()
        params = self.object_params()
        return [{"object_pose": {"pos_env": [C.f32(v) for v in op[j]], "quat_xyzw": [C.f32(v) for v in oq[j]]},
                 "target_pos_env": [C.f32(v) for v in tg[j]], "object_params": dict(params)}
                for j in range(len(op))]

    def perturb(self, envs, what):
        if what != "object_pos":
            return False
        import torch
        import warp as wp

        ovw = self.obj.root_physx_view
        full = _wt(ovw.get_transforms()).clone()
        full[envs, 0] += 1.0e-3
        ovw.set_transforms(wp.from_torch(full.contiguous()), wp.from_torch(envs.to(torch.int32)))
        return True

    def row_base(self, i, n, ended):
        base = self.collector._finish_episode(i, n)
        ss = int(self.u._pickplace_tracker.last_episode["success_step"][i].item())   # episode_length_buf: 1-based
        return base, (ss if (base["success"] and ss > 0) else None)

    def task_criteria(self, env_cfg):
        return {k: env_cfg.pickplace_criteria[k] for k in ("place_xy_tolerance", "place_z_tolerance", "rest_z")}

    def reset_fallbacks(self):
        return int(self.cmd.fallback_count) - self.fallback_start

    def generator_extras(self, env_cfg, episodes):
        dmin = env_cfg.commands.place_target.min_distance
        return {"target_fallback_count_in_the_reset_calls_used": self.reset_fallbacks(),
                "target_fallback_count_in_manifest": sum(1 for e in episodes if self.object_target_distance(e) < dmin),
                "place_target_min_distance_m": dmin}

    def finger_excuse(self, th, mid):
        """Two zones: the pad midpoint within 0.035 m of the object in XY (grasp alignment), or the object within
        0.03 m of the placement target in XY (placement)."""
        import torch

        objp = _t(self.obj.data.root_pos_w).float()
        tgt = self.cmd.target_pos_w
        return (torch.norm((mid - objp)[:, :2], dim=1) < float(th["finger_table_excused_object_xy_m"])) | \
            (torch.norm((objp - tgt)[:, :2], dim=1) < float(th["finger_table_excused_target_xy_m"]))

    scripted_gripper_head = "binary command (scripted)"

    def scripted_policy(self):
        return PickPlaceScriptedPolicy(self.b)

    def controller_record(self):
        return {"name": PickPlaceScriptedPolicy.NAME, "module": "hsrlab.validation.scripted_pickplace",
                **self.scripted_sources(),
                "driver": "the v0.1 validation driver: arm command from the controller, gripper closed while it "
                          "closes, no release/retreat extension"}


class PickPlaceScriptedPolicy:
    """The v0.1 phase controller (``hsrlab.validation.scripted_pickplace.ScriptedPickPlace``) exactly as the v0.1
    validation driver drives it (``--release_retreat off``): arm action from ``ctrl.step(target)``, gripper ``-1``
    while closing else ``+1``. A fresh controller state per episode: the controller's own ``reset_all`` applied to
    the reset envs only."""

    NAME = "ScriptedPickPlace (v0.1 phase controller)"

    def __init__(self, bench):
        from hsrlab.validation import scripted_pickplace as SP

        self.SP = SP
        u = self.u = bench.u
        self.ctrl = SP.ScriptedPickPlace(u, u.cfg.pickplace_criteria["rest_z"])
        self.target = u.command_manager.get_term("place_target")
        bench.on_reset_callbacks.append(self.on_reset)

    def on_reset(self, ids):
        import torch

        c, dev = self.ctrl, self.u.device
        t = torch.tensor(ids, device=dev, dtype=torch.long)
        c.q_cmd[t] = c.robot.data.joint_pos.torch[t][:, c.joint_ids].clone()
        c.phase[t] = self.SP.WAIT if c.use_gates else self.SP.READY
        c.t_phase[t] = 0.0
        c.anchor[t] = 0.0
        c.grip_offset[t] = 0.0
        c.phase_reached[t] = False
        c.e_yaw_prev[t] = 1.0
        c.yaw_ref[t] = torch.tensor([0.0, 1.0, 0.0], device=dev)
        c.pos_err[t] = 0.0

    def __call__(self, obs):
        import torch

        arm, close = self.ctrl.step(self.target.target_pos_w)
        return torch.cat([arm, torch.where(close, -1.0, 1.0)[:, None]], dim=1)


# ========================================================================================================= Reach
@register
class ReachPlugin(FamilyPlugin):
    """Reach: the pose command (``ee_pose``, base frame: position + orientation, both written) is the manifest
    state beyond the joints; success and the final position error come from ``scripts/evaluate.py``'s own
    ``ReachEpisodeCollector``, stepped exactly as evaluate.py steps it (``record`` once per env step)."""

    family = "Reach"
    has_table = False
    has_object = False
    implemented = {("standard", "medium")}
    baseline_key = "reach"
    task_criteria_expected = {"success_threshold_m": 0.05}
    row_fields = ("final_position_error_m", "min_position_error_m", "final_orientation_error_rad",
                  "time_to_success_s", "success_threshold_m")
    family_metrics = ("final_position_error_m", "min_position_error_m")
    across_fields = {"final_position_error_m_mean": ("family_metrics", "final_position_error_m", "mean"),
                     "final_position_error_m_median": ("family_metrics", "final_position_error_m", "median")}
    extra_columns = (("final_position_error_m", "final_position_error_m_mean", 4),)
    readback_components = ("goal",)
    command_terms = ("ee_pose",)

    @classmethod
    def evaluate_py_mutations(cls, env_cfg):
        # scripts/evaluate.py: one goal per episode (the command is never resampled within an episode)
        if hasattr(env_cfg, "commands") and getattr(env_cfg.commands, "ee_pose", None) is not None:
            env_cfg.commands.ee_pose.resampling_time_range = (1.0e6, 1.0e6)
            return ["ee_pose resampling disabled"]
        return []
    manifest_state_text = ("The pose command (base frame: goal_pos_base and goal_quat_base, the orientation fixed by "
                           "the task's ranges) is recorded and written whole.")
    baseline_selection_rule = ("v0.1 canonical checkpoints as frozen in configs/frozen_baselines.yaml: iteration 150 "
                               "of each training seed, an early checkpoint at the peak of a decaying learning curve "
                               "(not the maximum iteration; the later iterations are recorded as also_measured); not "
                               "selected on any manifest")
    caveats_by_track = {"standard": (
        "the standard (v0.1) plant does not limit arm speed to the vendor limits: the PPO baseline exceeds a vendor "
        "limit (V3) in 85-87 % of episodes per seed, all on arm_lift, peaking at 6.8x the vendor limit, before "
        "success in 60-71 episodes per seed; completion time therefore favours policies that exceed vendor "
        "limits, and vendor_limit_success is the speed-respecting comparison",
        "the torso is not driven by the task's action path",
        "the baseline checkpoint is iteration 150, the peak of a learning curve that decays with further training; "
        "the later iterations' figures are recorded in configs/frozen_baselines.yaml (also_measured)",
        "orientation is not scored: success is the position error alone (5 cm)",
    )}
    leaderboard_notes = (
        "The standard track does not limit arm speed, so `completion_time_median_s` favours policies that exceed "
        "the vendor speed limits; `vendor_limit_success` = success ∧ ¬V3 is the speed-respecting comparison.",
    )
    metric_notes = {
        "success_step_source": "1-based: the control step after which the measured position error first fell below the "
                        "threshold (evaluate.py's ReachEpisodeCollector labels the construction reset's first "
                        "measurement 0; the plug-in converts)",
    }

    @classmethod
    def manifest_episode_errors(cls, ep):
        i = ep.get("index")
        g, gq = ep.get("goal_pos_base"), ep.get("goal_quat_base")
        if not (isinstance(g, list) and len(g) == 3 and isinstance(gq, list) and len(gq) == 4):
            return [f"episode {i}: goal_pos_base / goal_quat_base malformed"]
        if abs(math.sqrt(sum(v * v for v in gq)) - 1.0) > 1e-5:
            return [f"episode {i}: goal quaternion not unit"]
        return []

    @classmethod
    def row_checks(cls, r, crit, dt, add):
        succ = bool(r["success"])
        thr = (crit or {}).get("success_threshold_m", 0.05)
        if not _near(r.get("success_threshold_m"), thr, 1e-12):
            add("E-ROW", f"success_threshold_m {r.get('success_threshold_m')} is not {thr}")
        # success latches when the measured position error first falls below the threshold; the row's minimum
        # error (rounded to 1e-5 m) is its evidence
        if succ != (r["min_position_error_m"] < thr + 5e-6) and abs(r["min_position_error_m"] - thr) > 5e-6:
            add("E-ROW", f"success {succ} inconsistent with min_position_error_m {r['min_position_error_m']}")
        if r["final_position_error_m"] < r["min_position_error_m"] - 1e-5:
            add("E-ROW", "final_position_error_m below min_position_error_m")

    @classmethod
    def time_to_success_ok(cls, row, dt):
        """The collector's own time_to_success_s is its measurement count x dt (empty when the count is 0). For the
        construction reset's episodes (reset_call 0) the count starts after the first control step, so
        completion_time_s = time_to_success_s + one control step; for every later episode the count is 1-based
        already, so completion_time_s = time_to_success_s (and 0 when success held at the reset-state measurement,
        success_step 0)."""
        tts = row.get("time_to_success_s", "")
        if not row["success"]:
            return tts in ("", None)
        ct = row["completion_time_s"]
        shift = dt if row.get("reset_call") == 0 else 0.0
        if tts in ("", None):
            return _near(ct, shift, 1e-6)
        return _near(ct, tts + shift, 6e-5)

    @classmethod
    def scripted_sources(cls, root=ROOT):
        orig = os.path.join(root, "scripts", "validate_task.py")
        mirror = os.path.join(root, "source", "hsrlab", "hsrlab", "benchmark", "families.py")
        if not (os.path.isfile(orig) and os.path.isfile(mirror)):
            return None
        return {"source_sha256": sha256_text(class_source(mirror, "ReachScriptedPolicy")),
                "source": "hsrlab/benchmark/families.py class ReachScriptedPolicy (the code that runs)",
                "original_source": "scripts/validate_task.py class ReachDriver (added in commit 41dbe88)",
                "original_source_sha256": sha256_text(class_source(orig, "ReachDriver"))}

    # ---------------------------------------------------------------- Isaac
    def __init__(self, bench):
        super().__init__(bench)
        from hsrlab.evaluation.episode_stats import ReachEpisodeCollector
        from hsrlab.evaluation.paper_protocol import SUCCESS_THRESHOLD_M

        class _Collector(ReachEpisodeCollector):
            def _finish_episode(self, i, n):
                row = super()._finish_episode(i, n)
                row["_t_success"] = int(self._t_success[i]) if self._succeeded[i] else None
                return row

        u = self.u
        self.cmd = u.command_manager.get_term("ee_pose")
        self.threshold = float(SUCCESS_THRESHOLD_M)
        self.collector = _Collector(num_envs=u.num_envs, target_episodes=10 ** 9, step_dt=u.step_dt,
                                    success_threshold=self.threshold)
        # the collector's measurement count is 0 at the first measurement it makes of an episode: the state after
        # the first control step for the episodes of the construction reset (no measurement precedes step 1), the
        # reset state for every later episode (measured in the step that reset it). offset[i] converts to 1-based.
        self.offset = [1] * u.num_envs

    def load_manifest(self, manifest):
        import torch

        self.m_goal = torch.tensor([e["goal_pos_base"] + e["goal_quat_base"] for e in manifest["episodes"]],
                                   dtype=torch.float32, device=self.u.device)

    def inject(self, envs, ks):
        self.cmd.pose_command_b[envs] = self.m_goal[ks]

    def readback(self, envs, ks, jp):
        return {"goal": (self.cmd.pose_command_b[envs] - self.m_goal[ks]).abs().amax(dim=1)}

    def capture(self, envs):
        C = _core()
        g = self.cmd.pose_command_b[envs].cpu().tolist()
        return [{"goal_pos_base": [C.f32(v) for v in x[:3]], "goal_quat_base": [C.f32(v) for v in x[3:7]]} for x in g]

    def per_step(self, dones):
        coll = self.collector
        before = len(coll.episodes)
        coll.record(self.u, dones)
        out = {}
        for r in coll.episodes[before:]:            # every ended episode, recorded or filler
            e = r["env"]
            out[e] = {**r, "_offset": self.offset[e]}
            self.offset[e] = 0                     # the env's next episode: its reset state is measured (count 0)
        return out

    def row_base(self, i, n, ended):
        row = dict(ended[i])
        for k in ("episode", "env", "steps", "duration_s", "mean_sq_action"):
            row.pop(k, None)
        t = row.pop("_t_success")
        off = row.pop("_offset")
        row["success_threshold_m"] = self.threshold
        # 1-based control step. A success already at the reset-state measurement of a later episode (count 0,
        # offset 0) is NOT relabelled: it stays success_step 0, and the runner flags and counts it (the body poses
        # are not refreshed by the reset write, so it may be a stale-pose artifact)
        return row, (None if t is None else t + off)

    def task_criteria(self, env_cfg):
        return {"success_threshold_m": self.threshold}

    scripted_gripper_head = "no gripper (scripted)"

    def scripted_policy(self):
        return ReachScriptedPolicy(self.b)

    def controller_record(self):
        return {"name": ReachScriptedPolicy.NAME, **self.scripted_sources(),
                "driver": "the task validator's v0 phase-controller path for Reach (--controller phase), not the "
                          "time-aware speed-limited reference"}


class ReachScriptedPolicy:
    """The v0 scripted Reach reference: ``scripts/validate_task.py`` ``ReachDriver`` (added in commit 41dbe88; its
    default ``--controller phase`` path), mirrored statement for statement because that file parses its own
    arguments on import (tests/test_bench_reach.py compares the two bodies). Damped-least-squares IK on the scored
    ee_frame point toward the commanded position; stateless."""

    NAME = "ReachDriver (v0 scripted Reach reference: damped-least-squares IK)"

    def __init__(self, bench):
        from hsrlab.robots import hsr as H
        from hsrlab.validation.scripted_pickplace import _ee_parent_body_from_scene

        self.base = bench.u
        r = self.r = self.base.scene["robot"]
        self.dev = self.base.device
        names = list(r.joint_names)
        self.ids = r.find_joints([j for j in H.ARM_CHAIN_JOINTS if j in names], preserve_order=True)[0]
        body = _ee_parent_body_from_scene(self.base)
        self.body_idx = r.find_bodies(body)[0][0]
        self.jac_idx = self.body_idx - 1 if r.is_fixed_base else self.body_idx
        self.cols = self.ids if r.is_fixed_base else [j + 6 for j in self.ids]
        lim = r.data.soft_joint_pos_limits.torch
        lo, hi = lim[0, :, 0].clone(), lim[0, :, 1].clone()
        self.lo, self.hi = lo[self.ids], hi[self.ids]

    def __call__(self, obs):
        import torch
        from isaaclab.utils.math import quat_apply

        from hsrlab.validation.scripted_pickplace import _skew

        base, r = self.base, self.r
        cmd = base.command_manager.get_command("ee_pose")[:, :3]
        des = r.data.root_pos_w.torch + quat_apply(r.data.root_quat_w.torch, cmd)
        ee = base.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
        J = r.data.body_com_jacobian_w.torch[:, self.jac_idx][:, :, self.cols]
        com = r.data.body_com_pos_w.torch[:, self.body_idx]
        Jv = J[:, :3] - _skew(ee - com) @ J[:, 3:]
        dp = des - ee
        dp = dp * (0.05 / torch.norm(dp, dim=1, keepdim=True).clamp(min=0.05)) * 3.0
        Jt = Jv.transpose(1, 2)
        A = Jt @ Jv + (0.03 ** 2) * torch.eye(len(self.ids), device=self.dev)
        dq = torch.linalg.solve(A, Jt @ dp[..., None])[..., 0].clamp(-0.06, 0.06)
        q = r.data.joint_pos.torch[:, self.ids]
        q_cmd = torch.maximum(torch.minimum(q + dq, self.hi), self.lo)
        return 2.0 * (q_cmd - self.lo) / (self.hi - self.lo) - 1.0


# ========================================================================================================= Grasp
@register
class GraspPlugin(FamilyPlugin):
    """Grasp: a table and an object, NO place target and no command manager. The manifest state beyond the joints
    is the object pose; success and the stages come from ``scripts/evaluate.py``'s own ``GraspEpisodeCollector``
    (thresholds from the task config, as evaluate.py uses them), stepped exactly as evaluate.py steps it."""

    family = "Grasp"
    has_table = True
    has_object = True
    contact_filter_prim = "Object"
    #: the Grasp scene declares no finger-contact sensors: the benchmark adds PickPlace's two (add_crosscheck_sensors)
    crosscheck_sensors = ("finger_contact_l", "finger_contact_r")
    implemented = {("standard", "medium")}
    #: the nominal play id the headline was measured on (grasp_dr.eval_task, HSR-Grasp-G5-DR-Play-v0, is the same
    #: config class, HSRGraspSmoothLateEnvCfg_PLAY)
    eval_ids = {"standard": "HSR-Grasp-G5-Play-v0"}
    baseline_key = "grasp_dr"
    task_criteria_expected = {"grasp_threshold_m": 0.07, "max_span_m": 0.105, "lift_height_m": 0.68}
    row_fields = ("held_at_end", "stage_reached", "stage_grasped", "stage_lifted", "min_fingertip_object_distance_m",
                  "max_object_height_m", "time_to_grasp_s", "arm_lift_max_target_m", "arm_lift_max_m",
                  "arm_lift_upper_limit_m")
    rate_fields = ("held_at_end",)
    across_fields = {"held_at_end": ("rates", "held_at_end", "rate")}
    extra_columns = (("held_at_end", "held_at_end", 3),)
    readback_components = ("object_pos", "object_quat")
    test_perturbations = ("object_pos",)
    manifest_state_text = ("The object pose (env frame, quaternion xyzw) is recorded and written; object_params are "
                           "assertions checked against the cfg, never written. There is no command.")
    baseline_selection_rule = ("the Grasp headline policies as frozen in configs/frozen_baselines.yaml (grasp_dr): "
                               "G5 trained under medium domain randomisation, model_1998 of each training seed (the "
                               "final checkpoint of the 2000-iteration run); evaluated on the nominal play id; not "
                               "selected on any manifest")
    caveats_by_track = {"standard": (
        "the standard (v0.1) plant does not hold the arm-lift joint to the vendor's 0.2 m/s; the vendor-limit metric "
        "is reported separately and is not part of safe_success on this track",
        "the torso is not driven by the task's action path",
        "grip force is not physically calibrated in this model",
        "the baseline policies were trained under medium domain randomisation and are evaluated on the nominal "
        "dynamics",
    )}
    leaderboard_notes = (
        "`held_at_end`: the object is held (pad midpoint within 0.07 m of the object, finger span below 0.105 m) above "
        "the 0.68 m lift height at the episode's last measurement (spec §6.1); success latches on the first such "
        "lift while held.",
    )
    metric_notes = {
        "V1_excuse_zones": "finger contact is excused while the pad midpoint is within 0.035 m of the object in XY "
                           "(grasp alignment); there is no placement target",
        "success_step_source": "1-based: the control step after which the collector's measured state first "
                               "satisfies grasped and lifted while held (evaluate.py's GraspEpisodeCollector "
                               "counts measurements, starting one step late for the construction reset's episodes; "
                               "the plug-in converts)",
        "held_at_end": "the collector's held test (pad midpoint within grasp_threshold of the object and span below "
                       "max_span) with the object above lift_height, at the collector's last measurement of the "
                       "episode (the state after the terminal step is overwritten by the reset)",
        "arm_lift_reach_diagnostic": "arm_lift_max_target_m / arm_lift_max_m: the largest arm_lift joint position target and position "
                    "in the episode; arm_lift_upper_limit_m: its soft upper limit (diagnostic for lift reach)",
    }
    TOL = 1e-5

    @classmethod
    def add_crosscheck_sensors(cls, env_cfg):
        """PickPlace's finger contact sensors, as its env cfg declares them (distal links, filtered against the
        object), read by the recorder's cross-check alone. Read-only: the distal links already carry the bench's
        contact reporting, and nothing in the task reads the sensors (shown bitwise neutral on the scripted
        reference's 100 rows, BENCH-HARDEN (e))."""
        from isaaclab.sensors import ContactSensorCfg

        from hsrlab.robots import hsr as H

        added = []
        for nm, side in zip(cls.crosscheck_sensors, ("l", "r")):
            if getattr(env_cfg.scene, nm, None) is None:
                setattr(env_cfg.scene, nm, ContactSensorCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/" + H.BODY_REL_PATHS[f"hand_{side}_distal_link"],
                    filter_prim_paths_expr=["{ENV_REGEX_NS}/" + cls.contact_filter_prim], update_period=0.0,
                    history_length=1))
                added.append(nm)
        return added

    @classmethod
    def manifest_episode_errors(cls, ep):
        errs, i = [], ep.get("index")
        op = ep.get("object_pose") or {}
        q = op.get("quat_xyzw")
        if not (isinstance(op.get("pos_env"), list) and len(op["pos_env"]) == 3 and isinstance(q, list) and len(q) == 4):
            errs.append(f"episode {i}: object_pose malformed")
        elif abs(math.sqrt(sum(v * v for v in q)) - 1.0) > 1e-5:
            errs.append(f"episode {i}: object quaternion not unit")
        p = ep.get("object_params") or {}
        for k in ("size", "mass", "static_friction", "dynamic_friction"):
            if k not in p:
                errs.append(f"episode {i}: object_params.{k} missing")
        return errs

    @classmethod
    def row_checks(cls, r, crit, dt, add):
        succ = bool(r["success"])
        if succ != bool(r["stage_grasped"] and r["stage_lifted"]):
            add("E-ROW", "success is not stage_grasped and stage_lifted (the collector's definition)")
        for a, b in (("stage_lifted", "stage_grasped"), ("stage_grasped", "stage_reached"), ("held_at_end", "success")):
            if r[a] and not r[b]:
                add("E-ROW", f"{a} without {b}")
        if crit:
            if r["stage_lifted"] and not r["max_object_height_m"] > crit["lift_height_m"] - cls.TOL:
                add("E-ROW", "stage_lifted but the object never rose above the lift height")
            if r["stage_reached"] and not r["min_fingertip_object_distance_m"] < crit["grasp_threshold_m"] + cls.TOL:
                add("E-ROW", "stage_reached but the pads never came within the grasp threshold")
        if r["time_to_grasp_s"] not in ("", None) and not r["stage_grasped"]:
            add("E-ROW", "a time to grasp without a grasp")
        if not r["arm_lift_max_target_m"] <= r["arm_lift_upper_limit_m"] + cls.TOL:
            add("E-ROW", "arm_lift target above its soft upper limit")

    @classmethod
    def time_to_success_ok(cls, row, dt):
        """The collector records the time to GRASP (its measurement count x dt; empty when the count is 0), not the
        time to success. Success needs the grasp, so on a success the grasp comes no later: time_to_grasp_s +
        (one control step on the construction reset's episodes, reset_call 0) <= completion_time_s."""
        if not row["success"]:
            return True
        tg = row.get("time_to_grasp_s", "")
        if tg in ("", None):
            return True
        shift = dt if row.get("reset_call") == 0 else 0.0
        return float(tg) + shift <= float(row["completion_time_s"]) + 6e-5

    @classmethod
    def scripted_sources(cls, root=ROOT):
        orig = os.path.join(root, "scripts", "validate_task.py")
        mirror = os.path.join(root, "source", "hsrlab", "hsrlab", "benchmark", "families.py")
        ctrl = os.path.join(root, "source", "hsrlab", "hsrlab", "validation", "scripted_pickplace.py")
        if not all(os.path.isfile(p) for p in (orig, mirror, ctrl)):
            return None
        C = _core()
        return {"source_sha256": sha256_text(class_source(mirror, "GraspScriptedPolicy")),
                "source": "hsrlab/benchmark/families.py class GraspScriptedPolicy (the code that runs)",
                "original_source": "scripts/validate_task.py class GraspDriver (added in commit 41dbe88)",
                "original_source_sha256": sha256_text(class_source(orig, "GraspDriver")),
                "controller_module": "hsrlab/validation/scripted_pickplace.py (ScriptedPickPlace, variant lift_high)",
                "controller_module_sha256": C.sha256_file(ctrl)}

    # ---------------------------------------------------------------- Isaac
    def __init__(self, bench):
        super().__init__(bench)
        from hsrlab.evaluation.episode_stats import GraspEpisodeCollector
        from hsrlab.mdp.rewards import _pad_positions

        class _Collector(GraspEpisodeCollector):
            """evaluate.py's collector, unchanged, plus the step success first holds and held_at_end."""

            def _init_state(self):
                super()._init_state()
                self._t_success = [-1] * self.num_envs
                self._held_now = [False] * self.num_envs

            def _reset_env(self, i):
                super()._reset_env(i)
                self._t_success[i] = -1
                self._held_now[i] = False

            def _measure(self, env):
                before = list(self._lifted)
                super()._measure(env)
                obj = env.scene["object"].data.root_pos_w.torch
                left, right = _pad_positions(env, None)
                dist = torch.norm(obj - 0.5 * (left + right), dim=1).cpu()
                span = torch.norm(left - right, dim=1).cpu()
                height = obj[:, 2].cpu()
                for i in range(self.num_envs):
                    self._held_now[i] = bool(float(dist[i]) < self.grasp_threshold and float(span[i]) < self.max_span
                                             and float(height[i]) > self.lift_height)
                    if self._lifted[i] and not before[i]:          # lifted is set only while grasped
                        self._t_success[i] = self._steps[i]

            def _finish_episode(self, i, n):
                row = super()._finish_episode(i, n)
                row["held_at_end"] = int(self._held_now[i])
                row["_t_success"] = int(self._t_success[i]) if row["success"] else None
                return row

        import torch

        u = self.u
        self.obj = u.scene[self.object_entity]
        self.collector = _Collector(num_envs=u.num_envs, target_episodes=10 ** 9, step_dt=u.step_dt)
        # see ReachPlugin: the collector's count is 0 at its first measurement of an episode (after step 1 for the
        # construction reset's episodes, the reset state for later ones); offset converts to 1-based
        self.offset = [1] * u.num_envs
        r = u.scene["robot"]
        self.lift_id = list(r.joint_names).index("arm_lift_joint")
        self.lift_hi = float(_t(r.data.soft_joint_pos_limits)[0, self.lift_id, 1])
        self.lift_max_tgt = [-math.inf] * u.num_envs
        self.lift_max = [-math.inf] * u.num_envs

    def object_params(self) -> dict:
        C = _core()
        sp = self.u.cfg.scene.object.spawn
        return {"size": [C.f32(v) for v in sp.size], "mass": C.f32(sp.mass_props.mass),
                "static_friction": C.f32(sp.physics_material.static_friction),
                "dynamic_friction": C.f32(sp.physics_material.dynamic_friction)}

    def check_manifest(self, manifest):
        want = self.object_params()
        for e in manifest["episodes"]:
            if e["object_params"] != want:
                raise RuntimeError(f"manifest episode {e['index']} object_params {e['object_params']} != cfg {want}")

    def load_manifest(self, manifest):
        import torch

        self.m_obj = torch.tensor([e["object_pose"]["pos_env"] + e["object_pose"]["quat_xyzw"]
                                   for e in manifest["episodes"]], dtype=torch.float32, device=self.u.device)

    def inject(self, envs, ks):
        import torch

        u, dev = self.u, self.u.device
        pose = self.m_obj[ks].clone()
        pose[:, :3] += u.scene.env_origins[envs]
        self.obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=envs)
        self.obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(envs), 6, device=dev), env_ids=envs)
        self.pose = pose

    def readback(self, envs, ks, jp):
        otr = _wt(self.obj.root_physx_view.get_transforms()).reshape(self.u.num_envs, -1)[envs].float()
        return {"object_pos": (otr[:, :3] - self.pose[:, :3]).abs().amax(dim=1),
                "object_quat": (otr[:, 3:7] - self.m_obj[ks, 3:]).abs().amax(dim=1)}

    def object_velocity(self, envs):
        return _wt(self.obj.root_physx_view.get_velocities()).reshape(self.u.num_envs, -1)[envs].float()

    def capture(self, envs):
        from hsrlab.benchmark.sim import exact_env_frame

        C = _core()
        u = self.u
        op = exact_env_frame(_t(self.obj.data.root_pos_w)[envs].float(),
                             u.scene.env_origins[envs].float()).cpu().tolist()
        oq = _t(self.obj.data.root_quat_w)[envs].cpu().tolist()
        params = self.object_params()
        return [{"object_pose": {"pos_env": [C.f32(v) for v in op[j]], "quat_xyzw": [C.f32(v) for v in oq[j]]},
                 "object_params": dict(params)} for j in range(len(op))]

    def perturb(self, envs, what):
        if what != "object_pos":
            return False
        import torch
        import warp as wp

        ovw = self.obj.root_physx_view
        full = _wt(ovw.get_transforms()).clone()
        full[envs, 0] += 1.0e-3
        ovw.set_transforms(wp.from_torch(full.contiguous()), wp.from_torch(envs.to(torch.int32)))
        return True

    def per_step(self, dones):
        r = self.u.scene["robot"]
        tgt = _t(r.data.joint_pos_target)[:, self.lift_id].cpu().tolist()
        pos = _t(r.data.joint_pos)[:, self.lift_id].cpu().tolist()
        coll = self.collector
        before = len(coll.episodes)
        coll.record(self.u, dones)
        out = {}
        for row in coll.episodes[before:]:          # every ended episode, recorded or filler
            e = row["env"]
            out[e] = {**row, "_offset": self.offset[e], "_lift": (self.lift_max_tgt[e], self.lift_max[e])}
            self.offset[e] = 0
            self.lift_max_tgt[e] = self.lift_max[e] = -math.inf
        # the state after this step belongs to the episode now running in each env (a reset one included: its
        # reset state is the first sample, as the collector's own reset-state measurement)
        for i in range(self.u.num_envs):
            self.lift_max_tgt[i] = max(self.lift_max_tgt[i], tgt[i])
            self.lift_max[i] = max(self.lift_max[i], pos[i])
        return out

    def row_base(self, i, n, ended):
        row = dict(ended[i])
        for k in ("episode", "env", "steps", "duration_s", "mean_sq_action"):
            row.pop(k, None)
        t = row.pop("_t_success")
        off = row.pop("_offset")
        lt, lp = row.pop("_lift")
        row.update(arm_lift_max_target_m=round(lt, 5), arm_lift_max_m=round(lp, 5),
                   arm_lift_upper_limit_m=round(self.lift_hi, 5))
        # 1-based control step; a success at the reset-state measurement keeps 0 and is flagged by the runner
        return row, (None if t is None else t + off)

    def task_criteria(self, env_cfg):
        c = self.collector
        return {"grasp_threshold_m": float(c.grasp_threshold), "max_span_m": float(c.max_span),
                "lift_height_m": float(c.lift_height)}

    def finger_excuse(self, th, mid):
        """One zone, the object's: the pad midpoint within 0.035 m of the object in XY (grasp alignment)."""
        import torch

        objp = _t(self.obj.data.root_pos_w).float()
        return torch.norm((mid - objp)[:, :2], dim=1) < float(th["finger_table_excused_object_xy_m"])

    scripted_gripper_head = "binary command (scripted)"

    def scripted_policy(self):
        return GraspScriptedPolicy(self.b)

    def controller_record(self):
        return {"name": GraspScriptedPolicy.NAME, **self.scripted_sources(),
                "driver": "the task validator's v0 phase-controller path for Grasp (--controller phase): the v0.1 "
                          "ScriptedPickPlace, variant lift_high, goal = the object's spawn pose; not the time-aware "
                          "speed-limited reference"}


class GraspScriptedPolicy:
    """The v0 scripted Grasp reference: ``scripts/validate_task.py`` ``GraspDriver`` (added in commit 41dbe88; its
    default ``--controller phase`` path), mirrored statement for statement because that file parses its own
    arguments on import (tests/test_bench_grasp.py compares the bodies and the constructed state). The v0.1 phase
    controller ``ScriptedPickPlace`` with ``variant="lift_high"``, driven toward the object's spawn pose.

    The one benchmark adaptation: validate_task builds a fresh driver after each ``env.reset()`` (one episode per
    env per round), the benchmark runs episodes back to back, so ``on_reset`` gives the reset envs exactly that: the
    controller's own ``reset_all`` state and the goal = the object's pose as injected, for those envs only."""

    NAME = "GraspDriver (v0 scripted Grasp reference: ScriptedPickPlace lift_high to the object's spawn pose)"

    def __init__(self, bench):
        from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G
        from hsrlab.validation.scripted_pickplace import PHASE_NAMES, ScriptedPickPlace

        base = bench.u
        self.base, self.obj = base, base.scene["object"]
        self.names = PHASE_NAMES
        self.ctrl = ScriptedPickPlace(base, G.TABLE_HEIGHT + G.OBJECT_SIZE / 2, variant="lift_high")
        self.goal = self.obj.data.root_pos_w.torch.clone()
        bench.on_reset_callbacks.append(self.on_reset)

    def on_reset(self, ids):
        import torch

        c, n = self.ctrl, self.base.num_envs
        t = torch.tensor(ids, device=self.base.device, dtype=torch.long)
        keep = torch.ones(n, dtype=torch.bool, device=self.base.device)
        keep[t] = False
        saved = {k: v.clone() for k, v in vars(c).items() if isinstance(v, torch.Tensor) and v.shape[:1] == (n,)}
        c.reset_all()                                  # the controller's own per-episode state ...
        for k, v in saved.items():                     # ... for the reset envs only
            getattr(c, k)[keep] = v[keep]
        # the goal: the object's spawn pose as the engine holds it after the injection (validate_task reads it after
        # env.reset(); the asset buffer is not refreshed by a write within the reset)
        self.goal[t] = _wt(self.obj.root_physx_view.get_transforms()).reshape(n, -1)[t, :3].float()

    def act(self):
        import torch

        arm, close = self.ctrl.step(self.goal)
        return torch.cat([arm, torch.where(close, -1.0, 1.0)[:, None]], dim=1)

    def __call__(self, obs):
        return self.act()
