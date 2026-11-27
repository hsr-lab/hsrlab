# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The V1 lock: MobilePickPlace V1's plant must stay bit-identical forever.

Why this file exists
--------------------
V1 is the *abstract-base* mobile-manipulation result (three virtual planar joints; see
internal note v1_abstract_base). Its checkpoints are a frozen benchmark entry, and V2 introduces a
second, hardware-faithful base to the same repository. The failure mode this guards against is
not a crash: it is a V1 checkpoint that silently loads against a subtly different robot, produces
a different number, and gets reported as V1.

Two specific hazards, both real rather than hypothetical:

1. ``hsr_usd.usd_filename`` keys the generated-USD cache on the *patch* flags and on
   ``merge_fixed_joints`` -- but NOT on ``fix_base``, which ``convert_hsr_urdf_to_usd`` takes as a
   separate argument. A V2 conversion with ``fix_base=False`` therefore resolves to the SAME
   filename as V1 (``hsrb4s_hsrlab_mipj``) and overwrites V1's asset. The tests below pin the V1
   stem so that closing this hole cannot move it, and ``test_fix_base_is_in_the_cache_key``
   asserts the hole is actually closed.
2. The base-state refactor (``robots/base_model.py``) touches the observation and command terms
   every mobile task reads. V1 is preserved there by *dispatch* -- the accessor falls back to the
   existing planar-joint path when a task config declares no ``base_model`` -- so the lock checks
   that V1's task configs still resolve to the original action term.

These tests must not require Isaac Sim. Anything that needs a spawned articulation is skipped
rather than silently passing; the asset-hash check is the one that catches real drift, and it runs
only where the generated asset exists.
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ASSETS = os.path.join(REPO, "source", "hsrlab", "hsrlab", "assets")


def _load_asset_module(filename):
    """Load an ``hsrlab.assets`` module without executing ``hsrlab/__init__.py``.

    Same motivation as the helper in ``tests/test_urdf_patch.py``: importing ``hsrlab`` pulls in
    ``hsrlab.tasks``, which needs ``isaaclab_tasks``. The filename and fingerprint checks below are
    pure string logic, and they are the ones guarding V1's asset -- they must not be skippable on a
    machine without Isaac installed.

    This goes one step further than that helper because ``hsr_usd.py`` does
    ``from .urdf_patch import ...``, and a relative import needs a parent package. So one bare
    parent package carrying only ``__path__`` is registered, which is enough for the import system
    to resolve ``.urdf_patch`` without running the real ``__init__``.

    The parent is registered under an ISOLATED name, never ``hsrlab``. An earlier version used the
    true dotted names, and because the stub runs no ``__init__`` it registers no gym tasks -- so
    every later ``import hsrlab`` in the session got the stub and saw an empty task registry. That
    silently broke the two Isaac-dependent tests in this very file plus two in
    ``test_task_configs.py``, which is how part of the V1 lock came to be permanently failing
    rather than protecting anything. Run alone, ``test_task_configs.py`` passed 24/24; collected
    with this file it failed 2. The isolated name cannot shadow the real package, so the string
    tests still run without Isaac and the real ``hsrlab`` stays importable in the same session.
    """
    _STUB_PKG = "_v1lock_hsrlab_assets"
    if _STUB_PKG not in sys.modules:
        stub = importlib.util.module_from_spec(
            importlib.machinery.ModuleSpec(_STUB_PKG, None, is_package=True)
        )
        stub.__path__ = [_ASSETS]
        sys.modules[_STUB_PKG] = stub

    dotted = f"{_STUB_PKG}.{filename[:-3]}"
    if dotted in sys.modules:
        return sys.modules[dotted]
    spec = importlib.util.spec_from_file_location(dotted, os.path.join(_ASSETS, filename))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[dotted] = mod
    spec.loader.exec_module(mod)
    return mod

#: The V1 patch/convert configuration, spelled out rather than imported from a default, so that a
#: change to a default value shows up here as a failure instead of travelling silently.
V1_FLAGS = dict(
    use_real_base_mass=True,
    fix_inertias=True,
    add_planar_base=True,
    merge_fixed_joints=True,
)

#: The generated USD stem V1's checkpoints were trained against. This literal is the lock.
V1_USD_STEM = "hsrb4s_hsrlab_mipj"


def test_v1_usd_stem_is_pinned():
    """V1's asset filename must not move. It is the cache key its checkpoints were trained on."""
    hsr_usd = _load_asset_module("hsr_usd.py")

    assert hsr_usd.usd_filename(**V1_FLAGS) == V1_USD_STEM


def test_v1_urdf_fingerprint_is_pinned():
    """The patch fingerprint feeding that filename is equally load-bearing."""
    urdf_patch = _load_asset_module("urdf_patch.py")

    tag = urdf_patch.urdf_fingerprint(
        use_real_base_mass=True, fix_inertias=True, add_planar_base=True
    )
    assert tag == "mip", f"V1 fingerprint moved to {tag!r}; V1's asset would be regenerated"


def test_v1_default_usd_path_resolves_to_the_pinned_stem():
    """``default_usd_path()`` with no arguments is what every V1 task config spawns."""
    hsr_usd = _load_asset_module("hsr_usd.py")

    path = hsr_usd.default_usd_path()
    assert V1_USD_STEM in path, f"default_usd_path() no longer points at V1's asset: {path}"


def test_fix_base_is_in_the_cache_key():
    """A floating-base conversion must NOT resolve to V1's filename.

    This is the hole described in the module docstring. Until the base mode reaches
    ``usd_filename``, a V2 build silently overwrites V1's asset -- so this test is expected to
    fail before that change lands and to pass afterwards. It is the regression guard for the
    single most dangerous line for V1 reproducibility.
    """
    import inspect

    hsr_usd = _load_asset_module("hsr_usd.py")

    # inspect.signature, not co_varnames[:co_argcount]: usd_filename's parameters are keyword-only,
    # which co_argcount does not count, so the code-object route reports an empty tuple regardless.
    sig = tuple(inspect.signature(hsr_usd.usd_filename).parameters)
    keyed_on_base_mode = any("base_mode" in name or "fix_base" in name for name in sig)
    assert keyed_on_base_mode, (
        "usd_filename() does not key the cache on the base mode / fix_base, so a floating-base "
        f"(V2) conversion resolves to V1's stem {V1_USD_STEM!r} and overwrites it. "
        f"Current parameters: {sig}"
    )


def test_v1_planar_base_patch_is_unchanged_by_the_base_mode_refactor():
    """``base_mode='planar_v1'`` must produce byte-identical output to ``add_planar_base=True``.

    Skipped until the refactor introduces ``base_mode``; once it exists this is the check that the
    keyword-compatible shim really is a shim.
    """
    import inspect

    urdf_patch = _load_asset_module("urdf_patch.py")
    patch_urdf = urdf_patch.patch_urdf

    params = inspect.signature(patch_urdf).parameters
    if "base_mode" not in params:
        pytest.skip("base_mode not introduced yet; nothing to compare")

    src = os.path.join(REPO, "third_party", "hsr_description", "robots", "hsrb4s.urdf")
    meshes = os.path.join(REPO, "third_party", "hsr_meshes", "meshes")
    if not os.path.exists(src):
        pytest.skip("third_party/hsr_description absent (gitignored, fetched on demand)")

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        a = os.path.join(tmp, "a.urdf")
        b = os.path.join(tmp, "b.urdf")
        patch_urdf(src, a, meshes, add_planar_base=True)
        patch_urdf(src, b, meshes, base_mode="planar_v1")
        with open(a, "rb") as fa, open(b, "rb") as fb:
            assert fa.read() == fb.read(), (
                "base_mode='planar_v1' is not byte-identical to add_planar_base=True; "
                "V1's asset would be regenerated differently"
            )


def test_v1_base_actuator_group_is_unchanged():
    """The planar base's drive is what makes V1's ``(vx, vy, wz)`` command behave as it does.

    ``stiffness=0`` with large damping is a velocity-tracking drive; MobilePickPlace raises the
    stiffness at task level for ``hold_position``. Either value moving changes how every V1
    mobile checkpoint responds.
    """
    pytest.importorskip("isaaclab", reason="HSR_CFG builds an Isaac Lab ArticulationCfg")
    from hsrlab.robots.hsr import HSR_CFG

    base = HSR_CFG.actuators["base"]
    assert base.stiffness == 0.0
    assert base.damping == 1.0e4
    assert base.effort_limit_sim == 2.0e3


def test_v1_base_joint_constants_are_unchanged():
    """``BASE_JOINTS`` is the three virtual joints; the real wheels stay passive in V1."""
    pytest.importorskip("isaaclab", reason="importing hsrlab.robots pulls in Isaac Lab")
    from hsrlab.robots.hsr import BASE_JOINTS, PASSIVE_BASE_JOINTS

    assert list(BASE_JOINTS) == ["odom_x_joint", "odom_y_joint", "odom_t_joint"]

    # The real mechanism is present but undriven in V1. V2 drives these; V1 must not.
    expected_passive = {
        "base_roll_joint",
        "base_r_drive_wheel_joint",
        "base_l_drive_wheel_joint",
        "base_r_passive_wheel_x_frame_joint",
        "base_r_passive_wheel_y_frame_joint",
        "base_r_passive_wheel_z_joint",
        "base_l_passive_wheel_x_frame_joint",
        "base_l_passive_wheel_y_frame_joint",
        "base_l_passive_wheel_z_joint",
    }
    assert set(PASSIVE_BASE_JOINTS) == expected_passive


def test_v1_passive_group_stays_undriven():
    """V2 drives the wheels and turntable. In V1 they must stay free-spinning.

    A driven wheel in V1 would change the robot's dynamics even with the planar joints still doing
    the work, because the wheel reaction torques feed back into the chassis.
    """
    pytest.importorskip("isaaclab", reason="HSR_CFG builds an Isaac Lab ArticulationCfg")
    from hsrlab.robots.hsr import HSR_CFG

    g = HSR_CFG.actuators["passive_wheels"]
    assert g.stiffness == 0.0
    assert g.damping == 1.0
    assert g.effort_limit_sim == 1.0e1


def test_v1_mobile_tasks_still_use_the_original_action_term():
    """Every V1 mobile task must still command the base through ``HSRBaseVelocityAction``.

    The V2 work adds an action-term hierarchy. V1 task configs must keep using the original term
    verbatim -- not a subclass, not a wrapper -- because that term's exact arithmetic is part of
    the plant V1's checkpoints were trained against.
    """
    pytest.importorskip("isaaclab", reason="task registration needs Isaac Lab")

    import gymnasium as gym

    import hsrlab  # noqa: F401  (registers tasks)
    from hsrlab.mdp.actions_cfg import HSRBaseVelocityActionCfg

    v1_ids = [
        "HSR-MobilePickPlace-v0",
        "HSR-MobilePickPlace-ReleaseStop-v0",
        "HSR-MobilePickPlace-ReleaseStopFloorArmFirst-v0",
        "HSR-MobilePickPlace-ArmFirst-EvalPlay-v0",
        "HSR-Navigation-v0",
    ]
    for task_id in v1_ids:
        assert task_id in gym.registry, f"V1 task id {task_id} is no longer registered"
        entry = gym.registry[task_id].kwargs["env_cfg_entry_point"]
        module_name, _, cls_name = entry.partition(":")
        import importlib

        cfg = getattr(importlib.import_module(module_name), cls_name)()
        term = cfg.actions.base_velocity
        assert isinstance(term, HSRBaseVelocityActionCfg), (
            f"{task_id} no longer commands the base through HSRBaseVelocityActionCfg "
            f"(found {type(term).__name__}); V1's plant has changed"
        )
        assert type(term) is HSRBaseVelocityActionCfg, (
            f"{task_id} uses a SUBCLASS of HSRBaseVelocityActionCfg. Even a subclass that "
            "behaves identically today is a place where V1 can drift; V1 must use the term itself"
        )


def test_v1_task_configs_declare_no_base_model():
    """V1 is preserved by dispatch: it must never gain a ``base_model`` attribute.

    ``robots/base_model.py`` routes base-state reads through an abstraction, defaulting to the
    existing planar-joint path when a config declares nothing. If a V1 config ever declares one,
    V1's observations change meaning.
    """
    pytest.importorskip("isaaclab", reason="task registration needs Isaac Lab")

    import importlib

    import gymnasium as gym

    import hsrlab  # noqa: F401

    for task_id in ("HSR-MobilePickPlace-v0", "HSR-Navigation-v0"):
        entry = gym.registry[task_id].kwargs["env_cfg_entry_point"]
        module_name, _, cls_name = entry.partition(":")
        cfg = getattr(importlib.import_module(module_name), cls_name)()
        assert getattr(cfg, "base_model", None) is None, (
            f"{task_id} declares a base_model; V1 must use the default planar-joint path"
        )


def test_v1_patched_urdf_hash_matches_the_frozen_record():
    """The drift guard that survives a rebuild. **Read this before trusting the one below it.**

    ``test_v1_asset_hash_matches_the_frozen_record`` hashes the generated USD, which identifies
    *this artifact* but is NOT reproducible: Isaac Lab's URDF importer bakes the ``mkdtemp``
    directory it worked in into a ``doc`` string in every layer, binary ones included. Measured on
    2026-10-30 against ``hsrc1s``, which is built independently on each node rather than copied:
    all nine layers differ between ``reference-node`` and ``lab-node-2``, and the whole diff is
    three ``doc`` lines per text layer naming different ``/tmp`` paths. V1's USD agrees across
    machines because it was built once on 2026-09-04 and copied -- which is what the freeze wants,
    but it means a rebuild of V1 would fail that test for a reason unrelated to the robot.

    The patched URDF is deterministic and carries every physical parameter the converter consumes,
    so this is the hash that answers "is this still V1's robot?" rather than "is this still V1's
    file?". Both are worth having; only this one survives regeneration.
    """
    import yaml

    frozen_path = os.path.join(REPO, "configs", "frozen_baselines.yaml")
    if not os.path.exists(frozen_path):
        pytest.skip("configs/frozen_baselines.yaml absent")
    with open(frozen_path) as f:
        frozen = yaml.safe_load(f) or {}

    entry = frozen.get("mobile_pickplace_v1") or {}
    recorded = entry.get("patched_urdf_sha256")
    if not recorded:
        pytest.skip("no V1 patched-URDF hash recorded yet")

    rel = entry.get("patched_urdf") or os.path.join(
        "source", "hsrlab", "hsrlab", "assets", "hsr", "generated", f"{V1_USD_STEM}.urdf"
    )
    path = os.path.join(REPO, rel)
    if not os.path.exists(path):
        pytest.skip("V1 patched URDF absent on this machine")

    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    assert digest == recorded, (
        "V1's patched URDF has changed. Unlike the USD hash, this one is reproducible, so a "
        "mismatch means the ROBOT changed -- a vendor URDF update, a patch-pipeline change, or a "
        "different flag set -- not merely that the asset was regenerated."
    )


def test_v1_asset_hash_matches_the_frozen_record():
    """Detect drift in the generated V1 asset itself.

    NOT reproducible across builds -- see ``test_v1_patched_urdf_hash_matches_the_frozen_record``
    above for why, and prefer that one when asking whether V1's robot has changed.

    Runs only where the asset exists (it is gitignored and built on demand) and where
    ``configs/frozen_baselines.yaml`` records a hash. Without this, a regenerated V1 asset is
    invisible: the filename is the same, so nothing else notices.
    """
    import yaml

    frozen_path = os.path.join(REPO, "configs", "frozen_baselines.yaml")
    if not os.path.exists(frozen_path):
        pytest.skip("configs/frozen_baselines.yaml absent")
    with open(frozen_path) as f:
        frozen = yaml.safe_load(f) or {}

    recorded = (frozen.get("mobile_pickplace_v1") or {}).get("asset_sha256")
    if not recorded:
        pytest.skip("no V1 asset hash recorded yet")

    generated = os.path.join(
        REPO, "source", "hsrlab", "hsrlab", "assets", "hsr", "generated", V1_USD_STEM
    )
    if not os.path.isdir(generated):
        pytest.skip("V1 generated asset absent on this machine")

    # Hash the USDA layers in a stable order. Binary payload files are excluded: the meshes are
    # CC BY-NC-ND and fetched separately, so their presence is not a property of the patch.
    h = hashlib.sha256()
    for root, dirs, files in os.walk(generated):
        dirs.sort()
        for name in sorted(files):
            if name.endswith((".usda", ".usd")):
                with open(os.path.join(root, name), "rb") as f:
                    h.update(f.read())
    assert h.hexdigest() == recorded, (
        "V1's generated asset has changed. Its checkpoints were trained against the recorded "
        "hash; a different asset means their numbers are no longer V1's numbers."
    )
