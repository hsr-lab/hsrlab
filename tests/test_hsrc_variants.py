"""Every HSR-C plant variant must differ from its HSR-B parent in the plant and nothing else.

Written 2026-10-30, when the HSR-C variants were extended from PickPlace to Reach, Grasp and
Navigation and the swap was moved into one shared module
(``hsrlab.tasks.manager_based.hsrc_plant``).

The motivation is a measured defect, not a hypothetical one. Until that refactor every HSR-C
PickPlace variant was built by **rebuilding** ``scene.robot`` through
``hsr_c.hsr_c_articulation_cfg``, which reinstates ``hsr.py``'s actuator defaults and so silently
dropped whatever the config chain had set. ``HSRPickPlaceFullyDeployableEnvCfg`` descends from
``HSRPickPlaceEMAVelLimitEnvCfg`` and sets ``actuators["arm"].velocity_limit_sim`` to the robot's
own declared joint speeds -- one of the three things its docstring names as making it deployable.
All eight HSR-C `FullyDeployable` variants were therefore running with **no arm speed ceiling**
while the HSR-B arm they are compared against has one, so the robot-swap gap measurement was
changing two variables. The same rebuild appears at the surface-friction sites and cost the
deployment candidate the same field, on HSR-B as well as HSR-C.

Nothing checked, so nothing caught it. `test_actuators_match_the_hsrb_parent` is the check.
"""

from __future__ import annotations

import importlib

import pytest

gym = pytest.importorskip("gymnasium")

PLANT = "hsrlab.tasks.manager_based.hsrc_plant"

#: ``(module, class name)`` for every HSR-C env config, discovered rather than listed so a new
#: variant is covered the day it is written instead of the day someone remembers this file.
PACKAGES = (
    "hsrlab.tasks.manager_based.reach.hsrc_variants",
    "hsrlab.tasks.manager_based.grasp.hsrc_variants",
    "hsrlab.tasks.manager_based.navigation.hsrc_variants",
    "hsrlab.tasks.manager_based.pickplace.hsrc_variants",
)

#: Gym ids the gap measurement runs. Listed explicitly: this is the contract a runbook types.
EVAL_TASK_IDS = (
    "HSR-Reach-HSRC-Play-v0",
    "HSR-Grasp-G5-HSRC-Play-v0",
    "HSR-Navigation-HSRC-Play-v0",
    "HSR-PickPlace-FullyDeployable-HSRC-Play-v0",
)


def _hsrc_configs():
    """Every HSR-C env config class, with the HSR-B ancestor it must match outside the plant."""
    out = []
    for modname in PACKAGES:
        mod = importlib.import_module(modname)
        for name in sorted(dir(mod)):
            if "HSRC" not in name or not name.startswith("HSR"):
                continue
            cls = getattr(mod, name)
            if not isinstance(cls, type) or not hasattr(cls, "__mro__"):
                continue
            # The nearest ancestor that is not itself an HSR-C variant: the HSR-B config this one
            # is the plant swap OF. Taken from the MRO so a chained variant
            # (30Hz -> Latency -> Friction) still resolves past the intermediate HSR-C links to
            # its HSR-B root.
            parents = [
                c for c in cls.__mro__[1:]
                if c.__name__.startswith(("HSRPickPlace", "HSRReach", "HSRGrasp", "HSRNavigation"))
                and "HSRC" not in c.__name__
            ]
            if not parents:
                continue
            out.append(pytest.param(cls, parents[0], id=f"{name}"))
    return out


HSRC_CONFIGS = _hsrc_configs()


def test_the_discovery_found_the_variants():
    """A test parametrised over an empty list passes while checking nothing."""
    assert len(HSRC_CONFIGS) >= 20, f"only {len(HSRC_CONFIGS)} HSR-C configs discovered"


def test_asset_swap_is_the_only_articulation_difference():
    """``hsrc_plant`` repoints ``spawn.usd_path``; that is correct only while this holds."""
    importlib.import_module(PLANT).assert_only_asset_differs()


@pytest.mark.parametrize("cls,parent", HSRC_CONFIGS)
def test_spawns_the_hsrc_asset_its_name_declares(cls, parent):
    """``HSRCv2`` in a class name means HSR-C-v2 (``hsrc_v2``); any other ``HSRC`` means v1."""
    from hsrlab.assets.hsr_usd import default_usd_path

    cfg = cls()
    got = str(cfg.scene.robot.spawn.usd_path)
    want = default_usd_path(robot="hsrc_v2" if "HSRCv2" in cls.__name__ else "hsrc1s")
    assert got == want, f"{cls.__name__} spawns {got!r}, expected {want!r}"
    assert "hsrb4s" not in got, f"{cls.__name__} fell back to hsrb4s: {got!r}"


@pytest.mark.parametrize("cls,parent", HSRC_CONFIGS)
def test_actuators_match_the_hsrb_parent(cls, parent):
    """The regression guard for the dropped ``velocity_limit_sim``.

    The two robots reuse HSR-B's actuator groups deliberately -- ``hsr_c``'s docstring says so and
    says why: the gap measurement must change the robot and nothing else. So an HSR-C variant's
    actuators must equal its HSR-B parent's exactly. A difference here means a rebuild reinstated
    defaults over a config the chain had set, which is silent on every assertion in the repo and
    shows up only as a wrong number.
    """
    c, b = cls().scene.robot.actuators, parent().scene.robot.actuators
    assert set(c) == set(b), f"{cls.__name__} actuator groups differ from {parent.__name__}"
    for group in sorted(b):
        assert c[group].to_dict() == b[group].to_dict(), (
            f"{cls.__name__}'s `{group}` actuator differs from {parent.__name__}'s. The HSR-C "
            f"swap must change the asset, the wrist body and the palm offset -- not the drives. "
            f"HSR-B: {b[group].to_dict()}\nHSR-C: {c[group].to_dict()}")


@pytest.mark.parametrize("cls,parent", HSRC_CONFIGS)
def test_no_hsrb_wrist_body_survives_anywhere(cls, parent):
    """``wrist_roll_link`` does not exist on HSR-C, so any reference to it is a dangling path.

    Checked over the whole serialised config rather than the fields this swap knows about: the
    fields that carry a body name are spread over sensors, commands, rewards and terminations, and
    a missed one is silent on HSR-B and fatal (or worse, wrong) on HSR-C.

    ``wrist_roll_JOINT`` exists on both robots and must survive, which is why the forbidden token
    is the full ``wrist_roll_link``.
    """
    plant = importlib.import_module(PLANT)
    text = repr(cls().to_dict())
    assert plant.B_WRIST_BODY not in text, (
        f"{cls.__name__} still references {plant.B_WRIST_BODY!r}, which HSR-C's fixed-joint "
        f"merging removes. It should be {plant.C_WRIST_BODY!r}.")
    assert "wrist_roll_joint" in text, (
        f"{cls.__name__} no longer mentions wrist_roll_joint -- the rewrite was too greedy and "
        "has eaten a joint name that exists on both robots.")


@pytest.mark.parametrize("cls,parent", HSRC_CONFIGS)
def test_end_effector_offset_is_hsrc_palm(cls, parent):
    """HSR-C's palm sits 14.5 mm further out and 12 mm less forward than HSR-B's.

    Against a 50 mm success threshold and a measured -0.360 cost for a 20 mm pose error, an
    end-effector frame left on HSR-B's offset would report a point 19 mm from where the hand is.
    """
    from hsrlab.robots import hsr as B
    from hsrlab.robots import hsr_c as C

    frame = getattr(cls().scene, "ee_frame", None)
    if frame is None:
        pytest.skip(f"{cls.__name__} declares no ee_frame (Navigation)")
    for target in frame.target_frames:
        assert tuple(target.offset.pos) != tuple(B.EE_OFFSET_POS), (
            f"{cls.__name__}'s `{target.name}` frame still uses HSR-B's palm offset")
        assert tuple(target.offset.pos) == tuple(C.EE_OFFSET_POS), (
            f"{cls.__name__}'s `{target.name}` frame offset is {tuple(target.offset.pos)}, "
            f"expected HSR-C's {tuple(C.EE_OFFSET_POS)}")


def test_applying_the_swap_twice_raises():
    """A subclass that re-applies the swap must fail loudly, not move the palm twice.

    The offsets are moved only where they match HSR-B's exactly, so a second application finds
    nothing to move -- which is indistinguishable from a parent that changed its offset. Both are
    real problems, so both raise.
    """
    plant = importlib.import_module(PLANT)
    from hsrlab.tasks.manager_based.reach.hsrc_variants import HSRReachHSRCEnvCfg

    cfg = HSRReachHSRCEnvCfg()
    with pytest.raises(AssertionError, match="no end-effector offset matched"):
        plant.use_hsrc1s(cfg)


def test_the_swap_needs_a_built_scene():
    """Called before the parent's ``__post_init__``, the swap has no robot to repoint."""
    plant = importlib.import_module(PLANT)

    class _Empty:
        class scene:  # noqa: N801
            robot = None

    with pytest.raises(AttributeError, match="no spawned asset"):
        plant.use_hsrc1s(_Empty())


@pytest.mark.parametrize("task_id", EVAL_TASK_IDS)
def test_the_gap_measurement_task_ids_are_registered(task_id):
    """The ids a runbook types. A missing one is a typo that costs a queued job, not a crash."""
    import hsrlab.tasks  # noqa: F401  registers every task

    assert task_id in gym.registry, f"{task_id} is not registered"
    entry = gym.registry[task_id].kwargs["env_cfg_entry_point"]
    assert "hsrc_variants" in entry, (
        f"{task_id} resolves to {entry!r}, which is not an hsrc_variants config -- an HSR-C task "
        "id pointing at an HSR-B config would report the wrong plant under the right name.")


def test_every_hsrc_eval_id_has_an_hsrb_counterpart():
    """A gap figure needs the pair. An HSR-C id with no HSR-B twin has nothing to be a gap from."""
    import hsrlab.tasks  # noqa: F401

    missing = [t for t in EVAL_TASK_IDS if t.replace("-HSRC", "") not in gym.registry]
    assert not missing, f"HSR-C eval ids whose HSR-B counterpart is not registered: {missing}"

def test_the_yaml_and_the_registry_agree_on_the_hsrc_eval_ids():
    """``frozen_baselines.yaml``'s ``hsrc_eval_task`` is what a runbook reads. It must resolve.

    The YAML is the single source of truth for baseline figures
    (``tests/test_baseline_consistency.py``), so it is also where the HSR-C arm of each pair
    belongs -- otherwise the gap measurement's task ids live only in prose, and a typo in prose
    costs a queued job rather than failing a test.
    """
    import pathlib

    import hsrlab.tasks  # noqa: F401
    yaml = pytest.importorskip("yaml")

    root = pathlib.Path(__file__).resolve().parents[1]
    with (root / "configs" / "frozen_baselines.yaml").open() as fh:
        data = yaml.safe_load(fh)

    declared = {name: e["hsrc_eval_task"] for name, e in data.items()
                if isinstance(e, dict) and e.get("hsrc_eval_task")}
    assert declared, "no entry declares an hsrc_eval_task"
    for name, task_id in sorted(declared.items()):
        assert task_id in gym.registry, f"{name}: hsrc_eval_task {task_id!r} is not registered"
        entry = gym.registry[task_id].kwargs["env_cfg_entry_point"]
        assert "hsrc_variants" in entry, (
            f"{name}: {task_id} resolves to {entry!r}, not an hsrc_variants config")
    # Every eval id this module exercises should also be declared, so the two lists cannot drift.
    assert set(EVAL_TASK_IDS) <= set(declared.values()), (
        f"eval ids not declared in the YAML: {sorted(set(EVAL_TASK_IDS) - set(declared.values()))}")
