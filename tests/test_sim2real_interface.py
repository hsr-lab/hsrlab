# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The deployment contract, checked against the robot that will execute it.

Two things are tested here, and they are the same thing seen from two ends.

**The limits.** ``sim2real/interface.py`` declares the joint limits an adapter is allowed to
command. Until 2026-10-09 it declared exactly one robot's, and it was the wrong one: HSRLab
simulates an HSR-B (``hsrb4s``) while the lab's robot is an HSR-C (``hsrc1s``). On two joints
the limits differ, and they differ in a shape built to pass inspection: ``arm_roll_joint`` keeps
its midpoint (+0.875 rad on both robots) and loses 9.74 deg at EACH end, so nothing about the
joint's centre or its symmetry looks wrong while a saturating policy commands 0.17 rad past both
of the real limits -- and the declared contract clips nothing, because it is checking against
the wrong robot. A test that compared the declared numbers against a second copy of the same
literals would pass too, so :func:`test_hsr_c_arm_limits_are_the_expanded_urdfs` re-parses the
authoritative URDF instead -- the fully expanded description the running robot's
``robot_state_publisher`` actually published (`the lab hardware record` 11.3).

**The latency.** ``DelayedAction``'s fixed-integer delay cannot represent what the robot does:
command-to-motion onset measured across eleven base manoeuvres runs from ~17 ms at the wheels to
~53-60 ms at the body (`the lab hardware record` 9.1 and 10.6, and the ``command_latency`` entry
in ``configs/robot/hsr_realistic_base.yaml``). ``delay_steps`` therefore also takes a range. The
tests that matter are the two conservation properties: the fixed path must still be the OLD path
-- ``test_fixed_delay_matches_the_pre_range_implementation`` re-implements the previous ring
buffer and demands the same tensors, because ``HSR-PickPlace-EMA-Latency-v0`` (2 steps) and
``-Latency1-v0`` (1 step) are measured results that have to keep reproducing -- and the
randomised path must deliver each env's command exactly its own sampled number of steps late.

Loading conventions, both deliberate:

* ``interface.py`` is loaded BY FILE PATH. It is pure NumPy dataclasses by design, and
  ``hsrlab/__init__.py`` pulls in ``isaaclab_tasks``; importing the module in isolation is how
  the "no simulator in the contract" promise gets checked rather than asserted.
* ``actions.py`` needs ``isaaclab.managers.action_manager.ActionTerm``. When Isaac Lab is
  installed it is imported for real. When it is not, a minimal stand-in stands in for exactly
  that one base class and is removed from ``sys.modules`` again immediately, so this module can
  never shadow a real Isaac Lab for the rest of the suite.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import sys
import types
import xml.etree.ElementTree as ET

import numpy as np
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INTERFACE_PY = os.path.join(REPO_ROOT, "source", "hsrlab", "hsrlab", "sim2real", "interface.py")
ACTIONS_PY = os.path.join(REPO_ROOT, "source", "hsrlab", "hsrlab", "mdp", "actions.py")
HSRC_URDF = os.path.join(REPO_ROOT, "third_party", "hsrc1s_robot_description.urdf")
HSRB_URDF = os.path.join(REPO_ROOT, "third_party", "hsr_description", "robots", "hsrb4s.urdf")

requires_hsrc_urdf = pytest.mark.skipif(
    not os.path.isfile(HSRC_URDF),
    reason=f"HSR-C expanded URDF not present ({HSRC_URDF}); third_party/ is gitignored",
)
requires_hsrb_urdf = pytest.mark.skipif(
    not os.path.isfile(HSRB_URDF),
    reason=f"official HSR-B description not fetched ({HSRB_URDF}); third_party/ is gitignored",
)

try:  # DelayedAction is a torch ring buffer; interface.py deliberately is not.
    import torch
except ImportError:  # pragma: no cover - exercised only on an interpreter without torch
    torch = None  # type: ignore[assignment]

requires_torch = pytest.mark.skipif(torch is None, reason="DelayedAction needs torch")


# ---------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------


def _load_by_path(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def iface():
    """``interface.py``, standalone. No Isaac, no torch, no ROS -- that is the contract."""
    return _load_by_path("hsrlab_sim2real_interface_undertest", INTERFACE_PY)


def _isaaclab_stub() -> dict[str, types.ModuleType]:
    """The one base class ``actions.py`` imports, and nothing else."""

    class ActionTerm:
        def __init__(self, cfg, env):
            self.cfg = cfg
            self._env = env

        @property
        def num_envs(self) -> int:
            return self._env.num_envs

        @property
        def device(self):
            return self._env.device

    root = types.ModuleType("isaaclab")
    root.__path__ = []  # type: ignore[attr-defined]
    managers = types.ModuleType("isaaclab.managers")
    managers.__path__ = []  # type: ignore[attr-defined]
    action_manager = types.ModuleType("isaaclab.managers.action_manager")
    action_manager.ActionTerm = ActionTerm  # type: ignore[attr-defined]
    managers.action_manager = action_manager  # type: ignore[attr-defined]
    root.managers = managers  # type: ignore[attr-defined]
    return {
        "isaaclab": root,
        "isaaclab.managers": managers,
        "isaaclab.managers.action_manager": action_manager,
    }


@pytest.fixture(scope="module")
def actions():
    """``actions.py``, with Isaac Lab if it is installed and a stand-in base class if not.

    The stand-in is torn out of ``sys.modules`` before any other test module runs: a fake
    ``isaaclab`` left behind would silently shadow the real one for the whole session, which
    would be a far worse bug than the one this file is testing.
    """
    if torch is None:
        pytest.skip("DelayedAction needs torch")
    if importlib.util.find_spec("isaaclab") is not None:
        return _load_by_path("hsrlab_actions_undertest", ACTIONS_PY)

    stubs = _isaaclab_stub()
    injected = [name for name in stubs if name not in sys.modules]
    sys.modules.update({name: mod for name, mod in stubs.items() if name in injected})
    try:
        return _load_by_path("hsrlab_actions_undertest", ACTIONS_PY)
    finally:
        for name in injected:
            sys.modules.pop(name, None)


# ---------------------------------------------------------------------------------------
# URDF helpers -- the limits come out of the file, never out of a second copy of the
# literals they are supposed to be checking.
# ---------------------------------------------------------------------------------------


def _joint_limits(urdf_path: str) -> dict[str, tuple[float, float]]:
    root = ET.parse(urdf_path).getroot()
    out: dict[str, tuple[float, float]] = {}
    for joint in root.iter("joint"):
        limit = joint.find("limit")
        name = joint.get("name")
        if limit is None or name is None:
            continue
        lower, upper = limit.get("lower"), limit.get("upper")
        if lower is None or upper is None:
            continue
        out[name] = (float(lower), float(upper))
    return out


# ---------------------------------------------------------------------------------------
# A: the limits
# ---------------------------------------------------------------------------------------


def test_the_alias_still_means_the_simulated_robot(iface):
    """``HSR_SPEC`` must not quietly change robot: HSR-B numbers are published results."""
    assert iface.HSR_SPEC is iface.HSR_B_SPEC
    assert iface.HSR_B_SPEC.model == "hsrb4s"
    assert iface.HSR_C_SPEC.model == "hsrc1s"
    assert iface.spec_for_model("hsrb4s") is iface.HSR_B_SPEC
    assert iface.spec_for_model("hsrc1s") is iface.HSR_C_SPEC
    with pytest.raises(ValueError):
        iface.spec_for_model("hsrb4s ")  # a near-miss must raise, not fall back to a default


def test_the_hsr_b_spec_is_unchanged(iface):
    """The contract the HSR-B results were produced against, frozen as literals.

    Deliberately a second copy of the numbers, unlike every other check here: the point of this
    one is that a future edit to the default spec FAILS, including on a machine with no
    ``third_party/``.
    """
    spec = iface.HSR_B_SPEC
    assert spec.arm_joints == (
        "arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint",
    )
    assert spec.arm_limits == (
        (0.0, 0.69), (-2.62, 0.0), (-2.09, 3.84), (-1.92, 1.22), (-1.92, 3.67),
    )
    assert spec.head_limits == ((-3.84, 1.75), (-1.57, 0.52))
    assert spec.torso_limits == (0.0, 0.345)
    assert spec.gripper_limits == (-0.798, 1.24)
    assert spec.base_velocity_limits == (0.8, 0.8, 1.5)
    assert spec.control_hz == 60.0
    assert spec.quaternion_order == "xyzw"
    assert spec.torso_lift_ratio == 0.5


@requires_hsrb_urdf
def test_the_hsr_b_spec_is_the_official_urdfs(iface):
    limits = _joint_limits(HSRB_URDF)
    spec = iface.HSR_B_SPEC
    for name, declared in zip(spec.arm_joints, spec.arm_limits):
        assert limits[name] == pytest.approx(declared, abs=1e-9), name


@requires_hsrc_urdf
def test_hsr_c_arm_limits_are_the_expanded_urdfs(iface):
    """The authoritative source is the URDF the real robot loaded, so parse that one.

    ``third_party/hsrc1s_robot_description.urdf`` is the fully expanded description
    ``robot_state_publisher`` was publishing on 2026-10-09, with every xacro macro resolved --
    so it settles parameter-substitution questions that reading the ``.xacro`` files cannot.
    """
    limits = _joint_limits(HSRC_URDF)
    spec = iface.HSR_C_SPEC
    for name, declared in zip(spec.arm_joints, spec.arm_limits):
        assert limits[name] == pytest.approx(declared, abs=1e-9), name
    # The rest of the declared contract, same file, same rule.
    for name, declared in zip(spec.head_joints, spec.head_limits):
        assert limits[name] == pytest.approx(declared, abs=1e-9), name
    assert limits[spec.torso_joint] == pytest.approx(spec.torso_limits, abs=1e-9)
    assert limits[spec.gripper_joint] == pytest.approx(spec.gripper_limits, abs=1e-9)


@requires_hsrc_urdf
@requires_hsrb_urdf
def test_exactly_two_arm_joints_differ_between_the_robots(iface):
    """Which joints moved, and HOW -- the shape of the difference is the safety argument.

    Recorded because the project's own notes get this wrong: the plan and
    `the lab hardware record` 2 describe ``arm_roll`` as "rotated 9.74 deg, span identical".
    The span is not identical (5.93 vs 5.59 rad). The window is narrowed symmetrically about an
    UNCHANGED midpoint, by 9.74 deg at each end. The practical difference matters: on the
    rotation reading HSR-C would have 0.17 rad of travel an HSR-B-limited policy never explores,
    and it does not -- HSR-C's travel is a strict subset of HSR-B's.
    """
    b, c = _joint_limits(HSRB_URDF), _joint_limits(HSRC_URDF)
    differing = {n for n in iface.HSR_B_SPEC.arm_joints if b[n] != c[n]}
    assert differing == {"arm_roll_joint", "wrist_flex_joint"}

    span = lambda lim: lim[1] - lim[0]  # noqa: E731
    mid = lambda lim: 0.5 * (lim[0] + lim[1])  # noqa: E731

    assert span(c["arm_roll_joint"]) < span(b["arm_roll_joint"])
    assert mid(c["arm_roll_joint"]) == pytest.approx(mid(b["arm_roll_joint"]), abs=1e-9), (
        "the midpoint is what did NOT move: a centre or symmetry check cannot catch this"
    )
    assert math.degrees(c["arm_roll_joint"][0] - b["arm_roll_joint"][0]) == pytest.approx(9.74, abs=0.01)
    assert math.degrees(b["arm_roll_joint"][1] - c["arm_roll_joint"][1]) == pytest.approx(9.74, abs=0.01)
    assert math.degrees(c["wrist_flex_joint"][0] - b["wrist_flex_joint"][0]) == pytest.approx(9.74, abs=0.01)
    assert c["wrist_flex_joint"][1] == b["wrist_flex_joint"][1]

    # The safety-relevant invariant, over every joint in the contract, not just the two:
    # HSR-C's limits are inside HSR-B's, so an HSR-B-limited command can always overshoot.
    for name in iface.HSR_B_SPEC.arm_joints:
        assert c[name][0] >= b[name][0] and c[name][1] <= b[name][1], name


def test_clip_arm_on_hsr_c_catches_a_command_that_is_legal_on_hsr_b(iface):
    """The safety case, stated as the failure it prevents.

    ``arm_roll = 3.80 rad`` and ``wrist_flex = -1.90 rad`` are both inside HSR-B's limits, so the
    old contract passed them through untouched and an adapter would have sent them to the robot.
    Both are outside HSR-C's.
    """
    illegal = np.array([0.3, -1.0, 3.80, -1.90, 0.0])

    unchanged = iface.HSR_B_SPEC.clip_arm(illegal)
    assert np.array_equal(unchanged, illegal), "HSR-B must not clip its own legal command"

    clipped = iface.HSR_C_SPEC.clip_arm(illegal)
    assert clipped[2] == pytest.approx(3.67)
    assert clipped[3] == pytest.approx(-1.75)
    # And nothing else moved: the other three joints are identical on the two robots.
    assert np.array_equal(clipped[[0, 1, 4]], illegal[[0, 1, 4]])

    # The same thing through the action, which is the path an adapter actually takes.
    action = iface.HSRAction(
        base_velocity=np.zeros(3),
        arm_position=illegal.copy(),
        gripper_command=0.0,
        spec=iface.HSR_C_SPEC,
    )
    assert action.clipped().arm_position[2] == pytest.approx(3.67)
    assert action.clipped().spec is iface.HSR_C_SPEC


def test_hsr_c_base_envelope_is_the_measured_one(iface):
    """0.9256 m/s is an arithmetic claim about two lab-read numbers; check the arithmetic."""
    vx, vy, yaw = iface.HSR_C_SPEC.base_velocity_limits
    wheel_velocity_limit, wheel_radius = 20.8, 0.0445  # controllers_hsrc.yaml; expanded URDF
    assert vx == pytest.approx(wheel_velocity_limit * wheel_radius, abs=1e-4)
    assert vy == vx, "the HSR is commanded omnidirectionally; the ceiling is the same either way"
    assert yaw == pytest.approx(1.8), "yaw_velocity_limit, read from the robot's own controller"
    # Not HSR-B's radius (0.832) and not the common controllers.yaml's 8.5 rad/s (0.378).
    assert not math.isclose(vx, 0.040 * wheel_velocity_limit, rel_tol=1e-3)
    assert not math.isclose(vx, 8.5 * wheel_radius, rel_tol=1e-3)
    # The envelope widened on every axis, so a policy clipped to HSR-B's stays admissible.
    assert all(c >= b for c, b in zip(iface.HSR_C_SPEC.base_velocity_limits,
                                      iface.HSR_B_SPEC.base_velocity_limits))


@requires_hsrc_urdf
def test_the_hsr_c_wheel_radius_the_envelope_rests_on_is_in_the_urdf():
    """0.0445 m is half the derivation of 0.9256 m/s, and it is HSR-C's, not HSR-B's."""
    source = open(HSRC_URDF, encoding="utf-8").read()
    block = re.search(r"<link name=\"base_r_drive_wheel_link\".*?</link>", source, re.S)
    assert block, "base_r_drive_wheel_link not found in the expanded URDF"
    radii = {float(r) for r in re.findall(r"<cylinder[^>]*radius=\"([0-9.]+)\"", block.group(0))}
    assert radii == {0.0445}, radii


def test_the_contract_imports_no_simulator(iface):
    """The module docstring's first promise, enforced: no torch, no Isaac, no ROS."""
    source = open(INTERFACE_PY, encoding="utf-8").read()
    for forbidden in ("import torch", "import isaaclab", "import rclpy", "from isaaclab"):
        assert forbidden not in source, forbidden
    assert iface.HSRObservation.__module__ == iface.__name__


# ---------------------------------------------------------------------------------------
# B: the delay
# ---------------------------------------------------------------------------------------


class _Scene:
    """Minimal stand-in for ``InteractiveScene``: resolve an asset name to something.

    ``DelayedAction`` itself never touches the asset -- it only buffers raw actions -- but Isaac
    Lab's real ``ActionTerm.__init__`` does ``self._asset = self._env.scene[self.cfg.asset_name]``
    unconditionally. Without this the tests pass under the no-Isaac stand-in base class and fail
    on a machine that HAS Isaac Lab, which is the worse of the two outcomes: the environment where
    the code actually runs is the one where the test does not.
    """

    def __getitem__(self, name: str) -> object:
        return object()


class _Env:
    """The attributes ``ActionTerm`` reads, including the scene its constructor indexes."""

    def __init__(self, num_envs: int, device: str = "cpu"):
        self.num_envs = num_envs
        self.device = device
        self.physics_dt = 1.0 / 120.0
        self.scene = _Scene()


def _recorder_cls(actions_module):
    """An inner action term that records exactly what the wrapper handed it.

    Derived from whatever ``ActionTerm`` ``actions.py`` actually imported -- the real Isaac Lab
    one when it is installed, the stand-in otherwise -- so the inner term is never a different
    kind of object from the one the wrapper was written against.
    """

    class _Recorder(actions_module.DelayedAction.__bases__[0]):
        def __init__(self, cfg, env):
            super().__init__(cfg, env)
            self.seen: list[torch.Tensor] = []
            self._raw = torch.zeros(env.num_envs, cfg.dim, device=env.device)
            self.resets: list[object] = []

        @property
        def action_dim(self) -> int:
            return self.cfg.dim

        @property
        def raw_actions(self):
            return self._raw

        @property
        def processed_actions(self):
            return self._raw

        def process_actions(self, actions):
            self.seen.append(actions.clone())
            self._raw[:] = actions

        def apply_actions(self):
            pass

        def reset(self, env_ids=None):
            self.resets.append(env_ids)

    return _Recorder


def _make(actions_module, delay_steps, num_envs=8, dim=3):
    # `debug_vis` is read by Isaac Lab's real ActionTerm.__init__ (set_debug_vis). It is absent
    # from a bare SimpleNamespace, so without it these tests pass under the no-Isaac stand-in and
    # fail wherever Isaac Lab is actually installed -- i.e. everywhere the code runs.
    inner_cfg = types.SimpleNamespace(
        class_type=_recorder_cls(actions_module), asset_name="robot", dim=dim, debug_vis=False,
    )
    cfg = types.SimpleNamespace(
        class_type=actions_module.DelayedAction,
        asset_name="robot",
        wrapped=inner_cfg,
        delay_steps=delay_steps,
        debug_vis=False,
    )
    return actions_module.DelayedAction(cfg, _Env(num_envs)), cfg


@requires_torch
def test_delay_bounds_rejects_what_it_cannot_model(actions):
    bounds = actions._delay_bounds
    assert bounds(1) == (1, 1)
    assert bounds(2) == (2, 2)
    assert bounds((2, 4)) == (2, 4)
    assert bounds((3, 3)) == (3, 3)
    for bad in (0, -1, (0, 3), (4, 2), (2,), (2, 3, 4), 2.5, (2.0, 4.0), "2", None):
        with pytest.raises(ValueError):
            bounds(bad)


@requires_torch
def test_fixed_delay_matches_the_pre_range_implementation(actions):
    """``delay_steps=2`` must be the OLD code, not a new code path that agrees in spirit.

    The reference below is the implementation as it stood before ``delay_steps`` could be a
    range (one ring of depth ``delay_steps``, read-then-write, head advanced every step, buffer
    zeroed on reset). ``HSR-PickPlace-EMA-Latency-v0`` at 2 steps and ``-Latency1-v0`` at 1 step
    measured -0.345 and -0.203 success against this exact arithmetic.
    """
    for delay in (1, 2, 3):
        torch.manual_seed(delay)
        term, _ = _make(actions, delay, num_envs=6, dim=4)

        buf = torch.zeros(delay, 6, 4)
        head = 0

        for step in range(25):
            action = torch.randn(6, 4)
            term.process_actions(action)

            due = buf[head].clone()
            buf[head] = action
            head = (head + 1) % delay

            assert torch.equal(term._inner.seen[-1], due), f"delay={delay}, step={step}"

            if step == 9:  # partial reset, the case the ring buffer gets wrong if mishandled
                ids = torch.tensor([1, 4])
                term.reset(ids)
                buf[:, ids] = 0.0
            if step == 17:
                term.reset(None)
                buf.zero_()

        assert term._buf.shape[0] == delay
        assert torch.equal(term.delay_steps, torch.full((6,), delay, dtype=torch.long))


@requires_torch
def test_a_fixed_delay_draws_no_random_numbers(actions):
    """Bit-identical includes the RNG STREAM: a stray draw would reshuffle everything downstream."""
    torch.manual_seed(1234)
    before = torch.random.get_rng_state()
    term, _ = _make(actions, 2, num_envs=16)
    for _ in range(5):
        term.process_actions(torch.zeros(16, 3))
        term.reset(None)
    assert torch.equal(torch.random.get_rng_state(), before)


@requires_torch
def test_a_randomised_delay_stays_inside_its_bounds_and_sizes_the_buffer(actions):
    torch.manual_seed(0)
    term, _ = _make(actions, (2, 4), num_envs=512)
    assert term._buf.shape[0] == 4, "the ring must be sized for the MAXIMUM delay"
    for _ in range(10):
        term.reset(None)
        delays = term.delay_steps
        assert delays.shape == (512,)
        assert int(delays.min()) >= 2 and int(delays.max()) <= 4
    # Over ten resets of 512 envs, every value in the range must have been drawn.
    seen = set()
    for _ in range(10):
        term.reset(None)
        seen.update(int(d) for d in term.delay_steps.unique())
    assert seen == {2, 3, 4}


@requires_torch
def test_a_randomised_delay_resamples_per_episode_and_only_for_the_reset_envs(actions):
    torch.manual_seed(7)
    term, _ = _make(actions, (1, 8), num_envs=256)
    first = term.delay_steps.clone()

    ids = torch.arange(0, 128)
    term.reset(ids)
    after = term.delay_steps
    assert torch.equal(after[128:], first[128:]), "envs that did not reset must keep their delay"
    assert not torch.equal(after[:128], first[:128]), "a reset must resample (1..8, 128 envs)"

    term.reset(None)
    assert not torch.equal(term.delay_steps, after)


@requires_torch
def test_each_env_gets_its_own_command_exactly_its_own_delay_late(actions):
    """The property the whole wrapper exists for, now per-env.

    Actions are tagged with the step index, so the applied command names the step it was issued
    on. Before an env's history is long enough the honest answer is zero -- a controller that has
    not yet received a command -- which is the semantics the fixed version documented.
    """
    torch.manual_seed(3)
    num_envs, dim = 64, 2
    term, _ = _make(actions, (1, 5), num_envs=num_envs, dim=dim)
    delays = term.delay_steps.clone()

    for step in range(30):
        term.process_actions(torch.full((num_envs, dim), float(step)))
        applied = term._inner.seen[-1]
        for env in range(num_envs):
            d = int(delays[env])
            expected = float(step - d) if step >= d else 0.0
            assert applied[env, 0].item() == pytest.approx(expected), (step, env, d)


@requires_torch
def test_the_delay_is_applied_to_the_raw_action_before_the_wrapped_term(actions):
    """Documented semantics: the wrapper reports what was APPLIED, not what the policy wished."""
    torch.manual_seed(11)
    term, _ = _make(actions, 2, num_envs=4, dim=3)
    wish = torch.full((4, 3), 5.0)
    term.process_actions(wish)
    assert torch.equal(term.raw_actions, torch.zeros(4, 3)), "step 1 of a 2-step delay applies nothing"
    assert torch.equal(term.processed_actions, term._inner.processed_actions)
    term.process_actions(torch.full((4, 3), 6.0))
    term.process_actions(torch.full((4, 3), 7.0))
    assert torch.equal(term.raw_actions, wish), "the first command lands two steps later"


@requires_torch
def test_reset_zeroes_the_pending_queue_for_the_reset_envs_only(actions):
    """An env that resets starts from zeros; an env that did not keeps its command in flight."""
    torch.manual_seed(5)
    term, _ = _make(actions, 3, num_envs=4, dim=1)
    term.process_actions(torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
    term.reset(torch.tensor([0, 2]))
    for _ in range(3):  # three more steps bring the ring back to the slot that holds it
        term.process_actions(torch.zeros(4, 1))
    applied = term._inner.seen[-1]
    assert applied.flatten().tolist() == [0.0, 2.0, 0.0, 4.0]
    assert term._inner.resets, "the wrapped term must still be reset"
