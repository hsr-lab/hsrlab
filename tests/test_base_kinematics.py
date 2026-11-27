# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the HSR base kinematics.

No Isaac import: ``hsrlab.robots.base_kinematics`` is pure PyTorch precisely so its algebra can be
checked in a plain pytest process, and these tests hold it to that. Run them with
``python3 -m pytest tests/test_base_kinematics.py -q``.

The assertions are chosen to be facts about the *robot*, not about the code: a closed-form strafe
trajectory, the fixed-point turntable angle of a constant-radius arc, and the 0.832 m/s ceiling the
wheel velocity limit imposes. Each one would fail if a sign, an offset or a limit were wrong, and
none of them merely restates the implementation.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROBOTS = os.path.join(_HERE, "..", "source", "hsrlab", "hsrlab", "robots")


def _load():
    """Load base_kinematics standalone, without importing the hsrlab package.

    Same reason as tests/test_urdf_patch.py: ``hsrlab/__init__.py`` and ``robots/__init__.py`` pull
    in Isaac Lab, and this module is deliberately free of it. The sys.modules registration is
    required, not incidental -- ``@dataclass`` resolves annotations through
    ``sys.modules[cls.__module__]``.
    """
    name = "hsrlab_base_kinematics_standalone"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(_ROBOTS, "base_kinematics.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bk = _load()
GEOM = bk.HSR_BASE_GEOM
LIMITS = bk.HSR_BASE_LIMITS
R, B, D = GEOM.wheel_radius, GEOM.half_tread, GEOM.axle_offset


def test_geometry_matches_the_verified_urdf_values():
    """A guard on the constants themselves: every other test's numbers assume these."""
    assert (R, B, D) == (0.040, 0.133, 0.110)
    assert (LIMITS.wheel_vel, LIMITS.turntable_vel) == (20.8, 2.5)
    assert LIMITS.max_lin_vel is None and LIMITS.max_ang_vel is None


def test_round_trip_over_random_twists_and_all_quadrants_of_phi():
    """forward(inverse(twist, phi), phi) == twist, including phi at 0, +-pi/2, +-pi.

    The exactness matters: any loss here is a systematic bias between what a policy commands and
    what the base reports back to it.
    """
    torch.manual_seed(0)
    n = 4096
    vx = torch.empty(n).uniform_(-1.0, 1.0)
    vy = torch.empty(n).uniform_(-1.0, 1.0)
    omega = torch.empty(n).uniform_(-2.0, 2.0)
    phi = torch.empty(n).uniform_(-math.pi, math.pi)
    # Pin the singular-looking angles explicitly; uniform sampling never hits them.
    edges = torch.tensor([0.0, math.pi / 2, -math.pi / 2, math.pi, -math.pi, 1e-7, math.pi - 1e-7])
    phi[: len(edges)] = edges

    out_vx, out_vy, out_omega = bk.forward(*bk.inverse(vx, vy, omega, phi, geom=GEOM), phi, geom=GEOM)
    for got, want, name in ((out_vx, vx, "vx"), (out_vy, vy, "vy"), (out_omega, omega, "omega")):
        assert torch.allclose(got, want, rtol=1e-5, atol=1e-5), \
            f"{name} round-trip max error {(got - want).abs().max().item():.3e}"


def test_strafe_transient_matches_the_closed_form_solution():
    """Commanding (0, V, 0) from phi=0 gives dphi/dt = (V/d) cos(phi).

    Separating gives ln(tan(phi/2 + pi/4)) = (V/d) t, the Gudermannian: the turntable approaches
    +-pi/2 asymptotically and never reaches it, which is the honest statement that this base cannot
    strafe -- it can only spend time turning its drive unit sideways. At V = 0.2 m/s reaching 80 deg
    takes ~1.34 s, and that second and a third of wheel motion is what a policy pays for a lateral
    command.
    """
    v, dt, target = 0.2, 1.0 / 60.0, math.radians(80.0)
    analytic = (D / v) * math.log(math.tan(target / 2 + math.pi / 4))
    assert analytic == pytest.approx(1.34, abs=0.02)  # the figure quoted in the derivation notes

    phi = torch.zeros(1)
    zero = torch.zeros(1)
    t = 0.0
    for _ in range(10_000):
        if phi.item() >= target:
            break
        _, _, phidot = bk.inverse(zero, torch.full((1,), v), zero, phi, geom=GEOM)
        phi = phi + phidot * dt
        t += dt
    else:
        pytest.fail("integration never reached 80 deg")

    assert t == pytest.approx(analytic, rel=0.05), f"integrated {t:.4f} s vs analytic {analytic:.4f} s"


def test_strafe_at_0_3_saturates_the_turntable():
    """V = 0.3 m/s asks for phidot = V/d = 2.727 rad/s from rest, over the 2.5 rad/s joint limit."""
    v = torch.tensor([0.3])
    zero = torch.zeros(1)
    _, _, phidot = bk.inverse(zero, v, zero, zero, geom=GEOM)
    assert phidot.item() == pytest.approx(0.3 / D, rel=1e-6)
    assert phidot.item() > LIMITS.turntable_vel

    scale = bk.feasible_scale(zero, v, zero, zero, geom=GEOM, limits=LIMITS)
    assert 0.0 < scale.item() < 1.0
    assert scale.item() == pytest.approx(LIMITS.turntable_vel / (0.3 / D), rel=1e-6)

    _, _, phidot_s = bk.inverse(zero, scale * v, zero, zero, geom=GEOM)
    assert abs(phidot_s.item()) <= LIMITS.turntable_vel + 1e-6


def test_constant_radius_arc_has_a_steady_turntable_angle():
    """vx=V, vy=0, omega=V/R holds phidot=0 only where sin(phi) = -d/R.

    The offset drive unit trails the turn: on a 1 m circle it sits 6.3 deg off the body's heading,
    and that lean is a permanent feature of an arc, not a transient. A controller that assumes
    phi -> 0 in steady state is wrong by exactly this angle.
    """
    v, radius = 0.4, 1.0
    phi_fix = math.asin(-D / radius)
    assert phi_fix == pytest.approx(-0.1103, abs=1e-3)

    args = (torch.full((1,), v), torch.zeros(1), torch.full((1,), v / radius))
    _, _, phidot = bk.inverse(*args, torch.full((1,), phi_fix), geom=GEOM)
    assert abs(phidot.item()) < 1e-6, f"phidot = {phidot.item():.3e} at the predicted fixed point"

    # And it is an attractor from the side, not a coincidence: phidot pushes phi back toward it.
    below, above = bk.inverse(*args, torch.tensor([phi_fix - 0.05, phi_fix + 0.05]), geom=GEOM)[2]
    assert below > 0.0 > above


def test_spin_in_place_moves_only_the_turntable():
    """(0, 0, omega) must be exactly zero wheel motion and phidot = -omega.

    Rotating base_link about the turntable axis while the drive unit stays put in the world: the
    wheels do not roll at all. Any nonzero wheel command here would mean the axle offset had leaked
    into the pure-rotation column of the map.
    """
    omega = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0])
    phi = torch.tensor([-math.pi, -0.7, 0.0, 0.7, math.pi])
    thetadot_r, thetadot_l, phidot = bk.inverse(torch.zeros(5), torch.zeros(5), omega, phi, geom=GEOM)
    assert torch.equal(thetadot_r, torch.zeros(5))
    assert torch.equal(thetadot_l, torch.zeros(5))
    assert torch.equal(phidot, -omega)


def test_saturation_preserves_the_commanded_direction():
    """The whole point of a scalar scale: a clipped command must still point where it was aimed.

    Per-actuator clipping fails this test by construction -- see the docstring of feasible_scale and
    the 29-of-100 incident it cites in validation/scripted_pickplace.py.
    """
    vx = torch.tensor([3.0, -2.0, 0.5, -4.0])
    vy = torch.tensor([1.5, 2.0, -3.0, -0.25])
    omega = torch.tensor([2.0, -3.0, 1.0, 0.0])
    phi = torch.tensor([0.0, 0.6, -1.2, math.pi / 2])

    scale = bk.feasible_scale(vx, vy, omega, phi, geom=GEOM, limits=LIMITS)
    assert (scale < 1.0).all(), "these commands are meant to be over limit"

    got_vx, got_vy, got_omega = bk.forward(
        *bk.inverse(scale * vx, scale * vy, scale * omega, phi, geom=GEOM), phi, geom=GEOM
    )
    n_cmd = torch.sqrt(vx * vx + vy * vy)
    n_got = torch.sqrt(got_vx * got_vx + got_vy * got_vy)
    cos = (got_vx * vx + got_vy * vy) / (n_got * n_cmd)
    angle = torch.rad2deg(torch.acos(cos.clamp(-1.0, 1.0)))
    assert (angle < 0.5).all(), f"direction bent by up to {angle.max().item():.3f} deg"
    assert (n_got < n_cmd).all(), "a saturated command must be slower, not faster"
    # The yaw rate is scaled by the same scalar, so the full twist -- not just its linear part --
    # stays parallel. That is what keeps phidot = Omega - omega homogeneous.
    assert torch.allclose(got_omega, scale * omega, rtol=1e-5, atol=1e-6)

    _, _, phidot = bk.inverse(scale * vx, scale * vy, scale * omega, phi, geom=GEOM)
    assert (phidot.abs() <= LIMITS.turntable_vel + 1e-5).all()


def test_forward_speed_ceiling_is_the_wheel_limit():
    """r * 20.8 = 0.832 m/s, and nothing scales above it."""
    ceiling = R * LIMITS.wheel_vel
    assert ceiling == pytest.approx(0.832, abs=1e-9)

    phi = torch.tensor([0.0, 0.3, -0.9, math.pi / 2, math.pi])
    vx = torch.full((5,), 100.0)
    zeros = torch.zeros(5)
    scale = bk.feasible_scale(vx, zeros, zeros, phi, geom=GEOM, limits=LIMITS)
    got_vx, got_vy, _ = bk.forward(*bk.inverse(scale * vx, zeros, zeros, phi, geom=GEOM), phi, geom=GEOM)
    speed = torch.sqrt(got_vx * got_vx + got_vy * got_vy)
    assert (speed <= ceiling + 1e-4).all(), f"reached {speed.max().item():.4f} m/s"
    # Aligned with the drive unit the wheel limit is the only binding one, so the ceiling is met.
    assert speed[0].item() == pytest.approx(ceiling, rel=1e-5)


def test_zero_command_and_optional_envelope():
    """scale is exactly 1.0 for a zero command (no 0/0), and the twist envelope also binds."""
    z = torch.zeros(3)
    assert torch.equal(bk.feasible_scale(z, z, z, torch.tensor([0.0, 1.0, -2.0]), geom=GEOM, limits=LIMITS),
                       torch.ones(3))

    capped = bk.BaseLimits(max_lin_vel=0.2, max_ang_vel=0.5)
    vx = torch.tensor([0.4])
    scale = bk.feasible_scale(vx, torch.zeros(1), torch.zeros(1), torch.zeros(1), geom=GEOM, limits=capped)
    assert scale.item() == pytest.approx(0.5, rel=1e-6)  # 0.2 / 0.4, well inside the wheel limit
    scale = bk.feasible_scale(torch.zeros(1), torch.zeros(1), torch.tensor([2.0]), torch.zeros(1),
                              geom=GEOM, limits=capped)
    assert scale.item() == pytest.approx(0.25, rel=1e-6)  # 0.5 / 2.0; phidot = -2.0 is inside 2.5


def test_batched_and_device_agnostic():
    """Leading env dimension, float32 out, and scalars broadcast against a batch."""
    phi = torch.linspace(-math.pi, math.pi, 64)
    thetadot_r, thetadot_l, phidot = bk.inverse(0.3, 0.0, 0.2, phi, geom=GEOM)
    assert thetadot_r.shape == thetadot_l.shape == phidot.shape == (64,)
    assert thetadot_r.dtype == torch.float32
    with pytest.raises(TypeError):
        bk.inverse(0.3, 0.0, 0.2, 0.0, geom=GEOM)  # no tensor -> no device to infer


def test_lateral_velocity_is_available_immediately_not_delayed():
    """A lateral command is met in full on the first step, with zero body yaw.

    This pins a correction. The mechanism was first described -- in this project's own earlier audit
    -- as making lateral motion *delayed*, available only once the turntable had swung round.
    The kinematics say otherwise: commanding ``(0, V, 0)`` at ``phi = 0`` gives ``Omega = V/d`` and
    hence ``w = Omega*d = V``, so the body translates sideways at the full commanded speed while the
    turntable absorbs the rotation. The distinction matters because a delay can be waited out and a
    ceiling cannot.
    """
    bk = _load()
    g = bk.HSR_BASE_GEOM
    phi = torch.zeros(1)
    V = 0.2
    tr, tl, pd = bk.inverse(torch.zeros(1), torch.tensor([V]), torch.zeros(1), phi, geom=g)
    vx, vy, omega = bk.forward(tr, tl, pd, phi, geom=g)

    assert vy.item() == pytest.approx(V, rel=1e-5), "lateral velocity is not delivered on step one"
    assert vx.item() == pytest.approx(0.0, abs=1e-6)
    assert omega.item() == pytest.approx(0.0, abs=1e-6), "the chassis should not yaw; the turntable does"
    # The wheels counter-rotate: that is the turntable being driven round.
    assert tr.item() == pytest.approx(-tl.item(), rel=1e-5)
    assert tr.item() == pytest.approx(V / g.axle_offset * g.half_tread / g.wheel_radius, rel=1e-5)


def test_sustained_lateral_speed_has_an_angle_dependent_ceiling():
    """The real constraint: 0.275 m/s facing forward, 0.832 m/s already sideways.

    ``V_max(phi) = min(phidot_max * d / cos(phi), r * thetadot_max)``. The planar abstraction this
    replaces offers the wheel limit in every direction at all times, which is the overstatement the
    V1/V2 comparison exists to quantify.
    """
    bk = _load()
    g, l = bk.HSR_BASE_GEOM, bk.HSR_BASE_LIMITS

    # Facing forward: the turntable rate binds.
    ceiling_fwd = l.turntable_vel * g.axle_offset
    assert ceiling_fwd == pytest.approx(0.275, abs=1e-3)
    s = bk.feasible_scale(torch.zeros(1), torch.tensor([ceiling_fwd]), torch.zeros(1),
                          torch.zeros(1), geom=g, limits=l)
    assert s.item() == pytest.approx(1.0, abs=1e-3), "the ceiling itself must be feasible"

    # Just above it, the command is scaled down, and the achieved speed sits at the ceiling.
    over = 0.30
    s = bk.feasible_scale(torch.zeros(1), torch.tensor([over]), torch.zeros(1),
                          torch.zeros(1), geom=g, limits=l)
    assert s.item() < 1.0
    assert (over * s.item()) == pytest.approx(ceiling_fwd, rel=2e-2)

    # Already sideways: the wheel limit binds instead, and it is far higher.
    phi = torch.tensor([math.pi / 2])
    tr, tl, pd = bk.inverse(torch.zeros(1), torch.tensor([0.80]), torch.zeros(1), phi, geom=g)
    assert abs(pd.item()) < 0.05, "at phi = 90 deg the turntable barely needs to move"
    assert abs(tr.item()) <= l.wheel_vel and abs(tl.item()) <= l.wheel_vel
