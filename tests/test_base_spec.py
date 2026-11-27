# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The base datasheet's provenance promise, enforced.

Four of these tests are schema checks -- every leaf carries a value, a unit and a tag from
the four-word vocabulary; every UNKNOWN says what it assumes, why, and how to measure it;
every INFERRED says what it reasoned from. Useful, but cheap.

The one that earns its keep is :func:`test_verified_fields_match_the_official_urdf`. It
re-parses the official URDF and asserts that every number claiming
``VERIFIED_FROM_OFFICIAL_MODEL`` is actually in it. Without that test the provenance tags
are prose: a comment saying "verified" verifies nothing, and drifts silently when the
upstream model is updated. With it, the claim is executable.

``third_party/`` is gitignored and fetched on demand, so the URDF tests skip when it is
absent rather than failing CI on a machine that has no assets.

This module loads ``base_spec.py`` BY FILE PATH rather than as ``hsrlab.robots.base_spec``.
That is not a workaround, it is part of the test: ``hsrlab/__init__.py`` pulls in
``isaaclab_tasks``, and the loader's contract is that it works before Isaac exists. Loading
it in isolation is how that contract gets checked -- see
:func:`test_loader_does_not_import_isaac`.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import struct
import sys
import xml.etree.ElementTree as ET

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC_YAML = os.path.join(REPO_ROOT, "configs", "robot", "hsr_realistic_base.yaml")
LOADER_PY = os.path.join(REPO_ROOT, "source", "hsrlab", "hsrlab", "robots", "base_spec.py")
URDF = os.path.join(REPO_ROOT, "third_party", "hsr_description", "robots", "hsrb4s.urdf")
BASE_STL = os.path.join(REPO_ROOT, "third_party", "hsr_meshes", "meshes", "base_v2", "base.stl")

requires_urdf = pytest.mark.skipif(
    not os.path.isfile(URDF),
    reason=f"official HSR description not fetched ({URDF}); third_party/ is gitignored",
)
requires_meshes = pytest.mark.skipif(
    not os.path.isfile(BASE_STL),
    reason=f"official HSR meshes not fetched ({BASE_STL}); third_party/ is gitignored",
)


def _load_module():
    """Import ``base_spec.py`` standalone, without running ``hsrlab/__init__``."""
    spec = importlib.util.spec_from_file_location("hsrlab_base_spec_undertest", LOADER_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base_spec_module = _load_module()
BaseSpec = base_spec_module.BaseSpec
BaseSpecError = base_spec_module.BaseSpecError
UnjustifiedAssumptionError = base_spec_module.UnjustifiedAssumptionError
PROVENANCE_TAGS = base_spec_module.PROVENANCE_TAGS


@pytest.fixture(scope="module")
def spec():
    return BaseSpec.from_yaml(SPEC_YAML)


@pytest.fixture(scope="module")
def urdf():
    return ET.parse(URDF).getroot()


# ---------------------------------------------------------------------------------------
# URDF helpers. Deliberately literal: each pulls exactly the element a `source` string
# names, so a citation and its check read the same way.
# ---------------------------------------------------------------------------------------


def _joint(root, name):
    for joint in root.findall("joint"):
        if joint.get("name") == name:
            return joint
    raise AssertionError(f"joint '{name}' not in {URDF}")


def _link(root, name):
    for link in root.findall("link"):
        if link.get("name") == name:
            return link
    raise AssertionError(f"link '{name}' not in {URDF}")


def _xyz(joint, index):
    origin = joint.find("origin")
    assert origin is not None, f"joint '{joint.get('name')}' has no <origin>"
    # The file whitespace-pads some xyz attributes across source lines; split() handles it.
    return float(origin.get("xyz").split()[index])


def _limit(root, joint_name, attr):
    limit = _joint(root, joint_name).find("limit")
    assert limit is not None, f"joint '{joint_name}' has no <limit>"
    return float(limit.get(attr))


def _damping(root, joint_name):
    dynamics = _joint(root, joint_name).find("dynamics")
    assert dynamics is not None, f"joint '{joint_name}' has no <dynamics>"
    return float(dynamics.get("damping"))


def _joint_type(root, joint_name):
    return _joint(root, joint_name).get("type")


def _mass(root, link_name):
    return float(_link(root, link_name).find("inertial/mass").get("value"))


def _gazebo_scalar(root, reference, tag):
    for gazebo in root.findall("gazebo"):
        if gazebo.get("reference") == reference:
            element = gazebo.find(tag)
            if element is not None:
                return float(element.text)
    raise AssertionError(f"no <{tag}> under <gazebo reference='{reference}'> in {URDF}")


def _collision_shape(root, link_name, shape, attr):
    element = _link(root, link_name).find(f"collision/geometry/{shape}")
    assert element is not None, f"link '{link_name}' has no collision <{shape}>"
    return float(element.get(attr))


def _hardware_interface(root, joint_name):
    for transmission in root.findall("transmission"):
        joint = transmission.find("joint")
        if joint is not None and joint.get("name") == joint_name:
            return joint.find("hardwareInterface").text
    raise AssertionError(f"no <transmission> for joint '{joint_name}' in {URDF}")


def _mechanical_reduction(root, joint_name):
    for transmission in root.findall("transmission"):
        joint = transmission.find("joint")
        if joint is not None and joint.get("name") == joint_name:
            return float(transmission.find("actuator/mechanicalReduction").text)
    raise AssertionError(f"no <transmission> for joint '{joint_name}' in {URDF}")


def _commented_real_base_mass(_root=None):
    """The real base mass, which lives ONLY in an XML comment the parser throws away.

    ``<mass value="50.00"/>`` followed by
    ``<!-- use dummy weight to stabilize gazebo move base (real value: 11.017971)-->``.
    An ElementTree walk cannot see it, which is precisely why the wrong number is the easy
    one to end up with.
    """
    raw = open(URDF, encoding="utf-8").read()
    match = re.search(r"real value:\s*([0-9.]+)\s*\)\s*-->", raw)
    assert match, f"the 'real value:' comment for base_link's mass is no longer in {URDF}"
    return float(match.group(1))


def _stl_vertices(path):
    """Yield (x, y, z) from a binary STL. The base mesh is binary despite the ASCII header."""
    data = open(path, "rb").read()
    count = struct.unpack("<I", data[80:84])[0]
    assert 84 + count * 50 == len(data), f"{path} is not a binary STL of {count} triangles"
    for i in range(count):
        offset = 84 + i * 50
        values = struct.unpack("<12f", data[offset : offset + 48])
        for k in range(3):
            yield values[3 + k * 3 : 6 + k * 3]


# ---------------------------------------------------------------------------------------
# 1-3: schema
# ---------------------------------------------------------------------------------------


def test_every_leaf_is_a_mapping_with_value_unit_and_valid_provenance(spec):
    """No bare scalars, no missing units, no tags outside the four-word vocabulary."""
    fields = spec.fields()
    assert fields, "the datasheet has no fields at all"
    for field in fields:
        entry = spec.entry(field)
        assert isinstance(entry, dict), f"{field}: leaf is not a mapping"
        has_value = entry.get("value") is not None or entry.get("assumed_value") is not None
        assert has_value, f"{field}: needs either `value` or `assumed_value`"
        assert str(entry.get("unit", "")).strip(), f"{field}: needs a `unit` ('none' if dimensionless)"
        tag = entry.get("provenance")
        assert tag in PROVENANCE_TAGS, f"{field}: provenance {tag!r} is not one of {sorted(PROVENANCE_TAGS)}"
        # A verified field must say WHICH file and WHICH element.
        if str(tag).startswith("VERIFIED"):
            source = str(entry.get("source", "")).strip()
            assert source, f"{field}: tagged {tag} but cites no `source`"
            assert "::" in source, f"{field}: `source` must name file and element as 'path :: element', got {source!r}"


def test_every_unknown_field_is_a_justified_assumption_with_a_way_out(spec):
    """UNKNOWN is a to-do item, not a shrug: assume something, say why, say how to measure."""
    unknowns = spec.assumptions()
    assert unknowns, "no UNKNOWN fields at all -- suspicious for a datasheet with no lab measurements yet"
    for field in unknowns:
        entry = spec.entry(field)
        assert entry.get("assumed_value") is not None, f"{field}: UNKNOWN needs an `assumed_value`"
        assert str(entry.get("justification", "")).strip(), f"{field}: UNKNOWN needs a `justification`"
        procedure = str(entry.get("measurement_procedure", "")).strip()
        assert procedure, f"{field}: UNKNOWN needs a `measurement_procedure`"
        assert len(procedure) > 40, f"{field}: `measurement_procedure` is too thin to act on: {procedure!r}"
        # And it must be readable through the loader, which is the whole point of justifying it.
        assert spec.value(field) == entry["assumed_value"]
        assert spec.is_assumed(field)


def test_every_inferred_field_shows_its_reasoning(spec):
    """An inference without a justification is a guess wearing a better tag."""
    inferred = spec.fields_with_provenance("INFERRED")
    assert inferred, "no INFERRED fields -- max_forward_speed at least should be one"
    for field in inferred:
        entry = spec.entry(field)
        justification = str(entry.get("justification", "")).strip()
        assert justification, f"{field}: INFERRED needs a `justification`"
        assert len(justification) > 40, f"{field}: `justification` is too thin: {justification!r}"
        assert entry.get("value") is not None, f"{field}: INFERRED needs a `value`"


#: Fields measured on the physical robot. Was empty until 2026-10-09, when the lab robot was
#: driven for the first time (the lab hardware record sections 9-11).
MEASURED_ON_HARDWARE = ["controller.command_latency"]


def test_every_verified_from_lab_system_claim_cites_its_measurement(spec):
    """A field may only claim VERIFIED_FROM_LAB_SYSTEM if it says which recording proved it.

    This replaces ``test_no_verified_from_lab_system_claims_yet``, which asserted the list was
    empty and whose own failure message said: "someone tagged a field VERIFIED_FROM_LAB_SYSTEM.
    Good -- now update this test and make sure each one cites the run or log it was measured from."
    That happened on 2026-10-09, so this is that update.

    The stronger guarantee is the citation, not the count. A provenance tag that cannot be traced
    back to a file is indistinguishable from an assumption with a better label -- which is the
    exact failure this datasheet exists to prevent, and which the project has already hit twice
    (the 1.5 rad/s yaw limit and the 33 ms latency were both carried as facts).
    """
    measured = spec.fields_with_provenance("VERIFIED_FROM_LAB_SYSTEM")
    assert sorted(measured) == sorted(MEASURED_ON_HARDWARE), (
        "the set of hardware-measured fields changed. Add it to MEASURED_ON_HARDWARE above, and "
        f"check it cites a recording: {measured}"
    )
    for field in measured:
        source = spec.source(field)
        assert source, f"{field} claims VERIFIED_FROM_LAB_SYSTEM with no source"
        assert "::" in source, (
            f"{field}'s source must name the artefact AND how the value was extracted from it, "
            f"separated by '::'. A bare filename does not let anyone re-derive the number. "
            f"Got: {source!r}"
        )
        assert "data/hardware/" in source, (
            f"{field}'s source must point at a committed recording under data/hardware/, so the "
            f"claim survives the robot being unavailable. Got: {source!r}"
        )


# ---------------------------------------------------------------------------------------
# 4: the important one -- every VERIFIED_FROM_OFFICIAL_MODEL claim re-checked live
# ---------------------------------------------------------------------------------------

#: Field -> callable(urdf_root) -> expected value. One entry per VERIFIED_FROM_OFFICIAL_MODEL
#: field; `test_every_verified_field_is_covered` fails if a new one is added without a check,
#: so this table cannot quietly fall behind the datasheet.
URDF_CHECKS = {
    # geometry
    "geometry.wheel_radius": lambda r: _collision_shape(r, "base_r_drive_wheel_link", "cylinder", "radius"),
    "geometry.wheel_width": lambda r: _collision_shape(r, "base_r_drive_wheel_link", "cylinder", "length"),
    "geometry.half_tread": lambda r: _xyz(_joint(r, "base_l_drive_wheel_joint"), 1),
    "geometry.axle_offset": lambda r: abs(_xyz(_joint(r, "base_r_drive_wheel_joint"), 0)),
    "geometry.caster_radius": lambda r: _collision_shape(r, "base_r_passive_wheel_z_link", "sphere", "radius"),
    "geometry.caster_offset_x": lambda r: _xyz(_joint(r, "base_r_passive_wheel_x_frame_joint"), 0),
    "geometry.caster_offset_y": lambda r: _xyz(_joint(r, "base_l_passive_wheel_x_frame_joint"), 1),
    "geometry.caster_offset_z": lambda r: _xyz(_joint(r, "base_r_passive_wheel_x_frame_joint"), 2),
    # actuation
    "actuation.drive_wheel_effort_limit": lambda r: _limit(r, "base_r_drive_wheel_joint", "effort"),
    "actuation.drive_wheel_velocity_limit": lambda r: _limit(r, "base_r_drive_wheel_joint", "velocity"),
    "actuation.drive_wheel_damping": lambda r: _damping(r, "base_r_drive_wheel_joint"),
    "actuation.drive_wheel_joint_type": lambda r: _joint_type(r, "base_r_drive_wheel_joint"),
    "actuation.turntable_effort_limit": lambda r: _limit(r, "base_roll_joint", "effort"),
    "actuation.turntable_velocity_limit": lambda r: _limit(r, "base_roll_joint", "velocity"),
    "actuation.turntable_damping": lambda r: _damping(r, "base_roll_joint"),
    "actuation.turntable_joint_type": lambda r: _joint_type(r, "base_roll_joint"),
    "actuation.caster_x_frame_effort_limit": lambda r: _limit(r, "base_r_passive_wheel_x_frame_joint", "effort"),
    "actuation.caster_x_frame_velocity_limit": lambda r: _limit(r, "base_r_passive_wheel_x_frame_joint", "velocity"),
    "actuation.caster_x_frame_damping": lambda r: _damping(r, "base_r_passive_wheel_x_frame_joint"),
    "actuation.caster_y_frame_effort_limit": lambda r: _limit(r, "base_r_passive_wheel_y_frame_joint", "effort"),
    "actuation.caster_y_frame_velocity_limit": lambda r: _limit(r, "base_r_passive_wheel_y_frame_joint", "velocity"),
    "actuation.caster_z_effort_limit": lambda r: _limit(r, "base_r_passive_wheel_z_joint", "effort"),
    "actuation.caster_z_velocity_limit": lambda r: _limit(r, "base_r_passive_wheel_z_joint", "velocity"),
    # command semantics
    "control_interface.drive_wheel_command_interface": lambda r: _hardware_interface(r, "base_r_drive_wheel_joint"),
    "control_interface.turntable_command_interface": lambda r: _hardware_interface(r, "base_roll_joint"),
    "control_interface.mechanical_reduction": lambda r: _mechanical_reduction(r, "base_r_drive_wheel_joint"),
    # friction
    "friction.drive_wheel_mu1": lambda r: _gazebo_scalar(r, "base_r_drive_wheel_link", "mu1"),
    "friction.drive_wheel_mu2": lambda r: _gazebo_scalar(r, "base_r_drive_wheel_link", "mu2"),
    "friction.caster_mu1": lambda r: _gazebo_scalar(r, "base_r_passive_wheel_z_link", "mu1"),
    "friction.caster_mu2": lambda r: _gazebo_scalar(r, "base_r_passive_wheel_z_link", "mu2"),
    "friction.base_shell_mu": lambda r: _gazebo_scalar(r, "base_link", "mu1"),
    # inertial
    "inertial.base_link_mass": _commented_real_base_mass,
    "inertial.base_link_mass_urdf_declared": lambda r: _mass(r, "base_link"),
    "inertial.base_roll_link_mass": lambda r: _mass(r, "base_roll_link"),
    "inertial.drive_wheel_mass": lambda r: _mass(r, "base_r_drive_wheel_link"),
    "inertial.caster_frame_mass": lambda r: _mass(r, "base_r_passive_wheel_x_frame"),
}

#: Verified from the official MESHES rather than the URDF; checked separately because they
#: need the mesh pack, which is skipped independently.
MESH_FIELDS = {"geometry.ground_clearance", "geometry.base_collision_radius"}


@requires_urdf
@pytest.mark.parametrize("field", sorted(URDF_CHECKS))
def test_verified_fields_match_the_official_urdf(spec, urdf, field):
    """THE TEST THAT MAKES THE PROVENANCE TAGS MEAN SOMETHING.

    Every ``VERIFIED_FROM_OFFICIAL_MODEL`` value is re-read out of ``hsrb4s.urdf`` right
    here. A datasheet number that has drifted from the official model -- by a typo, by a
    copied folklore value, or because upstream changed -- fails, and the failure names the
    field.
    """
    assert spec.provenance(field) == "VERIFIED_FROM_OFFICIAL_MODEL"
    recorded = spec.value(field)
    actual = URDF_CHECKS[field](urdf)
    if isinstance(actual, str):
        assert recorded == actual, f"{field}: datasheet says {recorded!r}, URDF says {actual!r}"
    else:
        assert float(recorded) == pytest.approx(actual, rel=1e-9, abs=1e-12), (
            f"{field}: datasheet says {recorded}, URDF says {actual}"
        )


@requires_urdf
def test_symmetric_pairs_really_are_symmetric(spec, urdf):
    """The citations say "left identical" / "symmetric". Check it, do not take it on faith."""
    assert _limit(urdf, "base_l_drive_wheel_joint", "effort") == _limit(urdf, "base_r_drive_wheel_joint", "effort")
    assert _limit(urdf, "base_l_drive_wheel_joint", "velocity") == _limit(urdf, "base_r_drive_wheel_joint", "velocity")
    assert _damping(urdf, "base_l_drive_wheel_joint") == _damping(urdf, "base_r_drive_wheel_joint")
    assert _mass(urdf, "base_l_drive_wheel_link") == _mass(urdf, "base_r_drive_wheel_link")
    # Wheels straddle the turntable axis; casters do too.
    assert _xyz(_joint(urdf, "base_l_drive_wheel_joint"), 1) == -_xyz(_joint(urdf, "base_r_drive_wheel_joint"), 1)
    assert _xyz(_joint(urdf, "base_l_passive_wheel_x_frame_joint"), 1) == -_xyz(
        _joint(urdf, "base_r_passive_wheel_x_frame_joint"), 1
    )
    assert _xyz(_joint(urdf, "base_l_passive_wheel_x_frame_joint"), 0) == _xyz(
        _joint(urdf, "base_r_passive_wheel_x_frame_joint"), 0
    )
    assert _gazebo_scalar(urdf, "base_l_drive_wheel_link", "mu1") == _gazebo_scalar(
        urdf, "base_r_drive_wheel_link", "mu1"
    )
    assert _gazebo_scalar(urdf, "base_l_passive_wheel_z_link", "mu1") == _gazebo_scalar(
        urdf, "base_r_passive_wheel_z_link", "mu1"
    )
    # Both wheels take velocity commands; the turntable takes position. Both wheels, not one.
    assert _hardware_interface(urdf, "base_l_drive_wheel_joint") == "VelocityJointInterface"


@requires_urdf
def test_the_real_base_mass_is_the_commented_one_not_the_declared_one(spec, urdf):
    """The 50 kg in the URDF attribute is a Gazebo crutch; 11.017971 kg is the robot.

    This is the single most dangerous number in the base description, because the wrong one
    is the one an XML parser returns. The datasheet records both, and this test pins the
    relationship: the declared attribute really is 50, the real value really is only in a
    comment, and the datasheet's ``base_link_mass`` really is the latter.
    """
    declared = _mass(urdf, "base_link")
    assert declared == pytest.approx(50.0)
    assert spec.value("inertial.base_link_mass_urdf_declared") == pytest.approx(declared)

    real = spec.base_link_mass
    assert real == pytest.approx(11.017971)
    assert real != pytest.approx(declared)

    # The real value exists nowhere but a comment, so find it there.
    raw = open(URDF, encoding="utf-8").read()
    assert "real value: 11.017971" in raw, (
        "the URDF no longer carries the 'real value: 11.017971' comment that "
        "inertial.base_link_mass cites. Upstream changed; re-verify before trusting it."
    )


@requires_urdf
def test_total_mass_is_the_sum_with_the_dummy_replaced(spec, urdf):
    """The INFERRED total is reproducible from the URDF, so reproduce it."""
    total = 0.0
    for link in urdf.findall("link"):
        mass = link.find("inertial/mass")
        if mass is not None:
            total += float(mass.get("value"))
    corrected = total - _mass(urdf, "base_link") + spec.base_link_mass
    assert spec.total_mass == pytest.approx(corrected, abs=1e-5)
    assert total == pytest.approx(73.748073, abs=1e-5), "the URDF's declared mass total moved"


@requires_meshes
def test_ground_clearance_and_footprint_come_from_the_collision_mesh(spec):
    """The base shell's clearance is the lowest vertex of the mesh the URDF collides with."""
    vertices = list(_stl_vertices(BASE_STL))
    assert vertices, "base.stl parsed to no vertices"
    assert spec.ground_clearance == pytest.approx(min(v[2] for v in vertices), abs=1e-6)
    radius = max(max(abs(v[0]) for v in vertices), max(abs(v[1]) for v in vertices))
    assert spec.base_collision_radius == pytest.approx(radius, abs=1e-6)
    # The reason the field carries a PhysX warning at all.
    assert spec.ground_clearance < 0.025


@requires_urdf
def test_every_verified_field_is_covered_by_a_live_check(spec):
    """No VERIFIED_FROM_OFFICIAL_MODEL field may exist without something re-reading it.

    Otherwise the guarantee decays one convenient exception at a time.
    """
    verified = set(spec.fields_with_provenance("VERIFIED_FROM_OFFICIAL_MODEL"))
    unchecked = verified - set(URDF_CHECKS) - MESH_FIELDS
    assert not unchecked, (
        "these fields claim VERIFIED_FROM_OFFICIAL_MODEL but nothing re-reads them from the "
        f"official model: {sorted(unchecked)}. Add them to URDF_CHECKS."
    )
    stale = set(URDF_CHECKS) - verified
    assert not stale, f"URDF_CHECKS references fields that are no longer verified: {sorted(stale)}"


# ---------------------------------------------------------------------------------------
# Derived arithmetic -- INFERRED values must follow from the verified ones, in this file,
# not in the author's head.
# ---------------------------------------------------------------------------------------


def test_derived_values_follow_from_the_verified_ones(spec):
    assert spec.max_forward_speed == pytest.approx(spec.wheel_radius * spec.drive_wheel_velocity_limit, abs=1e-6)
    assert spec.wheel_separation == pytest.approx(2.0 * spec.half_tread, abs=1e-9)
    assert spec.max_wheel_traction_force == pytest.approx(spec.drive_wheel_effort_limit / spec.wheel_radius, abs=1e-3)
    assert spec.max_yaw_rate_counter_rotation == pytest.approx(spec.max_forward_speed / spec.half_tread, abs=1e-3)
    assert spec.max_yaw_rate_turntable == pytest.approx(spec.turntable_velocity_limit, abs=1e-9)
    accel = 2.0 * spec.max_wheel_traction_force / spec.total_mass
    assert spec.float_value("derived.torque_limited_acceleration") == pytest.approx(accel, abs=1e-2)


def test_the_uncited_sim2real_numbers_are_placed(spec):
    """The two folklore numbers this datasheet exists to answer.

    0.8 m/s: corroborated by the mechanism to within 4%, so it survives -- with a derivation
    behind it now. 1.5 rad/s: corroborated by nothing, matching neither yaw ceiling, so it
    stays UNKNOWN until somebody measures it.
    """
    assert abs(spec.max_forward_speed - 0.8) / 0.8 < 0.05
    assert spec.provenance("derived.max_forward_speed") == "INFERRED"

    assert spec.provenance("controller.max_angular_velocity") == "UNKNOWN"
    assert spec.max_angular_velocity == pytest.approx(1.5)
    # Not the counter-rotation ceiling, and not the turntable ceiling.
    assert not math.isclose(spec.max_angular_velocity, spec.max_yaw_rate_counter_rotation, rel_tol=0.1)
    assert not math.isclose(spec.max_angular_velocity, spec.max_yaw_rate_turntable, rel_tol=0.1)


def test_command_semantics_are_recorded_because_they_constrain_the_action_space(spec):
    assert spec.drive_wheel_command_interface == "VelocityJointInterface"
    assert spec.turntable_command_interface == "PositionJointInterface"


# ---------------------------------------------------------------------------------------
# 5: the loader's refusal
# ---------------------------------------------------------------------------------------

MALFORMED = """
schema_version: 1
controller:
  command_latency:
    provenance: UNKNOWN
    unit: s
  turntable_servo_lag:
    provenance: UNKNOWN
    assumed_value: 0.05
    unit: s
  command_rate_hz:
    provenance: UNKNOWN
    assumed_value: 20.0
    unit: Hz
    justification: assumed one command period at a common ROS base rate
    measurement_procedure: publish at 200 Hz and read the staircase in the wheel velocities
"""


@pytest.fixture
def malformed_spec(tmp_path):
    path = tmp_path / "malformed_base.yaml"
    path.write_text(MALFORMED, encoding="utf-8")
    return BaseSpec.from_yaml(str(path))


def test_unknown_without_assumed_value_or_justification_raises(malformed_spec):
    """No assumed_value AND no justification: the loader refuses, and says both are missing."""
    with pytest.raises(UnjustifiedAssumptionError) as excinfo:
        malformed_spec.value("controller.command_latency")
    message = str(excinfo.value)
    assert "controller.command_latency" in message, "the error must name the offending field"
    assert "assumed_value" in message and "justification" in message
    assert "MEASURE" in message, "the error must tell the reader how to fix it, not just that it is broken"


def test_unknown_with_assumed_value_but_no_justification_still_raises(malformed_spec):
    """An unjustified assumption is the exact failure mode this datasheet exists to prevent."""
    with pytest.raises(UnjustifiedAssumptionError) as excinfo:
        malformed_spec.value("controller.turntable_servo_lag")
    message = str(excinfo.value)
    assert "controller.turntable_servo_lag" in message
    assert "justification" in message
    # The complaint line names only what is actually absent: the assumed_value is present.
    complaint = message.splitlines()[0]
    assert "is missing justification" in complaint, (
        f"the error should report only what is actually missing, got: {complaint!r}"
    )


def test_a_justified_unknown_passes_through(malformed_spec):
    """The check is about justification, not about disliking assumptions."""
    assert malformed_spec.value("controller.command_rate_hz") == pytest.approx(20.0)
    assert malformed_spec.is_assumed("controller.command_rate_hz")


def test_typed_accessors_route_through_the_same_check(tmp_path):
    """A named property is a spelling convenience, never a way around the refusal."""
    path = tmp_path / "bad_property.yaml"
    path.write_text(
        "schema_version: 1\ncontroller:\n  max_angular_velocity:\n    provenance: UNKNOWN\n    unit: rad/s\n",
        encoding="utf-8",
    )
    bad = BaseSpec.from_yaml(str(path))
    with pytest.raises(UnjustifiedAssumptionError):
        _ = bad.max_angular_velocity


def test_a_bare_scalar_leaf_is_rejected(tmp_path):
    """The whole schema rests on leaves being mappings; a scalar carries no provenance."""
    path = tmp_path / "bare.yaml"
    path.write_text("schema_version: 1\ngeometry:\n  wheel_radius: 0.04\n", encoding="utf-8")
    bare = BaseSpec.from_yaml(str(path))
    with pytest.raises(BaseSpecError, match="bare float"):
        bare.value("geometry.wheel_radius")


def test_an_invented_provenance_tag_is_rejected(tmp_path):
    """Four tags, and only four. 'PROBABLY_FINE' is how a vocabulary dies."""
    path = tmp_path / "bad_tag.yaml"
    path.write_text(
        "schema_version: 1\ngeometry:\n  wheel_radius:\n    value: 0.04\n"
        "    unit: m\n    provenance: PROBABLY_FINE\n",
        encoding="utf-8",
    )
    with pytest.raises(BaseSpecError, match="not in the"):
        BaseSpec.from_yaml(str(path))


def test_missing_field_and_missing_file_errors_are_readable(spec, tmp_path):
    with pytest.raises(BaseSpecError, match="no field 'wheel_radius_typo'"):
        spec.value("geometry.wheel_radius_typo")
    with pytest.raises(BaseSpecError, match="no such section"):
        spec.value("nonsense.field")
    with pytest.raises(BaseSpecError, match="not found"):
        BaseSpec.from_yaml(str(tmp_path / "absent.yaml"))


def test_verified_field_without_a_source_is_rejected(tmp_path):
    """A verification claim that names no file and no element verifies nothing."""
    path = tmp_path / "uncited.yaml"
    path.write_text(
        "schema_version: 1\ngeometry:\n  wheel_radius:\n    value: 0.04\n"
        "    unit: m\n    provenance: VERIFIED_FROM_OFFICIAL_MODEL\n",
        encoding="utf-8",
    )
    uncited = BaseSpec.from_yaml(str(path))
    assert uncited.value("geometry.wheel_radius") == pytest.approx(0.04)  # the value still reads
    with pytest.raises(BaseSpecError, match="cites no `source`"):
        uncited.source("geometry.wheel_radius")


# ---------------------------------------------------------------------------------------
# The import-time contract
# ---------------------------------------------------------------------------------------


def test_loader_does_not_import_isaac():
    """Config code imports this before ``SimulationApp`` exists.

    Checked two ways, because either alone is weak: the module object really did load in a
    process with no Isaac installed (this file imported it at module scope), and its source
    names neither package.
    """
    source = open(LOADER_PY, encoding="utf-8").read()
    for banned in ("import isaaclab", "from isaaclab", "import omni", "from omni", "import torch"):
        assert banned not in source, f"base_spec.py must not `{banned}`; it loads before the app does"
    # The positive half: the module object at the top of this file loaded and works, in a
    # process where `import isaaclab_tasks` fails outright.
    assert base_spec_module.BaseSpec.from_yaml(SPEC_YAML).wheel_radius > 0


def test_repeated_loads_are_cached(spec):
    assert base_spec_module.base_spec(SPEC_YAML) is base_spec_module.base_spec(SPEC_YAML)


def test_datasheet_is_the_one_shipped_at_the_default_path():
    assert os.path.normpath(base_spec_module.default_spec_path()) == os.path.normpath(SPEC_YAML)
