# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`hsrlab.sim2real.obs_layout`, and the drift guards that give it authority.

Two kinds of test here, and the second kind is the point of the module:

1. Ordinary unit tests of the lookups and the assembly.
2. **Drift guards against the other two declarations of the same layout.** ``obs_layout``
   claims to be the single source of truth for a vector that is currently declared three
   times. That claim is worth nothing unless something fails when the copies disagree, and
   until the sim config imports from this module (the plan's intent; ``pickplace_env_cfg.py``
   is outside this change's ownership) the only available lock is to read the other
   declarations and compare. They are read with :mod:`ast`, not imported, because importing
   either one pulls in Isaac Lab.

These tests run on a machine with no ROS, no torch and no Isaac Lab -- which is the whole
reason ``obs_layout`` has no dependencies.
"""

from __future__ import annotations

import ast
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SIM2REAL = os.path.dirname(_HERE)
_REPO = os.path.abspath(os.path.join(_SIM2REAL, "..", "..", "..", ".."))
if _SIM2REAL not in sys.path:
    # Imported as a top-level module, NOT as hsrlab.sim2real.obs_layout: `hsrlab/__init__.py`
    # imports isaaclab_tasks, so the package route needs a simulator that neither this
    # machine nor the robot has.
    sys.path.insert(0, _SIM2REAL)

import obs_layout as OL  # noqa: E402

VALIDATOR = os.path.join(_REPO, "scripts", "validate_mobile_pickplace_modular.py")
ENV_CFG = os.path.join(
    _REPO, "source", "hsrlab", "hsrlab", "tasks", "manager_based", "pickplace", "pickplace_env_cfg.py"
)
INTERFACE = os.path.join(_SIM2REAL, "interface.py")


# ---------------------------------------------------------------------------
# Helpers that read the other declarations without importing them
# ---------------------------------------------------------------------------


def _module_assignment(path: str, name: str):
    """The literal value assigned to a module-level ``name`` in ``path``."""
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found at module level in {path}")


def _policy_cfg_term_order(path: str) -> list[str]:
    """Attribute names assigned in ``ObservationsCfg.PolicyCfg``, in source order.

    That source order *is* the concatenation order: the group sets
    ``concatenate_terms = True`` and Isaac Lab concatenates in declaration order.
    """
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "ObservationsCfg":
            for inner in node.body:
                if isinstance(inner, ast.ClassDef) and inner.name == "PolicyCfg":
                    return [
                        t.id
                        for stmt in inner.body
                        if isinstance(stmt, ast.Assign)
                        for t in stmt.targets
                        if isinstance(t, ast.Name)
                    ]
    raise AssertionError(f"ObservationsCfg.PolicyCfg not found in {path}")


def _spec_default(path: str, class_name: str, field: str):
    """Default value of a dataclass field, read out of the source."""
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    if stmt.target.id == field and stmt.value is not None:
                        return ast.literal_eval(stmt.value)
    raise AssertionError(f"{class_name}.{field} default not found in {path}")


def _home_joint_pos(path: str) -> dict[str, float]:
    """The literal float entries of ``HOME_JOINT_POS``.

    Non-literal entries (``torso_target(0.0)``, ``**GRIPPER_OPEN_TARGETS``) are skipped --
    none of them is an arm-chain joint, which is all this test needs.
    """
    tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "HOME_JOINT_POS" for t in node.targets
        ):
            out = {}
            for key, value in zip(node.value.keys, node.value.values):
                if key is None:
                    continue
                try:
                    out[ast.literal_eval(key)] = float(ast.literal_eval(value))
                except (ValueError, TypeError):
                    continue
            return out
    raise AssertionError(f"HOME_JOINT_POS not found in {path}")


# ---------------------------------------------------------------------------
# Widths and order
# ---------------------------------------------------------------------------


def test_the_two_widths_are_29_and_23():
    assert OL.FULL_OBS_DIM == 29
    assert OL.PICK_ONLY_OBS_DIM == 23
    assert set(OL.OBS_LAYOUTS) == {29, 23}


def test_widths_are_the_sum_of_their_terms_not_a_written_constant():
    for dim, terms in OL.OBS_LAYOUTS.items():
        assert OL.width_of(terms) == dim


def test_pick_only_is_the_full_layout_minus_exactly_the_two_target_terms():
    full = OL.term_names(OL.FULL_OBS_DIM)
    pick = OL.term_names(OL.PICK_ONLY_OBS_DIM)
    assert set(full) - set(pick) == set(OL.TARGET_TERM_NAMES)
    # Order of what remains is untouched: this is what makes the derivation safe.
    assert pick == tuple(n for n in full if n not in OL.TARGET_TERM_NAMES)


def test_dropping_the_target_terms_costs_exactly_six_scalars():
    assert OL.FULL_OBS_DIM - OL.PICK_ONLY_OBS_DIM == 6


# ---------------------------------------------------------------------------
# Drift guards against the other declarations
# ---------------------------------------------------------------------------


def test_matches_the_validator_that_has_actually_run_against_the_frozen_checkpoints():
    """``OBS_TERMS`` in ``validate_mobile_pickplace_modular.py`` is the assembly of record."""
    validator_terms = [(n, w) for n, w in _module_assignment(VALIDATOR, "OBS_TERMS")]
    ours = [(t.name, t.width) for t in OL.layout_for(OL.FULL_OBS_DIM)]
    assert ours == validator_terms
    assert _module_assignment(VALIDATOR, "FIXED_BASE_OBS_DIM") == OL.FULL_OBS_DIM
    assert _module_assignment(VALIDATOR, "PICK_ONLY_OBS_DIM") == OL.PICK_ONLY_OBS_DIM


def test_matches_the_executable_definition_in_the_training_config():
    """``ObservationsCfg.PolicyCfg`` is what training actually consumed.

    Only names and order can be checked from the config -- the widths live inside the
    ``mdp`` functions -- but names and order are the half of the contract that silently
    produces a policy running smoothly to the wrong place.
    """
    cfg_order = _policy_cfg_term_order(ENV_CFG)
    assert cfg_order == list(OL.term_names(OL.FULL_OBS_DIM))


def test_arm_joint_order_matches_the_declared_interface():
    """``interface.py``'s ``HSRRobotSpec.arm_joints`` must be the same five, in order.

    Read from source rather than imported so that this test does not depend on numpy, and
    so it keeps working while another agent edits that file.
    """
    assert tuple(_spec_default(INTERFACE, "HSRRobotSpec", "arm_joints")) == OL.ARM_CHAIN_JOINTS


def test_home_offsets_match_the_robot_configs_init_state():
    """``joint_pos_rel`` subtracts the articulation's default, i.e. ``H.HOME_JOINT_POS``."""
    home = _home_joint_pos(os.path.join(_REPO, "source", "hsrlab", "hsrlab", "robots", "hsr.py"))
    expected = tuple(home[j] for j in OL.ARM_CHAIN_JOINTS)
    assert expected == OL.ARM_HOME_POSITION
    # The one that matters: arm_flex is the only non-zero offset, so it is the only input a
    # bridge can get wrong while looking almost right.
    assert OL.ARM_HOME_POSITION[OL.ARM_CHAIN_JOINTS.index("arm_flex_joint")] == pytest.approx(-0.05)
    assert sum(1 for v in OL.ARM_HOME_POSITION if v != 0.0) == 1


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def test_layout_for_rejects_an_unknown_width_and_says_what_it_knows():
    with pytest.raises(ValueError) as err:
        OL.layout_for(32)  # the MOBILE policy group's width -- a plausible mistake
    assert "29-D (fixed-base)" in str(err.value)
    assert "23-D (pick-only)" in str(err.value)


def test_term_of_names_every_index_and_the_boundaries_are_right():
    assert OL.term_of(0) == "joint_pos[0]"
    assert OL.term_of(4) == "joint_pos[4]"
    assert OL.term_of(5) == "joint_vel[0]"
    assert OL.term_of(10) == "object_position[0]"
    assert OL.term_of(16) == "fingertip_span[0]"
    assert OL.term_of(17) == "target_position[0]"
    assert OL.term_of(22) == "object_target_offset[2]"
    assert OL.term_of(23) == "actions[0]"
    assert OL.term_of(28) == "actions[5]"
    assert [OL.term_of(i).split("[")[0] for i in range(29)].count("fingertip_span") == 1


def test_term_of_uses_the_layout_it_is_given_which_is_the_whole_point():
    """From index 17 the two layouts disagree, and mislabelling that is a real past failure.

    The z-score-by-term report is the instrument that diagnosed G7. Naming a 23-D policy's
    index off the 29-D table would attribute ``actions`` to ``target_position``. Index 16
    (``fingertip_span``) is the last one on which the two layouts still agree.
    """
    assert OL.term_of(16, OL.FULL_OBS_DIM) == OL.term_of(16, OL.PICK_ONLY_OBS_DIM) == "fingertip_span[0]"
    assert OL.term_of(17, OL.FULL_OBS_DIM) == "target_position[0]"
    assert OL.term_of(17, OL.PICK_ONLY_OBS_DIM) == "actions[0]"


def test_term_of_rejects_an_out_of_range_index():
    for bad in (-1, 29):
        with pytest.raises(IndexError):
            OL.term_of(bad)


def test_slice_of_covers_the_vector_exactly_once():
    covered = []
    for name in OL.term_names(OL.FULL_OBS_DIM):
        covered.extend(range(*OL.slice_of(name).indices(OL.FULL_OBS_DIM)))
    assert covered == list(range(OL.FULL_OBS_DIM))


def test_slice_of_refuses_a_term_absent_from_the_layout():
    assert OL.slice_of("target_position", OL.FULL_OBS_DIM) == slice(17, 20)
    with pytest.raises(KeyError):
        OL.slice_of("target_position", OL.PICK_ONLY_OBS_DIM)


def test_the_scene_terms_are_declared_unavailable_on_hardware():
    """These four are the Phase 5 gap. If this list ever shrinks, perception arrived."""
    assert OL.unavailable_terms(OL.FULL_OBS_DIM) == (
        "object_position",
        "object_ee_offset",
        "target_position",
        "object_target_offset",
    )
    assert OL.unavailable_terms(OL.PICK_ONLY_OBS_DIM) == ("object_position", "object_ee_offset")


def test_every_term_records_units_and_a_sim_source():
    for terms in OL.OBS_LAYOUTS.values():
        for term in terms:
            assert term.units.strip()
            assert term.sim_source.strip()


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _full_parts():
    return {
        "joint_pos": [0.1, 0.2, 0.3, 0.4, 0.5],
        "joint_vel": [1.0, 1.1, 1.2, 1.3, 1.4],
        "object_position": [2.0, 2.1, 2.2],
        "object_ee_offset": [3.0, 3.1, 3.2],
        "fingertip_span": 0.0632,
        "target_position": [4.0, 4.1, 4.2],
        "object_target_offset": [5.0, 5.1, 5.2],
        "actions": [6.0, 6.1, 6.2, 6.3, 6.4, 6.5],
    }


def test_assemble_concatenates_in_layout_order_not_mapping_order():
    parts = _full_parts()
    shuffled = {k: parts[k] for k in reversed(list(parts))}
    obs = OL.assemble(shuffled, OL.FULL_OBS_DIM)
    assert len(obs) == 29
    assert obs[:5] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert obs[16] == pytest.approx(0.0632)
    assert obs[23:] == [6.0, 6.1, 6.2, 6.3, 6.4, 6.5]


def test_assemble_accepts_a_scalar_for_a_width_one_term():
    parts = _full_parts()
    parts["fingertip_span"] = 0.1432
    assert OL.assemble(parts, OL.FULL_OBS_DIM)[16] == pytest.approx(0.1432)


def test_assemble_pick_only_drops_the_target_terms():
    parts = {k: v for k, v in _full_parts().items() if k not in OL.TARGET_TERM_NAMES}
    obs = OL.assemble(parts, OL.PICK_ONLY_OBS_DIM)
    assert len(obs) == 23
    assert obs[16] == pytest.approx(0.0632)   # fingertip_span, the last shared index
    assert obs[17] == 6.0                    # actions start where target_position used to


def test_assemble_rejects_a_missing_term():
    parts = _full_parts()
    del parts["fingertip_span"]
    with pytest.raises(ValueError, match="fingertip_span"):
        OL.assemble(parts, OL.FULL_OBS_DIM)


def test_assemble_rejects_an_extra_term_rather_than_dropping_it():
    """Handing target terms to a 23-D policy means the wrong layout was assumed upstream."""
    with pytest.raises(ValueError, match="target_position"):
        OL.assemble(_full_parts(), OL.PICK_ONLY_OBS_DIM)


def test_assemble_rejects_a_wrong_width_term_and_reports_both_layouts():
    parts = _full_parts()
    parts["object_position"] = [1.0, 2.0]  # a 2-D "position"
    with pytest.raises(ValueError) as err:
        OL.assemble(parts, OL.FULL_OBS_DIM)
    message = str(err.value)
    assert "object_position" in message and "= 29" in message


def test_assemble_rejects_an_unknown_width():
    with pytest.raises(ValueError):
        OL.assemble(_full_parts(), 32)
