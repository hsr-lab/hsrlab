# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Physical-v1.1 control-path fix (DEV02-V11): the torso position target follows the arm_lift target.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Plan (approved 2026-11-03): the internal DEV02-V11 plan.
Evidence for the defect it fixes: the internal DEV02-N32 plan (Outcome; known_issues N32).

On EVERY physics substep, after the arm action term has applied its targets, the ``torso_lift_joint`` position
target is set to::

    torso target = TORSO_LIFT_RATIO (0.5) x arm_lift applied joint_pos_target

This is the DEV02-N32 C1 condition (``TorsoHook`` of the DEV02-N32 probe, v0.2-dev tooling), moved from the probe's
wrapper into the task's action path as a ZERO-DIMENSION action term. Isaac Lab's ``ActionManager`` splits the
action by ``term.action_dim`` (a 0-dim term receives an ``(N, 0)`` slice), sums ``action_term_dim`` for the action
space, and calls ``apply_actions`` of every term, in declaration order, once per physics substep
(``ManagerBasedRLEnv.step``: ``action_manager.apply_action()`` -> ``scene.write_data_to_sim()`` -> ``sim.step``).
The term is appended LAST to the cfg's actions, so it reads the arm_lift target every other term has already
written in that substep. The policy action dimension is unchanged; the term has no tunable parameter (the ratio
is the URDF mimic, ``hsrlab.robots.hsr.TORSO_LIFT_RATIO``).

Import discipline (as ``relative_action``): the cfg imports no Isaac Lab action module; the ActionTerm class is
built on first attribute access, when the action manager resolves ``class_type`` after the app has started.
"""

from __future__ import annotations

import torch

from isaaclab.managers import ActionTermCfg
from isaaclab.utils.configclass import configclass

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"

#: Name of the term in ``env_cfg.actions`` (the controller and the validator detect the coupled plant by it).
COUPLING_TERM = "torso_coupling"
LIFT_JOINT = "arm_lift_joint"
TORSO_JOINT = "torso_lift_joint"     # == hsrlab.robots.hsr.TORSO_LIFT_JOINT (asserted by the term at build)
TORSO_LIFT_RATIO = 0.5              # == hsrlab.robots.hsr.TORSO_LIFT_RATIO (asserted by the term at build)


def coupled_torso_target(lift_target: torch.Tensor) -> torch.Tensor:
    """The torso position target for an arm_lift target: ``TORSO_LIFT_RATIO * lift_target``."""
    return TORSO_LIFT_RATIO * lift_target


def has_torso_coupling(action_manager) -> bool:
    """True when ``action_manager`` (an Isaac Lab ``ActionManager``, or anything with ``active_terms`` and
    ``get_term``) carries the Physical-v1.1 coupling term, i.e. the plant is the COUPLED one."""
    names = list(getattr(action_manager, "active_terms", None) or ())
    if COUPLING_TERM not in names:
        return False
    return bool(getattr(action_manager.get_term(COUPLING_TERM), "is_torso_lift_coupling", False))


@configclass
class TorsoLiftCouplingActionCfg(ActionTermCfg):
    """Zero-dimension term: torso target = 0.5 x arm_lift target, every physics substep (DEV02-V11).

    EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    class_type: type | str = "hsrlab.tasks.manager_based.physical.torso_coupling:TorsoLiftCouplingAction"
    asset_name: str = "robot"


def _term_class():
    from isaaclab.managers.action_manager import ActionTerm

    from hsrlab.robots import hsr as H

    if H.TORSO_LIFT_RATIO != TORSO_LIFT_RATIO or H.TORSO_LIFT_JOINT != TORSO_JOINT:
        raise AssertionError("torso_coupling restates the robot's torso mimic; it drifted from hsrlab.robots.hsr")

    def _t(x) -> torch.Tensor:
        return x.torch if hasattr(x, "torch") else x

    class TorsoLiftCouplingAction(ActionTerm):
        """No action input. ``apply_actions`` writes the torso target from the arm_lift target already applied.

        Exposed: ``lift_id``, ``torso_id`` (articulation joint indices), ``_joint_ids`` = [torso_id] (the joint
        whose target it writes), ``apply_calls`` (number of substeps it has written)."""

        cfg: TorsoLiftCouplingActionCfg
        is_torso_lift_coupling = True

        def __init__(self, cfg: TorsoLiftCouplingActionCfg, env):
            super().__init__(cfg, env)
            self._asset = env.scene[cfg.asset_name]
            names = list(self._asset.joint_names)
            missing = [j for j in (LIFT_JOINT, TORSO_JOINT) if j not in names]
            if missing:
                raise ValueError(f"TorsoLiftCouplingAction: the robot has no {missing}")
            self.lift_id, self.torso_id = names.index(LIFT_JOINT), names.index(TORSO_JOINT)
            self._joint_ids = [self.torso_id]
            self._raw = torch.zeros(self.num_envs, 0, device=self.device)
            self.apply_calls = 0

        @property
        def action_dim(self) -> int:
            return 0

        @property
        def raw_actions(self) -> torch.Tensor:
            return self._raw

        @property
        def processed_actions(self) -> torch.Tensor:
            return self._raw

        def process_actions(self, actions: torch.Tensor):
            if actions.shape[-1] != 0:
                raise ValueError(f"TorsoLiftCouplingAction takes no action input, got {tuple(actions.shape)}")

        def apply_actions(self):
            lift = _t(self._asset.data.joint_pos_target)[:, self.lift_id]
            self._asset.set_joint_position_target_index(target=coupled_torso_target(lift)[:, None],
                                                        joint_ids=self._joint_ids)
            self.apply_calls += 1

        def reset(self, env_ids=None):
            pass

    return TorsoLiftCouplingAction


_CLS = None


def __getattr__(name):
    global _CLS
    if name == "TorsoLiftCouplingAction":
        if _CLS is None:
            _CLS = _term_class()
        return _CLS
    raise AttributeError(name)
