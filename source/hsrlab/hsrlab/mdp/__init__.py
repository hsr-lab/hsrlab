# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""MDP terms for HSRLab tasks.

Deliberately `lazy_export()` rather than `from isaaclab.envs.mdp import *`.
Isaac Lab 3.0 makes its MDP package lazy on purpose: a wildcard import forces
every action term to load eagerly, including the Pink-IK and RMPflow terms and
their pinocchio/USD dependencies. Doing that before ``SimulationApp`` starts
loads a `pxr` that Kit then cannot use, and Kit dies at startup with
``No to_python (by-value) converter found for C++ type: ... GfVec3f``.

That failure points at Kit, not at the import that caused it, so it is worth
naming precisely: the eager import happens when the trainer resolves the task
config, which by design runs BEFORE the app launches.

The `.pyi` stub is the source of truth for what this package exports. Its
trailing ``from isaaclab.envs.mdp import *`` installs a lazy fallback, so
``mdp.joint_pos_rel`` and friends still resolve -- just on first use.
"""

from isaaclab.utils.module import lazy_export

lazy_export()
