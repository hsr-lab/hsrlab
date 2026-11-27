# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Command-path models: what happens between a policy's joint target and the servo's position goal.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. No frozen profile uses anything here.

* :mod:`.jtc_batched` -- a batched (torch) form of ``hsrlab.calibration.arm.jtc``, the single-joint emulator of
  ros2_controllers ``joint_trajectory_controller`` 2.52.1 that reproduces the HSR-B arm controller's logged reference
  (held-out median 0.0003 mm, internal study 2026-11-10-arm-lift-command-path).
  ``tests/test_command_path.py`` checks it against that emulator.
* :mod:`.semantics` -- the deployment command semantics: how a 60 Hz policy target becomes a trajectory message.
* :mod:`.action` -- a zero-dimension action term that runs the emulated controller inside an Isaac Lab env.
  It is inserted after the arm action term (which still integrates the policy's command) and before the torso
  coupling term, and overwrites the arm joints' position targets with the controller reference.
* :mod:`.validator` -- command-path safety diagnostics, which keep JTC-reference limit violations separate from
  measured-joint ones.

Docs: internal note hsrb_arm_command_path.
"""
