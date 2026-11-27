# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSRLab benchmark 0.2.0-dev (``docs/benchmark/specification.md``): scenario manifests, the manifest runner,
safety and efficiency metrics, result files, their validator and the leaderboard.

Two halves:

* **pure** (stdlib + PyYAML + numpy; no Isaac): :mod:`core` (identity, statistics, aggregation, platform
  status, result builder), :mod:`episode_metrics` (V1/V2/V3 and efficiency from one episode's trace),
  :mod:`validate` (``hsrlab validate-result``), :mod:`leaderboard`. These are loaded BY PATH by ``bin/hsrlab``
  and the tests, exactly as ``profiles/registry.py`` is, so they never import the ``hsrlab`` package (whose
  ``__init__`` registers every task and therefore imports Isaac Lab). Sibling imports go through
  :func:`core.sibling`.
* **Isaac side**: :mod:`sim` (env construction, manifest capture and injection, the per-physics-step safety
  recorder, the manifest-index scheduler and the episode loop), used by ``scripts/bench/*.py``.

Nothing here modifies a task, a task id, ``scripts/evaluate.py`` or the v0.1 protocol.
"""
