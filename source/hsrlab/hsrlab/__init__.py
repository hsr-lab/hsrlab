# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSRLab: an Isaac Lab benchmark for household mobile manipulation with the Toyota HSR.

Importing this package registers every HSRLab Gym task. Nothing here pulls in
``omni``, so it stays importable before ``SimulationApp`` starts -- which is
what lets Isaac Lab's trainers register external tasks via
``--external_callback hsrlab.register_external_tasks``.
"""

from .environment import check_environment
from .tasks import register_tasks

# Warn once if the installed stack differs from the one HSRLab's measured
# results came from. HSRLab does not own its Isaac Lab checkout -- see
# hsrlab.environment for why that matters here specifically.
check_environment()

register_tasks()


def register_external_tasks() -> list[str]:
    """Entry point for Isaac Lab's ``--external_callback``.

    Returns:
        Command-line arguments not consumed by this callback (none).
    """
    register_tasks()
    return []


__all__ = ["check_environment", "register_external_tasks", "register_tasks"]
