# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""HSRLab task implementations.

Tasks are discovered by walking this package: every sub-package's
``__init__.py`` runs, executing its ``gym.register`` calls. Adding a task means
adding a directory, not editing a registry.
"""

from isaaclab_tasks.utils import import_packages

# Sub-packages that hold helpers rather than task registrations.
_BLACKLIST_PKGS = ["utils", ".mdp", ".agents"]

_REGISTERED = False


def register_tasks() -> None:
    """Import every task package, registering its Gym environments.

    Idempotent: Gym raises on duplicate ids, and this is called both at import
    time and again through the external-callback entry point.
    """
    global _REGISTERED
    if _REGISTERED:
        return
    import_packages(__name__, _BLACKLIST_PKGS)
    _REGISTERED = True


register_tasks()
