# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Toyota HSR asset acquisition, URDF patching, and USD conversion.

Nothing in this package is committed to the repository: see
``docs/assets_and_licenses.md``. ``hsr_meshes`` is CC BY-NC-ND 4.0, so the
meshes -- and everything generated downstream of them -- stay local.
"""

from .vendor import HSR_DESCRIPTION_DIR, HSR_MESHES_DIR, HSRB_URDF_PATH, ensure_vendor_repos

__all__ = ["HSR_DESCRIPTION_DIR", "HSR_MESHES_DIR", "HSRB_URDF_PATH", "ensure_vendor_repos"]
