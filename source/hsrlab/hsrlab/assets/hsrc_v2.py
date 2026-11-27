"""HSR-C-v2: HSR-C with its hand's placeholder inertials replaced (N44).

**HSR-C-v1** is the ``hsrc1s`` asset: the vendor description exactly as read off the lab robot,
through ``urdf_patch``. It is preserved unchanged -- every HSR-C figure measured up to git tag
``hsrc1s-v1-last`` is an HSR-C-v1 figure and stays one. **HSR-C-v2** is the ``hsrc_v2`` asset: the
same patched URDF with the inertials of the 14 hand links in :data:`N44_HAND_INERTIALS` replaced,
and nothing else changed. It is the HSR-C plant for physical-fidelity claims from 2026-10-30 on.

WHY. The vendor file says so itself: *"The weight of all hand links is set lightly. The reason is
to make it easy to adjust the hand control gain in gazebo. TODO Reset the weight parameter to the
correct value"* (``hsrc_description/urdf/hand_v0/hand.urdf.xacro``). Every finger link ships
0.001 kg with a 0.001 kg*m^2 diagonal -- a 1 m radius of gyration on a 1 g part -- and
``urdf_patch`` only recognises HSR-B's 0.015 placeholder, so v1 carries them into PhysX.

SOURCE, by the hierarchy fixed before any value was chosen (the internal benchmark plan
§B2e). (1) No Toyota/TRI inertial for the HSR-C hand exists anywhere in the vendor tree or the
robot-pulled data. (2) So the four finger links are **geometry-derived**: mass = HSR-B's per-link
density implied by Toyota's HSR-B mass over the HSR-B mesh's convex-hull volume, times the HSR-C
visual mesh's convex-hull volume; inertia = that density times the unit-density inertia of the
HSR-C hull about its centroid; COM = the vendor origin already in the HSR-C URDF (Toyota copied
HSR-B's; it lies inside the HSR-C hull for all four links). The method was checked first on HSR-B,
whose meshes and official inertials both exist: principal moments within 0.87-1.33x and principal
axes cosine >= 0.976 on three of four finger links. The fourth, HSR-B's ``hand_l_distal_link``,
does not match its own geometry (smallest moment 0.12x, axes disagree) while its mirror twin does;
it is treated as a vendor data error and was not used. Expected accuracy: about +/-30 % on the
tensors. Masses are 0.90-1.29x HSR-B's: the HSR-C distal parts are physically larger (+4.7 mm y,
+2 mm z). (3) The ten frame/dummy links carry no geometry; they get exactly the treatment
``urdf_patch`` gives the same links on HSR-B, ``_InertiaFix(0.01, 0.01)``.

HSR-B's values are NOT copied: no hand mesh is byte-identical between the robots and the distal
parts differ in size. B2d's ``hyb_c_bhandinertia`` cell, which did copy them (including the suspect
``hand_l_distal_link``), remains an instrument, not a plant.

The palm is not touched: ``urdf_patch`` already gives it the same 0.15 kg / r = 0.04 m treatment
as HSR-B's palm. The values below are fixed in the commit that pre-registers B2e and are not tuned
after any result.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET

#: Frame/dummy-link treatment, identical to ``urdf_patch._InertiaFix(0.01, 0.01)`` on HSR-B:
#: 0.01 kg, isotropic 2/5 m r^2 with r = 0.01 m.
_FRAME = {"mass": 0.01, "ixx": 4e-07, "ixy": 0.0, "ixz": 0.0, "iyy": 4e-07, "iyz": 0.0, "izz": 4e-07}

#: Link -> replacement ``<inertial>`` values. ``origin`` None keeps the vendor origin, which for
#: the four finger links is the COM and for the frames is irrelevant to an isotropic tensor.
N44_HAND_INERTIALS: dict[str, dict[str, float]] = {
    "hand_l_spring_proximal_link": {"mass": 0.0393093, "ixx": 1.89028e-05, "ixy": -8.67129e-08,
                                    "ixz": 2.02177e-07, "iyy": 2.07431e-05, "iyz": -3.81174e-08,
                                    "izz": 3.65637e-06},
    "hand_r_spring_proximal_link": {"mass": 0.0402671, "ixx": 1.93639e-05, "ixy": -8.88055e-08,
                                    "ixz": -2.07184e-07, "iyy": 2.12490e-05, "iyz": 3.91523e-08,
                                    "izz": 3.74548e-06},
    "hand_l_distal_link": {"mass": 0.0357859, "ixx": 7.51572e-06, "ixy": -1.99110e-07,
                           "ixz": 3.34947e-07, "iyy": 8.83239e-06, "iyz": -7.17247e-07,
                           "izz": 6.80735e-06},
    "hand_r_distal_link": {"mass": 0.0247696, "ixx": 4.21947e-06, "ixy": -9.72223e-08,
                           "ixz": 7.98888e-08, "iyy": 5.79155e-06, "iyz": 1.11318e-06,
                           "izz": 4.05385e-06},
    **{name: dict(_FRAME) for name in (
        "hand_motor_dummy_link",
        "hand_l_proximal_link", "hand_r_proximal_link",
        "hand_l_mimic_distal_link", "hand_r_mimic_distal_link",
        "hand_l_finger_tip_frame", "hand_r_finger_tip_frame",
        "hand_l_finger_vacuum_frame",
        "hand_camera_frame", "hand_camera_gazebo_frame",
    )},
}

#: The placeholder each replaced link must carry in v1, so an upstream fix supersedes this
#: instead of being silently overwritten (the same rule ``urdf_patch`` follows).
V1_PLACEHOLDER_MASSES = (0.001, 0.01)
V1_PLACEHOLDER_DIAGONAL = 0.001


def apply_n44(v1_patched_urdf: str) -> ET.ElementTree:
    """The v1 patched URDF with :data:`N44_HAND_INERTIALS` applied; nothing else changes.

    Raises if a link is missing, has no inertial, or no longer carries the v1 placeholder.
    """
    tree = ET.parse(v1_patched_urdf)
    root = tree.getroot()
    for name, v in N44_HAND_INERTIALS.items():
        link = root.find(f"link[@name='{name}']")
        if link is None:
            raise ValueError(f"{name} is not in {v1_patched_urdf}")
        inertial = link.find("inertial")
        if inertial is None:
            raise ValueError(f"{name} has no <inertial> to correct")
        mass, inertia = inertial.find("mass"), inertial.find("inertia")
        m = float(mass.get("value"))
        diag = [float(inertia.get(a)) for a in ("ixx", "iyy", "izz")]
        if not (any(abs(m - p) < 1e-12 for p in V1_PLACEHOLDER_MASSES)
                and all(abs(d - V1_PLACEHOLDER_DIAGONAL) < 1e-12 for d in diag)):
            raise ValueError(f"{name} no longer carries the v1 placeholder (mass {m}, diagonal {diag}); "
                             "the vendor may have fixed it -- re-derive rather than overwrite")
        mass.set("value", f"{v['mass']:.6g}")
        for axis in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
            inertia.set(axis, f"{v[axis]:.6g}")
    return tree


def radius_of_gyration(v: dict[str, float]) -> float:
    """Largest principal radius of gyration, sqrt(I_max / m), in metres."""
    import numpy as np

    t = np.array([[v["ixx"], v["ixy"], v["ixz"]], [v["ixy"], v["iyy"], v["iyz"]], [v["ixz"], v["iyz"], v["izz"]]])
    return float(np.sqrt(np.linalg.eigvalsh(t).max() / v["mass"]))


__all__ = ["N44_HAND_INERTIALS", "apply_n44", "radius_of_gyration"]
