# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid HSR-B / HSR-C URDFs for benchmark B2d: one robot's body with the other's hand.

Evaluation instruments only, never plants (the internal benchmark plan §B2d). Built from the two
**already patched** URDFs, so no patch logic runs twice and every mesh path is already absolute:

* the **hand** is ``hand_palm_joint`` and its whole subtree. It hangs off ``wrist_roll_link`` on both
  robots and has the same 15 link names on both, so it can be swapped as a unit;
* the **body** is everything else;
* the inertials-only variant keeps HSR-C's geometry and replaces only the ``<inertial>`` blocks of
  the hand subtree with HSR-B's -- the cell that measures N44's placeholder finger inertials.

Pure ``xml.etree``; no Isaac import, so it is testable anywhere the patched URDFs exist.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET

HAND_ROOT_JOINT = "hand_palm_joint"


def hand_subtree(root: ET.Element) -> tuple[list[str], list[str]]:
    """Joint and link names of the hand, in tree order starting at :data:`HAND_ROOT_JOINT`."""
    joints = {j.get("name"): j for j in root.findall("joint")}
    children: dict[str, list[str]] = {}
    for name, j in joints.items():
        children.setdefault(j.find("parent").get("link"), []).append(name)
    if HAND_ROOT_JOINT not in joints:
        raise ValueError(f"no {HAND_ROOT_JOINT} in this URDF")
    js, ls, stack = [HAND_ROOT_JOINT], [], [joints[HAND_ROOT_JOINT].find("child").get("link")]
    while stack:
        link = stack.pop(0)
        ls.append(link)
        for jn in children.get(link, []):
            js.append(jn)
            stack.append(joints[jn].find("child").get("link"))
    return js, ls


def total_mass(root: ET.Element, links: list[str] | None = None) -> float:
    total = 0.0
    for link in root.findall("link"):
        if links is not None and link.get("name") not in links:
            continue
        m = link.find("inertial/mass")
        if m is not None:
            total += float(m.get("value"))
    return total


def graft_hand(body_urdf: str, hand_urdf: str) -> ET.ElementTree:
    """``body_urdf`` with its hand subtree replaced by ``hand_urdf``'s."""
    body = ET.parse(body_urdf)
    hand = ET.parse(hand_urdf).getroot()
    broot = body.getroot()
    bj, bl = hand_subtree(broot)
    hj, hl = hand_subtree(hand)
    if sorted(bl) != sorted(hl):
        raise ValueError(f"the two hands have different links: {sorted(set(bl) ^ set(hl))}")
    if hand.find(f"joint[@name='{HAND_ROOT_JOINT}']/parent").get("link") != \
            broot.find(f"joint[@name='{HAND_ROOT_JOINT}']/parent").get("link"):
        raise ValueError(f"{HAND_ROOT_JOINT} hangs off different parents on the two robots")
    for el in list(broot):
        if (el.tag == "joint" and el.get("name") in bj) or (el.tag == "link" and el.get("name") in bl):
            broot.remove(el)
    for el in hand:
        if (el.tag == "joint" and el.get("name") in hj) or (el.tag == "link" and el.get("name") in hl):
            broot.append(copy.deepcopy(el))
    return body


def swap_hand_inertials(geometry_urdf: str, inertial_urdf: str) -> ET.ElementTree:
    """``geometry_urdf`` with each hand link's ``<inertial>`` taken from ``inertial_urdf``.

    A link with no inertial in the donor loses its own, so the hand's inertial content is exactly
    the donor's. Visuals, collisions and joints are untouched.
    """
    tree = ET.parse(geometry_urdf)
    root = tree.getroot()
    donor = ET.parse(inertial_urdf).getroot()
    _, links = hand_subtree(root)
    for name in links:
        mine = root.find(f"link[@name='{name}']")
        theirs = donor.find(f"link[@name='{name}']")
        if theirs is None:
            raise ValueError(f"the inertial donor has no link {name}")
        for old in mine.findall("inertial"):
            mine.remove(old)
        new = theirs.find("inertial")
        if new is not None:
            mine.insert(0, copy.deepcopy(new))
    return tree


__all__ = ["HAND_ROOT_JOINT", "graft_hand", "hand_subtree", "swap_hand_inertials", "total_mass"]
