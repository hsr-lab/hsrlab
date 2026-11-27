# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Findings, level semantics and rendering for the model auditor. Pure python.

A rule never decides PASS/WARN/FAIL directly. It returns a :class:`Finding` with a *class*, and the
level the user picked maps that class to a status:

=============  ========  ==========  ========  ==================================================
class          basic     physical    strict    meaning
=============  ========  ==========  ========  ==================================================
``pass``       PASS      PASS        PASS      check ran and found nothing
``info``       INFO      INFO        INFO      fact worth stating; never a verdict
``structural`` FAIL      FAIL        FAIL      the model is wrong as a simulation (partial velocity
                                               table, zero mass, non-PD inertia, unresolved joint,
                                               HSR-C actuators differ from the HSR-B parent ...)
``physical``   WARN      FAIL        FAIL      the model contradicts the real HSR where the value is
                                               known (N45 unit error, N44 placeholder inertials ...)
``gap``        INFO      WARN        FAIL      a known, documented physical-fidelity gap that v0.2
                                               does not resolve (abstract base, undriven torso,
                                               unknown grip force ...)
``advisory``   INFO      WARN        WARN      worth a reviewer's attention at any physical level,
                                               never blocking
=============  ========  ==========  ========  ==================================================

Exit code of the CLI: 1 iff any finding renders as FAIL at the chosen level.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

LEVELS = ("basic", "physical", "strict")
DEFAULT_LEVEL = "physical"
SECTIONS = ("Arm", "Torso", "Hand", "Base", "Sensors", "Provenance")

STATUS_BY_CLASS: dict[str, tuple[str, str, str]] = {
    "pass": ("PASS", "PASS", "PASS"),
    "info": ("INFO", "INFO", "INFO"),
    "structural": ("FAIL", "FAIL", "FAIL"),
    "physical": ("WARN", "FAIL", "FAIL"),
    "gap": ("INFO", "WARN", "FAIL"),
    "advisory": ("INFO", "WARN", "WARN"),
}


def status_for(cls: str, level: str) -> str:
    if level not in LEVELS:
        raise ValueError(f"unknown level {level!r}; expected one of {LEVELS}")
    if cls not in STATUS_BY_CLASS:
        raise ValueError(f"unknown finding class {cls!r}; expected one of {tuple(STATUS_BY_CLASS)}")
    return STATUS_BY_CLASS[cls][LEVELS.index(level)]


@dataclass
class Finding:
    section: str
    check: str
    detail: str
    cls: str
    defect: str | None = None      # e.g. "N45", "N42", "N44", "N32"
    layer: str = "config"          # "config" | "built" | "provenance"
    data: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.section not in SECTIONS:
            raise ValueError(f"unknown section {self.section!r}")
        status_for(self.cls, DEFAULT_LEVEL)  # validates cls

    def status(self, level: str) -> str:
        return status_for(self.cls, level)


@dataclass
class Report:
    target: str
    level: str = DEFAULT_LEVEL
    header: dict = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    def add(self, *findings: Finding) -> None:
        self.findings.extend(findings)

    def counts(self, level: str | None = None) -> dict[str, int]:
        level = level or self.level
        c = {"PASS": 0, "WARN": 0, "FAIL": 0, "INFO": 0}
        for f in self.findings:
            c[f.status(level)] += 1
        return c

    def exit_code(self, level: str | None = None) -> int:
        return 1 if self.counts(level)["FAIL"] else 0

    def summary_line(self, level: str | None = None) -> str:
        c = self.counts(level)
        return f"Summary: PASS {c['PASS']} WARN {c['WARN']} FAIL {c['FAIL']}"

    def render(self, level: str | None = None) -> str:
        level = level or self.level
        lines = [f"HSRLab model audit -- {self.target} -- level {level}"]
        for k, v in self.header.items():
            lines.append(f"  {k}: {v}")
        for section in SECTIONS:
            lines.append("")
            lines.append(f"[{section}]")
            rows = [f for f in self.findings if f.section == section]
            if not rows:
                lines.append("INFO (no checks in this section for this target)")
            for f in rows:
                tag = f" [{f.defect}]" if f.defect else ""
                lines.append(f"{f.status(level)} {f.check}{tag}: {f.detail}")
        lines.append("")
        c = self.counts(level)
        lines.append(self.summary_line(level) + f"   (INFO {c['INFO']})")
        return "\n".join(lines)

    def to_json(self, level: str | None = None) -> dict:
        level = level or self.level
        return {
            "target": self.target,
            "level": level,
            "header": self.header,
            "summary": self.counts(level),
            "exit_code": self.exit_code(level),
            "findings": [dict(asdict(f), status=f.status(level)) for f in self.findings],
        }

    def write_json(self, path: str, level: str | None = None) -> None:
        with open(path, "w") as fh:
            json.dump(self.to_json(level), fh, indent=2, default=str)
            fh.write("\n")
