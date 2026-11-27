# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic, assertion-based validation of the HSR articulation.

Every check commands a motion, waits for it to settle, and compares a *measured*
quantity against a tolerance. Nothing here passes because a script ran without
raising -- "the program started" is not evidence that a robot works, and the
predecessor project's own bug list is mostly things that looked fine until
somebody measured them.

Each :class:`Check` records the numbers it saw, so the JSON report is a
measurement record rather than a row of green ticks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Check:
    """One validation check and the measurement that decided it."""

    name: str
    group: str
    passed: bool
    detail: str
    measured: dict[str, float] = field(default_factory=dict)
    tolerance: float | None = None

    def line(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.group:<10} {self.name:<38} {self.detail}"


class CheckLog:
    """Accumulates checks and decides the overall exit status."""

    def __init__(self) -> None:
        self.checks: list[Check] = []

    def add(
        self,
        name: str,
        group: str,
        passed: bool,
        detail: str,
        measured: dict[str, float] | None = None,
        tolerance: float | None = None,
    ) -> Check:
        check = Check(name, group, bool(passed), detail, measured or {}, tolerance)
        self.checks.append(check)
        print(check.line(), flush=True)
        return check

    def close_to(
        self,
        name: str,
        group: str,
        actual: float,
        expected: float,
        tol: float,
        units: str = "",
        note: str = "",
    ) -> Check:
        """Assert ``|actual - expected| <= tol`` and record all three numbers."""
        err = abs(actual - expected)
        detail = f"actual={actual:.4f}{units} expected={expected:.4f}{units} err={err:.4f} tol={tol:.4f}"
        if note:
            detail += f"  ({note})"
        return self.add(
            name, group, err <= tol, detail,
            measured={"actual": float(actual), "expected": float(expected), "error": float(err)},
            tolerance=float(tol),
        )

    def at_least(
        self, name: str, group: str, actual: float, minimum: float, units: str = "", note: str = ""
    ) -> Check:
        detail = f"actual={actual:.4f}{units} required>={minimum:.4f}{units}"
        if note:
            detail += f"  ({note})"
        return self.add(
            name, group, actual >= minimum, detail,
            measured={"actual": float(actual), "minimum": float(minimum)},
        )

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.passed]

    def summary(self) -> str:
        n_pass = sum(1 for c in self.checks if c.passed)
        lines = ["", "=" * 78,
                 f"RESULT: {n_pass}/{len(self.checks)} checks passed"]
        if self.failed:
            lines.append("failed checks:")
            lines += [f"  - {c.group}/{c.name}: {c.detail}" for c in self.failed]
        lines.append("=" * 78)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "num_checks": len(self.checks),
            "num_passed": len(self.checks) - len(self.failed),
            "num_failed": len(self.failed),
            "all_passed": not self.failed,
            "checks": [asdict(c) for c in self.checks],
        }
