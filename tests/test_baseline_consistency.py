"""Every published baseline figure must agree with ``configs/frozen_baselines.yaml``.

Written 2026-10-30 for the benchmark programme (the internal benchmark plan, Gap A7).

The motivation is a measured failure, not a hypothetical one. Grasp's dispersion was published
three different ways at once -- ``0.78 +/- 0.17`` in ``frozen_baselines.yaml``, ``0.78 +/- 0.10``
in an internal record, ``README.md`` *and* the (internal) maintainer state record, and
``0.760 +/- 0.182`` in an internal record. Only the first was traceable: the audit found that
``0.78 +/- 0.10`` matches **no recorded measurement of any Grasp policy**, and had been carried in
three documents for weeks. Nothing checked, so nothing caught it.

A benchmark's credibility is its number hygiene. These tests make the YAML the single source of
truth and fail the suite when a document drifts from it.

Scope, deliberately narrow: this checks the *headline* figure each document quotes per task, which
is where an outside reader looks and where the drift happened. It does not try to parse every
figure in every analysis document -- those legitimately carry many configurations, and a test that
tried would either be unmaintainable or would forbid writing about variants.
"""

from __future__ import annotations

import pathlib
import re

import pytest

yaml = pytest.importorskip("yaml")

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASELINES = ROOT / "configs" / "frozen_baselines.yaml"


def _load() -> dict:
    with BASELINES.open() as fh:
        return yaml.safe_load(fh)


def _headline(entry: dict) -> tuple[float, float] | None:
    """The mean/sd a document should be quoting for this entry."""
    ev = entry.get("evaluation")
    if isinstance(ev, dict) and "success_mean_sd" in ev:
        mean, sd = ev["success_mean_sd"]
        return float(mean), float(sd)
    if "success_mean_sd" in entry:
        mean, sd = entry["success_mean_sd"]
        return float(mean), float(sd)
    return None


# --------------------------------------------------------------------------------------------
# The YAML's own integrity
# --------------------------------------------------------------------------------------------

def test_every_entry_declares_a_plant():
    """`an internal record: 'Every reported number states its plant.'

    A number without a plant is ambiguous now that HSRLab carries more than one robot model, and
    comparing across plants as though it were an algorithmic result is the specific error the rule
    exists to prevent.
    """
    missing = [name for name, e in _load().items()
               if not isinstance(e, dict) or not e.get("plant")]
    assert not missing, f"entries with no `plant:` field: {missing}"


def test_every_evaluated_entry_declares_its_protocol():
    """A success rate measured off-protocol is not comparable with one measured on it."""
    offenders = []
    for name, e in _load().items():
        if not isinstance(e, dict):
            continue
        ev = e.get("evaluation")
        if isinstance(ev, dict) and "success_mean_sd" in ev and "protocol" not in ev:
            offenders.append(name)
    assert not offenders, f"evaluated entries with no `protocol:`: {offenders}"


def test_per_seed_values_reproduce_the_recorded_mean_and_sd():
    """Where per-seed values exist, the recorded mean/sd must be the SAMPLE statistics of them.

    This is the test that would have caught the Grasp defect directly: ``0.78 +/- 0.10`` is not the
    sample sd of 0.93/0.59/0.81 (that is 0.172), and 0.10 is not the sample sd of any recorded
    Grasp seed triple. `±` means the sample standard deviation across seeds, everywhere.
    """
    import statistics as st

    for name, e in _load().items():
        if not isinstance(e, dict):
            continue
        ev = e.get("evaluation")
        if not isinstance(ev, dict):
            continue
        per_seed = ev.get("success_per_seed")
        recorded = ev.get("success_mean_sd")
        if not per_seed or not recorded:
            continue
        values = [float(v) for _, v in sorted(per_seed.items())]
        if len(values) < 2:
            continue
        mean, sd = st.mean(values), st.stdev(values)
        assert abs(mean - float(recorded[0])) < 0.005, (
            f"{name}: recorded mean {recorded[0]} but per-seed values give {mean:.4f}")
        assert abs(sd - float(recorded[1])) < 0.005, (
            f"{name}: recorded sd {recorded[1]} but per-seed values give {sd:.4f} "
            f"(sample sd). Standard error would be {sd / len(values) ** 0.5:.4f} -- `±` in this "
            f"repository means the SAMPLE SD across seeds, never the standard error.")


def test_no_entry_hides_current_figures_below_superseded_ones():
    """Gap A3: ``navigation:`` carried its SUPERSEDED mean as its top-level field for weeks.

    A reader or a script taking the obvious field got the wrong number. Whatever an entry's
    top-level/``evaluation`` figure is, it must be the current one -- history belongs under a
    ``superseded`` key, not above it.
    """
    for name, e in _load().items():
        if not isinstance(e, dict):
            continue
        sup = e.get("superseded")
        head = _headline(e)
        if not isinstance(sup, dict) or head is None:
            continue
        old = sup.get("success_mean_sd")
        if not old:
            continue
        assert tuple(head) != (float(old[0]), float(old[1])), (
            f"{name}: the headline figure equals the superseded one -- the entry is inverted")


# --------------------------------------------------------------------------------------------
# Result classification (B4, 2026-10-31; an internal record)
# --------------------------------------------------------------------------------------------

#: The five classes every benchmark result falls into, exactly one each. Defined in the YAML's
#: header comment and in an internal record.
CLASSIFICATIONS = {"canonical", "ablation", "historical", "physical-fidelity-only", "abstract-only"}

#: Allowed ONLY on an entry that holds no figure at all (``mobile_pickplace_v2``). A sentinel rather
#: than a sixth class: it classifies the absence of a result, not a result.
NO_RESULT = "no-result"


def _is_figure_key(key) -> bool:
    key = str(key)
    return key.endswith("_per_seed") or key.endswith("_mean_sd") or key == "success"


def _figures_with_class(node, path=(), inherited=None):
    """Yield ``(path, effective classification)`` for every figure-bearing key under ``node``.

    A block's own ``classification:`` governs it and everything beneath it; otherwise the nearest
    ancestor's does. That is the rule the YAML header states, so the test reads it the same way.
    """
    if not isinstance(node, dict):
        return
    own = node.get("classification", inherited)
    for key, value in node.items():
        if _is_figure_key(key):
            yield path + (str(key),), own
        if isinstance(value, dict):
            yield from _figures_with_class(value, path + (str(key),), own)


def _all_classification_values(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "classification":
                yield path, value
            yield from _all_classification_values(value, path + (str(key),))


def test_every_entry_declares_a_classification():
    """Every benchmark result is exactly one of five classes, so every entry must say which."""
    bad = {}
    for name, entry in _load().items():
        if not isinstance(entry, dict):
            continue
        cls = entry.get("classification")
        if cls not in CLASSIFICATIONS | {NO_RESULT}:
            bad[name] = cls
    assert not bad, (f"entries with a missing or unknown `classification:` {bad}; "
                     f"allowed: {sorted(CLASSIFICATIONS)} (or {NO_RESULT!r} for an entry with no figure)")


def test_every_nested_classification_is_an_allowed_value():
    bad = [(".".join(p), v) for p, v in _all_classification_values(_load())
           if p and len(p) > 1 and v not in CLASSIFICATIONS]
    assert not bad, f"sub-block classifications outside {sorted(CLASSIFICATIONS)}: {bad}"


def test_no_result_is_used_only_where_there_is_no_figure():
    """``no-result`` must not become a way to leave a real number unclassified."""
    offenders = []
    for name, entry in _load().items():
        if isinstance(entry, dict) and entry.get("classification") == NO_RESULT:
            figs = [".".join(p) for p, _ in _figures_with_class(entry)]
            if figs:
                offenders.append((name, figs))
    assert not offenders, f"`{NO_RESULT}` entries that DO carry figures: {offenders}"


def test_hsrc_figures_carry_their_plant_version_class():
    """HSR-C-v1 figures are historical; HSR-C-v2 figures are physical-fidelity-only.

    Decided 2026-10-31 (B2e): every ``hsrc1s`` figure is retained as measured but is history for
    physical claims, and ``hsrc_v2`` is the plant for physical-fidelity claims. A figure whose key
    path names a plant must sit under a block classified to match, so a new HSR-C number cannot be
    added under a canonical parent and silently inherit the headline class.
    """
    wrong = []
    for name, entry in _load().items():
        if not isinstance(entry, dict):
            continue
        for path, cls in _figures_with_class(entry, (name,)):
            joined = ".".join(path)
            if "hsrc1s" in joined and cls != "historical":
                wrong.append((joined, cls, "historical"))
            if "hsrc_v2" in joined and cls != "physical-fidelity-only":
                wrong.append((joined, cls, "physical-fidelity-only"))
    assert not wrong, f"HSR-C figures under the wrong class (path, has, needs): {wrong}"


def test_superseded_figures_are_historical():
    wrong = []
    for name, entry in _load().items():
        if not isinstance(entry, dict):
            continue
        for path, cls in _figures_with_class(entry, (name,)):
            if "superseded" in path and cls != "historical":
                wrong.append((".".join(path), cls))
    assert not wrong, f"superseded figures not classified historical: {wrong}"


def _family(entry: dict) -> str | None:
    for key in ("task", "task_train", "eval_task", "task_eval"):
        tid = entry.get(key)
        if isinstance(tid, str) and tid.startswith("HSR-"):
            return tid.split("-")[1]
    return None


def test_at_most_one_canonical_entry_per_task_family():
    """A task has one benchmark figure. Two canonical PickPlace entries would be BENCH-A8 again."""
    seen: dict[str, list[str]] = {}
    for name, entry in _load().items():
        if isinstance(entry, dict) and entry.get("classification") == "canonical":
            seen.setdefault(_family(entry) or f"<no task id: {name}>", []).append(name)
    dup = {fam: names for fam, names in seen.items() if len(names) > 1}
    assert not dup, f"more than one canonical entry per task family: {dup}"


# --------------------------------------------------------------------------------------------
# Documents must agree with the YAML
# --------------------------------------------------------------------------------------------

#: Task row label in a document -> the ``frozen_baselines.yaml`` entry it must match.
#:
#: Only tasks with ONE entry can be resolved by bare label. PickPlace has two (``pickplace_ema``
#: and ``pickplace_fulldep``) whose means agree to 0.006, so a label-keyed lookup would silently
#: accept either figure under either configuration -- which is how ``README.md`` came to pair
#: ``HSR-PickPlace-v0`` with the EMA arm's 0.601 until 2026-10-30. That id registers
#: ``HSRPickPlaceEnvCfg``, the base continuous-gripper task, in which the figure was never
#: measured; a reader who ran it would not reproduce the number. Ambiguous tasks are therefore
#: resolved by exact task id instead, via ``_entries_by_task_id`` below.
DOC_ROWS = {
    "Reach": "reach",
    "Grasp": "grasp_dr",  # BENCH-A8: the headline is medium DR; `grasp` (G5) is the ablation
    "Navigation": "navigation",
}


def _entries_by_task_id(data: dict) -> dict[str, str]:
    """Map every ``task``/``eval_task`` id the YAML declares to its entry name.

    Derived from the YAML rather than hard-coded, so adding an entry extends the guard for free.
    An id claimed by two entries is dropped: it cannot discriminate, and silently picking one
    would reintroduce exactly the ambiguity this function exists to remove.
    """
    seen: dict[str, set[str]] = {}
    for name, entry in data.items():
        if not isinstance(entry, dict):
            continue
        for key in ("task", "eval_task"):
            tid = entry.get(key)
            if isinstance(tid, str) and tid:
                seen.setdefault(tid, set()).add(name)
    return {tid: next(iter(names)) for tid, names in seen.items() if len(names) == 1}

_FIG = re.compile(r"([01]\.\d{2,4})\s*±\s*(\d\.\d{2,4})")


def _summary_rows(path: pathlib.Path, by_id: dict[str, str] | None = None
                  ) -> dict[str, tuple[float, float]]:
    """Pull ``| <Task> | ... <mean> ± <sd> ...|`` rows out of a markdown summary table.

    Keys are *entry names*. A row whose first cell is an exact task id the YAML declares resolves
    to that id's entry; otherwise the bare label resolves through ``DOC_ROWS``.
    """
    by_id = by_id or {}
    found: dict[str, tuple[float, float]] = {}
    for line in path.read_text().splitlines():
        # README nests its table in a blockquote, so normalise the leading "> " away FIRST and
        # parse the normalised row -- parsing the raw line yields ">" as the first cell.
        row = line.strip()
        while row.startswith(">"):
            row = row[1:].strip()
        if not row.startswith("|"):
            continue
        cells = [c.strip().strip("`*") for c in row.strip("|").split("|")]
        if not cells:
            continue
        entry_name = by_id.get(cells[0])
        if entry_name is None:
            # A specification table keeps the plain task name in its first cell and names the
            # configuration beside the figure, so look for a declared id anywhere in the row
            # before falling back to the label.
            for cell in cells[1:]:
                for tid, nm in by_id.items():
                    if tid in cell:
                        entry_name = nm
                        break
                if entry_name:
                    break
        if entry_name is None:
            label = cells[0].replace("HSR-", "").split("-")[0].strip()
            entry_name = DOC_ROWS.get(label)
        if entry_name is None or entry_name in found:
            continue
        m = _FIG.search(row)
        if m:
            found[entry_name] = (float(m.group(1)), float(m.group(2)))
    return found


@pytest.mark.parametrize("relpath", [
    "README.md",
])
def test_document_summary_tables_match_the_frozen_baselines(relpath):
    path = ROOT / relpath
    if not path.exists():
        pytest.skip(f"{relpath} absent")
    data = _load()
    rows = _summary_rows(path, _entries_by_task_id(data))
    assert rows, f"no recognisable baseline rows found in {relpath}"
    for name, (mean, sd) in rows.items():
        entry = data[name]
        expected = _headline(entry)
        assert expected is not None, f"{name} has no headline figure to compare"
        assert abs(mean - expected[0]) < 0.005 and abs(sd - expected[1]) < 0.005, (
            f"{relpath} quotes {name} as {mean} ± {sd}, but "
            f"configs/frozen_baselines.yaml records {expected[0]} ± {expected[1]}. "
            f"Fix the document, or update the YAML and say why in its comment -- the YAML is the "
            f"single source of truth.")


def test_the_unsourced_grasp_figure_stays_gone():
    """A regression guard on the specific defect this module was written for.

    ``0.78 ± 0.10`` matches no recorded measurement of any Grasp policy: not the frozen G5's
    0.78 ± 0.17, not the local-machine read 0.78 ± 0.25, not `medium` DR at 1000 iterations
    (0.78 ± 0.07) or at 2000 (0.89 ± 0.03), and not an internal record's 0.760 ± 0.182. It was
    carried in three documents at once. If it reappears, something has been copied from a stale
    source rather than from the YAML.

    the maintainers state record was the third of those documents, and it is the one that shows why
    this guard is worth its line count: it quoted the bad pair *with a citation attached* to
    ``domain_randomization.md``, which contains neither number. A citation that does not resolve is
    worse than no citation, because it stops the reader checking.
    """
    offenders = []
    for rel in ("README.md",):
        path = ROOT / rel
        if not path.exists():
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if "0.78 ± 0.10" not in line:
                continue
            # Only a QUOTED figure is a defect. These documents also *discuss* the bad pair in
            # their audit prose and in the audit table that records where it came from, and a
            # line-scoped keyword guard cannot tell those apart because the sentences wrap.
            # A quotation is a summary-table row: a pipe row whose first cell is a task label.
            row = line.strip()
            while row.startswith(">"):
                row = row[1:].strip()
            if not row.startswith("|"):
                continue
            first = row.strip("|").split("|")[0].strip().strip("`*")
            if first.replace("HSR-", "").split("-")[0].strip() in DOC_ROWS:
                offenders.append(f"{rel}:{n}")
    assert not offenders, (
        "the unsourced Grasp figure 0.78 ± 0.10 is quoted as a baseline at: "
        + ", ".join(offenders))


@pytest.mark.parametrize("relpath", [
    "README.md",
])
def test_document_summary_tables_quote_only_canonical_figures(relpath):
    """A per-task summary row is where a reader takes THE number for a task, so it must be the
    canonical one. Quoting a historical (pre-reset-fix, HSR-C-v1) or ablation figure there is how
    the Grasp headline came to read differently in three files (Gap A2/A8)."""
    path = ROOT / relpath
    if not path.exists():
        pytest.skip(f"{relpath} absent")
    data = _load()
    rows = _summary_rows(path, _entries_by_task_id(data))
    wrong = {name: data[name].get("classification") for name in rows
             if data[name].get("classification") not in ("canonical", "abstract-only")}
    assert not wrong, f"{relpath} quotes non-canonical entries in its summary table: {wrong}"
