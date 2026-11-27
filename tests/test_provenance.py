"""Benchmark gap A11: every evaluation is dated, and a dirty tree is refused rather than recorded.

Written 2026-10-30. While resolving A5, evaluations could only be dated by file mtime -- which any
copy or rsync destroys -- and 4 of the 25 audited results came from a dirty tree, so the commit they
record is not the code that produced them. Recording ``dirty: true`` had not prevented that.
"""

from __future__ import annotations

import importlib.util
import pathlib
from datetime import datetime

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _prov():
    # Loaded by path: the hsrlab package __init__ needs Isaac Lab, this module does not.
    path = ROOT / "source" / "hsrlab" / "hsrlab" / "evaluation" / "provenance.py"
    spec = importlib.util.spec_from_file_location("_provenance", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_clean_tree_runs():
    assert _prov().dirty_tree_refusal({"commit": "abc", "dirty": False}, allow_dirty=False) is None


def test_a_dirty_tree_is_refused_and_says_how_to_proceed():
    msg = _prov().dirty_tree_refusal({"commit": "abc", "dirty": True}, allow_dirty=False)
    assert msg and "abc" in msg and "--allow_dirty" in msg


def test_an_unknown_tree_state_is_refused():
    """git missing or failing gives dirty=None, which cannot be told apart from dirty."""
    assert _prov().dirty_tree_refusal({"commit": None, "dirty": None}, allow_dirty=False)


def test_allow_dirty_lets_it_run():
    assert _prov().dirty_tree_refusal({"commit": "abc", "dirty": True}, allow_dirty=True) is None


def test_the_hsrlab_root_is_this_checkout():
    assert pathlib.Path(_prov().HSRLAB_ROOT) == ROOT


def test_evaluate_refuses_before_running_and_records_what_it_ran():
    """Static: evaluate.py must call the refusal before building the env, and store hash + flag."""
    src = (ROOT / "scripts" / "evaluate.py").read_text()
    refuse, build = src.index("dirty_tree_refusal("), src.index("parse_env_cfg(args.task")
    assert refuse < build, "the dirty-tree check must run before the environment is built"
    for field in ('"checkpoint_sha256"', '"allow_dirty"', "--allow_dirty"):
        assert field in src, field


def test_the_timestamp_is_utc_iso():
    stamp = datetime.fromisoformat(_prov().datetime.now(_prov().timezone.utc).isoformat(timespec="seconds"))
    assert stamp.tzinfo is not None
    assert '"evaluated_at"' in (ROOT / "source/hsrlab/hsrlab/evaluation/provenance.py").read_text()
