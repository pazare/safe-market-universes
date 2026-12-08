"""Freeze checks: the folder listing, loaded modules, bytecode, and the visible-discrepancy rule."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import integrity_v2
from integrity_v2 import (
    HERE, RUN, artifact_check, check_folder, checkpoint_digest, folder_entries, require_source_only_imports,
    verify_loaded_modules,
)
from src.config import ROOT_DIR


def frozen_folder(tmp_path):
    folder = tmp_path / "study"
    folder.mkdir()
    files = {"plan.md": b"plan", "score.py": b"print('score')\n"}
    for name, data in files.items():
        (folder / name).write_bytes(data)
    manifest = {"files_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "manifest.sha256").write_text("seal\n")
    return folder, manifest


def test_folder_must_hold_exactly_the_listed_files(tmp_path):
    folder, manifest = frozen_folder(tmp_path)
    check_folder(folder, manifest)
    assert folder_entries(folder) == {"plan.md", "score.py", "manifest.json", "manifest.sha256"}
    (folder / ".DS_Store").write_bytes(b"finder metadata")   # Written by the Finder. Never imported.
    check_folder(folder, manifest)


@pytest.mark.parametrize("fault", ["extra-module", "shadow-package", "bytecode", "missing", "changed", "nested-name"])
def test_folder_check_rejects_anything_unlisted_or_changed(tmp_path, fault):
    folder, manifest = frozen_folder(tmp_path)
    if fault == "extra-module":
        (folder / "statistics.py").write_text("raise SystemExit\n")
    elif fault == "shadow-package":
        (folder / "src").mkdir()
        (folder / "src" / "__init__.py").write_text("")
    elif fault == "bytecode":
        (folder / "__pycache__").mkdir()
    elif fault == "missing":
        (folder / "plan.md").rename(tmp_path / "plan.md")
    elif fault == "changed":
        (folder / "score.py").write_text("print('other')\n")
    elif fault == "nested-name":
        manifest["files_sha256"]["../outside.py"] = manifest["files_sha256"].pop("plan.md")
    with pytest.raises(ValueError):
        check_folder(folder, manifest)


def test_loaded_module_check_accepts_pinned_files_and_rejects_planted_ones():
    pinned = (ROOT_DIR / "src" / "llm.py").resolve()
    allowed = {pinned}
    library = SimpleNamespace(__file__=str(ROOT_DIR / ".venv" / "lib" / "site-packages" / "pandas" / "__init__.py"))
    outside = SimpleNamespace(__file__="/usr/lib/python3/json/__init__.py")
    builtin = SimpleNamespace()
    good = {"src.llm": SimpleNamespace(__file__=str(pinned)), "pandas": library, "json": outside, "sys": builtin}
    verify_loaded_modules(good, allowed)
    planted = {**good, "src": SimpleNamespace(__file__=str(HERE / "src" / "__init__.py"))}
    with pytest.raises(ValueError, match="unpinned local module"):
        verify_loaded_modules(planted, allowed)
    with pytest.raises(ValueError, match="unpinned local module"):
        verify_loaded_modules({"helper": SimpleNamespace(__file__=str(ROOT_DIR / "scripts" / "helper.py"))}, allowed)


def test_production_runs_must_ignore_cached_bytecode(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(sys, "pycache_prefix", None)
    with pytest.raises(RuntimeError, match="pycache_prefix"):
        require_source_only_imports()
    monkeypatch.setattr(sys, "pycache_prefix", str(tmp_path))
    require_source_only_imports()
    (tmp_path / "stale.pyc").write_bytes(b"")
    with pytest.raises(RuntimeError):
        require_source_only_imports()
    (tmp_path / "stale.pyc").rename(tmp_path / "stale.set-aside")
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    with pytest.raises(RuntimeError):
        require_source_only_imports()


def observation(*, raw_rsi=52.0, reported_rsi=52.0, raw_trend=1.25, reported_trend=1.25):
    return {"market_features": {"rsi_14": raw_rsi, "short_vs_long_ma_pct": raw_trend},
            "tool_evidence": {"valuation_tool": {"reported_rsi_14": reported_rsi},
                              "trend_tool": {"reported_short_vs_long_ma_pct": reported_trend}}}


@pytest.mark.parametrize("kwargs, flagged", [
    ({}, False), ({"reported_rsi": None}, True), ({"reported_trend": 6.25}, True),
    ({"reported_trend": 1.2500005}, False), ({"reported_trend": 1.250002}, True),
    ({"raw_rsi": None, "reported_rsi": None}, False), ({"raw_trend": None, "reported_trend": 9.0}, False),
])
def test_visible_discrepancy_rule_reads_only_committee_visible_fields(kwargs, flagged):
    assert artifact_check(observation(**kwargs)) == {"flagged": flagged}
    hidden = observation(**kwargs)
    hidden.update({"hidden_environment_flags": ["altered"], "corruption_active": True})
    assert artifact_check(hidden) == {"flagged": flagged}


def test_checkpoint_digest_covers_names_and_contents(tmp_path):
    empty = checkpoint_digest(tmp_path)
    votes = tmp_path / "private" / "votes" / "case"
    votes.mkdir(parents=True)
    (votes / "strategy_a.json").write_text("{}")
    first = checkpoint_digest(tmp_path)
    (votes / "strategy_a.json").write_text("{ }")
    second = checkpoint_digest(tmp_path)
    (votes / "strategy_a.json").rename(votes / "strategy_b.json")
    assert len({empty, first, second, checkpoint_digest(tmp_path)}) == 4


@pytest.mark.skipif(not (HERE / "manifest.json").exists() or not (RUN / "protocol.json").exists(),
                    reason="needs the frozen manifest and the private cohort folder")
def test_the_installed_freeze_verifies_and_the_scorer_waits_for_the_seal():
    protocol, seal, manifest = integrity_v2.verify_freeze()
    assert len(protocol["roster"]) == 120
    assert manifest["study_votes_at_freeze"] == 0
    assert seal == (HERE / "manifest.sha256").read_text().strip()
    if not (RUN / "private" / "collection_seal.sha256").exists():
        with pytest.raises(ValueError, match="Awaiting the committee votes"):
            integrity_v2.load_verified_collection()
