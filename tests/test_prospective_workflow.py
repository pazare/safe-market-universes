import csv
import json
import shutil
from threading import Barrier, Lock

import numpy as np
import pandas as pd
import pytest

from src.benchmark import prospective as study


@pytest.fixture
def frozen(tmp_path):
    market = tmp_path / "market"
    market.mkdir()
    days = pd.bdate_range("2026-01-02", periods=175)
    close = 90 + 3 * np.sin(np.arange(len(days)) / 1.4)
    frame = pd.DataFrame({"Open": close, "High": close + 0.3, "Low": close - 0.3,
                          "Close": close, "Volume": 1000}, index=days)
    frame.to_csv(market / "TEST.csv")
    run = tmp_path / "study"
    kwargs = dict(start=days[110].date().isoformat(), end=days[174].date().isoformat(),
                  development_through="2026-05-22", episode_count=8, seed=17,
                  model="fixture-model", review_cost=0.1, fixture=True)
    study.freeze(run, market, **kwargs)
    return run, market, kwargs


def scripted_vote(role, observation, *, model):
    assert model == "fixture-model"
    assert not ({"hidden_environment_flags", "realized_outcome"} & observation.keys())
    assert "realized_outcome" not in (observation["previous_step_summary"] or {})
    return {"name": role, "strategy_key": role, "decision": "HOLD",
            "confidence": 6 + observation["step_index"] % 2, "verification_need": "low",
            "justification": "Scripted fixture examines only the evidence supplied at this date.",
            "cited_signals": ["rsi_14"], "risk_flags": [],
            "mandate_compliance_note": "Fixture supplies a directional forecast independently."}


def test_interruption_checkpoint_blind_review_and_scoring(frozen):
    run, _, _ = frozen
    with pytest.raises(ValueError, match="Synthetic"):
        study.collect(run)
    calls = 0

    def interrupted(role, obs, *, model):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupted")
        return scripted_vote(role, obs, model=model)

    with pytest.raises(RuntimeError, match="interrupted"):
        study.collect(run, fixture_vote=interrupted)
    checkpoints = list((run / "private" / "votes").glob("*/*.json"))
    assert len(checkpoints) == 1
    calls = 0

    def resumed(role, obs, *, model):
        nonlocal calls
        calls += 1
        return scripted_vote(role, obs, model=model)

    study.collect(run, fixture_vote=resumed)
    assert calls == 8 * 4 * 3 - 1
    study.collect(run, fixture_vote=resumed)
    assert calls == 95
    reviewer_dir = study.packet(run)
    with pytest.raises(ValueError):
        study.score(run)
    assert not (run / "results.json").exists()
    all_ids = set()
    for panel in sorted(reviewer_dir.glob("panel_*")):
        packet = json.loads((panel / "cases.json").read_text())
        assert len(packet["cases"]) == 8
        ids = {case["case_id"] for case in packet["cases"]}
        assert ids.isdisjoint(all_ids)
        all_ids.update(ids)
        with (panel / "responses.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        with (panel / "responses.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                # Deterministic test double, independent of the private key.
                row.update(reviewed_action="BUY", seconds="12")
                writer.writerow(row)
    assert len(all_ids) == 32
    study.packet(run)  # Regenerating packets preserves completed work.
    result_path = study.score(run)
    actual = json.loads(result_path.read_text())
    assert actual["mode"] == "synthetic_fixture"
    assert actual["cases"] == 32 and actual["date_block_count"] == 8
    assert actual["policies_per_episode"]["exact_model"]["reviews"] == pytest.approx(1)
    assert actual["policies_per_episode"]["never_review"]["reviews"] == 0
    assert actual["paired_contrasts"][0]["paired_95pct_interval"] is not None
    assert actual["observed_all_reviews"]["review_seconds"] == 32 * 12
    assert study.score(run) == result_path


def test_frozen_input_integrity_and_freshness(frozen):
    run, market, kwargs = frozen
    with pytest.raises(FileExistsError):
        study.freeze(run, market, **kwargs)
    before = {**kwargs, "development_through": "2026-04-01"}
    with pytest.raises(ValueError, match="archived"):
        study.freeze(run.parent / "stale", market, **before)
    data = run / "private" / "market" / "TEST.csv"
    data.write_bytes(data.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="market history"):
        study.collect(run, fixture_vote=scripted_vote)
    assert not (run / "private" / "votes").exists()
    protocol = run / "protocol.json"
    protocol.write_bytes(protocol.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="protocol has changed"):
        study.packet(run)


def test_parallel_collection_matches_serial_artifacts_in_frozen_order(frozen):
    run, _, _ = frozen
    serial = run.with_name("serial-copy")
    shutil.copytree(run, serial)
    reference = study.collect(serial, fixture_vote=scripted_vote)
    gate = Barrier(2, timeout=10)
    lock = Lock()
    calls = []
    def simultaneous(role, obs, *, model):
        with lock:
            calls.append((obs["episode_id"], obs["step_index"], role))
            initial = len(calls) <= 2
        if initial:
            gate.wait()
        return scripted_vote(role, obs, model=model)
    result = study.collect(run, fixture_vote=simultaneous, workers=2)
    assert result.read_bytes() == reference.read_bytes()
    assert result.with_suffix(".sha256").read_bytes() == reference.with_suffix(".sha256").read_bytes()
    assert len(calls) == len(set(calls)) == 96
    study.collect(run, fixture_vote=simultaneous, workers=2)
    assert len(calls) == 96


def test_parallel_failure_preserves_votes_and_retains_exclusive_run_lock(frozen):
    run, _, _ = frozen
    gate = Barrier(2, timeout=10)
    lock = Lock()
    calls = []
    def interrupt(role, obs, *, model):
        with lock:
            calls.append((obs["episode_id"], obs["step_index"], role))
            sequence = len(calls)
        if sequence <= 2:
            gate.wait()
        if sequence == 1:
            with pytest.raises(RuntimeError, match="already running"):
                study.collect(run, fixture_vote=scripted_vote, workers=2)
            raise RuntimeError("provider failed")
        return scripted_vote(role, obs, model=model)
    with pytest.raises(RuntimeError, match="provider failed"):
        study.collect(run, fixture_vote=interrupt, workers=2)
    sealed = run / "private" / "episodes.sha256"
    assert not sealed.exists()
    existing = {p: p.read_bytes() for p in (run / "private" / "votes").glob("*/*.json")}
    assert existing
    resumed = []
    def resume(role, obs, *, model):
        with lock:
            resumed.append((obs["episode_id"], obs["step_index"], role))
        return scripted_vote(role, obs, model=model)
    study.collect(run, fixture_vote=resume, workers=2)
    assert len(resumed) == len(set(resumed)) == 96 - len(existing)
    assert all(p.read_bytes() == value for p, value in existing.items())
    assert sealed.exists()


@pytest.mark.parametrize("workers", [0, 5, True, 1.5])
def test_collection_rejects_unbounded_or_noninteger_workers(frozen, workers):
    run, _, _ = frozen
    with pytest.raises(ValueError, match="workers"):
        study.collect(run, fixture_vote=scripted_vote, workers=workers)
