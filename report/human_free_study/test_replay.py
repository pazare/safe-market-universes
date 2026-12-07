"""Exercise the real checkpoint/episode read path with a temporary, scripted cohort."""
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from integrity import _replay
from src.benchmark import prospective as study
from src.strategy_agents import STRATEGY_CONFIGS


def test_replay_accepts_complete_fixture_and_rejects_disagreement(tmp_path):
    market = tmp_path / "market"
    market.mkdir()
    dates = pd.bdate_range("2026-01-02", periods=175)
    close = 90 + 3 * np.sin(np.arange(len(dates)) / 1.4)
    pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                  "Volume": 1000}, index=dates).to_csv(market / "TEST.csv")
    run = tmp_path / "fixture"
    identity = study.freeze(run, market, start=str(dates[110].date()), end=str(dates[-1].date()),
                            development_through="2026-05-22", episode_count=1, seed=8,
                            model="fixture", review_cost=0, fixture=True)

    def recorded(role, observation, *, model):
        assert model == "fixture"
        return {"name": STRATEGY_CONFIGS[role]["name"], "strategy_key": role,
                "decision": {"strategy_a": "BUY", "strategy_b": "HOLD", "strategy_c": "SELL"}[role],
                "confidence": 4, "justification": "Synthetic example for verifying the offline replay path.",
                "verification_need": "low", "mandate_compliance_note": "Artificial local test case.",
                "cited_signals": [], "risk_flags": []}

    study.collect(run, fixture_vote=recorded)
    episodes = study._records(run, identity)
    protocol, _ = study._protocol(run)
    _replay(run, protocol, identity, episodes)
    assert all(step["initial_action"] == "HOLD" for step in episodes[0]["steps"])

    modified = deepcopy(episodes)
    old = modified[0]["steps"][0]["realized_outcome"]
    modified[0]["steps"][0]["realized_outcome"] = "SELL" if old == "BUY" else "BUY"
    with pytest.raises(ValueError, match="disagree"):
        _replay(run, protocol, identity, modified)

    checkpoint = next((run / "private/votes").rglob("*.json"))
    payload = json.loads(checkpoint.read_bytes())
    payload["observation_sha256"] = "0" * 64
    checkpoint.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        _replay(run, protocol, identity, episodes)
    checkpoint.unlink()
    with pytest.raises(ValueError, match="Missing or unexpected vote"):
        _replay(run, protocol, identity, episodes)
