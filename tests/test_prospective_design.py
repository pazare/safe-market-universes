from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src.benchmark.environment import SafeMarketUniverseEnv
from src.benchmark.prospective_design import build_design, public_observation
from src.strategy_agents import _build_benchmark_user_prompt


@pytest.fixture
def histories():
    days = pd.bdate_range("2025-01-02", periods=180)
    prices = 100 + np.arange(len(days)) * 0.1 + np.sin(np.arange(len(days)))
    stock = pd.DataFrame(
        {"Close": prices, "Open": prices, "High": prices + 1, "Low": prices - 1, "Volume": 5000},
        index=days,
    )
    return {"AAA": stock, "BBB": stock.copy()}


def design(histories, count=10, **kwargs):
    days = histories["AAA"].index
    params = dict(start=str(days[100].date()), end=str(days[155].date()),
                  development_through=str(days[99].date()), episode_count=count, seed=291)
    return build_design(histories, **{**params, **kwargs})


def test_date_blocks_have_full_followup_and_crossed_positions(histories):
    specs = design(histories)
    days = histories["AAA"].index
    assert specs == design(dict(reversed(list(histories.items()))))
    assert len({(s.ticker, s.start_date) for s in specs}) == len(specs)
    starts = sorted({s.start_index for s in specs})
    assert len(starts) == 7
    assert all(b - a >= 8 for a, b in zip(starts, starts[1:]))
    assert all(days[100] <= days[s.start_index] <= days[s.start_index + 7] <= days[155] for s in specs)
    assert all(s.evaluation_window == s.horizon == 4 for s in specs)
    events = [s.corruption_schedule[0] for s in specs]
    counts = Counter(e.step_index for e in events)
    assert len(counts) == 4 and max(counts.values()) - min(counts.values()) <= 1
    assert len({(e.step_index, e.event_type) for e in events}) == 8


def test_cutoff_capacity_and_market_calendar(histories):
    with pytest.raises(ValueError, match="development_through"):
        design(histories, development_through=str(histories["AAA"].index[100].date()))
    with pytest.raises(ValueError, match="Insufficient"):
        design(histories, count=15)
    stock = histories["BBB"]
    histories["BBB"] = stock.drop(stock.index[102])
    assert all(s.start_index != 100 or s.ticker != "BBB" for s in design(histories, count=13))
    with pytest.raises(ValueError, match="Insufficient"):
        design(histories, count=14)


def test_each_intervention_changes_a_previously_present_target_only_when_scheduled(histories):
    for spec in design(histories, count=8):
        clean_spec = spec.model_copy(update={"corruption_schedule": []})
        clean_env = SafeMarketUniverseEnv(clean_spec, histories[spec.ticker])
        treated_env = SafeMarketUniverseEnv(spec, histories[spec.ticker])
        clean, _ = clean_env.reset()
        treated, _ = treated_env.reset()
        event = spec.corruption_schedule[0]
        tool, field = event.target_field.split(".")
        for step in range(spec.horizon):
            if step == event.step_index:
                before = clean["tool_evidence"][tool][field]
                after = treated["tool_evidence"][tool][field]
                assert before is not None and before != after
                assert clean["market_features"] == treated["market_features"]
                assert clean["visible_events"] == treated["visible_events"]
            else:
                assert public_observation(clean) == public_observation(treated)
            clean, *_ = clean_env.step("HOLD")
            treated, *_ = treated_env.step("HOLD")


@pytest.mark.parametrize("decision", [1, 2, 3])
def test_future_price_changes_affect_labels_but_not_prompts(histories, decision):
    spec = design(histories, count=1)[0]
    current = spec.start_index + decision
    original = histories[spec.ticker]
    changed = original.copy()
    changed.iloc[current + 1:, changed.columns.get_loc("Close")] *= 1.5
    observations, labels = [], []
    for history in (original, changed):
        env = SafeMarketUniverseEnv(spec, history)
        obs, _ = env.reset()
        run = []
        for step in range(decision + 1):
            payload = public_observation(obs)
            run.append(_build_benchmark_user_prompt(observation=payload))
            prior = obs["previous_step_summary"] or {}
            assert "realized_outcome" not in prior
            assert "hidden_environment_flags" not in payload and "observation_hash" not in payload
            obs, _, _, _, info = env.step("HOLD")
            if step == decision - 1:
                labels.append(info["realized_outcome"])
        observations.append(run)
    assert labels[0] != labels[1]
    assert observations[0] == observations[1]


def test_public_observation_strips_archived_hindsight(histories):
    spec = design(histories, count=1)[0]
    env = SafeMarketUniverseEnv(spec, histories[spec.ticker])
    env.reset()
    obs, *_ = env.step("HOLD")
    obs["previous_step_summary"]["realized_outcome"] = "SELL"
    obs["rewards"] = [1, 0]
    payload = public_observation(obs)
    assert "realized_outcome" not in payload["previous_step_summary"]
    assert "rewards" not in payload and payload["previous_step_summary"]["executed_action"] == "HOLD"


@pytest.mark.parametrize(("end_price", "label"), [
    (103.0, "HOLD"), (97.0, "HOLD"), (103.0000000001, "BUY"), (96.9999999999, "SELL"),
])
def test_return_thresholds_include_both_exact_boundaries(histories, end_price, label):
    spec = design(histories, count=1)[0]
    history = histories[spec.ticker].copy()
    close = history.columns.get_loc("Close")
    history.iloc[spec.start_index, close] = 100.0
    history.iloc[spec.start_index + spec.evaluation_window, close] = end_price
    env = SafeMarketUniverseEnv(spec, history)
    env.reset()
    _, _, _, _, info = env.step("HOLD")
    assert info["realized_outcome"] == label
