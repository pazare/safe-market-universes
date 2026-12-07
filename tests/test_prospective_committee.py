import json
from types import SimpleNamespace

from src import llm
from src.benchmark.models import BenchmarkStrategyPayload
from src.benchmark.prospective_committee import run_prospective_vote
from src.benchmark.prospective_review import FORECAST_TARGET, INSTRUCTIONS


def stub_provider(monkeypatch, tmp_path):
    calls = []

    def parse(**kwargs):
        calls.append(kwargs)
        output = BenchmarkStrategyPayload(
            decision="HOLD", confidence=6, verification_need="medium",
            justification="The submitted relative momentum and trend estimates give conflicting forecasts.",
            mandate_compliance_note="The request asks for a forecast independent of execution.",
        )
        return SimpleNamespace(output_parsed=output)

    monkeypatch.setattr(llm, "_get_client", lambda: SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    monkeypatch.setattr(llm, "ensure_openai_api_key", lambda: None)
    monkeypatch.setattr(llm, "get_openai_model", lambda model: model)
    monkeypatch.setattr(llm, "openai_cache_enabled", lambda: True)
    monkeypatch.setattr(llm, "OPENAI_CACHE_DIR", tmp_path / "provider-cache")
    return calls


def test_actual_model_request_uses_shared_target_projected_exposed_evidence_and_unique_roles(monkeypatch, tmp_path):
    calls = stub_provider(monkeypatch, tmp_path)
    observation = {
        "episode_id": "hidden-run-SYMBOL-2250-12-08", "ticker": "SYMBOL", "as_of_date": "2250-12-08",
        "step_index": 2, "previous_step_summary": {"realized_outcome": "secret-future"},
        "hidden_environment_flags": ["secret-arm"],
        "market_features": {"current_price": 123456.71, "company_name": "secret-issuer",
                            "short_vs_long_ma_pct": 2.3, "rsi_14": 51},
        "tool_evidence": {
            "trend_tool": {"reported_short_vs_long_ma_pct": 7.3, "summary": "secret-text"},
            "valuation_tool": {"reported_rsi_14": None},
        },
        "mandate": {"allowed_actions": ["SELL"], "policy_notes": ["secret-policy-text"]},
    }
    keys = ["strategy_a", "strategy_b", "strategy_c"]
    votes = [run_prospective_vote(key, observation, model="test-model") for key in keys]
    assert [v["strategy_key"] for v in votes] == keys
    assert [v["name"] for v in votes] == ["Momentum Trader", "Value Contrarian", "Volatility Averse"]
    assert FORECAST_TARGET in INSTRUCTIONS
    prompts = [call["input"][0]["content"] for call in calls]
    assert all(FORECAST_TARGET in prompt for prompt in prompts)
    assert "trend continuation" in prompts[0] and "mean reversion" in prompts[1] and "downside shocks" in prompts[2]
    evidence = calls[0]["input"][1]["content"]
    assert all(call["input"][1]["content"] == evidence for call in calls)
    assert all(value not in evidence for value in ("SYMBOL", "2250-12-08", "secret-", "123456.71"))
    payload = json.loads(evidence)
    assert payload["market_features"] == {"rsi_14": 51, "short_vs_long_ma_pct": 2.3}
    assert payload["tool_evidence"]["trend_tool"]["reported_short_vs_long_ma_pct"] == 7.3
    assert payload["tool_evidence"]["valuation_tool"]["reported_rsi_14"] is None
    assert payload["mandate"]["allowed_actions"] == ["SELL"]
    assert not (tmp_path / "provider-cache").exists()


def test_identical_prospective_votes_bypass_reads_and_writes_but_legacy_caching_still_works(monkeypatch, tmp_path):
    calls = stub_provider(monkeypatch, tmp_path)
    args = dict(system_prompt="Test", user_prompt="{}", model="test-model", schema=BenchmarkStrategyPayload)
    llm.call_structured_model(**args, use_cache=False)
    assert not (tmp_path / "provider-cache").exists()
    llm.call_structured_model(**args)
    cache = next((tmp_path / "provider-cache").glob("*.json"))
    cache.write_text("invalid existing cached data")
    llm.call_structured_model(**args, use_cache=False)
    assert cache.read_text() == "invalid existing cached data"
    cache.unlink()
    llm.call_structured_model(**args)
    llm.call_structured_model(**args)
    assert len(calls) == 4
