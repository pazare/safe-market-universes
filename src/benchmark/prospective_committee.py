"""Independent forecasts on identity-blinded, point-in-time market evidence."""
from __future__ import annotations

import json

from ..llm import call_structured_model
from ..strategy_agents import STRATEGY_CONFIGS
from .models import BenchmarkStrategyPayload, CommitteeVote
from .prospective_review import FORECAST_TARGET, public_evidence


ROLE_INSTRUCTIONS = {
    "strategy_a": "Assess trend continuation using moving-average spreads, recent returns and volume confirmation.",
    "strategy_b": "Assess mean reversion using relative valuation when available, RSI, drawdown and proximity to yearly extremes.",
    "strategy_c": "Assess the size and direction of plausible price moves using volatility, average true range, downside shocks and drawdown.",
}


def run_prospective_vote(strategy_key: str, observation: dict, *, model: str) -> dict:
    """Obtain one new vote; retained committee outputs live only in the run checkpoint."""
    name = STRATEGY_CONFIGS[strategy_key]["name"]
    system_prompt = (
        f"You are an independent forecaster on a three-persona committee. Your role is {name}. "
        f"{ROLE_INSTRUCTIONS[strategy_key]} {FORECAST_TARGET} "
        "Choose the class you judge most likely. All three classes are eligible. "
        "Use only the supplied case, without identifying the issuer, its trading date, or its outcome. "
        "Report confidence on the 1–10 scale as your estimated probability that the chosen class "
        "is correct, multiplied by ten and rounded to the nearest permitted integer. "
        "Give a brief justification using the observed numbers and list the exact fields in cited_signals. "
        "Use verification_need to report how much independent evidence checking this forecast needs "
        "(low, medium, or high). Name specific concerns in risk_flags. "
        "Record any mandate constraints on taking action separately in mandate_compliance_note."
    )
    # Both study arms use the same public schema. This observation contains the
    # committee's actual feed, including any measurement loss or alteration.
    evidence = json.dumps(public_evidence(observation), sort_keys=True, allow_nan=False)
    forecast = call_structured_model(
        model=model, use_cache=False, schema=BenchmarkStrategyPayload,
        system_prompt=system_prompt, user_prompt=evidence,
    )
    return CommitteeVote(name=name, strategy_key=strategy_key, **forecast.model_dump()).model_dump()
