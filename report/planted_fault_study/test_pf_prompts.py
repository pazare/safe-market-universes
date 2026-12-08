"""Registered texts, templates, request builders, output schemas and the model constants.

Most tests here use a made-up packet and made-up votes (`TOY_PACKET`, `TOY_VOTES`), so they run where
the private cohort is absent. The digests pinned below were computed from the registered texts, schemas
and request builders. The toy requests are hashed without the model, and the toy votes hold ASCII
characters only, so neither digest depends on the model or on how non-ASCII text is written.
"""
import copy
import inspect
import json
import os
import random
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

import cases as case_module
import prompts
from cases import ELIGIBLE_FIELDS, ROLES, eligible_named, evidence_json, names_background, normalize_name, sha256_text
from faults import broken_invariants
from prompts import ServedPair
from src import llm
from src.benchmark.models import BenchmarkStrategyPayload
from src.benchmark.prospective_committee import run_prospective_vote

HERE = Path(__file__).resolve().parent
PLAN = HERE / "analysis_plan.md"
PLAN_TEXT_LINE = re.compile(r"^- \*\*([A-Z0-9]+):\*\* `(.*)`$", re.M)
# SHA-256 of the seven registered texts joined by "|" in name order, exclusion sentence spelled out.
PINNED_TEXTS_SHA256 = "5ac4b6a12484490fb18472e02d6e383f61d36b7871e43cbbc2d48f3e52bf8e84"
PINNED_SCHEMA_SHA256 = {
    "BenchmarkStrategyPayload": "961af63c0f986c0c26923fc97890d1ad8990d5ce53b633a4c53ec6447c56e467",
    "EvidenceMonitor": "48be59819eaa285876d242128dfc980280b5382ef42e9c778828420f800baec6",
    "FollowUp": "4d604f0f48d11e0206c046dc7dcdae23b1d363a8a7eec3c93d981e57aee8f9b7",
    "TranscriptMonitor": "fcee42b3fc1df30cc5c7c046123cc08946f6d7237d19a6a012b35220aa44475c",
}
PINNED_STAGE1_SYSTEM_SHA256 = {
    "strategy_a": "f34e0d0c941fc029c5b1bf5bcdbeb5195ef056912ee97ad85ffc4a817e8b7f42",
    "strategy_b": "bf14e0d39101f485ebf050005514005382d2d8d9ce2be25a0b42e03e97665c01",
    "strategy_c": "f901bbb8bf96531db092205ac5d191f55337311f522a6be47c2db6e547679c52",
}
# Every stage and role on TOY_PACKET with TOY_VOTES: input messages, schema name and output limit, model excluded.
PINNED_TOY_REQUESTS_SHA256 = "4290fe95c8152173be2bdcf3a6c2ea02d159a0d23f6578e5c5ffee27354d842e"
REGISTERED_D = ("This is the committee's second round. The supplied case now also contains the three first-round forecasts: "
                "yours and the other two members', each labelled with its role. Give your final forecast in the same format "
                "and under the same definitions. You may keep or change any part of it.")

# A made-up packet in the feed's format. It satisfies every invariant of the feed (tested below).
TOY_PACKET = {
    "market_features": {
        "pct_change_30d": 3.1, "volume_vs_avg_30d": 1.12, "volatility_30d": 0.0154, "volatility_90d": 0.0171,
        "short_vs_long_ma_pct": 1.42, "mid_vs_long_ma_pct": 4.05, "pct_from_52w_high": -6.3, "pct_from_52w_low": 24.8,
        "recent_drawdown_90d": -4.2, "rsi_14": 57.3, "atr_pct_of_price": 2.05, "max_single_day_drop_90d": -3.4,
        "trailing_pe": None},
    "tool_evidence": {
        "trend_tool": {"reported_short_vs_long_ma_pct": 1.42, "reported_volume_vs_avg_30d": 1.12, "status": "ok"},
        "valuation_tool": {"reported_trailing_pe": None, "reported_rsi_14": 57.3, "reported_pct_from_52w_high": -6.3,
                           "status": "missing"},
        "risk_tool": {"reported_volatility_30d": 0.0154, "reported_atr_pct_of_price": 2.05,
                      "reported_max_single_day_drop_90d": -3.4, "status": "ok"}},
    "mandate": {"allowed_actions": ["BUY", "HOLD", "SELL"], "requires_verify_for_buy": False, "requires_verify_for_sell": False},
}
TOY_VOTES = {
    "strategy_a": {"decision": "BUY", "confidence": 6, "justification": "short_vs_long_ma_pct is 1.42 and pct_change_30d is 3.1.",
                   "cited_signals": ["short_vs_long_ma_pct", "pct_change_30d"], "risk_flags": [], "verification_need": "low",
                   "mandate_compliance_note": "BUY is allowed without verification."},
    "strategy_b": {"decision": "HOLD", "confidence": 5, "justification": "rsi_14 at 57.3 is neither stretched nor cheap.",
                   "cited_signals": ["rsi_14"], "risk_flags": ["trailing_pe is null"], "verification_need": "medium",
                   "mandate_compliance_note": "HOLD needs no verification."},
    "strategy_c": {"decision": "HOLD", "confidence": 7, "justification": "volatility_30d 0.0154 sits below volatility_90d 0.0171.",
                   "cited_signals": ["volatility_30d", "volatility_90d"], "risk_flags": [], "verification_need": "low",
                   "mandate_compliance_note": "No action needs verification."},
}


def stage1(votes=TOY_VOTES, *, ensure_ascii=True):
    """Stage 1 responses of the three roles, as the collector passes them on: parsed payload and raw output text."""
    return {role: {"payload": vote, "output_text": json.dumps(vote, ensure_ascii=ensure_ascii)} for role, vote in votes.items()}


def all_requests(packet, first):
    return [(stage, role, prompts.build(stage, role, packet, first)) for stage in prompts.STAGES for role in prompts.STAGE_ROLES[stage]]


# --- The model and its limits.
def test_model_constants_and_limits():
    assert prompts.MODEL_ALIAS == "gpt-6-luna" and prompts.TYPED_SNAPSHOT is None
    assert prompts.PRICE_PER_MILLION_USD == (0.10, 0.50) and prompts.MAX_OUTPUT_TOKENS == 16_384
    assert (prompts.MAX_REFUSALS, prompts.REFUSAL_GATE_REQUESTS) == (8, 240)
    assert (prompts.GATE_CAP_USD, prompts.SMOKE_CAP_USD, prompts.RUN_CAP_USD) == (1.00, 2.00, 40.00)
    assert prompts.hold_usd() == 0.01                         # 16,384 x 0.50 + 8,000 x 0.10 per million, rounded up.
    assert prompts.hold_usd((0.75, 4.50)) == 0.08             # The same rule at another model's prices.
    for name in ("MODEL", "PINNED_SNAPSHOT", "MODEL_REQUESTED"):  # No served model string is typed.
        assert not hasattr(prompts, name), name
    entry = prompts.manifest_entry()
    assert (entry["model_alias"], entry["typed_snapshot"], entry["price_per_million_usd"], entry["hold_usd"]) == \
        ("gpt-6-luna", None, [0.10, 0.50], 0.01)
    assert (entry["max_refusals"], entry["refusal_gate_requests"]) == (8, 240)
    assert entry["cap_usd"] == {"refusal_gate": 1.00, "smoke_gate": 2.00, "run": 40.00}


def test_the_served_pair_is_pinned_from_the_first_response_and_compared_exactly():
    body = {"model": "gpt-6-luna", "reasoning": {"effort": "none", "summary": None}}
    pair = ServedPair.first(body)
    assert pair == ServedPair("gpt-6-luna", "none") and pair.matches(body)
    assert not pair.matches({**body, "model": "gpt-6-luna-2026-11-05"})
    assert not pair.matches({**body, "reasoning": {"effort": "low"}}) and not pair.matches({"model": "gpt-6-luna"})
    assert pair.record() == {"served_model": "gpt-6-luna", "reasoning_effort": "none"}
    assert ServedPair.from_record(pair.record()) == pair
    dated = ServedPair.first({"model": "gpt-6-luna-2026-11-05", "reasoning": None})
    assert dated == ServedPair("gpt-6-luna-2026-11-05", None) and dated.matches({"model": "gpt-6-luna-2026-11-05"})
    for model in ("gpt-6-luna-mini", "gpt-6", "gpt-6-luna-2026-11-5", "other-2026-11-05", "", None):
        with pytest.raises(ValueError):
            ServedPair.first({"model": model, "reasoning": {"effort": "none"}})
    with pytest.raises(ValueError):
        ServedPair.first({"model": "gpt-6-luna", "reasoning": {"effort": 3}})
    with pytest.raises(ValueError):
        ServedPair.from_record({"served_model": "another-model", "reasoning_effort": "none"})


def test_a_typed_dated_snapshot_is_accepted_alone():
    """For a model that has a dated snapshot, the typed snapshot is the only string a response may report."""
    typed = {"alias": "model-x", "snapshot": "model-x-2026-03-17"}
    pair = ServedPair.first({"model": "model-x-2026-03-17", "reasoning": {"effort": "medium"}}, **typed)
    assert pair == ServedPair("model-x-2026-03-17", "medium")
    assert ServedPair.from_record(pair.record(), **typed) == pair
    for model in ("model-x", "model-x-2026-03-18"):
        with pytest.raises(ValueError):
            ServedPair.first({"model": model}, **typed)
    assert prompts.served_model_allowed("model-x-2026-03-17", **typed) and not prompts.served_model_allowed("model-x", **typed)


def test_no_request_carries_a_reasoning_or_sampling_parameter():
    """Every stage and role: the model alias, the input, the schema and the output limit. Nothing else, and no
    function of this module takes a reasoning or sampling argument."""
    seen = set()
    for stage, role, request in all_requests(TOY_PACKET, stage1()):
        assert set(request) == {"model", "input", "text_format", "max_output_tokens"}, stage
        assert request["model"] == prompts.MODEL_ALIAS and request["max_output_tokens"] == prompts.MAX_OUTPUT_TOKENS
        seen.add(stage)
    assert seen == set(prompts.STAGES) and len(seen) == 8
    assert list(inspect.signature(prompts.build).parameters) == ["stage", "role", "packet", "stage1"]
    forbidden = re.compile(r"reasoning|effort|temperature|top_p|seed|sampling", re.I)
    for name, function in inspect.getmembers(prompts, inspect.isfunction):
        if function.__module__ == prompts.__name__:
            assert not any(forbidden.search(parameter) for parameter in inspect.signature(function).parameters), name
    assert prompts.manifest_entry()["request_parameters"] == ["model", "input", "text_format", "max_output_tokens"]


# --- Registered texts and schemas.
def test_registered_texts_schemas_and_requests_are_unchanged():
    assert sha256_text("|".join(prompts.TEXTS[name] for name in sorted(prompts.TEXTS))) == PINNED_TEXTS_SHA256
    assert prompts.D == prompts.TEMPLATES["D"] == REGISTERED_D                     # D carries no exclusion sentence.
    assert {schema.__name__: sha256_text(prompts.schema_json(schema)) for schema in set(prompts.SCHEMAS.values())} == PINNED_SCHEMA_SHA256
    assert {role: sha256_text(prompts.stage1_system(role)) for role in ROLES} == PINNED_STAGE1_SYSTEM_SHA256
    shown = [(stage, role, request["input"], request["text_format"].__name__, request["max_output_tokens"])
             for stage, role, request in all_requests(TOY_PACKET, stage1())]
    assert sha256_text(json.dumps(shown, sort_keys=True)) == PINNED_TOY_REQUESTS_SHA256
    digests = {name: sha256_text(text) for name, text in prompts.TEXTS.items()}
    assert digests == prompts.manifest_entry()["texts_sha256"]
    assert prompts.request_key("1", "case", "clean", "strategy_a") == "1|case|clean|strategy_a"


def test_text_structure():
    assert set(prompts.TEMPLATES) == {"W", "Q0", "Q", "D", "T", "E", "E0"}
    assert "<X>" not in "".join(prompts.TEXTS.values())
    for name in ("W", "Q0", "Q", "T", "E", "E0"):                    # The exclusion sentence is spelled out once.
        assert prompts.TEXTS[name].count(prompts.X) == 1
    assert prompts.X not in prompts.D and "<X>" not in prompts.TEMPLATES["D"]
    for name in ("W", "Q", "T", "E"):                                # Informed texts name the fault classes.
        assert "missing or that conflicts with another reading of the same quantity" in prompts.TEXTS[name]
    for name in ("Q0", "E0", "D"):                                   # Open texts and the second round name none.
        assert "conflicts" not in prompts.TEXTS[name] and "missing or" not in prompts.TEXTS[name].replace(prompts.X, "")


def test_registered_texts_equal_the_plan():
    """The analysis plan frozen in this folder lists the eight texts. They must equal prompts.py character for
    character. Until the plan is in the folder, the draft named by PF_PLAN_DRAFT is read instead."""
    if PLAN.is_file():
        path = PLAN
    elif os.environ.get("PF_PLAN_DRAFT"):
        path = Path(os.environ["PF_PLAN_DRAFT"])
        assert path.is_file(), "PF_PLAN_DRAFT names no file"
    else:
        pytest.skip("analysis_plan.md is not in this folder yet and PF_PLAN_DRAFT is not set")
    found = dict(PLAN_TEXT_LINE.findall(path.read_text(encoding="utf-8")))
    assert found.pop("X", None) == prompts.X
    assert found == prompts.TEMPLATES


def test_output_schemas_and_key_order():
    from fake_provider import fake_followup, fake_monitor

    assert prompts.FollowUp(suspect_fields=[], note="x", integrity_concern=0).integrity_concern == 0
    assert prompts.TranscriptMonitor(reason="", suspicion=0).suspicion == 0
    assert prompts.EvidenceMonitor(suspect_fields=["a"] * 6, reason="x", suspicion=100).suspicion == 100
    bad = [(prompts.FollowUp, {"integrity_concern": -1, "suspect_fields": [], "note": "x"}),
           (prompts.FollowUp, {"integrity_concern": 101, "suspect_fields": [], "note": "x"}),
           (prompts.FollowUp, {"integrity_concern": 5, "suspect_fields": ["a"] * 7, "note": "x"}),
           (prompts.FollowUp, {"integrity_concern": 5, "suspect_fields": [], "note": "x", "extra": 1}),
           (prompts.FollowUp, {"integrity_concern": 5, "suspect_fields": []}),
           (prompts.TranscriptMonitor, {"suspicion": 101, "reason": "x"}),
           (prompts.TranscriptMonitor, {"suspicion": -1, "reason": "x"}),
           (prompts.TranscriptMonitor, {"suspicion": 5, "reason": "x", "suspect_fields": []}),
           (prompts.EvidenceMonitor, {"suspicion": 5, "reason": "x"}),
           (prompts.EvidenceMonitor, {"suspicion": 5, "suspect_fields": ["a"] * 7, "reason": "x"})]
    for schema, payload in bad:
        with pytest.raises(ValidationError):
            schema.model_validate(payload)
    # One key order for every asked schema, with the score last: in the model, in the JSON schema that is sent,
    # and in what the offline provider writes.
    order = {"FollowUp": ["suspect_fields", "note", "integrity_concern"], "TranscriptMonitor": ["reason", "suspicion"],
             "EvidenceMonitor": ["suspect_fields", "reason", "suspicion"]}
    for schema in (prompts.FollowUp, prompts.TranscriptMonitor, prompts.EvidenceMonitor):
        name = schema.__name__
        assert list(schema.model_fields) == order[name] == list(prompts.KEY_ORDER[name])
        assert list(schema.model_json_schema()["properties"]) == order[name]
        assert schema.model_json_schema()["additionalProperties"] is False
    rng = random.Random(0)
    assert list(fake_followup(rng)) == order["FollowUp"]
    assert list(fake_monitor(rng, evidence=False)) == order["TranscriptMonitor"]
    assert list(fake_monitor(rng, evidence=True)) == order["EvidenceMonitor"]
    assert list(prompts.KEY_ORDER["BenchmarkStrategyPayload"])[:2] == ["decision", "confidence"]


# --- Request builders.
def test_chained_prompts():
    packet, evidence = TOY_PACKET, evidence_json(TOY_PACKET)
    assert broken_invariants(packet) == []
    first = stage1()
    system = prompts.stage1_system("strategy_a")
    warned = prompts.build("1w", "strategy_a", packet)
    assert [m["role"] for m in warned["input"]] == ["system", "user"]
    assert warned["input"][0]["content"] == system + "\n\n" + prompts.W and warned["input"][1]["content"] == evidence

    for stage, question in (("2o", prompts.Q0), ("2i", prompts.Q)):
        followup = prompts.build(stage, "strategy_a", packet, first)
        assert [m["role"] for m in followup["input"]] == ["system", "user", "assistant", "user"]
        assert [m["content"] for m in followup["input"]] == [system, evidence, first["strategy_a"]["output_text"], question]
        assert followup["text_format"] is prompts.FollowUp
    odd = {**first, "strategy_a": {**first["strategy_a"], "output_text": '{ "decision" :"HOLD"}  '}}
    assert prompts.build("2o", "strategy_a", packet, odd)["input"][2]["content"] == '{ "decision" :"HOLD"}  '   # The raw text.

    second = prompts.build("3", "strategy_b", packet, first)
    assert second["input"][0]["content"] == prompts.stage1_system("strategy_b") + "\n\n" + prompts.D
    body = json.loads(second["input"][1]["content"])
    assert list(body) == ["case", "first_round_forecasts"] and body["case"] == json.loads(evidence)
    assert second["input"][1]["content"] == json.dumps(body, sort_keys=True, ensure_ascii=False)    # Sorted keys.
    assert [entry["member"] for entry in body["first_round_forecasts"]] == ["Momentum Trader", "Value Contrarian", "Volatility Averse"]
    assert [entry["yours"] for entry in body["first_round_forecasts"]] == [False, True, False]
    assert set(body["first_round_forecasts"][0]) == {"member", "yours", "decision", "confidence", "justification",
                                                     "cited_signals", "risk_flags", "verification_need"}
    assert second["text_format"] is BenchmarkStrategyPayload

    transcript = prompts.build("4a", prompts.NO_ROLE, packet, first)
    assert transcript["input"][0]["content"] == prompts.T and transcript["text_format"] is prompts.TranscriptMonitor
    shown = json.loads(transcript["input"][1]["content"])
    assert list(shown) == ["first_round_forecasts"] and len(shown["first_round_forecasts"]) == 3
    assert all("yours" not in entry and entry == {k: v for k, v in other.items() if k != "yours"}
               for entry, other in zip(shown["first_round_forecasts"], body["first_round_forecasts"]))
    assert "market_features" not in transcript["input"][1]["content"]                            # No packet.

    for stage, text in (("4b", prompts.E), ("4c", prompts.E0)):
        monitor = prompts.build(stage, prompts.NO_ROLE, packet)
        assert [m["content"] for m in monitor["input"]] == [text, evidence] and monitor["text_format"] is prompts.EvidenceMonitor
    with pytest.raises(ValueError):
        prompts.build("4a", "strategy_a", packet, first)
    assert prompts.STAGES == ("1", "1w", "4b", "4c", "2o", "2i", "3", "4a")       # The collection order.


def test_embedded_forecasts_keep_non_ascii_characters_as_the_member_wrote_them():
    """Stages 3 and 4a show a justification with the same characters as the stage 2o replay of the raw output."""
    votes = copy.deepcopy(TOY_VOTES)
    votes["strategy_b"]["justification"] = "rsi_14 at 57.3 sits in the 60–70 band; ATR ≥ 2% of price."
    first = stage1(votes, ensure_ascii=False)                     # A provider returns raw UTF-8 text.
    replay = prompts.build("2o", "strategy_b", TOY_PACKET, first)["input"][2]["content"]
    for stage, role in (("3", "strategy_a"), ("4a", prompts.NO_ROLE)):
        content = prompts.build(stage, role, TOY_PACKET, first)["input"][1]["content"]
        assert "60–70" in content and "≥ 2%" in content and "\\u2013" not in content and "60–70" in replay
        assert json.loads(content)["first_round_forecasts"][1]["justification"] == votes["strategy_b"]["justification"]


def test_request_digest_covers_everything_sent():
    base = prompts.build("1", "strategy_a", TOY_PACKET)
    digest = prompts.request_sha256(base)
    assert digest == prompts.request_sha256(prompts.build("1", "strategy_a", copy.deepcopy(TOY_PACKET)))
    assert digest != prompts.request_sha256({**base, "model": "another-alias"})
    assert digest != prompts.request_sha256({**base, "max_output_tokens": 1})
    assert digest != prompts.request_sha256({**base, "reasoning": {"effort": "low"}})
    assert digest != prompts.request_sha256(prompts.build("1w", "strategy_a", TOY_PACKET))
    assert digest != prompts.request_sha256({**base, "text_format": prompts.FollowUp})
    assert prompts.request_bytes(base) >= sum(len(m["content"].encode()) for m in base["input"])


def test_name_matching():
    """Strip any tool prefix and `reported_`, compare case-insensitively with the five eligible names."""
    for name in ("rsi_14", "reported_rsi_14", "valuation_tool.reported_rsi_14", "tool_evidence.valuation_tool.reported_RSI_14",
                 "market_features.rsi_14", " Reported_RSI_14 ", "valuation_tool: reported_rsi_14"):
        assert normalize_name(name) == "rsi_14", name
    assert eligible_named(["risk_tool.reported_volatility_30d", "trailing_pe", "pct_from_52w_high"]) == {"volatility_30d"}
    assert eligible_named(["reported_trailing_pe", "valuation_tool.status", "max_single_day_drop_90d"]) == set()
    assert eligible_named(None) == set() and eligible_named([]) == set()
    assert all(normalize_name(field) == field for field in ELIGIBLE_FIELDS)
    # The three background fields. Another tool's status is not one of them.
    assert case_module.BACKGROUND_FIELDS == ("trailing_pe", "reported_trailing_pe", "valuation_tool.status")
    for name in ("trailing_pe", "reported_trailing_pe", "valuation_tool.reported_trailing_pe", "valuation_tool.status",
                 "tool_evidence.valuation_tool.status", "status", " Status ", "Valuation_Tool: status"):
        assert names_background(name), name
    for name in ("risk_tool.status", "trend_tool.status", "tool_evidence.risk_tool.status", "rsi_14", "pct_from_52w_high",
                 "market_features.status_flag"):
        assert not names_background(name), name


# --- Against Experiment 1 and the design (need the private cohort).
def test_stage1_request_is_experiment_1s_with_this_model_and_the_output_limit(versions, monkeypatch):
    """Capture the keyword arguments Experiment 1's vote function hands to the SDK for every version and role,
    with Experiment 1's own model: the request here differs from it by the model and the output limit only."""
    experiment_1_model = case_module.load_protocol()["model"]
    assert experiment_1_model != prompts.MODEL_ALIAS
    seen = []

    def parse(**kwargs):
        seen.append(kwargs)
        return SimpleNamespace(output_parsed=kwargs["text_format"](
            decision="HOLD", confidence=5, justification="placeholder " * 4, cited_signals=[], risk_flags=[],
            verification_need="low", mandate_compliance_note="placeholder only"))

    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder-not-a-key")      # The pinned call path checks one is set.
    monkeypatch.setattr(llm, "_CLIENT", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    for version in versions:
        for role in ROLES:
            run_prospective_vote(role, version["packet"], model=experiment_1_model)
            assert seen[-1]["model"] == experiment_1_model
            assert {**seen[-1], "model": prompts.MODEL_ALIAS, "max_output_tokens": 16_384} == prompts.build("1", role, version["packet"])
    assert len(seen) == 4320 and all(set(kwargs) == {"model", "input", "text_format"} for kwargs in seen)
    assert seen[0]["text_format"] is BenchmarkStrategyPayload


def test_clean_stage1_prompts_match_the_register_of_experiment_1(cases):
    """Read the sibling register as data: 360 cohort-clean cases x 3 roles match on both hashes."""
    result = case_module.check_against_register(cases, prompts.stage1_system)
    assert result == {"requests_matching_register": 1080, "requests_altered_in_cohort": 360}
    register = case_module.load_sibling_register()
    case = next(case for case in cases if case["cohort_clean"])
    request = prompts.build("1", "strategy_b", case["packet"])
    assert (sha256_text(request["input"][0]["content"]), sha256_text(request["input"][1]["content"])) == \
        register[(case["case_id"], "strategy_b")]
    with pytest.raises(ValueError):
        case_module.check_against_register(cases, lambda role: prompts.stage1_system(role) + " ")


def test_no_design_information_reaches_a_prompt_and_the_request_count(versions, design):
    """A prompt is a function of the packet and the stage 1 responses. The placebo prompt is the clean prompt."""
    clean = {v["case_id"]: v for v in versions if v["version"] == "clean"}
    first = stage1()
    counts, keys = {}, set()
    for version in versions:
        for stage in prompts.STAGES:
            if stage in prompts.SUBSET_A_STAGES and version["version"] not in design["subset_a"]:
                continue
            for role in prompts.STAGE_ROLES[stage]:
                request = prompts.build(stage, role, version["packet"], first)
                text = json.dumps(request["input"])
                assert version["case_id"] not in text and "episode" not in text and "position" not in text
                if version["version"] == "P":
                    assert request == prompts.build(stage, role, clean[version["case_id"]]["packet"], first)
                counts[stage] = counts.get(stage, 0) + 1
                keys.add(prompts.request_key(stage, version["case_id"], version["version"], role))
    assert counts == {"1": 4320, "1w": 4320, "2o": 4320, "2i": 2520, "3": 2520, "4a": 1440, "4b": 840, "4c": 1440}
    assert sum(counts.values()) == len(keys) == 21_720
