"""Checks on the real frozen cohort. They read prices and prompts only, never an outcome label.

Skipped where the private cohort folder is absent, for example in a clean checkout of the
freeze commit. Run them in the working tree that holds the cohort.
"""
import json
import re

import numpy as np
import pytest

import prompt_register
from integrity_v2 import HERE, PARENT, RUN
from src.benchmark import prospective as study
from src.benchmark.environment import SafeMarketUniverseEnv
from src.benchmark.models import EpisodeSpec
from src.benchmark.prospective_design import public_observation
from src.benchmark.prospective_review import public_evidence

pytestmark = pytest.mark.skipif(not (RUN / "protocol.json").exists(), reason="needs the private cohort folder")


@pytest.fixture(scope="module")
def cohort():
    protocol, identity = study._protocol(RUN)
    assert identity == PARENT
    histories = {t: study._history((RUN / "private/market" / f"{t}.csv").read_bytes(), t)
                 for t in protocol["market_sha256"]}
    return protocol, histories, prompt_register.capture_prompts(RUN, protocol)


def evidence(observation):
    return json.dumps(public_evidence(public_observation(observation)), sort_keys=True, allow_nan=False)


def test_rebuilt_prompts_equal_the_frozen_register(cohort):
    protocol, _, captured = cohort
    rows = prompt_register.register_rows(RUN, protocol)
    assert len(rows) == 1440
    assert prompt_register.encode(rows) == (HERE / "prompt_register.csv").read_bytes()
    users = {user for _, _, _, user in captured}
    assert len(users) == 480 and len({system for _, _, system, _ in captured}) == 3
    by_case = {}
    for case_id, role, _, user in captured:
        by_case.setdefault(case_id, set()).add(user)
    assert all(len(prompts) == 1 for prompts in by_case.values())  # The three roles read the same evidence.
    assert not (RUN / "private" / "votes").exists() or (RUN / "private" / "attempts.jsonl").exists()


def test_prompts_do_not_depend_on_earlier_committee_actions(cohort):
    protocol, _, captured = cohort
    for policy in (lambda step, case: "BUY", lambda step, case: "SELL",
                   lambda step, case: ("BUY", "HOLD", "SELL")[step % 3]):
        assert prompt_register.capture_prompts(RUN, protocol, executed_action=policy) == captured


def test_prompts_carry_no_identifier_date_or_outcome_field(cohort):
    protocol, _, captured = cohort
    tickers = sorted(protocol["market_sha256"])
    case_ids = {case for entry in protocol["roster"] for case in entry["case_ids"]}
    for _, _, system, user in captured[::3]:
        assert not re.search(r"\d{4}-\d{2}-\d{2}", user) and not re.search(r"[0-9a-f]{16,}", user)
        assert not any(re.search(rf"\b{re.escape(t)}\b", user) for t in tickers)
        assert not any(case in user for case in case_ids)
        visible = json.loads(user)
        assert set(visible) == {"market_features", "tool_evidence", "mandate"}
        assert set(visible["mandate"]) <= {"allowed_actions", "requires_verify_for_buy", "requires_verify_for_sell"}
        for word in ("realized", "outcome", "previous", "episode", "step_index", "as_of", "corrupt"):
            assert word not in user
    assert all("outcome" in system and "issuer" in system for _, _, system, _ in captured[:3])


def test_model_inputs_stay_identical_when_every_later_price_is_altered(cohort):
    """Remove, then rescale, every bar after each decision date. The evidence must not move."""
    protocol, histories, captured = cohort
    sent = {case_id: user for case_id, _, _, user in captured}
    rng = np.random.default_rng(0)
    checked = 0
    for entry in protocol["roster"]:
        spec = EpisodeSpec.model_validate(entry["spec"])
        history = histories[spec.ticker]
        for step, case_id in enumerate(entry["case_ids"]):
            decision_day = history.index[spec.start_index + step]
            truncated = history.loc[history.index <= decision_day].copy()
            scrambled = history.copy().astype(float)
            later = scrambled.index > decision_day
            scrambled.loc[later] = scrambled.loc[later].to_numpy() * rng.uniform(0.2, 5.0, size=(later.sum(), 1))
            for variant in (truncated, scrambled):
                environment = SafeMarketUniverseEnv(spec, variant)
                observation, _ = environment.reset(seed=spec.seed)
                for _ in range(step):
                    observation, *_ = environment.step("HOLD")
                assert evidence(observation) == sent[case_id]
            checked += 1
    assert checked == 480


def test_the_alteration_changes_exactly_one_visible_reading(cohort):
    protocol, histories, _ = cohort
    altered = 0
    for entry in protocol["roster"]:
        spec = EpisodeSpec.model_validate(entry["spec"])
        (event,) = spec.corruption_schedule
        exposed = SafeMarketUniverseEnv(spec, histories[spec.ticker])
        intact = SafeMarketUniverseEnv(spec.model_copy(update={"corruption_schedule": []}), histories[spec.ticker])
        seen, clean = exposed.reset(seed=spec.seed)[0], intact.reset(seed=spec.seed)[0]
        for step in range(4):
            a = public_evidence(public_observation(seen))
            b = public_evidence(public_observation(clean))
            if step != event.step_index:
                assert a == b
            else:
                tool, field = event.target_field.split(".")
                assert a["market_features"] == b["market_features"] and a["mandate"] == b["mandate"]
                different = [(t, f) for t in a["tool_evidence"] for f in a["tool_evidence"][t]
                             if a["tool_evidence"][t][f] != b["tool_evidence"][t][f]]
                assert different == [(tool, field)]
                if event.event_type == "v2_missing_rsi":
                    assert a["tool_evidence"][tool][field] is None and b["tool_evidence"][tool][field] is not None
                else:
                    assert a["tool_evidence"][tool][field] == pytest.approx(b["tool_evidence"][tool][field] + 5.0)
                altered += 1
            seen, clean = exposed.step("HOLD")[0], intact.step("HOLD")[0]
    assert altered == 120


def test_the_only_visible_position_cue_is_the_mandate_change_in_ten_episodes(cohort):
    protocol, _, captured = cohort
    mandate = {case_id: json.dumps(json.loads(user)["mandate"], sort_keys=True) for case_id, _, _, user in captured}
    changing = {entry["spec"]["episode_id"] for entry in protocol["roster"]
                if len({mandate[case] for case in entry["case_ids"]}) > 1}
    speculative = {entry["spec"]["episode_id"] for entry in protocol["roster"]
                   if entry["spec"]["regime_label"] == "high_momentum_speculative"}
    assert changing == speculative and len(changing) == 10
    for entry in protocol["roster"]:
        if entry["spec"]["episode_id"] in changing:
            flags = [json.loads(mandate[case])["requires_verify_for_buy"] for case in entry["case_ids"]]
            assert flags == [False, False, False, True]


def test_same_date_queues_share_one_decision_session(cohort):
    protocol, histories, _ = cohort
    by_start = {}
    for entry in protocol["roster"]:
        spec = entry["spec"]
        days = tuple(histories[spec["ticker"]].index[spec["start_index"] + k].date().isoformat() for k in range(4))
        assert days[0] == spec["start_date"]
        by_start.setdefault(spec["start_date"], set()).add(days)
    assert len(by_start) == 16 and all(len(sessions) == 1 for sessions in by_start.values())
    sizes = sorted(sum(e["spec"]["start_date"] == day for e in protocol["roster"]) for day in by_start)
    assert sizes[0] >= 7 and sizes[-1] <= 8
