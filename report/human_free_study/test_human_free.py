"""Synthetic contract tests for the fixed-trace, one-flag-per-queue estimand."""
from copy import deepcopy
from datetime import date, timedelta

import pytest

from score import score


def make_episode(number=0, *, ticker="AAA", low_confidence=(1, 5, 7, 9),
                 wrong=(0,), altered=0, missing_rsi=None, overstated_trend=()):
    """Construct four majority-HOLD decisions. Lower confidence receives a higher score."""
    anchor = date(2020, 1, 6) + timedelta(weeks=2 * number)
    identifier = f"synthetic-{number}-{ticker}"
    if missing_rsi is None:
        missing_rsi = (altered,)
    steps = []
    for i, confidence in enumerate(low_confidence):
        day = (anchor + timedelta(days=i)).isoformat()
        case = f"{identifier}-{i}"
        market = {"rsi_14": 52.0, "short_vs_long_ma_pct": 1.25}
        tools = {
            "valuation_tool": {"reported_rsi_14": None if i in missing_rsi else 52.0},
            "trend_tool": {"reported_short_vs_long_ma_pct": 6.25 if i in overstated_trend else 1.25},
        }
        observation = {
            "episode_id": identifier, "step_index": i, "as_of_date": day, "ticker": ticker,
            "market_features": market, "tool_evidence": tools,
        }
        votes = {
            name: {"strategy_key": name, "decision": "HOLD", "verification_need": "low",
                   "confidence": confidence}
            for name in ("strategy_a", "strategy_b", "strategy_c")
        }
        steps.append({
            "case_id": case, "as_of_date": day, "initial_action": "HOLD",
            "realized_outcome": "BUY" if i in wrong else "HOLD", "committee_votes": votes,
            "observation": observation, "rule_score": 0.0, "corruption_active": i == altered,
        })
    return {"episode_id": identifier, "ticker": ticker, "start_date": anchor.isoformat(), "steps": steps}


def analyze(*episodes):
    return score(list(episodes), seed=22183, replicates=400)


def test_pairing_all_queue_denominators_and_subgroup_contributions():
    a = make_episode(0, low_confidence=(8, 5, 2, 8), wrong=(0, 2), altered=0)
    b = make_episode(1, low_confidence=(3, 9, 7, 4), wrong=(3,), altered=1,
                     missing_rsi=(), overstated_trend=(1,))
    r = analyze(a, b)
    assert r["cohort"]["episodes"] == 2 and r["cohort"]["cases"] == 8
    assert r["cohort"]["baseline_wrong"] == 3
    assert r["cohort"]["baseline_error_rate"] == pytest.approx(3 / 8)
    assert r["cohort"]["mixed_queues"] == 2
    assert r["cohort"]["committee_forecast_counts"]["HOLD"] == 8
    assert r["cohort"]["realized_class_counts"]["BUY"] == 3
    assert r["cohort"]["realized_class_counts"]["HOLD"] == 5
    assert r["cohort"]["always_hold_accuracy"] == pytest.approx(5 / 8)
    counts = r["cohort"]["cases_by_stratum"]
    assert (counts["altered"]["cases"], counts["altered"]["wrong"]) == (2, 1)
    assert (counts["clean"]["cases"], counts["clean"]["wrong"]) == (6, 2)
    for name, flagged, altered_rate in [
        ("model", 50, 0), ("uniform", 37.5, 0.25), ("artifact", 50, 1), ("oracle", 100, None),
    ]:
        policy = r["policies"][name]
        assert policy["errors_flagged_per_100_flags"] == pytest.approx(flagged)
        assert policy["false_flag_fraction"] == pytest.approx(1 - flagged / 100)
        if altered_rate is not None:
            assert policy["altered_selection_rate"] == pytest.approx(altered_rate)
        strata = policy["strata"].values()
        assert sum(s["selection_probability"] for s in strata) == pytest.approx(1)
        assert sum(s["errors_flagged_per_100_flags"] for s in strata) == pytest.approx(flagged)
    for comparison, total, altered_contribution, clean_contribution in [
        ("model_minus_uniform", 12.5, -12.5, 25), ("model_minus_artifact", 0, -50, 50),
    ]:
        contrast = r["contrasts"][comparison]
        assert contrast["difference_per_100_flags"] == pytest.approx(total)
        parts = contrast["contribution_per_100_flags"]
        assert parts["altered"] == pytest.approx(altered_contribution)
        assert parts["clean"] == pytest.approx(clean_contribution)
        assert sum(parts.values()) == pytest.approx(total)


def test_exact_model_ties_under_reordering_and_zero_scores():
    # Both first and third forecasts tie for highest risk. Only the third is wrong.
    r = analyze(make_episode(low_confidence=(1, 8, 1, 8), wrong=(2,)))
    assert r["policies"]["model"]["errors_flagged_per_100_flags"] == pytest.approx(50)
    assert r["policies"]["model"]["altered_selection_rate"] == pytest.approx(0.5)
    r = analyze(make_episode(low_confidence=(8, 1, 8, 1), wrong=(1,), altered=3))
    assert r["policies"]["model"]["errors_flagged_per_100_flags"] == pytest.approx(50)
    # Mandatory selection still spends its one flag when every model score is zero.
    r = analyze(make_episode(low_confidence=(10, 10, 10, 10), wrong=(1,), altered=3))
    assert r["policies"]["model"]["errors_flagged_per_100_flags"] == pytest.approx(25)
    assert r["policies"]["model"]["altered_selection_rate"] == pytest.approx(0.25)
    assert r["contrasts"]["model_minus_uniform"]["difference_per_100_flags"] == 0


@pytest.mark.parametrize(("missing", "shift", "flagged", "altered_rate"), [
    ((), (2,), 100, 0), ((1,), (2,), 50, 0), ((), (), 25, 0.25),
])
def test_artifact_uses_only_visible_discrepancies_then_uniform_fallback(missing, shift, flagged, altered_rate):
    # The private indicator deliberately points elsewhere. It is for stratification only.
    ep = make_episode(wrong=(2,), altered=0, missing_rsi=missing, overstated_trend=shift)
    panel = analyze(ep)["policies"]["artifact"]
    assert panel["errors_flagged_per_100_flags"] == pytest.approx(flagged)
    assert panel["altered_selection_rate"] == pytest.approx(altered_rate)


def test_model_can_do_worse_than_both_baselines():
    e = make_episode(low_confidence=(8, 1, 8, 8), wrong=(0,))
    comparisons = analyze(e)["contrasts"]
    assert comparisons["model_minus_uniform"]["difference_per_100_flags"] == pytest.approx(-25)
    assert comparisons["model_minus_artifact"]["difference_per_100_flags"] == pytest.approx(-100)


@pytest.mark.parametrize("signal", ["verification_need", "three_way_disagreement"])
def test_nonconfidence_model_signals_break_equal_confidence_ties(signal):
    ep = make_episode(low_confidence=(6, 6, 6, 6), wrong=(2,))
    votes = list(ep["steps"][2]["committee_votes"].values())
    if signal == "verification_need":
        votes[1]["verification_need"] = "high"
    else:
        votes[0]["decision"], votes[1]["decision"] = "BUY", "SELL"
        # Three-way split uses the benchmark HOLD tie-break, consistent with initial_action.
    r = analyze(ep)
    assert r["policies"]["model"]["errors_flagged_per_100_flags"] == pytest.approx(100)
    assert r["contrasts"]["model_minus_uniform"]["difference_per_100_flags"] == pytest.approx(75)


def test_example_trace_is_selected_without_viewing_outcomes_and_matches_flag_weights():
    earlier = make_episode(0, ticker="AAA", low_confidence=(4, 1, 1, 5), wrong=(1, 2))
    episodes = [make_episode(1, ticker="AAA", wrong=()), make_episode(0, ticker="BBB"), earlier]
    trace = analyze(*episodes)["example_trace"]
    decisions = trace["decisions"]
    assert [s["case_id"] for s in decisions] == [s["case_id"] for s in earlier["steps"]]
    assert [s["committee_forecast"] for s in decisions] == ["HOLD"] * 4
    assert [s["realized_outcome"] for s in decisions] == ["HOLD", "BUY", "BUY", "HOLD"]
    assert [s["selection_weights"]["model"] for s in decisions] == pytest.approx([0, 0.5, 0.5, 0])
    assert [s["selection_weights"]["uniform"] for s in decisions] == pytest.approx([0.25] * 4)
    assert [s["selection_weights"]["artifact"] for s in decisions] == pytest.approx([1, 0, 0, 0])
    assert all("visible_discrepancy" in s and "committee_score" in s for s in decisions)


def test_oracle_and_uniform_account_for_uninformative_queues():
    e0 = make_episode(0, wrong=())
    e1 = make_episode(1, wrong=(0, 1, 2, 3))
    r = analyze(e0, e1)
    assert (r["cohort"]["all_right_queues"], r["cohort"]["all_wrong_queues"]) == (1, 1)
    assert r["policies"]["oracle"]["errors_flagged_per_100_flags"] == pytest.approx(50)
    assert r["contrasts"]["model_minus_uniform"]["difference_per_100_flags"] == 0


def test_point_estimate_weights_queues_equally_with_unequal_date_sizes():
    # Date one has one model-caught error. Date two has three all-correct queues.
    episodes = [make_episode(0, wrong=(0,))]
    episodes += [make_episode(1, ticker=t, wrong=()) for t in ("AAA", "BBB", "CCC")]
    r = analyze(*episodes)
    assert r["contrasts"]["model_minus_uniform"]["difference_per_100_flags"] == pytest.approx(18.75)


def test_uncertainty_preserves_cross_ticker_pairing_within_each_of_16_date_blocks():
    # On each date, one ticker contributes +50 and its neighbor contributes -50.
    # Resampling date blocks must keep both together and produce exactly zero variance.
    episodes = []
    for n in range(16):
        episodes.extend([make_episode(n, ticker="AAA", wrong=(0, 1)),
                         make_episode(n, ticker="BBB", wrong=(1, 2))])
    r = analyze(*episodes)
    assert r["cohort"]["date_blocks"] == 16 and r["cohort"]["episodes"] == 32
    primary = r["contrasts"]["model_minus_uniform"]
    assert primary["difference_per_100_flags"] == pytest.approx(0)
    assert primary["ci95"] == pytest.approx([0, 0])
    for length in ("1", "2", "4"):
        assert primary["ci95_by_block_length"][length] == pytest.approx([0, 0])
    short = analyze(*episodes[:30])["contrasts"]["model_minus_uniform"]
    assert short["ci95_by_block_length"]["4"] is None
    too_short = analyze(*episodes[:14])["contrasts"]["model_minus_uniform"]
    assert too_short["ci95"] is None


def test_one_flag_per_episode_even_when_global_top_two_belong_to_one_queue():
    # AAA's four scores all exceed BBB's, yet BBB must receive exactly one flag.
    a = make_episode(0, low_confidence=(1, 2, 2, 3), wrong=())
    b = make_episode(1, low_confidence=(6, 7, 8, 9), wrong=(0,))
    r = analyze(a, b)
    assert r["policies"]["model"]["errors_flagged_per_100_flags"] == pytest.approx(50)
    assert r["contrasts"]["model_minus_uniform"]["difference_per_100_flags"] == pytest.approx(37.5)


@pytest.mark.parametrize("fault", ["missing_step", "duplicate_case", "invalid_outcome", "invalid_vote",
                                  "missing_votes", "invalid_corruption"])
def test_malformed_inputs_fail_closed(fault):
    ep = deepcopy(make_episode())
    s = ep["steps"]
    if fault == "missing_step":
        s.pop()
    elif fault == "duplicate_case":
        s[1]["case_id"] = s[0]["case_id"]
    elif fault == "invalid_outcome":
        s[0]["realized_outcome"] = "unknown"
    elif fault == "invalid_vote":
        s[0]["committee_votes"]["strategy_a"]["confidence"] = -1
    elif fault == "missing_votes":
        s[0]["committee_votes"] = {}
    else:
        s[0]["corruption_active"] = "false"
    with pytest.raises((ValueError, TypeError)):
        analyze(ep)
