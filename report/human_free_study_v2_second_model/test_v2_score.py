"""Synthetic contract tests for the revision 2 estimands, comparators and decision sequence."""
import random
from copy import deepcopy
from datetime import date, timedelta

import pytest

from score_v2 import (
    CONFIRMATORY, DESCRIPTIVE, NAMED_SECONDARY, _reading, class_volatility_lookup, score, score_components,
)
from src.benchmark.oversight_allocation import model_signal_score

ROLES = ("strategy_a", "strategy_b", "strategy_c")
OTHER = {"HOLD": "BUY", "BUY": "HOLD", "SELL": "HOLD"}


def make_episode(block=0, ticker="AAA", *, confidence=(9, 5, 7, 9), wrong=(1,), altered=0,
                 forecasts=("HOLD",) * 4, needs=("low",) * 4, votes=None, volatility=(0.02,) * 4,
                 buy_verify=(False,) * 4, shift_days=0):
    """Four decisions. By default the three roles agree, so the forecast is their shared decision."""
    anchor = date(2020, 1, 6) + timedelta(days=14 * block)
    identifier = f"syn-{block:02d}-{ticker}"
    steps = []
    for i in range(4):
        day = (anchor + timedelta(days=i + shift_days)).isoformat()
        triple = votes[i] if votes else [(forecasts[i], confidence[i], needs[i])] * 3
        ballots = {role: {"strategy_key": role, "decision": d, "confidence": c, "verification_need": n}
                   for role, (d, c, n) in zip(ROLES, triple)}
        observation = {
            "episode_id": identifier, "step_index": i, "as_of_date": day, "ticker": ticker,
            "market_features": {"rsi_14": 52.0, "short_vs_long_ma_pct": 1.25, "volatility_30d": volatility[i]},
            "tool_evidence": {"valuation_tool": {"reported_rsi_14": None if i == altered else 52.0},
                              "trend_tool": {"reported_short_vs_long_ma_pct": 1.25}},
            "mandate": {"allowed_actions": ["BUY", "HOLD", "SELL"], "requires_verify_for_buy": buy_verify[i],
                        "requires_verify_for_sell": False},
        }
        steps.append({
            "case_id": f"{identifier}-{i}", "as_of_date": day, "initial_action": forecasts[i],
            "realized_outcome": OTHER[forecasts[i]] if i in wrong else forecasts[i],
            "committee_votes": ballots, "observation": observation, "corruption_active": i == altered,
        })
    return {"episode_id": identifier, "ticker": ticker, "start_date": anchor.isoformat(), "steps": steps}


def analyze(episodes, **kwargs):
    return score(list(episodes), seed=22183, replicates=400, **kwargs)


def estimate(result, name):
    return result["contrasts"][name]["difference_per_100_flags"]


def test_primary_is_the_plan_formula_over_every_queue():
    # Queue a: lowest confidence on case 2, which is wrong. Queue b: tie between cases 0 and 3, case 3 wrong.
    a = make_episode(0, confidence=(8, 5, 2, 8), wrong=(0, 2), altered=0)
    b = make_episode(1, confidence=(3, 9, 7, 3), wrong=(3,), altered=1)
    r = analyze([a, b])
    by_hand = 100 / 2 * ((1 - 2 / 4) + (0.5 - 1 / 4))
    assert estimate(r, "primary_model_minus_uniform") == pytest.approx(by_hand)
    cohort = r["cohort"]
    assert (cohort["episodes"], cohort["cases_scored"], cohort["baseline_wrong"]) == (2, 8, 3)
    assert cohort["mixed_queues"] == 2 and cohort["baseline_error_rate"] == pytest.approx(3 / 8)
    assert r["policies"]["uniform"]["wrong_forecasts_flagged_per_100_flags"] == pytest.approx(37.5)
    assert r["policies"]["oracle"]["wrong_forecasts_flagged_per_100_flags"] == pytest.approx(100.0)
    assert r["headroom"]["hindsight_ceiling_minus_uniform_per_100_flags"] == pytest.approx(62.5)
    assert r["score_resolution"]["episodes_by_size_of_top_tie"] == {1: 1, 2: 1}
    assert cohort["visible_discrepancy_equals_alteration_in_cases"] == 8


def test_class_matched_contrast_is_zero_when_the_score_only_tracks_the_forecast_class():
    # Directional forecasts carry lower confidence and are wrong more often. No information within a class.
    episodes = [make_episode(k, forecasts=("HOLD", "BUY", "HOLD", "BUY"), confidence=(7, 6, 7, 6),
                             wrong=(1, 3) if k % 2 else (1,), altered=k % 4) for k in range(8)]
    r = analyze(episodes)
    assert estimate(r, "primary_model_minus_uniform") > 20
    assert estimate(r, "within_class_model_minus_class_matched") == pytest.approx(0.0, abs=1e-12)
    assert estimate(r, "model_minus_predicted_class") == pytest.approx(0.0, abs=1e-12)
    assert r["by_committee_forecast_class"]["BUY"]["mean_score"] > r["by_committee_forecast_class"]["HOLD"]["mean_score"]
    assert r["by_committee_forecast_class"]["BUY"]["error_rate"] == pytest.approx(0.75)
    assert r["contrasts"]["within_class_model_minus_class_matched"]["within_stratum_randomization"][
        "p_one_sided_greater_or_equal"] == 1.0


def test_within_class_signal_survives_the_class_matched_contrast():
    episodes = [make_episode(k, forecasts=("HOLD", "BUY", "HOLD", "BUY"), confidence=(7, 6, 7, 4),
                             wrong=(3,), altered=k % 3) for k in range(8)]
    r = analyze(episodes)
    # The model always flags case 3. Class-matched moves that flag to either BUY case.
    assert estimate(r, "within_class_model_minus_class_matched") == pytest.approx(50.0)
    assert estimate(r, "model_minus_predicted_class") == pytest.approx(50.0)
    assert estimate(r, "primary_model_minus_uniform") == pytest.approx(75.0)


def test_all_hold_episodes_make_the_class_matched_contrast_equal_the_primary():
    episodes = [make_episode(k, confidence=(9, 4, 8, 7), wrong=(1,) if k % 2 else (0,), altered=3) for k in range(6)]
    r = analyze(episodes)
    assert estimate(r, "within_class_model_minus_class_matched") == pytest.approx(estimate(r, "primary_model_minus_uniform"))
    assert r["cohort"]["hold_share_of_forecasts"] == 1.0
    assert "localizing large realized moves" in r["cohort"]["endpoint_wording"]
    assert r["cohort"]["episodes_with_one_forecast_class"] == 6


def test_clean_only_contrast_removes_the_planted_cue():
    # The altered case draws the flag and is right. Among the clean cases the score ranks the wrong one first.
    episodes = [make_episode(k, confidence=(2, 8, 5, 8), wrong=(2,), altered=0) for k in range(6)]
    r = analyze(episodes)
    assert estimate(r, "primary_model_minus_uniform") == pytest.approx(-25.0)
    assert estimate(r, "clean_only_model_minus_uniform") == pytest.approx(100 * (1 - 1 / 3))
    assert r["policies"]["model"]["altered_case_selection_rate"] == 1.0
    assert r["altered_case_selection"]["difference_per_100_flags"] == pytest.approx(75.0)
    assert estimate(r, "model_minus_visible_discrepancy") == pytest.approx(0.0)


def test_score_components_reproduce_the_frozen_score_and_the_ablation_rules():
    rng = random.Random(3)
    for _ in range(300):
        triple = [(rng.choice(["BUY", "HOLD", "SELL"]), rng.randint(1, 10), rng.choice(["low", "medium", "high"]))
                  for _ in range(3)]
        step = make_episode(votes=[triple] * 4)["steps"][0]
        parts = score_components(step)
        assert parts["score"] == pytest.approx(model_signal_score(step), abs=1e-12)
        decisions = {d for d, _, _ in triple}
        assert parts["split"] == (0.30 if len(decisions) == 3 else 0.20 if {"BUY", "SELL"} <= decisions else 0.0)
        assert parts["any_dissent"] == float(len(decisions) > 1)
    # Confidence-only flags the lowest mean confidence even when verification need points elsewhere.
    episode = make_episode(confidence=(6, 5, 6, 6), needs=("high", "low", "low", "low"), wrong=(1,))
    r = analyze([episode])
    assert r["policies"]["confidence_only"]["wrong_forecasts_flagged_per_100_flags"] == 100.0
    assert r["policies"]["verification_only"]["wrong_forecasts_flagged_per_100_flags"] == 0.0
    assert r["policies"]["model"]["wrong_forecasts_flagged_per_100_flags"] == 0.0
    assert r["score_resolution"]["episodes_ranked_by_confidence_alone"] == 0


def random_cohort(seed, dates=16, tickers=3):
    rng = random.Random(seed)
    episodes = []
    for block in range(dates):
        for t in range(tickers):
            forecasts = tuple(rng.choice(["HOLD", "HOLD", "BUY", "SELL"]) for _ in range(4))
            episodes.append(make_episode(
                block, f"T{t}", forecasts=forecasts, confidence=tuple(rng.randint(4, 8) for _ in range(4)),
                needs=tuple(rng.choice(["low", "medium"]) for _ in range(4)),
                wrong=tuple(i for i in range(4) if rng.random() < 0.4), altered=rng.randrange(4),
                volatility=tuple(round(rng.uniform(0.005, 0.05), 4) for _ in range(4))))
    return episodes


def test_additive_decompositions_recover_the_primary():
    episodes = random_cohort(11)
    affected = [{"episode_id": "syn-missing", "ticker": "T9", "start_date": episodes[0]["start_date"]}]
    r = analyze(episodes, affected=affected)
    primary = estimate(r, "primary_model_minus_uniform")
    assert sum(v["contribution_to_primary_per_100_flags"] for v in r["by_committee_forecast_class"].values()) == \
        pytest.approx(primary)
    assert r["position"]["primary_explained_by_position_per_100_flags"] + \
        r["position"]["primary_within_position_per_100_flags"] == pytest.approx(primary)
    assert sum(r["position"]["model_flag_share_by_position"]) == pytest.approx(1.0)
    assert sum(v["episodes"] for v in r["primary_by_visible_mandate"].values()) == len(episodes)
    cells = r["contrasts"]["primary_model_minus_uniform"]["within_stratum_randomization"]
    assert cells["observed_grid_units"] == pytest.approx(
        12 * len(episodes) * r["policies"]["model"]["wrong_forecasts_flagged_per_100_flags"] / 100)
    assert cells["null_mean_grid_units"] == pytest.approx(
        12 * len(episodes) * r["policies"]["uniform"]["wrong_forecasts_flagged_per_100_flags"] / 100)


def test_missing_vote_rule_keeps_affected_episodes_in_the_denominator_at_zero():
    episodes = [make_episode(k, confidence=(9, 4, 8, 7), wrong=(1,), altered=0) for k in range(20)]
    full = analyze(episodes)
    assert estimate(full, "primary_model_minus_uniform") == pytest.approx(75.0)
    affected = [{"episode_id": "gone-1", "ticker": "ZZZ", "start_date": episodes[0]["start_date"]}]
    one = analyze(episodes, affected=affected)
    assert one["estimable"] is True
    assert one["cohort"]["episodes"] == 21 and one["cohort"]["complete_episodes"] == 20
    for name in CONFIRMATORY:
        assert estimate(one, name) == pytest.approx(estimate(full, name) * 20 / 21)
    assert one["contrasts"]["primary_model_minus_uniform"]["cr1_t"]["units"] == 21
    assert one["sensitivities"]["primary_complete_episodes_only"]["difference_per_100_flags"] == pytest.approx(75.0)
    assert one["cohort"]["episodes_by_start_date"][episodes[0]["start_date"]] == 2
    two = analyze(episodes, affected=affected + [{"episode_id": "gone-2", "ticker": "ZZZ",
                                                  "start_date": episodes[1]["start_date"]}])
    assert two["estimable"] is False
    assert {step["status"] for step in two["confirmatory_sequence"]} == {"not estimable"}
    for name in CONFIRMATORY + NAMED_SECONDARY:
        assert two["contrasts"][name]["reading"]["direction"].startswith("No reading: not estimable")
    # The ceiling shares the primary's denominator, so the share is unchanged by an affected episode.
    assert one["headroom"]["hindsight_ceiling_minus_uniform_per_100_flags"] == pytest.approx(75.0 * 20 / 21)
    assert one["headroom"]["primary_share_of_headroom"] == pytest.approx(1.0)
    stopped = analyze(episodes, affected=affected, cannot_finish="The attempt limit was reached.")
    assert stopped["estimable"] is False and stopped["cannot_finish_reason"] == "The attempt limit was reached."
    assert {step["status"] for step in stopped["confirmatory_sequence"]} == {"not estimable"}
    with pytest.raises(ValueError, match="carries no forecasts"):
        analyze(episodes, affected=[{**affected[0], "steps": []}])
    with pytest.raises(ValueError, match="Duplicate episode"):
        analyze(episodes, affected=[{**affected[0], "episode_id": episodes[0]["episode_id"]}])


def statuses(result):
    return [step["status"] for step in result["confirmatory_sequence"]]


def test_fixed_sequence_tests_each_step_only_after_the_previous_one_passes():
    rng = random.Random(5)

    def build(maker):
        return [maker(block, t) for block in range(16) for t in range(3)]

    # Real case-level signal among clean, same-class cases: every step passes.
    strong = build(lambda b, t: make_episode(
        b, f"T{t}", confidence=tuple(4 if i == (b + t) % 3 + 1 else 8 for i in range(4)),
        wrong=((b + t) % 3 + 1,) if rng.random() < 0.9 else (), altered=0))
    r = analyze(strong)
    assert statuses(r) == ["passed", "passed", "passed"]
    assert r["contrasts"]["primary_model_minus_uniform"]["reading"]["direction"].startswith("Supports")
    assert r["contrasts"]["primary_model_minus_uniform"]["cr1_t"]["clusters"] == 16
    assert r["contrasts"]["primary_model_minus_uniform"]["cr1_t"]["units"] == 48

    # The score follows the forecast class only: the primary passes and the second step stops the sequence.
    class_only = build(lambda b, t: make_episode(
        b, f"T{t}", forecasts=("HOLD", "BUY", "HOLD", "BUY"), confidence=(7, 6, 7, 6),
        wrong=(1, 3) if (b + t) % 2 else (3,), altered=(b + t) % 4))
    r = analyze(class_only)
    assert statuses(r) == ["passed", "did not pass", "not tested: an earlier step did not pass"]
    assert r["contrasts"]["within_class_model_minus_class_matched"]["reading"]["direction"].startswith("Direction")
    untested = r["contrasts"]["clean_only_model_minus_uniform"]["reading"]
    assert untested["direction"].startswith("No reading: not tested") and untested["no_better_than_chance"] is None

    # No signal at all: the first step stops the sequence.
    none = build(lambda b, t: make_episode(
        b, f"T{t}", confidence=tuple(rng.randint(4, 8) for _ in range(4)),
        wrong=tuple(i for i in range(4) if rng.random() < 0.4), altered=rng.randrange(4)))
    r = analyze(none)
    assert statuses(r)[0] == "did not pass" and statuses(r)[1:] == ["not tested: an earlier step did not pass"] * 2
    assert r["estimable"] is True


def test_same_date_queues_use_one_flag_per_decision_date_across_tickers():
    # Two tickers share each date. At position 0 ticker B is less confident and wrong.
    a = make_episode(0, "AAA", confidence=(8, 8, 8, 8), wrong=(), altered=1, volatility=(0.01,) * 4)
    b = make_episode(0, "BBB", confidence=(4, 8, 8, 8), wrong=(0,), altered=2, volatility=(0.04,) * 4)
    r = analyze([a, b])
    block = r["same_date_queues"]
    assert block["queues"] == 4 and block["cases_per_queue"] == {2: 4}
    # Position 0: the model flags B (wrong). Positions 1 to 3: ties, nothing wrong.
    yields = block["yield_per_100_flags_over_queues_with_a_choice"]
    assert yields["model"] == pytest.approx(25.0)
    assert yields["uniform"] == pytest.approx(12.5)
    assert block["queues_with_fewer_than_two_cases"] == 0
    assert block["queues_where_the_lookup_fell_back_to_uniform"] == 0
    # The lookup flags the higher-volatility HOLD forecast in every queue, here always ticker B.
    assert yields["lookup"] == pytest.approx(25.0)
    assert block["model_minus_class_volatility_lookup"]["difference_per_100_flags"] == pytest.approx(0.0)
    assert block["model_minus_uniform"]["cr1_t"]["clusters"] == 1
    shifted = make_episode(0, "CCC", shift_days=1)
    shifted["start_date"] = a["start_date"]
    with pytest.raises(ValueError, match="mixes decision dates"):
        analyze([a, shifted])


def test_same_date_reading_follows_the_two_intervals():
    def build(signal):
        return [make_episode(b, f"T{t}", confidence=tuple(4 if (signal and i == 1 and t == 0) else 8 for i in range(4)),
                             wrong=(1,) if t == 0 else (), altered=0,
                             volatility=(0.04,) * 4 if t == 0 else (0.01,) * 4) for b in range(16) for t in range(3)]

    r = analyze(build(True))
    assert r["same_date_queues"]["prespecified_reading"].startswith("Both positive")
    assert r["same_date_queues"]["model_minus_uniform"]["cr1_t"]["clusters"] == 16
    assert r["same_date_queues"]["queues"] == 64
    # Here the less confident ticker is also the more volatile one, so the lookup flags the same cases.
    assert r["same_date_queues"]["prespecified_reading_against_lookup"].startswith(
        "The same-date gain is not shown to exceed")
    r = analyze(build(False))
    assert r["same_date_queues"]["prespecified_reading"].startswith("The within-episode primary is not positive")
    assert r["same_date_queues"]["prespecified_reading_against_lookup"] == \
        "The same-date contrast against uniform is not positive."


def test_same_date_gain_beyond_the_lookup_is_reported_as_such():
    # Three tickers per date with equal volatility. The lookup ties, the score finds the wrong case.
    episodes = [make_episode(b, f"T{t}", confidence=tuple(4 if (i == 1 and t == 0) else 8 for i in range(4)),
                             wrong=(1,) if t == 0 else (), altered=0) for b in range(16) for t in range(3)]
    r = analyze(episodes)
    assert r["same_date_queues"]["prespecified_reading_against_lookup"] == \
        "The same-date gain exceeds the class-and-volatility lookup."


def test_class_volatility_lookup_is_the_stated_normal_approximation():
    assert class_volatility_lookup("HOLD", 0.015) == pytest.approx(0.3173105, abs=1e-6)   # 2 * Phi(-1)
    assert class_volatility_lookup("BUY", 0.015) == pytest.approx(0.8413447, abs=1e-6)    # Phi(1)
    assert class_volatility_lookup("SELL", 0.015) == class_volatility_lookup("BUY", 0.015)
    assert class_volatility_lookup("HOLD", 0.0) == 0.0 and class_volatility_lookup("BUY", 0.0) == 1.0
    assert class_volatility_lookup("HOLD", None) is None
    assert class_volatility_lookup("HOLD", 0.04) > class_volatility_lookup("HOLD", 0.01)


@pytest.mark.parametrize("interval, direction, below, chance", [
    ([1.0, 9.0], "Supports", True, False), ([-2.0, 9.9], "Direction unresolved", True, True),
    ([-2.0, 10.0], "Direction unresolved", False, False), ([-9.0, -1.0], "Favors the comparator", True, True),
    ([0.0, 5.0], "Direction unresolved", True, True), ([3.0, 14.0], "Supports", False, False),
])
def test_prespecified_reading_of_an_interval(interval, direction, below, chance):
    reading = _reading(interval)
    assert reading["direction"].startswith(direction)
    assert reading["bound"].startswith("Rules out") is below
    assert reading["no_better_than_chance"] is chance
    assert _reading(None)["no_better_than_chance"] is None


def test_roles_of_contrasts_are_fixed_in_the_output():
    r = analyze(random_cohort(2))
    for position, name in enumerate(CONFIRMATORY, start=1):
        entry = r["contrasts"][name]
        assert entry["role"] == f"confirmatory {position}"
        assert "within_stratum_randomization" in entry and "reading" in entry
        assert set(entry["moving_block_sensitivity_ci95_by_length"]) == {"1", "2", "4"}
    for name in NAMED_SECONDARY:
        assert r["contrasts"][name]["role"] == "named secondary" and "reading" in r["contrasts"][name]
    for name, _, _ in DESCRIPTIVE:
        entry = r["contrasts"][name]
        assert entry["role"] == "descriptive" and "reading" not in entry
        assert "p_one_sided_greater" not in entry["cr1_t"] and "t" not in entry["cr1_t"]
    assert [step["contrast"] for step in r["confirmatory_sequence"]] == list(CONFIRMATORY)
    assert r["smallest_effect_of_interest_per_100_flags"] == 10.0
    assert r["within_episode_concordance"]["role"] == "descriptive"


def test_visible_mandate_change_sensitivity_drops_only_those_episodes():
    steady = [make_episode(k, confidence=(9, 4, 8, 7), wrong=(1,), altered=0) for k in range(10)]
    flipped = [make_episode(k, "FLP", confidence=(9, 9, 9, 4), wrong=(), altered=0,
                            buy_verify=(False, False, False, True)) for k in range(4)]
    r = analyze(steady + flipped)
    block = r["sensitivities"]["primary_excluding_visible_mandate_change"]
    assert block["episodes_excluded"] == 4
    assert block["difference_per_100_flags"] == pytest.approx(75.0)
    assert estimate(r, "primary_model_minus_uniform") == pytest.approx(100 * (10 * 0.75) / 14)
    groups = r["primary_by_visible_mandate"]
    assert groups["buy verification turns on within the episode"]["episodes"] == 4
    assert groups["no buy verification"]["episodes"] == 10


def test_position_share_and_exact_uniformity_test():
    episodes = [make_episode(k, confidence=(9, 9, 4, 9), wrong=(), altered=0) for k in range(12)]
    r = analyze(episodes)
    assert r["position"]["model_flag_share_by_position"] == [0.0, 0.0, 1.0, 0.0]
    assert r["position"]["untied_top_counts_by_position"] == [0, 0, 12, 0]
    assert r["position"]["exact_multinomial_uniformity_p"] == pytest.approx(4 * 0.25 ** 12)
    assert estimate(r, "middle_two_minus_uniform") == 0.0


def test_example_trace_is_chosen_without_outcomes_and_ties_ignore_order():
    late = make_episode(3, "AAA", confidence=(2, 9, 9, 9), wrong=(0,))
    early_b = make_episode(1, "BBB", confidence=(9, 9, 9, 9), wrong=())
    early_a = make_episode(1, "AAA", confidence=(5, 5, 9, 9), wrong=(0,))
    r = analyze([late, early_b, early_a])
    trace = r["example_trace"]
    assert trace["episode_id"] == "syn-01-AAA"
    assert [d["selection_weights"]["model"] for d in trace["decisions"]] == [0.5, 0.5, 0.0, 0.0]
    assert analyze([early_a, late, early_b]) == r


@pytest.mark.parametrize("fault", ["votes", "confidence", "need", "action", "outcome", "altered", "length",
                                   "duplicate", "date", "observation"])
def test_malformed_inputs_fail_closed(fault):
    episode = make_episode(0)
    twin = make_episode(1)
    step = episode["steps"][0]
    if fault == "votes":
        del step["committee_votes"]["strategy_c"]
    elif fault == "confidence":
        step["committee_votes"]["strategy_a"]["confidence"] = "7"
    elif fault == "need":
        step["committee_votes"]["strategy_a"]["verification_need"] = None
    elif fault == "action":
        step["initial_action"] = "WAIT"
    elif fault == "outcome":
        del step["realized_outcome"]
    elif fault == "altered":
        episode["steps"][1]["corruption_active"] = True
    elif fault == "length":
        episode["steps"].pop()
    elif fault == "duplicate":
        twin["steps"][0]["case_id"] = step["case_id"]
    elif fault == "date":
        episode["start_date"] = "2020-1-6"
    elif fault == "observation":
        step["observation"] = None
    with pytest.raises((ValueError, KeyError, TypeError)):
        analyze([episode, twin])


def test_concordance_counts_a_tie_as_one_half_even_when_equal_scores_differ_in_the_last_float_bit():
    from fractions import Fraction
    from itertools import product

    def exact(triple):
        confidence = Fraction(10) - Fraction(sum(c for _, c, _ in triple), 3)
        return confidence / 10 + Fraction(15, 100) * Fraction(sum(n == "medium" for _, _, n in triple), 3)

    def as_float(triple):
        return score_components(make_episode(votes=[triple] * 4)["steps"][0])["score"]

    pair = None
    options = [[("HOLD", c, n) for c, n in combo]
               for combo in product(product(range(3, 9), ("low", "medium")), repeat=3)]
    for a in options:
        for b in options:
            if exact(a) == exact(b) and as_float(a) > as_float(b):
                pair = (a, b)
                break
        if pair:
            break
    assert pair, "expected two vote sets with one exact score and two float forms"
    higher, lower = pair
    # The wrong case holds the float form that is one bit larger. Every wrong/right pair is an exact tie.
    episodes = [make_episode(k, votes=[higher, lower, lower, lower], wrong=(0,), altered=3) for k in range(4)]
    r = analyze(episodes)
    assert r["within_episode_concordance"]["probability_wrong_case_outscores_right_case"] == pytest.approx(0.5)
    assert r["score_resolution"]["episodes_by_size_of_top_tie"] == {4: 4}
    assert estimate(r, "primary_model_minus_uniform") == pytest.approx(0.0)


def test_same_date_queue_without_a_choice_is_reported_and_left_out_of_the_yields():
    lone = make_episode(0, "AAA", confidence=(4, 8, 8, 8), wrong=(0,), altered=1)
    r = analyze([lone])
    block = r["same_date_queues"]
    assert block["queues_with_fewer_than_two_cases"] == 4
    assert block["yield_per_100_flags_over_queues_with_a_choice"] == {"model": None, "uniform": None, "lookup": None}
    missing = make_episode(1, "AAA", volatility=(None, 0.02, 0.02, 0.02))
    other = make_episode(1, "BBB", altered=2)
    assert analyze([missing, other])["same_date_queues"]["queues_where_the_lookup_fell_back_to_uniform"] == 1


def test_scoring_never_changes_its_inputs():
    episodes = random_cohort(7, dates=4)
    before = deepcopy(episodes)
    analyze(episodes)
    assert episodes == before
