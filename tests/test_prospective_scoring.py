import json
from datetime import date, timedelta

import pytest

from src.benchmark.prospective_scoring import score_reviews


def cohort(dates=1, tickers=("AAA",)):
    episodes, reviews = [], {}
    for index in range(dates):
        for ticker in tickers:
            episode_id = f"{ticker}-{index}"
            steps = []
            for pos, confidence in enumerate((4, 8, 9, 10)):
                case = f"{episode_id}-{pos}"
                steps.append({
                    "case_id": case,
                    "committee_votes": {
                        name: {"confidence": confidence, "verification_need": "low", "decision": "HOLD"}
                        for name in ("momentum", "value", "volatility")
                    },
                    "rule_score": int(pos == 3), "initial_action": "HOLD",
                    "realized_outcome": "BUY" if pos == 0 else "HOLD",
                })
                reviews[case] = {"reviewed_action": "BUY" if pos in (0, 3) else "HOLD", "seconds": pos + 1}
            episodes.append({
                "episode_id": episode_id, "ticker": ticker,
                "start_date": (date(2025, 1, 2) + timedelta(days=20 * index)).isoformat(), "steps": steps,
            })
    return episodes, reviews


def test_observed_human_benefit_harm_and_cost_are_paired():
    episodes, reviews = cohort()
    report = score_reviews(episodes, reviews, review_cost=0.25, seed=1)
    raw = report["observed_all_reviews"]
    assert raw["corrected_errors"] == raw["introduced_errors"] == 1
    assert raw["both_correct"] == 2
    assert raw["review_seconds"] == 10
    assert report["action_counts"] == {
        "initial": {"BUY": 0, "HOLD": 4, "SELL": 0},
        "reviewer": {"BUY": 2, "HOLD": 2, "SELL": 0},
        "realized": {"BUY": 1, "HOLD": 3, "SELL": 0},
    }
    policies = report["policies_per_episode"]
    assert policies["exact_model"]["net_errors_prevented"] == 1
    assert policies["exact_rule"]["net_errors_prevented"] == -1
    assert policies["exact_uniform"]["corrected_errors"] == 0.25
    assert policies["exact_uniform"]["introduced_errors"] == 0.25
    assert policies["exact_uniform"]["review_seconds"] == 2.5
    assert policies["exact_middle_two"]["net_errors_prevented"] == 0
    assert policies["exact_middle_two"]["review_seconds"] == 2.5
    assert policies["optional_model"]["net_benefit"] == 0.75
    assert policies["optional_rule"]["net_benefit"] == -1.25
    assert policies["never_review"]["final_errors"] == 1
    assert all(row["paired_95pct_interval"] is None for row in report["paired_contrasts"])
    assert all(row["reviews"] == 1 for name, row in policies.items() if name.startswith("exact_"))


def test_optional_thresholds_and_exact_average_ties():
    episodes, reviews = cohort()
    for step in episodes[0]["steps"]:
        step["rule_score"] = 0
        for vote in step["committee_votes"].values():
            vote["confidence"] = 9
    policies = score_reviews(episodes, reviews, review_cost=1, seed=3)["policies_per_episode"]
    assert policies["exact_model"] == policies["exact_rule"] == policies["exact_uniform"]
    assert policies["optional_model"] == policies["optional_rule"] == policies["never_review"]
    for vote in episodes[0]["steps"][0]["committee_votes"].values():
        vote["confidence"] = 5
    assert score_reviews(episodes, reviews, review_cost=1, seed=3)["policies_per_episode"]["optional_model"]["reviews"] == 1


def test_grouped_resampling_preserves_tickers_date_pairs_and_reproducibility():
    episodes, reviews = cohort(dates=9, tickers=("AAA", "BBB"))
    for i in range(0, len(episodes), 2):
        # Opposite reviewing effects on these two tickers always cancel within each date.
        step = episodes[i]["steps"][0]
        step["realized_outcome"] = "HOLD"
    report = score_reviews(episodes, reviews, review_cost=0, seed=17, bootstrap_replicates=200)
    assert score_reviews(episodes[::-1], reviews, review_cost=0, seed=17, bootstrap_replicates=200) == report
    assert report["date_block_count"] == 9
    assert set(report["episodes_by_start_date"].values()) == {2}
    contrast = next(row for row in report["paired_contrasts"] if row["policy"] == "optional_model")
    assert contrast["difference_per_episode"] == 0
    assert contrast["paired_95pct_interval"] == [0, 0]
    assert contrast["intervals_by_block_length"]["4"] is None
    json.dumps(report, allow_nan=False)


def test_incomplete_duplicate_or_unmatched_cases_cannot_be_scored():
    episodes, reviews = cohort()
    with pytest.raises(ValueError, match="missing human review"):
        score_reviews(episodes, {}, review_cost=0, seed=1)
    with pytest.raises(ValueError, match="outside this cohort"):
        score_reviews(episodes, {**reviews, "extra": {}}, review_cost=0, seed=1)
    episodes[0]["steps"][1]["case_id"] = episodes[0]["steps"][0]["case_id"]
    with pytest.raises(ValueError, match="Repeated case"):
        score_reviews(episodes, reviews, review_cost=0, seed=1)


@pytest.mark.parametrize("cost", [-1, float("nan"), True])
def test_cost_must_be_in_finite_nonnegative_error_units(cost):
    episodes, reviews = cohort()
    with pytest.raises(ValueError):
        score_reviews(episodes, reviews, review_cost=cost, seed=1)
