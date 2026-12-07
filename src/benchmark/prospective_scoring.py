"""Score frozen four-case review queues with observed reviewer decisions."""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from datetime import date
from statistics import mean

from .oversight_allocation import model_signal_score


ACTIONS = {"BUY", "HOLD", "SELL"}
MODEL_SPEND_THRESHOLD = 0.5
MIN_DATE_BLOCKS = 8
PRIMARY_BLOCK_LENGTH = 2


def _number(value, field, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{field} is outside the permitted range")
    return float(value)


def _identifier(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {field}")
    return value


def _top_weights(scores):
    """Integrate uniform tie breaking exactly, including an all-zero ranking."""
    best = max(scores)
    top = [math.isclose(score, best, abs_tol=1e-12, rel_tol=0) for score in scores]
    return [int(selected) / sum(top) for selected in top]


def _score_episode(episode, reviews, seen_cases, review_cost):
    steps = episode["steps"]
    if len(steps) != 4:
        raise ValueError("Each episode must contain four ordered steps")
    model, rule, before, after, seconds = [], [], [], [], []
    for step in steps:
        case_id = _identifier(step["case_id"], "case_id")
        if case_id in seen_cases or case_id not in reviews:
            raise ValueError(f"Repeated case or missing human review: {case_id}")
        seen_cases.add(case_id)
        review = reviews[case_id]
        initial, final, outcome = step["initial_action"], review["reviewed_action"], step["realized_outcome"]
        if any(action not in ACTIONS for action in (initial, final, outcome)):
            raise ValueError(f"Invalid action or reference outcome for {case_id}")
        votes = step["committee_votes"]
        if not votes or not all(
            type(v["confidence"]) is int and 1 <= v["confidence"] <= 10
            and v["verification_need"] in {"low", "medium", "high"} and v["decision"] in ACTIONS
            for v in votes.values()
        ):
            raise ValueError(f"Invalid committee signals for {case_id}")
        model.append(model_signal_score(step))
        rule.append(_number(step["rule_score"], "rule_score"))
        before.append(int(initial != outcome))
        after.append(int(final != outcome))
        seconds.append(_number(review["seconds"], "seconds", positive=True))

    model_weights = _top_weights(model)
    rule_weights = _top_weights(rule)
    skip = [0.0] * 4
    weights = {
        "exact_model": model_weights,
        "exact_rule": rule_weights,
        "exact_uniform": [0.25] * 4,
        "exact_middle_two": [0.0, 0.5, 0.5, 0.0],
        "optional_model": model_weights if max(model) >= MODEL_SPEND_THRESHOLD else skip,
        "optional_rule": rule_weights if max(rule) > 0 else skip,
        "never_review": skip,
    }
    corrected = [int(a == 1 and b == 0) for a, b in zip(before, after)]
    introduced = [int(a == 0 and b == 1) for a, b in zip(before, after)]
    rows = {}
    for policy, selection in weights.items():
        corrections = sum(w * x for w, x in zip(selection, corrected))
        harms = sum(w * x for w, x in zip(selection, introduced))
        spends = sum(selection)
        rows[policy] = {
            "reviews": spends,
            "review_seconds": sum(w * x for w, x in zip(selection, seconds)),
            "corrected_errors": corrections,
            "introduced_errors": harms,
            "final_errors": sum(before) - corrections + harms,
            "net_errors_prevented": corrections - harms,
            "review_cost": spends * review_cost,
            "net_benefit": corrections - harms - spends * review_cost,
        }
    return rows, {
        "initial_errors": sum(before),
        "reviewer_errors": sum(after),
        "corrected_errors": sum(corrected),
        "introduced_errors": sum(introduced),
        "both_correct": sum(a == b == 0 for a, b in zip(before, after)),
        "both_wrong": sum(a == b == 1 for a, b in zip(before, after)),
        "review_seconds": sum(seconds),
    }


def _draw_blocks(count, length, replicates, seed):
    """Draw circular blocks of successive market starts; truncate to original size."""
    if count < max(MIN_DATE_BLOCKS, 4 * length):
        return []
    rng = random.Random(seed)
    draws = []
    for _ in range(replicates):
        indices = []
        while len(indices) < count:
            first = rng.randrange(count)
            indices.extend((first + offset) % count for offset in range(length))
        draws.append(indices[:count])
    return draws


def _paired_contrast(rows, policy, comparator, endpoint, block_indices, draws_by_length):
    differences = [row[policy][endpoint] - row[comparator][endpoint] for row in rows]
    totals = [sum(differences[i] for i in group) for group in block_indices]
    sizes = [len(group) for group in block_indices]
    intervals = {}
    for length, draws in draws_by_length.items():
        estimates = sorted(
            sum(totals[j] for j in draw) / sum(sizes[j] for j in draw) for draw in draws
        )
        intervals[str(length)] = (
            [estimates[round((len(estimates) - 1) * q)] for q in (0.025, 0.975)] if estimates else None
        )
    return {"policy": policy, "comparator": comparator, "endpoint": endpoint,
            "difference_per_episode": mean(differences), "paired_95pct_interval": intervals[str(PRIMARY_BLOCK_LENGTH)],
            "intervals_by_block_length": intervals}


def score_reviews(episodes, reviews, *, review_cost: float, seed: int, bootstrap_replicates: int = 2000):
    """Compute episode-weighted contrasts. Cost is error-equivalents per completed review."""
    review_cost = _number(review_cost, "review_cost")
    if isinstance(bootstrap_replicates, bool) or not isinstance(bootstrap_replicates, int) or bootstrap_replicates < 200:
        raise ValueError("bootstrap_replicates must be an integer of at least 200")
    if not episodes:
        raise ValueError("At least one fully reviewed four-case episode is required")
    seen_episodes, seen_cases, tickers = set(), set(), set()
    date_indices = defaultdict(list)
    rows, raw = [], []
    for episode in sorted(episodes, key=lambda e: (e["start_date"], e["episode_id"])):
        identifier = _identifier(episode["episode_id"], "episode_id")
        if identifier in seen_episodes:
            raise ValueError(f"Repeated episode: {identifier}")
        seen_episodes.add(identifier)
        tickers.add(_identifier(episode["ticker"], "ticker"))
        anchor = date.fromisoformat(episode["start_date"])
        date_indices[anchor].append(len(rows))
        policy_rows, measurements = _score_episode(episode, reviews, seen_cases, review_cost)
        rows.append(policy_rows)
        raw.append(measurements)
    if set(reviews) != seen_cases:
        raise ValueError("Review records include cases outside this cohort")

    anchors = sorted(date_indices)
    block_indices = [date_indices[anchor] for anchor in anchors]
    draws = {length: _draw_blocks(len(anchors), length, bootstrap_replicates, seed) for length in (1, 2, 4)}
    comparisons = []
    for policy in ("exact_model", "exact_rule"):
        for comparator in ("exact_uniform", "exact_middle_two"):
            comparisons.append(_paired_contrast(rows, policy, comparator, "net_errors_prevented", block_indices, draws))
    for policy in ("optional_model", "optional_rule"):
        comparisons.append(_paired_contrast(rows, policy, "never_review", "net_benefit", block_indices, draws))
    all_steps = [step for episode in episodes for step in episode["steps"]]
    action_counts = {
        "initial": Counter(step["initial_action"] for step in all_steps),
        "reviewer": Counter(reviews[step["case_id"]]["reviewed_action"] for step in all_steps),
        "realized": Counter(step["realized_outcome"] for step in all_steps),
    }
    return {
        "schema": "smu_prospective_review_v1",
        "estimand": "Paired mean per frozen four-case episode; positive contrasts favor the named policy.",
        "episodes": len(rows), "cases": len(seen_cases), "tickers": len(tickers),
        "start_dates": len(anchors), "date_block_count": len(anchors),
        "episodes_by_start_date": {d.isoformat(): len(date_indices[d]) for d in anchors},
        "settings": {
            "review_cost_error_units": review_cost, "model_threshold_inclusive": MODEL_SPEND_THRESHOLD,
            "rule_threshold_exclusive": 0, "seed": seed, "bootstrap_replicates_requested": bootstrap_replicates,
            "bootstrap_replicates_used": len(draws[PRIMARY_BLOCK_LENGTH]),
            "primary_block_length": PRIMARY_BLOCK_LENGTH,
            "minimum_dates_by_block_length": {str(n): max(MIN_DATE_BLOCKS, 4 * n) for n in draws},
            "tie_policy": "Exact average across tied maxima (absolute score tolerance 1e-12).",
        },
        "observed_all_reviews": {key: sum(v[key] for v in raw) for key in raw[0]},
        "action_counts": {
            source: {action: counts[action] for action in sorted(ACTIONS)} for source, counts in action_counts.items()
        },
        "policies_per_episode": {
            policy: {key: mean(row[policy][key] for row in rows) for key in rows[0][policy]}
            for policy in rows[0]
        },
        "paired_contrasts": comparisons,
        "uncertainty": (
            "Circular moving-block percentile bootstrap over ordered nonoverlapping market start windows. "
            "All tickers, episodes, and policy comparisons on each start date stay paired. Length two is "
            "primary; lengths one and four check sensitivity to serial dependence. Each interval requires "
            "at least eight dates and four times its block length. Intervals are marginal, conditional "
            "on the sampled reviewers and tickers. Sparse dates or shared market regimes limit inference."
        ),
        "scope": "Observed reviews on fixed cases support batch allocation comparisons; online policy effects require fresh trajectories.",
    }
