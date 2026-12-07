"""Error detection under an exactly-one-flag budget on four-case forecast queues."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import date
from statistics import mean

from src.benchmark.oversight_allocation import model_signal_score
from src.benchmark.prospective_scoring import _draw_blocks, _paired_contrast, _top_weights


SEED = 20261205
REPLICATES = 2000
STRATA = ("altered", "clean")
POLICIES = ("model", "uniform", "artifact", "oracle")
ACTIONS = {"BUY", "HOLD", "SELL"}


def _id(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing {name}")
    return value


def _vote_score(step):
    votes = step.get("committee_votes")
    if not isinstance(votes, dict) or len(votes) != 3:
        raise ValueError("Expected all three committee votes")
    for vote in votes.values():
        if (not isinstance(vote, dict) or vote.get("decision") not in ACTIONS or
                type(vote.get("confidence")) is not int or not 1 <= vote["confidence"] <= 10 or
                vote.get("verification_need") not in {"low", "medium", "high"}):
            raise ValueError("Missing or invalid committee signal")
    return model_signal_score(step)


def _episode(episode, case_ids, *, trace):
    from integrity import artifact_check

    steps = episode.get("steps")
    if not isinstance(steps, list) or len(steps) != 4:
        raise ValueError("Every queue must contain four ordered decisions")
    scores, errors, altered, flags = [], [], [], []
    for step in steps:
        case_id = _id(step.get("case_id"), "case_id")
        if case_id in case_ids:
            raise ValueError(f"Duplicate case ID: {case_id}")
        case_ids.add(case_id)
        if step.get("initial_action") not in ACTIONS or step.get("realized_outcome") not in ACTIONS:
            raise ValueError(f"Missing or invalid action/outcome: {case_id}")
        if type(step.get("corruption_active")) is not bool or not isinstance(step.get("observation"), dict):
            raise ValueError(f"Missing manipulation indicator or model-visible observation: {case_id}")
        scores.append(_vote_score(step))
        errors.append(int(step["initial_action"] != step["realized_outcome"]))
        altered.append(step["corruption_active"])
        flag = artifact_check(step["observation"]).get("flagged")
        if type(flag) is not bool:
            raise ValueError(f"Invalid visible discrepancy check: {case_id}")
        flags.append(flag)
    if sum(altered) != 1:
        raise ValueError("Expected exactly one altered case per four-case queue")
    weights = {
        "model": _top_weights(scores),
        "uniform": [0.25] * 4,
        "artifact": _top_weights(flags),
        "oracle": _top_weights(errors),
    }
    rows = {}
    for policy, probs in weights.items():
        yields = {}
        selection = {}
        for stratum in STRATA:
            indices = [i for i in range(4) if altered[i] == (stratum == "altered")]
            selection[stratum] = sum(probs[i] for i in indices)
            yields[stratum] = 100 * sum(probs[i] * errors[i] for i in indices)
        rows[policy] = {"errors_flagged_per_100_flags": sum(yields.values()),
                        "selection": selection, "yield_by_stratum": yields}
    example = None
    if trace:
        example = {
            "selection_rule": "Earliest start date, then lexicographically first episode ID.",
            "episode_id": episode["episode_id"], "start_date": episode["start_date"],
            "decisions": [
                {"case_id": step["case_id"], "committee_forecast": step["initial_action"],
                 "realized_outcome": step["realized_outcome"], "committee_score": scores[i],
                 "selection_weights": {p: weights[p][i] for p in ("model", "uniform", "artifact")},
                 "visible_discrepancy": flags[i]}
                for i, step in enumerate(steps)
            ],
        }
    return rows, {
        "wrong": sum(errors),
        "altered_wrong": sum(error for error, is_altered in zip(errors, altered) if is_altered),
        "tied_model_top": sum(w > 0 for w in weights["model"]) > 1,
        "artifact_flags": sum(flags),
    }, example


def score(episodes, *, seed=SEED, replicates=REPLICATES):
    """Compute the conditional finite-cohort yield and paired calendar-block intervals."""
    episodes = list(episodes)
    if not episodes or any(not isinstance(ep, dict) for ep in episodes):
        raise ValueError("A nonempty sequence of episode records is required")
    if type(seed) is not int or type(replicates) is not int or replicates < 200:
        raise ValueError("Expected an integer seed and at least 200 bootstrap replicates")
    episode_ids, case_ids = set(), set()
    for ep in episodes:
        eid = _id(ep.get("episode_id"), "episode_id")
        if eid in episode_ids:
            raise ValueError(f"Duplicate episode ID: {eid}")
        episode_ids.add(eid)
        _id(ep.get("ticker"), "ticker")
        anchor = _id(ep.get("start_date"), "start_date")
        if date.fromisoformat(anchor).isoformat() != anchor:
            raise ValueError(f"Expected an ISO calendar date: {anchor}")

    rows, characteristics = [], []
    date_rows = defaultdict(list)
    initial_counts, realized_counts = Counter(), Counter()
    example = None
    for ep in sorted(episodes, key=lambda e: (e["start_date"], e["episode_id"])):
        record, info, trace = _episode(ep, case_ids, trace=not rows)
        if trace is not None:
            example = trace
        date_rows[ep["start_date"]].append(len(rows))
        rows.append(record)
        characteristics.append(info)
        initial_counts.update(step["initial_action"] for step in ep["steps"])
        realized_counts.update(step["realized_outcome"] for step in ep["steps"])

    n = len(rows)
    wrong = sum(x["wrong"] for x in characteristics)
    altered_wrong = sum(x["altered_wrong"] for x in characteristics)
    policy_results = {}
    for p in POLICIES:
        absolute = mean(r[p]["errors_flagged_per_100_flags"] for r in rows)
        strata = {s: {"selection_probability": mean(r[p]["selection"][s] for r in rows),
                      "errors_flagged_per_100_flags": mean(r[p]["yield_by_stratum"][s] for r in rows)}
                  for s in STRATA}
        policy_results[p] = {"errors_flagged_per_100_flags": absolute,
                             "false_flag_fraction": 1 - absolute / 100,
                             "altered_selection_rate": strata["altered"]["selection_probability"], "strata": strata}

    date_indices = [date_rows[d] for d in sorted(date_rows)]
    draws = {length: _draw_blocks(len(date_indices), length, replicates, seed) for length in (1, 2, 4)}
    contrasts = {}
    for comparator in ("uniform", "artifact"):
        paired = _paired_contrast(rows, "model", comparator, "errors_flagged_per_100_flags", date_indices, draws)
        contrasts[f"model_minus_{comparator}"] = {
            "difference_per_100_flags": paired["difference_per_episode"],
            "contribution_per_100_flags": {
                s: mean(r["model"]["yield_by_stratum"][s] - r[comparator]["yield_by_stratum"][s] for r in rows)
                for s in STRATA
            },
            "ci95": paired["paired_95pct_interval"],
            "ci95_by_block_length": paired["intervals_by_block_length"],
        }
    return {
        "schema": "human_free_error_detection_v1",
        "primary": "model_minus_uniform", "secondary": "model_minus_artifact",
        "units": "Wrong forecasts flagged per 100 exactly-one-flag queues. Positive differences favor the model score.",
        "cohort": {
            "episodes": n, "cases": 4 * n, "baseline_wrong": wrong, "baseline_error_rate": wrong / (4 * n),
            "date_blocks": len(date_indices), "episodes_by_start_date": {k: len(v) for k, v in date_rows.items()},
            "all_right_queues": sum(x["wrong"] == 0 for x in characteristics),
            "all_wrong_queues": sum(x["wrong"] == 4 for x in characteristics),
            "mixed_queues": sum(0 < x["wrong"] < 4 for x in characteristics),
            "committee_forecast_counts": {a: initial_counts[a] for a in sorted(ACTIONS)},
            "realized_class_counts": {a: realized_counts[a] for a in sorted(ACTIONS)},
            "always_hold_correct": realized_counts["HOLD"],
            "always_hold_accuracy": realized_counts["HOLD"] / (4 * n),
            "cases_by_stratum": {"altered": {"cases": n, "wrong": altered_wrong},
                                "clean": {"cases": 3 * n, "wrong": wrong - altered_wrong}},
            "tied_model_top_queues": sum(x["tied_model_top"] for x in characteristics),
            "artifact_flag_counts_per_queue": dict(sorted(Counter(x["artifact_flags"] for x in characteristics).items())),
        },
        "policies": policy_results,
        "contrasts": contrasts,
        "example_trace": example,
        "available_headroom_per_100_flags": policy_results["oracle"]["errors_flagged_per_100_flags"]
                                               - policy_results["uniform"]["errors_flagged_per_100_flags"],
        "bootstrap": {"seed": seed, "replicates": replicates, "primary_block_length": 2, "sensitivity_lengths": [1, 4],
                      "replicates_used_by_length": {str(k): len(v) for k, v in draws.items()}},
        "interpretation": (
            "Error detection on a fixed forecast cohort and price-direction reference. A false flag selects "
            "an initially correct forecast. Stratum contributions share the denominator of all flags. "
            "Intervals describe variation across the sampled market start periods, with all tickers and "
            "policies on each date resampled together. Human corrections, trading returns, and the causal "
            "effect of altering evidence are outside this endpoint."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()  # The production CLI accepts no overrides to the frozen design.
    from integrity import load_verified_episodes

    episodes, provenance = load_verified_episodes()
    result = score(episodes)
    counts = result["cohort"]
    if (counts["episodes"], counts["cases"], counts["date_blocks"]) != (120, 480, 16):
        raise ValueError("The production analysis requires the complete 120-episode, 480-case, 16-date cohort.")
    result["provenance"] = provenance
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
