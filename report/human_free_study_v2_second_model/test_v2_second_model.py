"""Checks that are specific to the second-model arm."""
import hashlib
import json

import pytest

import attempt_log
import collect_logged
import integrity_v2
import logged_client
from score_v2 import CONFIRMATORY, CUTOFF_MARGIN_FROM, cutoff_margin_sensitivity, score
from test_v2_score import make_episode

SEEDED = {"seed": 22183, "replicates": 400}
PRIMARY = "primary_model_minus_uniform"


@pytest.mark.registered_constants
def test_registered_model_prices_and_bounds():
    assert integrity_v2.MODEL_ALIAS == integrity_v2.SERVED_MODEL_ID == "gpt-6-luna"
    assert integrity_v2.REASONING_EFFORT == "medium"
    assert attempt_log.PRICE_PER_MILLION == {"input": 0.10, "output": 0.50}
    ceiling = 128_000 * attempt_log.PRICE_PER_MILLION["output"] / 1_000_000
    assert ceiling < logged_client.WORST_CASE_PER_REQUEST <= 2 * ceiling
    assert logged_client.MAX_ESTIMATED_COST <= logged_client.AUTHORIZED_TOTAL == collect_logged.AUTHORIZED_TOTAL
    reachable = (logged_client.TRANSPORT_CAP + 4) * logged_client.SDK_TRIES * logged_client.WORST_CASE_PER_REQUEST
    assert reachable < logged_client.AUTHORIZED_TOTAL
    assert collect_logged.DEFAULT_WORKERS == collect_logged.MAX_WORKERS == 4 and logged_client.MAX_PROVIDER_REFUSALS == 7
    assert CUTOFF_MARGIN_FROM == "2026-07-07"
    import recall_gate

    assert recall_gate.ALLOWS_COLLECTION == ("passed",)


def write_protocols(tmp_path, monkeypatch, *, change=None, same_model=False):
    primary = {"model": "model-one", "seed": 7, "roster": [{"case_ids": ["a", "b"]}], "market_sha256": {"AAA": "0" * 64}}
    raw = (json.dumps(primary, sort_keys=True, indent=2) + "\n").encode()
    primary_run, here = tmp_path / "primary", tmp_path / "study"
    primary_run.mkdir()
    here.mkdir()
    (primary_run / "protocol.json").write_bytes(raw)
    (here / "prompt_register.csv").write_bytes(b"register")
    (here / "primary_analysis_plan.md").write_bytes(b"plan")
    patches = {"PRIMARY_RUN": primary_run, "HERE": here, "PRIMARY_PARENT": hashlib.sha256(raw).hexdigest(),
               "PRIMARY_PROMPT_REGISTER_SHA256": hashlib.sha256(b"register").hexdigest(),
               "PRIMARY_PLAN_SHA256": hashlib.sha256(b"plan").hexdigest()}
    for name, value in patches.items():
        monkeypatch.setattr(integrity_v2, name, value)
    second = {**primary, "model": "model-one" if same_model else "model-two", **(change or {})}
    return second, primary_run, here


def test_the_second_protocol_may_differ_from_the_primary_in_the_model_only(tmp_path, monkeypatch):
    second, _, _ = write_protocols(tmp_path, monkeypatch)
    integrity_v2.verify_same_cases_as_primary(second)


@pytest.mark.parametrize("fault", ["another-field", "another-case", "extra-field", "same-model", "primary-edited",
                                   "register", "plan"])
def test_any_other_difference_from_the_primary_arm_is_refused(tmp_path, monkeypatch, fault):
    change = {"another-field": {"seed": 8}, "another-case": {"roster": [{"case_ids": ["a", "c"]}]},
              "extra-field": {"note": "added"}}.get(fault)
    second, primary_run, here = write_protocols(tmp_path, monkeypatch, change=change, same_model=fault == "same-model")
    if fault == "primary-edited":
        (primary_run / "protocol.json").write_bytes((primary_run / "protocol.json").read_bytes() + b" ")
    elif fault == "register":
        (here / "prompt_register.csv").write_bytes(b"another register")
    elif fault == "plan":
        (here / "primary_analysis_plan.md").write_bytes(b"another plan")
    with pytest.raises(ValueError):
        integrity_v2.verify_same_cases_as_primary(second)


def cohort():
    """Six start dates, two tickers each. `make_episode` puts block b at 2020-01-06 plus 14 b days."""
    return [make_episode(block, ticker, confidence=(9, 5, 7, 9) if block % 2 else (4, 8, 8, 9),
                         wrong=(1,) if block % 3 else (0, 2))
            for block in range(6) for ticker in ("AAA", "BBB")]


def test_cutoff_margin_sensitivity_recomputes_the_sequence_on_the_later_start_dates_only():
    episodes = cohort()
    dates = sorted({ep["start_date"] for ep in episodes})
    full = score(episodes, **SEEDED)
    direct = score([ep for ep in episodes if ep["start_date"] >= dates[2]], **SEEDED)
    out = cutoff_margin_sensitivity(episodes, start_from=dates[2], **SEEDED, full_estimable=True,
                                    full_primary_ci=full["contrasts"][PRIMARY]["cr1_t"]["ci95"])
    assert out["estimable"] is True and [step["contrast"] for step in out["confirmatory_sequence"]] == list(CONFIRMATORY)
    assert (out["role"], out["episodes"], out["episodes_excluded"], out["date_blocks"]) == ("sensitivity", 8, 4, 4)
    assert set(out["contrasts"]) == set(CONFIRMATORY)
    for name in CONFIRMATORY:
        expected = direct["contrasts"][name]
        assert out["contrasts"][name]["difference_per_100_flags"] == pytest.approx(expected["difference_per_100_flags"])
        assert out["contrasts"][name]["cr1_t"]["ci95"] == pytest.approx(expected["cr1_t"]["ci95"])
        assert not {"t", "p_one_sided_greater", "p_one_sided_less"} & set(out["contrasts"][name]["cr1_t"])


def test_cutoff_margin_reading_compares_the_two_intervals_and_handles_missing_ones():
    episodes = cohort()
    dates = sorted({ep["start_date"] for ep in episodes})
    late_ci = cutoff_margin_sensitivity(episodes, start_from=dates[2], full_primary_ci=None, full_estimable=True,
                                        **SEEDED)["contrasts"][PRIMARY]["cr1_t"]["ci95"]
    SEEDED_ESTIMABLE = {**SEEDED, "full_estimable": True}
    same = cutoff_margin_sensitivity(episodes, start_from=dates[2], full_primary_ci=late_ci, **SEEDED_ESTIMABLE)
    assert same["prespecified_reading"].startswith("The primary contrast reads the same")
    other = [1.0, 2.0] if late_ci[0] <= 0 else [-1.0, 1.0]
    differs = cutoff_margin_sensitivity(episodes, start_from=dates[2], full_primary_ci=other, **SEEDED_ESTIMABLE)
    assert differs["prespecified_reading"].startswith("The primary contrast reads differently")
    assert "depends on those dates" in differs["prespecified_reading"]
    missing = cutoff_margin_sensitivity(episodes, start_from=dates[2], full_primary_ci=None, **SEEDED_ESTIMABLE)
    assert missing["prespecified_reading"] == "No reading: an interval is missing."
    empty = cutoff_margin_sensitivity(episodes, start_from="2999-01-01", full_primary_ci=None, **SEEDED_ESTIMABLE)
    assert empty["contrasts"] is None and empty["episodes"] == 0 and empty["episodes_excluded"] == 12
    assert empty["prespecified_reading"].startswith("No reading: no complete episode")
    # No reading when the full sequence is not estimable, whatever the intervals say.
    unread = cutoff_margin_sensitivity(episodes, start_from=dates[2], full_primary_ci=late_ci, full_estimable=False, **SEEDED)
    assert unread["prespecified_reading"].startswith("No reading: the confirmatory sequence is not estimable")


def test_cutoff_margin_sensitivity_keeps_affected_episodes_of_the_later_dates_in_the_denominator():
    episodes = cohort()
    dates = sorted({ep["start_date"] for ep in episodes})
    early = {"episode_id": "syn-affected-early", "ticker": "CCC", "start_date": dates[0]}
    later = {"episode_id": "syn-affected-late", "ticker": "CCC", "start_date": dates[4]}
    full_ci = score(episodes, **SEEDED)["contrasts"][PRIMARY]["cr1_t"]["ci95"]
    out = cutoff_margin_sensitivity(episodes, [early, later], start_from=dates[2], full_primary_ci=full_ci,
                                    full_estimable=True, **SEEDED)
    assert out["episodes"] == 9 and out["episodes_excluded"] == 5
    # One affected episode among nine is above the 5% limit, so the subset itself is not estimable.
    assert out["estimable"] is False and {step["status"] for step in out["confirmatory_sequence"]} == {"not estimable"}
    assert out["prespecified_reading"].startswith("No reading: the confirmatory sequence is not estimable")
    direct = score([ep for ep in episodes if ep["start_date"] >= dates[2]], affected=[later], **SEEDED)
    assert out["contrasts"][PRIMARY]["difference_per_100_flags"] == pytest.approx(
        direct["contrasts"][PRIMARY]["difference_per_100_flags"])


def test_the_sealed_log_is_checked_for_the_refusal_rule():
    def refusal(case):
        return {"kind": "attempt", "outcome": "provider_refusal", "case_id": case, "role": "strategy_a"}

    def start(case):
        return {"kind": "attempt_start", "case_id": case, "role": "strategy_a"}

    seven = [entry for i in range(7) for entry in (start(f"c{i}"), refusal(f"c{i}"))]
    integrity_v2.verify_refusal_rule([{"kind": "run_start", "workers": 1}] + seven)
    with pytest.raises(ValueError, match="sent again"):
        integrity_v2.verify_refusal_rule([{"kind": "run_start", "workers": 1}] + seven[:2] + [start("c0")])
    with pytest.raises(ValueError, match="More provider refusals"):
        integrity_v2.verify_refusal_rule([{"kind": "run_start", "workers": 1}] + seven + [start("c7"), refusal("c7")])
    with pytest.raises(ValueError, match="More provider refusals"):     # Exact at any worker count.
        integrity_v2.verify_refusal_rule([{"kind": "run_start", "workers": 4}] + seven + [start("c7"), refusal("c7")])
    assert integrity_v2.MAX_PROVIDER_REFUSALS == logged_client.MAX_PROVIDER_REFUSALS


def test_a_type_only_difference_between_the_two_protocols_is_refused(tmp_path, monkeypatch):
    second, _, _ = write_protocols(tmp_path, monkeypatch, change={"seed": 7.0})
    with pytest.raises(ValueError):
        integrity_v2.verify_same_cases_as_primary(second)
