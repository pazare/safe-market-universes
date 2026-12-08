"""The recall gate, offline: its requests, its test, its stop rules and its sealed result."""
import json

import httpx
import pandas as pd
import pytest

import recall_gate
from attempt_log import AttemptLog
from logged_client import LoggedClient, ProviderUnavailable, RefusalLimitReached, build_openai_client
from recall_gate import (
    ROLE, RecallAnswer, advance_gate, evaluate, gate_folder, gate_register, gate_requests, register_bytes, run_gate,
    seal_gate, verify_recall_gate,
)
from src.benchmark import prospective as study
from test_v2_logged_client import ALIAS, REFUSAL_TEXT, SNAPSHOT, body

DAILY = {"AAA": 1.0, "BBB": 1.01, "CCC": 0.99}     # Flat, plus 1% a session, minus 1% a session.
EXPECTED = {"AAA": "HOLD", "BBB": "BUY", "CCC": "SELL"}


def cohort(start_dates=5, sessions=40):
    days = pd.bdate_range("2026-06-01", periods=sessions)
    histories = {ticker: pd.DataFrame({"Close": [100.0 * rate ** i for i in range(sessions)]}, index=days)
                 for ticker, rate in DAILY.items()}
    roster = [{"spec": {"start_date": days[5 * k].strftime("%Y-%m-%d"), "start_index": 5 * k, "evaluation_window": 4}}
              for k in range(start_dates) for _ in range(2)]
    return {"roster": roster}, histories


def gate_client(tmp_path, answer, *, name="attempts.jsonl", **options):
    """`answer(row, number)` returns a class, or 'refuse', 'drop' or 'invalid' for that HTTP request."""
    protocol, histories = cohort()
    rows = gate_requests(protocol, histories)
    by_user = {row["user"]: row for row in rows}
    requests = []

    def handler(request):
        requests.append(request)
        row = by_user[json.loads(request.content)["input"][1]["content"]]
        action = answer(row, len(requests))
        headers = {"x-request-id": f"req_{len(requests)}", "openai-project": "proj_study"}
        if action == "refuse":
            return httpx.Response(400, headers=headers, json={"error": {
                "message": REFUSAL_TEXT, "type": "invalid_request_error", "param": None, "code": "invalid_prompt"}})
        if action == "drop":
            raise httpx.ConnectError("connection dropped", request=request)
        if action == "other-model":
            return httpx.Response(200, headers=headers, json=body(
                json.dumps({"outcome_class": "HOLD"}), model="another-model", number=len(requests)))
        text = json.dumps({"outcome_class": "MAYBE" if action == "invalid" else action})
        return httpx.Response(200, json=body(text, number=len(requests)), headers=headers)

    log = AttemptLog(tmp_path / name)
    client = LoggedClient(log, gate_register(rows), model_alias=ALIAS, pinned_snapshot=SNAPSHOT, schema=RecallAnswer,
                          reasoning_effort="none", max_provider_refusals=1, **options)
    client.inner = build_openai_client("sk-test-not-a-real-key", client, timeout=5.0,
                                       transport=httpx.MockTransport(handler))
    return rows, client, log, requests


def quiet(seconds):
    return None


def test_gate_requests_cover_every_ticker_on_the_four_earliest_start_dates_in_fixed_order():
    protocol, histories = cohort()
    rows = gate_requests(protocol, histories)
    dates = sorted({entry["spec"]["start_date"] for entry in protocol["roster"]})
    assert [(row["date"], row["ticker"]) for row in rows] == [(day, t) for day in dates[:4] for t in sorted(DAILY)]
    assert all(row["realized"] == EXPECTED[row["ticker"]] for row in rows)
    for row in rows:
        assert row["ticker"] in row["user"] and row["date"] in row["user"] and row["realized"] not in row["system"]
        assert "100" not in row["user"] and row["case_id"] == f"recall:{row['ticker']}:{row['date']}"
    assert len(gate_register(rows)) == 12 and len(register_bytes(rows).split(b"\r\n")) == 14
    assert rows[0]["ticker"].encode() not in register_bytes(rows)


def test_a_move_of_exactly_three_percent_is_hold_as_in_the_pinned_rule():
    protocol, histories = cohort()
    histories["AAA"].iloc[4, 0] = 103.0
    histories["AAA"].iloc[9, 0] = 96.99
    rows = [row for row in gate_requests(protocol, histories) if row["ticker"] == "AAA"]
    assert [row["realized"] for row in rows[:2]] == ["HOLD", "SELL"]


@pytest.mark.parametrize("fault", ["few-dates", "wrong-date", "no-window", "two-positions", "other-window"])
def test_gate_requests_fail_closed(fault):
    protocol, histories = cohort(start_dates=3 if fault == "few-dates" else 5)
    if fault == "wrong-date":
        protocol["roster"][0]["spec"]["start_index"] = protocol["roster"][1]["spec"]["start_index"] = 1
    elif fault == "no-window":
        histories = {ticker: frame.iloc[:18] for ticker, frame in histories.items()}
    elif fault == "two-positions":
        protocol["roster"][0]["spec"]["start_index"] = 1
    elif fault == "other-window":
        protocol["roster"][-1]["spec"]["evaluation_window"] = 5
    with pytest.raises(ValueError):
        gate_requests(protocol, histories)


def test_perfect_recall_is_rejected_and_guessing_the_commonest_class_passes(tmp_path):
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: row["realized"])
    run_gate(rows, client, pause=quiet)
    state = evaluate(rows, log.entries)
    assert (state["status"], state["correct"], state["rejects_null"]) == ("rejected", 12, True)
    assert state["null_accuracy"] == pytest.approx(1 / 3) and state["p_one_sided"] == pytest.approx((1 / 3) ** 12)
    assert len(requests) == 12 and state["answered"] == 12

    rows, client, log, _ = gate_client(tmp_path, lambda row, n: "HOLD", name="guess.jsonl")
    run_gate(rows, client, pause=quiet)
    state = evaluate(rows, log.entries)
    assert (state["status"], state["correct"], state["rejects_null"]) == ("passed", 4, False)
    assert state["p_one_sided"] > 0.5 and state["answer_class_counts"] == {"HOLD": 12}


def test_the_gate_stops_at_the_first_provider_refusal_and_is_recorded_as_refused(tmp_path):
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "refuse" if n == 3 else "HOLD")
    with pytest.raises(RefusalLimitReached):
        run_gate(rows, client, pause=quiet)
    assert len(requests) == 3
    reopened = AttemptLog(tmp_path / "attempts.jsonl")
    state = evaluate(rows, reopened.entries)
    assert (state["status"], state["answered"], state["provider_refusals"], state["rejects_null"]) == ("refused", 2, 1, False)
    assert state["realized_class_counts_among_answered"] == {"BUY": 1, "HOLD": 1} and state["correct"] == 1
    # Nothing more is asked after a refusal, and no client is built.
    assert advance_gate(rows, reopened, lambda: pytest.fail("no client is built"))[0]["status"] == "refused"


def test_a_refusal_cannot_hide_answers_that_show_recall(tmp_path):
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "refuse" if n == 12 else row["realized"])
    state, note = advance_gate(rows, log, lambda: client, pause=quiet)
    assert note is None and len(requests) == 12
    assert (state["status"], state["answered"], state["correct"], state["rejects_null"]) == ("rejected", 11, 11, True)
    assert state["null_accuracy"] == pytest.approx(4 / 11) and state["p_one_sided"] == pytest.approx((4 / 11) ** 11)


def test_a_refusal_on_the_first_request_leaves_nothing_to_test(tmp_path):
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "refuse")
    state, note = advance_gate(rows, log, lambda: client, pause=quiet)
    assert (state["status"], state["answered"], state["rejects_null"], len(requests)) == ("refused", 0, None, 1)


def test_an_interrupted_gate_resumes_without_asking_again(tmp_path):
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "drop" if n > 5 else "HOLD",
                                              max_consecutive_transport=1)
    with pytest.raises(ProviderUnavailable):
        run_gate(rows, client, pause=quiet)
    assert evaluate(rows, log.entries)["status"] == "incomplete" and evaluate(rows, log.entries)["answered"] == 5
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "HOLD")
    run_gate(rows, client, pause=quiet)
    assert len(requests) == 7 and evaluate(rows, log.entries)["status"] == "passed"


def test_a_request_that_never_gets_a_valid_answer_leaves_the_gate_incomplete(tmp_path):
    first = "recall:AAA:2026-06-01"
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "invalid" if row["case_id"] == first else "HOLD")
    run_gate(rows, client, pause=quiet)
    state = evaluate(rows, log.entries)
    assert (state["status"], state["answered"]) == ("incomplete", 0) and len(requests) == 5



def sealed(tmp_path, monkeypatch, answer, started_under=None):
    protocol, histories = cohort()
    monkeypatch.setattr(recall_gate, "_histories", lambda run, protocol: histories)
    run = tmp_path / "run"
    rows, client, log, _ = gate_client(gate_folder(run), answer)
    if started_under:
        log.append("run_start", purpose="recall gate", manifest_sha256=started_under)
    run_gate(rows, client, pause=quiet)
    return run, protocol, rows, log, seal_gate(run, log, evaluate(rows, log.entries), "f" * 64)


def test_a_sealed_gate_that_passed_allows_collection_and_is_recomputed_from_its_log(tmp_path, monkeypatch):
    run, protocol, rows, log, result = sealed(tmp_path, monkeypatch, lambda row, n: "HOLD")
    assert result["status"] == "passed" and result["attempts"]["valid_votes"] == 12
    allowed = verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT)
    assert allowed["status"] == "passed" and len(allowed["result_sha256"]) == 64
    with pytest.raises(RuntimeError, match="sealed"):
        log.append("attempt", note="nothing is added after the seal")
    with pytest.raises(ValueError, match="does not match its log"):
        verify_recall_gate(run, protocol, "e" * 64, served_model_id=SNAPSHOT)
    with pytest.raises(ValueError, match="another model"):
        verify_recall_gate(run, protocol, "f" * 64, served_model_id="another-model")
    assert verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT, reasoning_effort="none")["status"] == "passed"
    with pytest.raises(ValueError, match="another reasoning effort"):
        verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT, reasoning_effort="medium")
    assert seal_gate(run, AttemptLog(gate_folder(run) / "attempts.jsonl"), evaluate(rows, log.entries), "f" * 64) == result
    # A result edited to say something else, with a matching digest file, is still caught by the log.
    edited = study._json({**result, "status": "passed", "correct": 1})
    (gate_folder(run) / "result.json").write_bytes(edited)
    (gate_folder(run) / "result.sha256").write_text(study._digest(edited) + "\n")
    with pytest.raises(ValueError, match="does not match its log"):
        verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT)


def test_a_gate_that_rejected_or_was_never_run_does_not_allow_collection(tmp_path, monkeypatch):
    run, protocol, rows, log, result = sealed(tmp_path, monkeypatch, lambda row, n: row["realized"])
    assert result["status"] == "rejected"
    with pytest.raises(ValueError, match="does not allow collection: rejected"):
        verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT)
    with pytest.raises(ValueError, match="has not been run"):
        verify_recall_gate(tmp_path / "elsewhere", protocol, "f" * 64, served_model_id=SNAPSHOT)


def test_answers_collected_under_another_manifest_do_not_carry_over(tmp_path, monkeypatch):
    run, protocol, rows, log, result = sealed(tmp_path, monkeypatch, lambda row, n: "HOLD", started_under="e" * 64)
    with pytest.raises(ValueError, match="another manifest"):
        verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT)


def test_a_limit_that_is_never_cleared_seals_the_gate_as_incomplete_and_blocks_collection(tmp_path, monkeypatch):
    protocol, histories = cohort()
    monkeypatch.setattr(recall_gate, "_histories", lambda run, protocol: histories)
    run = tmp_path / "run"
    rows, client, log, requests = gate_client(gate_folder(run), lambda row, n: "HOLD", max_total_attempts=2)
    state, note = advance_gate(rows, log, lambda: client, pause=quiet)
    assert note is None and (state["status"], state["answered"], len(requests)) == ("incomplete", 2, 2)
    seal_gate(run, log, state, "f" * 64)
    with pytest.raises(ValueError, match="does not allow collection: incomplete"):
        verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT)
    reopened = AttemptLog(gate_folder(run) / "attempts.jsonl")
    again, note = advance_gate(rows, reopened, lambda: pytest.fail("no client is built"))
    assert note is None and again["status"] == "incomplete"


def test_a_stop_that_may_be_cleared_needs_a_written_reason_before_the_gate_goes_on(tmp_path):
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "other-model" if n == 3 else "HOLD")
    state, note = advance_gate(rows, log, lambda: client, pause=quiet)
    assert state is None and (note["status"], note["reason"]) == ("aborted", "ServedModelMismatch")
    rows, client, log, requests = gate_client(tmp_path, lambda row, n: "HOLD")
    with pytest.raises(ValueError, match="--clear-abort"):
        advance_gate(rows, log, lambda: client, pause=quiet)
    state, note = advance_gate(rows, log, lambda: client, pause=quiet,
                               clearance="The provider confirmed a routing fault. Cleared for this test.")
    assert note is None and state["status"] == "passed" and len(requests) == 10


def test_sealing_completes_after_a_crash_between_the_log_entry_and_the_result_file(tmp_path, monkeypatch):
    protocol, histories = cohort()
    monkeypatch.setattr(recall_gate, "_histories", lambda run, protocol: histories)
    run = tmp_path / "run"
    rows, client, log, _ = gate_client(gate_folder(run), lambda row, n: "HOLD")
    run_gate(rows, client, pause=quiet)
    state = evaluate(rows, log.entries)
    log.append("seal", purpose="recall gate", status=state["status"])          # The crash happened here.
    reopened = AttemptLog(gate_folder(run) / "attempts.jsonl")
    seal_gate(run, reopened, evaluate(rows, reopened.entries), "f" * 64)
    assert verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT)["status"] == "passed"
    assert ROLE == "recall"


def test_a_gate_cut_short_by_a_refusal_does_not_allow_collection(tmp_path, monkeypatch):
    protocol, histories = cohort()
    monkeypatch.setattr(recall_gate, "_histories", lambda run, protocol: histories)
    run = tmp_path / "run"
    rows, client, log, requests = gate_client(gate_folder(run), lambda row, n: "refuse" if n == 3 else "HOLD")
    state, note = advance_gate(rows, log, lambda: client, pause=quiet)
    assert note is None and (state["status"], state["answered"], len(requests)) == ("refused", 2, 3)
    seal_gate(run, log, state, "f" * 64)
    with pytest.raises(ValueError, match="does not allow collection: refused"):
        verify_recall_gate(run, protocol, "f" * 64, served_model_id=SNAPSHOT)
