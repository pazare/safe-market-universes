"""The logged client against the real OpenAI SDK, with every HTTP exchange served in-process."""
import json
import threading

import httpx
import pytest

from attempt_log import AttemptLog, index_attempts, verify_chain, vote_is_missing
from logged_client import (
    AttemptCapReached, AttemptLimitReached, BudgetExhausted, InvalidModelOutput, LoggedClient, OffProtocolRequest,
    ProjectMismatch, ProviderUnavailable, RefusalLimitReached, RequestRejected, ServedModelMismatch, SettingsMismatch,
    SpendLimitReached, TransportFailure, WorstCaseBoundReached, build_openai_client, classify_failure,
    held_requests, mask, sha256_text,
)

REFUSAL_TEXT = ("Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again "
                "with a different prompt: https://platform.openai.com/docs/guides/reasoning#advice-on-prompting")
from src.benchmark.models import BenchmarkStrategyPayload

SNAPSHOT = "gpt-5.4-mini-2026-03-17"
ALIAS = "gpt-5.4-mini"
VOTE = {"decision": "HOLD", "confidence": 6, "verification_need": "medium", "cited_signals": ["rsi_14"],
        "risk_flags": [], "justification": "The relative momentum and trend readings point in different directions.",
        "mandate_compliance_note": "The forecast is given independently of execution limits."}
FAST = {"retry-after-ms": "1"}


def body(text, *, model=SNAPSHOT, number=1, refusal=False, output_tokens=250):
    content = ({"type": "refusal", "refusal": "I cannot help with that."} if refusal
               else {"type": "output_text", "text": text, "annotations": []})
    return {"id": f"resp_{number}", "object": "response", "created_at": 1796600000 + number, "status": "completed",
            "model": model, "output": [{"type": "message", "id": f"msg_{number}", "status": "completed",
                                        "role": "assistant", "content": [content]}],
            "usage": {"input_tokens": 700, "output_tokens": output_tokens, "total_tokens": 700 + output_tokens,
                      "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
            "reasoning": {"effort": "none", "summary": None}, "temperature": 1.0, "top_p": 1.0,
            "service_tier": "default", "parallel_tool_calls": True, "tool_choice": "auto", "tools": []}


class Provider:
    """Scripted stand-in for the provider. Each item answers one HTTP request; the default is a valid vote.

    A callable item receives the request and decides, which lets one prompt fail while others succeed.
    """

    def __init__(self, script=()):
        self.script, self.requests, self._lock = list(script), [], threading.Lock()

    def __call__(self, request):
        with self._lock:
            self.requests.append(request)
            number = len(self.requests)
            action = self.script.pop(0) if self.script else "ok"
        if callable(action):
            with self._lock:
                self.script.insert(0, action)        # A rule stays in force for every later request.
            action = action(request)
        headers = {"x-request-id": f"req_{number}", "openai-project": "proj_study", "openai-processing-ms": "9"}
        invalid = json.dumps({**VOTE, "confidence": 11})
        if isinstance(action, int):
            return httpx.Response(action, json={"error": {"message": "scripted sk-live1234abcd", "type": "error"}},
                                  headers={**headers, **FAST})
        if action == "refuse":      # The provider's input filter, as it answered on 2026-12-07.
            return httpx.Response(400, headers=headers, json={"error": {
                "message": REFUSAL_TEXT, "type": "invalid_request_error", "param": None, "code": "invalid_prompt"}})
        if action == "drop":
            raise httpx.ConnectError("connection dropped", request=request)
        if action == "timeout":
            raise httpx.ReadTimeout("no response in time", request=request)
        if action == "invalid":
            return httpx.Response(200, json=body(invalid, number=number), headers=headers)
        if action == "invalid-long":
            return httpx.Response(200, json=body(invalid, number=number, output_tokens=100_000), headers=headers)
        if action == "invalid-other-model":
            return httpx.Response(200, json=body(invalid, model="gpt-5.4-mini-2099-01-01", number=number),
                                  headers=headers)
        if action == "refusal":
            return httpx.Response(200, json=body("", number=number, refusal=True), headers=headers)
        if action == "other-model":
            return httpx.Response(200, json=body(json.dumps(VOTE), model="gpt-5.4-mini-2027-01-01", number=number),
                                  headers=headers)
        if action == "other-project":
            return httpx.Response(200, json=body(json.dumps(VOTE), number=number),
                                  headers={**headers, "openai-project": "proj_other"})
        return httpx.Response(200, json=body(json.dumps(VOTE), number=number), headers=headers)


def register(cases=8):
    return {(sha256_text("system"), sha256_text(f"user-{i}")): (f"case{i}", "strategy_a") for i in range(cases)}


def attach(client, provider, **options):
    client.inner = build_openai_client("sk-test-not-a-real-key", client, timeout=5.0,
                                       project=options.get("expect_project"),
                                       transport=httpx.MockTransport(provider))
    return client


def make(tmp_path, script=(), **options):
    log = AttemptLog(tmp_path / "attempts.jsonl")
    provider = Provider(script)
    client = attach(LoggedClient(log, register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                                 schema=BenchmarkStrategyPayload, **options), provider, **options)
    return client, log, provider


def ask(client, i=0, *, model=ALIAS, system="system", **extra):
    return client.responses.parse(model=model, text_format=BenchmarkStrategyPayload, **extra, input=[
        {"role": "system", "content": system}, {"role": "user", "content": f"user-{i}"}])


def ends(log):
    return [entry for entry in log.entries if entry["kind"] == "attempt"]


def summary(log):
    return index_attempts(log.entries)["summary"]


def test_valid_vote_is_logged_with_provider_metadata(tmp_path):
    client, log, provider = make(tmp_path)
    response = ask(client)
    assert response.output_parsed.model_dump() == VOTE
    start, entry = log.entries
    assert start["kind"] == "attempt_start" and (start["case_id"], start["role"], start["attempt"]) == \
        ("case0", "strategy_a", 1)
    assert start["base_url"] == "https://api.openai.com/v1" and start["model_requested"] == ALIAS
    assert start["system_prompt_sha256"] == sha256_text("system")
    assert entry["outcome"] == "valid" and entry["payload"] == VOTE and entry["attempt"] == 1
    assert entry["response_id"] == "resp_1" and entry["response_model"] == SNAPSHOT
    assert entry["response_created_at"] == 1796600001 and entry["request_id"] == "req_1"
    assert entry["usage"]["input_tokens"] == 700 and entry["usage"]["output_tokens"] == 250
    assert entry["reasoning"]["effort"] == "none" and entry["project"] == "proj_study"
    assert [(e["event"], e.get("status")) for e in entry["http"]] == [("request", None), ("response", 200)]
    assert entry["http"][0]["host"] == "api.openai.com" and entry["http"][0]["path"] == "/v1/responses"
    assert entry["http"][1]["body"]["model"] == SNAPSHOT and entry["http"][1]["body"]["id"] == "resp_1"
    sent = json.loads(provider.requests[0].content)
    assert set(sent) == {"model", "input", "text"} and sent["model"] == ALIAS
    assert client.estimated_cost() == pytest.approx((700 * 0.75 + 250 * 4.5) / 1e6)
    assert summary(log)["provider_settings_on_valid_votes"] == {
        "reasoning_effort": {"none": 1}, "temperature": {"1.0": 1}, "top_p": {"1.0": 1},
        "service_tier": {"default": 1}}


def test_sdk_retries_inside_one_attempt_are_visible(tmp_path):
    client, log, provider = make(tmp_path, [500, 429, "ok"])
    ask(client)
    (entry,) = ends(log)
    assert entry["outcome"] == "valid" and len(provider.requests) == 3
    assert [e["status"] for e in entry["http"] if e["event"] == "response"] == [500, 429, 200]
    stats = summary(log)
    assert (stats["attempts_started"], stats["attempts_ended"], stats["http_requests"],
            stats["http_responses_2xx"], stats["http_requests_without_response"]) == (1, 1, 3, 1, 0)


def test_wrong_served_model_aborts_before_any_vote_is_returned(tmp_path):
    client, log, provider = make(tmp_path, ["other-model"])
    with pytest.raises(ServedModelMismatch):
        ask(client)
    assert ends(log)[0]["outcome"] == "served_model_mismatch" and "payload" not in ends(log)[0]
    assert log.entries[-1]["kind"] == "abort" and log.entries[-1]["reason"] == "ServedModelMismatch"
    with pytest.raises(ServedModelMismatch):
        ask(client, 1)
    assert len(provider.requests) == 1 and index_attempts(log.entries)["valid"] == {}
    assert summary(log)["uncleared_aborts"] == [{"seq": log.entries[-1]["seq"], "reason": "ServedModelMismatch"}]


def test_wrong_served_model_aborts_even_when_its_payload_is_invalid(tmp_path):
    """Rule 2 comes before rule 3: the snapshot check does not depend on the SDK parsing the payload."""
    client, log, provider = make(tmp_path, ["invalid-other-model"])
    with pytest.raises(ServedModelMismatch):
        ask(client)
    entry = ends(log)[0]
    assert entry["outcome"] == "served_model_mismatch" and entry["response_model"] == "gpt-5.4-mini-2099-01-01"
    assert "message" not in entry and "input_value" not in json.dumps(entry)     # No content of it is kept.
    assert index_attempts(log.entries)["counted_failures"] == {} and len(provider.requests) == 1


def test_invalid_output_keeps_the_provider_record_and_counts_toward_spend(tmp_path):
    client, log, _ = make(tmp_path, ["invalid-long"] * 3, max_estimated_cost=1.0)
    for _ in range(2):
        with pytest.raises(InvalidModelOutput):
            ask(client)
    entry = ends(log)[0]
    assert entry["outcome"] == "invalid_output" and entry["exception"] == "ValidationError"
    assert entry["response_model"] == SNAPSHOT and entry["response_id"] == "resp_1"
    assert entry["usage"]["output_tokens"] == 100_000
    assert client.estimated_cost() == pytest.approx(2 * (700 * 0.75 + 100_000 * 4.5) / 1e6)
    assert summary(log)["output_tokens"] == 200_000
    # 0.90 USD of invalid output is logged. A third such response would pass the 1.00 limit, so the next attempt runs
    # and the one after it is refused.
    with pytest.raises(InvalidModelOutput):
        ask(client)
    with pytest.raises(SpendLimitReached, match="Estimated spend"):
        ask(client)


def test_response_from_another_project_aborts(tmp_path):
    client, log, _ = make(tmp_path, ["other-project"], expect_project="proj_study")
    with pytest.raises(ProjectMismatch):
        ask(client)
    assert ends(log)[0]["outcome"] == "project_mismatch"
    ok, ok_log, _ = make(tmp_path / "second", expect_project="proj_study")
    ask(ok)
    assert ends(ok_log)[0]["outcome"] == "valid"


def test_five_responses_without_a_valid_vote_make_the_vote_missing(tmp_path):
    client, log, provider = make(tmp_path, ["invalid", "refusal", "invalid", "invalid", "invalid"])
    for _ in range(5):
        with pytest.raises(InvalidModelOutput):
            ask(client)
    with pytest.raises(AttemptCapReached) as caught:
        ask(client)
    assert (caught.value.case_id, caught.value.role) == ("case0", "strategy_a")
    assert len(provider.requests) == 5
    assert [entry["outcome"] for entry in ends(log)] == ["invalid_output"] * 5
    assert ends(log)[1]["reason"] == "no parsed payload" and ends(log)[1]["response_model"] == SNAPSHOT
    assert log.entries[-1]["kind"] == "cap_refused"
    index = index_attempts(log.entries)
    assert index["counted_failures"][("case0", "strategy_a")] == 5 and not index["valid"]
    assert vote_is_missing(index, ("case0", "strategy_a"), attempt_cap=5, transport_cap=5)
    assert not vote_is_missing(index, ("case1", "strategy_a"), attempt_cap=5, transport_cap=5)
    ask(client, 1)  # Other votes continue.
    assert summary(log)["valid_votes"] == 1


def test_transport_failures_never_count_toward_the_response_cap(tmp_path):
    client, log, provider = make(tmp_path, [503] * 3 * 4 + ["ok"], max_consecutive_transport=8)
    for _ in range(4):
        with pytest.raises(TransportFailure):
            ask(client)
    ask(client)
    assert [entry["outcome"] for entry in ends(log)] == ["transport_error"] * 4 + ["valid"]
    index = index_attempts(log.entries)
    assert index["counted_failures"] == {} and index["transport_failures"][("case0", "strategy_a")] == 4
    assert len(provider.requests) == 13 and ends(log)[0]["exception"] == "InternalServerError"
    assert "sk-live1234abcd" not in json.dumps(log.entries) and "sk-[redacted]" in ends(log)[0]["message"]


def test_one_request_that_never_gets_a_model_response_becomes_missing_while_others_go_on(tmp_path):
    def rule(request):
        return 500 if "user-0" in request.content.decode() else "ok"

    client, log, _ = make(tmp_path, [rule], transport_cap=3, max_consecutive_transport=50)
    for round_number in range(3):
        with pytest.raises(TransportFailure):
            ask(client, 0)
        ask(client, round_number + 1)                # Successes in between reset the consecutive counter.
    with pytest.raises(AttemptCapReached):
        ask(client, 0)
    index = index_attempts(log.entries)
    assert index["transport_failures"][("case0", "strategy_a")] == 3 and len(index["valid"]) == 3
    assert vote_is_missing(index, ("case0", "strategy_a"), attempt_cap=5, transport_cap=3)
    assert not vote_is_missing(index, ("case0", "strategy_a"), attempt_cap=5, transport_cap=5)


def test_a_run_of_transport_failures_pauses_the_collection(tmp_path):
    client, log, _ = make(tmp_path, [500] * 9, max_consecutive_transport=3)
    for _ in range(2):
        with pytest.raises(TransportFailure):
            ask(client)
    with pytest.raises(ProviderUnavailable):
        ask(client)
    assert log.entries[-1]["reason"] == "ProviderUnavailable"
    with pytest.raises(ProviderUnavailable):
        ask(client, 1)
    assert summary(log)["uncleared_aborts"] == []          # A pause needs no clearance.
    resumed = attach(LoggedClient(AttemptLog(log.path), register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                                  schema=BenchmarkStrategyPayload), Provider())
    ask(resumed)
    assert summary(resumed.log)["attempts_by_outcome"] == {"transport_error": 3, "valid": 1}


def test_rejected_request_aborts_and_the_first_abort_is_the_one_reported(tmp_path):
    client, log, provider = make(tmp_path, [400])
    with pytest.raises(RequestRejected):
        ask(client)
    assert ends(log)[0]["outcome"] == "rejected" and len(provider.requests) == 1
    with pytest.raises(RequestRejected):
        ask(client, 2)
    with pytest.raises(RequestRejected):             # A later off-protocol request does not replace the first abort.
        ask(client, 99)
    assert [e["reason"] for e in log.entries if e["kind"] == "abort"][0] == "RequestRejected"


def test_refusal_rule_a_request_the_provider_refuses_is_missing_at_once_and_never_sent_again(tmp_path):
    client, log, provider = make(tmp_path, ["refuse"])
    with pytest.raises(AttemptCapReached):
        ask(client, 0)
    entry = ends(log)[0]
    assert entry["outcome"] == "provider_refusal" and entry["exception"] == "BadRequestError"
    assert entry["http"][-1]["error"] == {"type": "invalid_request_error", "code": "invalid_prompt", "param": None}
    assert entry["held_requests"] == 0 and "payload" not in entry
    assert [e["kind"] for e in log.entries] == ["attempt_start", "attempt"]      # No abort.
    with pytest.raises(AttemptCapReached):                                        # Asked again: not sent.
        ask(client, 0)
    assert len(provider.requests) == 1 and log.entries[-1]["kind"] == "cap_refused"
    ask(client, 1)                                                                # Other requests go on.
    index = index_attempts(log.entries)
    assert index["refused"] == {("case0", "strategy_a"): 1} and summary(log)["uncleared_aborts"] == []
    assert vote_is_missing(index, ("case0", "strategy_a"), attempt_cap=5, transport_cap=5)
    assert summary(log)["provider_refusals"] == [{"seq": 1, "case_id": "case0", "role": "strategy_a"}]
    # A new process finds the refusal in the log and does not send the request either.
    fresh = LoggedClient(AttemptLog(log.path), register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                         schema=BenchmarkStrategyPayload, inner=None)
    with pytest.raises(AttemptCapReached):
        ask(fresh, 0)


def test_refusal_rule_recognizes_the_refusal_logged_under_the_older_outcome_word(tmp_path):
    """The entry of 2026-12-07 09:08:50Z has the outcome `rejected` and the provider's text. It is never rewritten."""
    log = AttemptLog(tmp_path / "attempts.jsonl")
    log.append("attempt_start", case_id="case0", role="strategy_a", attempt=1)
    log.append("attempt", case_id="case0", role="strategy_a", attempt=1, outcome="rejected", held_requests=0,
               exception="BadRequestError",
               message="Error code: 400 - {'error': {'code': 'invalid_prompt', 'message': '" + REFUSAL_TEXT
                       + "', 'param': None, 'type': 'invalid_request_error'}}",
               http=[{"event": "request"}, {"event": "response", "status": 400}])
    log.append("abort", reason="RequestRejected", detail="case0/strategy_a: rejected BadRequestError")
    index = index_attempts(log.entries)
    assert index["refused"] == {("case0", "strategy_a"): 1}
    assert index["summary"]["uncleared_aborts"] == [{"seq": 2, "reason": "RequestRejected"}]   # Still needs a clearance.
    provider = Provider()
    client = attach(LoggedClient(AttemptLog(log.path), register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                                 schema=BenchmarkStrategyPayload), provider)
    with pytest.raises(AttemptCapReached):
        ask(client, 0)
    assert provider.requests == []
    ask(client, 1)
    assert len(provider.requests) == 1


def test_refusal_rule_the_seventh_refusal_stops_the_run_for_good_and_other_400s_still_abort(tmp_path):
    client, log, provider = make(tmp_path, ["refuse"] * 7)
    for i in range(6):
        with pytest.raises(AttemptCapReached):
            ask(client, i)
    with pytest.raises(RefusalLimitReached):
        ask(client, 6)
    assert len(provider.requests) == 7 and summary(log)["uncleared_aborts"][0]["reason"] == "RefusalLimitReached"
    with pytest.raises(RefusalLimitReached):
        ask(client, 7)
    assert len(provider.requests) == 7
    other, other_log, _ = make(tmp_path / "other", [400])                 # A 400 with another code is a rejected request.
    with pytest.raises(RequestRejected):
        ask(other, 0)
    assert ends(other_log)[0]["outcome"] == "rejected" and index_attempts(other_log.entries)["refused"] == {}


def test_first_valid_response_is_final_and_replays_from_the_log(tmp_path):
    client, log, provider = make(tmp_path)
    first = ask(client).output_parsed
    again = ask(client)
    assert again.replayed is True and again.output_parsed == first and len(provider.requests) == 1
    assert log.entries[-1]["kind"] == "replay"
    fresh = LoggedClient(AttemptLog(log.path), register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                         schema=BenchmarkStrategyPayload, inner=None)
    assert ask(fresh).output_parsed == first
    assert summary(fresh.log)["attempts_started"] == 1


@pytest.mark.parametrize("change", ["prompt", "system", "model", "extra"])
def test_requests_outside_the_register_are_refused(tmp_path, change):
    client, log, provider = make(tmp_path)
    with pytest.raises(OffProtocolRequest):
        if change == "prompt":
            ask(client, 99)
        elif change == "system":
            ask(client, system="another system prompt")
        elif change == "model":
            ask(client, model="gpt-5.5")
        else:
            ask(client, temperature=0)
    assert provider.requests == [] and log.entries[-1]["kind"] == "abort"


def test_attempt_limit_stops_the_collection(tmp_path):
    client, _, provider = make(tmp_path, max_total_attempts=2)
    ask(client, 0), ask(client, 1)
    with pytest.raises(AttemptLimitReached):
        ask(client, 2)
    assert len(provider.requests) == 2 and issubclass(AttemptLimitReached, BudgetExhausted)


def test_worst_case_bound_holds_every_request_whose_billing_is_unknown(tmp_path):
    # Each attempt in flight reserves three requests at 0.60 USD. A dropped connection leaves three holds.
    client, log, provider = make(tmp_path, ["drop"] * 3, authorized_total=2.0, max_consecutive_transport=50)
    assert client.worst_case_cost(extra_in_flight=1) == pytest.approx(1.8)
    with pytest.raises(TransportFailure):
        ask(client, 0)
    assert summary(log)["http_requests_without_response"] == 3 and summary(log)["held_requests"] == 3
    assert ends(log)[0]["held_requests"] == 3 and client.worst_case_cost() == pytest.approx(1.8)
    with pytest.raises(WorstCaseBoundReached, match="Worst-case spend"):
        ask(client, 1)
    assert len(provider.requests) == 3
    # A restart rebuilds the same bound from the log.
    again = LoggedClient(AttemptLog(log.path), register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                         schema=BenchmarkStrategyPayload, authorized_total=2.0)
    assert again.worst_case_cost() == pytest.approx(1.8)
    # A 5xx may follow a model run, so each one is held. A 429 is refused before any model run and holds nothing.
    errors, errors_log, _ = make(tmp_path / "errors", [503, 500, 502], max_consecutive_transport=50)
    with pytest.raises(TransportFailure):
        ask(errors, 0)
    assert errors.worst_case_cost() == pytest.approx(1.8) and summary(errors_log)["held_requests"] == 3
    limited, limited_log, _ = make(tmp_path / "limited", [429, 429, 429, 400], max_consecutive_transport=50)
    with pytest.raises(TransportFailure):
        ask(limited, 0)
    with pytest.raises(BudgetExhausted.__mro__[1]):          # CollectionAbort: the 400 is a rejected request.
        ask(limited, 1)
    assert limited.worst_case_cost() == 0.0 and summary(limited_log)["held_requests"] == 0
    # A valid vote is charged at its metered cost and holds nothing. A wrong snapshot is held.
    paid, paid_log, _ = make(tmp_path / "paid", ["ok", 500, "ok", "other-model"])
    ask(paid, 0), ask(paid, 1)
    assert paid.worst_case_cost() == pytest.approx(2 * (700 * 0.75 + 250 * 4.5) / 1e6 + 0.60)
    with pytest.raises(ServedModelMismatch):
        ask(paid, 2)
    assert summary(paid_log)["held_requests"] == 2
    assert held_requests([{"event": "request"}, {"event": "response", "status": 200}], final_usage=None) == 1
    assert held_requests([{"event": "request"}, {"event": "response", "status": 200}],
                         final_usage={"input_tokens": 1, "output_tokens": 2}) == 0


def test_in_flight_reservations_are_atomic_near_the_authorized_amount(tmp_path):
    release, entered = threading.Event(), threading.Barrier(3)

    def slow(request):
        entered.wait(timeout=5)
        release.wait(timeout=5)
        return "ok"

    # 3.70 USD admits two attempts in flight (1.80 each) and refuses a third until one settles.
    client, log, provider = make(tmp_path, [slow], authorized_total=3.70)
    errors = []

    def run(i):
        try:
            ask(client, i)
        except BaseException as exc:  # noqa: BLE001
            errors.append(type(exc).__name__)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    entered.wait(timeout=5)                                   # Both requests are now inside the provider.
    with pytest.raises(WorstCaseBoundReached):
        ask(client, 2)
    release.set()
    for thread in threads:
        thread.join()
    assert errors == [] and summary(log)["valid_votes"] == 2 and len(provider.requests) == 2


def test_holds_are_released_only_by_a_logged_figure_from_the_provider(tmp_path):
    client, log, _ = make(tmp_path, [500] * 6 + ["ok"], authorized_total=4.0, max_consecutive_transport=50)
    for _ in range(2):
        with pytest.raises(TransportFailure):
            ask(client, 0)
    assert client.worst_case_cost() == pytest.approx(3.6)
    with pytest.raises(WorstCaseBoundReached):
        ask(client, 0)
    reopened = AttemptLog(log.path)
    reopened.append("hold_release", evidence="Usage page for the project shows 0.02 USD.",
                    provider_reported_spend_usd=0.02)
    resumed = attach(LoggedClient(reopened, register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                                  schema=BenchmarkStrategyPayload, authorized_total=4.0), Provider())
    assert resumed.worst_case_cost() == pytest.approx(0.02)
    assert resumed._aborted is None
    ask(resumed, 0)
    stats = summary(reopened)
    assert stats["held_requests"] == 0 and stats["spend_floor_usd"] == 0.02
    assert stats["hold_releases"][0]["provider_reported_spend_usd"] == 0.02
    assert resumed.worst_case_cost() == pytest.approx(0.02 + (700 * 0.75 + 250 * 4.5) / 1e6)


def test_an_attempt_cut_off_by_a_hard_kill_leaves_a_start_entry_and_is_charged_on_restart(tmp_path):
    log = AttemptLog(tmp_path / "attempts.jsonl")
    log.append("attempt_start", case_id="case0", role="strategy_a", attempt=1)   # The process died here.
    client = attach(LoggedClient(AttemptLog(log.path), register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                                 schema=BenchmarkStrategyPayload), Provider())
    assert summary(client.log)["interrupted_attempts"] == 1
    assert client.worst_case_cost() == pytest.approx(3 * 0.60)     # All three possible requests stay held.
    ask(client, 0)
    starts = [e["attempt"] for e in client.log.entries if e["kind"] == "attempt_start"]
    assert starts == [1, 2] and summary(client.log)["valid_votes"] == 1


def test_a_timeout_is_a_transport_failure_even_after_response_headers(tmp_path):
    client, log, _ = make(tmp_path, ["timeout"] * 3, max_consecutive_transport=50)
    with pytest.raises(TransportFailure):
        ask(client)
    assert ends(log)[0]["outcome"] == "transport_error" and ends(log)[0]["exception"] == "APITimeoutError"
    import openai

    timeout = openai.APITimeoutError(request=httpx.Request("POST", "https://api.openai.com"))
    assert classify_failure(timeout, [{"event": "request"}, {"event": "response", "status": 200}]) == "transport_error"


@pytest.mark.registered_constants
def test_the_production_caps_fit_inside_the_worst_case_bound(tmp_path):
    """One request that never gets a model response reaches its cap before the bound stops the run."""
    from logged_client import AUTHORIZED_TOTAL, SDK_TRIES, TRANSPORT_CAP, WORST_CASE_PER_REQUEST

    assert TRANSPORT_CAP * SDK_TRIES * WORST_CASE_PER_REQUEST + 4 * SDK_TRIES * WORST_CASE_PER_REQUEST < AUTHORIZED_TOTAL

    def rule(request):
        return 500 if "user-0" in request.content.decode() else "ok"

    client, log, _ = make(tmp_path, [rule], max_consecutive_transport=1000)     # Production caps and bound.
    for round_number in range(TRANSPORT_CAP):
        with pytest.raises(TransportFailure):
            ask(client, 0)
        ask(client, 1 + round_number % 7)
    with pytest.raises(AttemptCapReached):
        ask(client, 0)
    assert summary(log)["held_requests"] == TRANSPORT_CAP * SDK_TRIES and summary(log)["uncleared_aborts"] == []


def test_a_200_that_is_not_a_provider_record_is_a_transport_failure_and_is_held(tmp_path):
    def page(request):
        return None

    class Pages(Provider):
        def __call__(self, request):
            self.requests.append(request)
            return httpx.Response(200, text="<html>gateway</html>", headers={"x-request-id": "req_page"})

    log = AttemptLog(tmp_path / "attempts.jsonl")
    provider = Pages()
    client = attach(LoggedClient(log, register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                                 schema=BenchmarkStrategyPayload, max_consecutive_transport=50), provider)
    with pytest.raises(TransportFailure):
        ask(client)
    entry = ends(log)[0]
    assert entry["outcome"] == "transport_error" and entry["http"][-1]["body_error"] == "JSONDecodeError"
    assert entry["held_requests"] >= 1 and index_attempts(log.entries)["counted_failures"] == {}


def test_concurrent_requests_keep_one_consistent_chain(tmp_path):
    client, log, _ = make(tmp_path)
    threads = [threading.Thread(target=ask, args=(client, i)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    entries, head = verify_chain(log.path)
    assert len(entries) == 16 and head == log.head
    assert {entry["case_id"] for entry in entries} == {f"case{i}" for i in range(8)}
    assert summary(log)["interrupted_attempts"] == 0


def test_chain_detects_edits_removals_reordering_and_partial_lines(tmp_path):
    client, log, _ = make(tmp_path)
    for i in range(4):
        ask(client, i)
    original = log.path.read_bytes()
    lines = original.split(b"\n")[:-1]
    verify_chain(log.path)
    for tampered in (
        b"\n".join([lines[0], lines[1].replace(b'"confidence":6', b'"confidence":9'), *lines[2:]]) + b"\n",
        b"\n".join([lines[0], *lines[2:]]) + b"\n",
        b"\n".join([lines[1], lines[0], *lines[2:]]) + b"\n",
        original[:-10],
        original.replace(b'"seq":0', b'"seq": 0', 1),
    ):
        log.path.write_bytes(tampered)
        with pytest.raises(ValueError):
            verify_chain(log.path)
    log.path.write_bytes(original)
    reopened = AttemptLog(log.path)
    reopened.append("seal", episodes_sha256="x", checkpoint_digest="y")
    with pytest.raises(RuntimeError, match="sealed"):
        reopened.append("attempt", outcome="valid")
    stale = AttemptLog(log.path)
    with log.path.open("ab") as handle:
        handle.write(b"{}\n")
    with pytest.raises(RuntimeError):
        stale.append("replay")


def test_failure_classification_and_masking():
    class Status(Exception):
        def __init__(self, status_code=None):
            self.status_code = status_code

    ok = [{"event": "request"}, {"event": "response", "status": 200}]
    assert classify_failure(ValueError("schema"), ok) == "invalid_output"
    assert classify_failure(Status(503), [{"event": "response", "status": 503}]) == "transport_error"
    assert classify_failure(Status(429), []) == "transport_error"
    assert classify_failure(Status(404), [{"event": "response", "status": 404}]) == "rejected"
    assert classify_failure(Status(401), []) == "rejected"
    assert classify_failure(RuntimeError("unknown"), [{"event": "request"}]) == "unclassified"
    import openai

    assert classify_failure(openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com")),
                            [{"event": "request"}]) == "transport_error"
    assert mask("Incorrect API key provided: sk-proj-abc***********XYZ9.") == \
        "Incorrect API key provided: sk-[redacted]"
    assert "secret" not in mask("Authorization: Bearer secret-token-value")


def test_a_response_served_with_another_reasoning_effort_is_not_saved_and_stops_the_run(tmp_path):
    client, log, provider = make(tmp_path, reasoning_effort="medium")     # The scripted provider answers with "none".
    with pytest.raises(SettingsMismatch):
        ask(client)
    entry = ends(log)[-1]
    assert entry["outcome"] == "settings_mismatch" and "payload" not in entry
    assert entry["reasoning"]["effort"] == "none" and entry["response_model"] == SNAPSHOT
    index = index_attempts(log.entries)
    assert summary(log)["valid_votes"] == 0
    assert vote_is_missing(index, ("case0", "strategy_a"), attempt_cap=5, transport_cap=5) is False
    assert [abort["reason"] for abort in summary(log)["uncleared_aborts"]] == ["SettingsMismatch"]
    with pytest.raises(SettingsMismatch):
        ask(client, 1)                                                    # Nothing is sent after the stop.
    assert len(provider.requests) == 1
    # The response was metered, and a resumed client counts it the same way.
    resumed = LoggedClient(AttemptLog(tmp_path / "attempts.jsonl"), register(), model_alias=ALIAS,
                           pinned_snapshot=SNAPSHOT, schema=BenchmarkStrategyPayload, reasoning_effort="medium")
    assert resumed.worst_case_cost() == pytest.approx(client.worst_case_cost()) and resumed.worst_case_cost() > 0


def test_the_registered_reasoning_effort_lets_matching_votes_through(tmp_path):
    client, log, _ = make(tmp_path, reasoning_effort="none")
    assert ask(client).output_parsed.model_dump() == VOTE
    assert summary(log)["provider_settings_on_valid_votes"]["reasoning_effort"] == {"none": 1}


def test_the_refusal_limit_can_be_one_which_is_what_a_gate_uses(tmp_path):
    client, log, provider = make(tmp_path, ["refuse"], max_provider_refusals=1)
    with pytest.raises(RefusalLimitReached):
        ask(client)
    with pytest.raises(RefusalLimitReached):
        ask(client, 1)
    assert len(provider.requests) == 1 and len(summary(log)["provider_refusals"]) == 1


def test_a_wrong_effort_response_that_fails_to_parse_also_stops_the_run(tmp_path):
    client, log, provider = make(tmp_path, ["invalid"], reasoning_effort="medium")
    with pytest.raises(SettingsMismatch):
        ask(client)
    entry = ends(log)[-1]
    assert entry["outcome"] == "settings_mismatch" and entry["reasoning"]["effort"] == "none" and "message" not in entry
    assert summary(log)["attempts_by_outcome"] == {"settings_mismatch": 1} and len(provider.requests) == 1
    assert index_attempts(log.entries)["counted_failures"] == {}
    matching, same_log, _ = make(tmp_path / "same", ["invalid"], reasoning_effort="none")
    with pytest.raises(InvalidModelOutput):
        ask(matching)
    assert ends(same_log)[-1]["outcome"] == "invalid_output" and ends(same_log)[-1]["reasoning"]["effort"] == "none"


def test_a_crash_between_the_last_refusal_and_its_stop_is_repaired_on_restart(tmp_path):
    client, log, provider = make(tmp_path, ["refuse"] * 7, max_provider_refusals=8)      # Seven refusals, no stop logged.
    for i in range(7):
        with pytest.raises(AttemptCapReached):
            ask(client, i)
    assert summary(log)["aborts"] == [] and len(provider.requests) == 7
    later = Provider()
    restarted = attach(LoggedClient(AttemptLog(tmp_path / "attempts.jsonl"), register(), model_alias=ALIAS,
                                    pinned_snapshot=SNAPSHOT, schema=BenchmarkStrategyPayload), later)
    with pytest.raises(RefusalLimitReached):
        ask(restarted, 7)
    assert later.requests == []
    reloaded = AttemptLog(tmp_path / "attempts.jsonl")
    assert [abort["reason"] for abort in index_attempts(reloaded.entries)["summary"]["aborts"]] == ["RefusalLimitReached"]
    attach(LoggedClient(reloaded, register(), model_alias=ALIAS, pinned_snapshot=SNAPSHOT,
                        schema=BenchmarkStrategyPayload), Provider())
    assert len(AttemptLog(tmp_path / "attempts.jsonl").entries) == len(reloaded.entries)     # The stop is logged once.


def test_the_refusal_stop_is_exact_with_several_requests_in_flight(tmp_path):
    import time

    def slow_refusal(request):
        time.sleep(0.05)
        return "refuse"

    client, log, provider = make(tmp_path, [slow_refusal], max_provider_refusals=3)
    errors, lock = [], threading.Lock()

    def worker(i):
        try:
            ask(client, i)
        except Exception as exc:  # noqa: BLE001
            with lock:
                errors.append(type(exc).__name__)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert len(provider.requests) == 3 and len(summary(log)["provider_refusals"]) == 3
    assert sorted(errors) == ["AttemptCapReached"] * 2 + ["RefusalLimitReached"] * 4
