"""The logged client and the collector, against the real OpenAI SDK, with every HTTP exchange served in-process.

Covered here: the log and the response files, holds and the spend bound, failures and pauses, provider
refusals (the exact stop, the registry, `refused_by_identity`), the served pair, the dispatch order,
the wire (one attempt is one HTTP request), the log's text, the refusal gate, the smoke gate, the
binding of a folder to its first start, every terminal state and its command, and restarts in the
middle of each step.
"""
import _thread
import json
import math
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import httpx
import pytest

import collect
import design as design_module
import prompts
import synthetic
from cases import ROLES, canonical
from client import (
    CONSECUTIVE_TRANSPORT_PAUSE, HOLD_USD, KEY_PREFIX, ORGANIZATION_PREFIX, PRICE_PER_MILLION, PROJECT_PREFIX,
    REGISTRY_NAME, TIMEOUT_SECONDS, USER_PREFIX, AttemptLimit, AttemptLog, Budget, BudgetExhausted, Collector,
    DuplicateResponseId, ProviderUnavailable, RefusalLimit, RefusalRegistry, RequestRejected, ServedModelMismatch,
    Stopped, billed_at_least_usd, build_sdk, cost_usd, index_log, key_order, mask, reservation_usd, response_path,
    response_record, sha256_bytes, verify_chain,
)
from conftest import FAKE_SERVED, TEST_KEY, fake_sdk
from fake_provider import REFUSAL_MESSAGE, FakeProvider

MANIFEST = "a" * 64
OTHER_MANIFEST = "b" * 64


def attempts(collector):
    return [entry for entry in collector.log.entries if entry["kind"] == "attempt"]


def noop(seconds):
    return None


def factory(handler):
    """What `collect.run` and `collect.run_refusal_gate` take as `sdk_factory`."""
    return lambda collector: build_sdk(TEST_KEY, collector, transport=httpx.MockTransport(handler))


def files_of(root: Path) -> dict:
    return {path.relative_to(root).as_posix(): sha256_bytes(path.read_bytes())
            for path in sorted(Path(root).rglob("*")) if path.is_file()}


def interrupting(provider, at: int):
    """Like a Ctrl-C in the main thread while request number `at` is answered."""
    def handler(request):
        response = provider(request)
        if provider.requests == at:
            _thread.interrupt_main()
        return response
    return handler


@pytest.fixture
def make(make_collector):
    """`make_collector` with the offline provider's pair pinned, as every collector outside the refusal gate is."""
    def build(**options):
        options.setdefault("served", FAKE_SERVED)
        return make_collector(**options)
    return build


@pytest.fixture(scope="module")
def design_sha256():
    return design_module.load_design()[1]


@pytest.fixture(scope="module")
def two(versions):
    """The first two episodes: 24 case versions, 362 requests."""
    return [version for version in versions if version["episode"] < 2]


@pytest.fixture(scope="module")
def gate_versions(cases):
    return synthetic.gate_versions(cases)


@pytest.fixture(scope="module")
def smoke_versions(cases):
    return synthetic.smoke_versions(cases)


def dry(out, versions, provider, design_sha256, *, workers=1, mode="dry_run", meta=None, **options):
    return collect.run(out, versions, mode=mode, served=options.pop("served", FAKE_SERVED), workers=workers,
                       sdk_factory=factory(provider), pause=noop,
                       meta=meta or {"design_sha256": design_sha256, "episodes": 2}, **options)


def gate(out, versions, provider, **options):
    return collect.run_refusal_gate(out, versions, sdk_factory=factory(provider), manifest_sha256=MANIFEST, pause=noop,
                                    registry=options.pop("registry", Path(out).parent / REGISTRY_NAME), **options)


# --- The log, the response files and the provider's record.
def test_valid_response_is_logged_with_provider_metadata_and_saved(make, stage1_requests):
    collector, provider = make()
    request = stage1_requests[0]
    entry = collector.fetch(request)
    assert prompts.BenchmarkStrategyPayload.model_validate(entry["payload"])
    assert json.loads(entry["output_text"]) == entry["payload"]              # The raw output text is kept as sent.
    start, end = collector.log.entries
    assert start["kind"] == "attempt_start" and start["reserved_usd"] == HOLD_USD and start["attempt"] == 1
    assert start["model_requested"] == prompts.MODEL_ALIAS and start["request_sha256"] == prompts.request_sha256(request["kwargs"])
    assert end["outcome"] == "valid" and end["key"] == request["key"] and end["stage"] == "1" and end["attempt"] == 1
    assert end["request_sha256"] == start["request_sha256"]
    assert end["response_id"] == f"resp_fake_{provider.token}_1" and end["served_model"] == FAKE_SERVED.model
    assert end["provider_request_id"] == "req_fake_1" and end["http_status"] == 200 and end["created_at"]
    assert end["usage"]["input_tokens"] > 0 and end["cost_usd"] == pytest.approx(cost_usd(end["usage"]))
    assert end["usage"]["output_tokens_details"] == {"reasoning_tokens": 0}
    # Returned reasoning and sampling settings, and elapsed seconds.
    assert end["settings"] == {"reasoning": {"effort": "none", "summary": None}, "temperature": 1.0, "top_p": 1.0,
                               "service_tier": "default", "max_output_tokens": 16_384, "truncation": "disabled"}
    assert isinstance(end["elapsed_seconds"], float) and 0 <= end["elapsed_seconds"] < 5 and end["key_order_ok"] is True
    assert [event["event"] for event in end["http"]] == ["request", "response"] and start["utc"] <= end["utc"]
    assert end["http"][0]["pinned_address"] is True and end["held_usd"] == 0.0
    saved = response_path(collector.out, request["key"]).read_bytes()
    assert sha256_bytes(saved) == end["response_sha256"] and json.loads(saved)["payload"] == entry["payload"]
    assert json.loads(saved)["output_text"] == entry["output_text"] and json.loads(saved)["settings"] == end["settings"]
    entries, head = verify_chain(collector.log.path)
    assert len(entries) == 2 and head == collector.log.head
    assert collector.budget.metered == pytest.approx(end["cost_usd"]) and collector.budget.in_flight == 0
    assert provider.requests == 1


def test_request_body_holds_only_model_input_schema_and_the_output_limit(tmp_path, versions):
    """What reaches the wire, for every stage. No sampling or reasoning parameter. Retries off, 120 second timeout,
    no redirect followed, nothing read from the environment."""
    provider = FakeProvider(served_model=FAKE_SERVED.model)
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return provider(request)

    collector = Collector(tmp_path / "run", cap_usd=prompts.RUN_CAP_USD, served=FAKE_SERVED)
    collector.sdk = fake_sdk(collector, handler)
    assert collector.sdk.max_retries == 0 and collector.sdk.timeout == TIMEOUT_SECONDS == 120.0
    http = collector.sdk._client
    assert http.follow_redirects is False and http.trust_env is False and str(collector.sdk.base_url) == "https://api.openai.com/v1/"
    version = versions[0]
    first = {}
    for role in prompts.ROLES:
        kwargs = prompts.build("1", role, version["packet"])
        first[role] = collector.fetch({"key": prompts.request_key("1", version["case_id"], "clean", role), "stage": "1", "kwargs": kwargs})
    for stage in prompts.STAGES[1:]:
        role = prompts.STAGE_ROLES[stage][0]
        kwargs = prompts.build(stage, role, version["packet"], first)
        collector.fetch({"key": prompts.request_key(stage, version["case_id"], "clean", role), "stage": stage, "kwargs": kwargs})
        assert bodies[-1]["input"] == kwargs["input"] and bodies[-1]["text"]["format"]["name"] == kwargs["text_format"].__name__
        assert list(bodies[-1]["text"]["format"]["schema"]["properties"]) == list(prompts.KEY_ORDER[kwargs["text_format"].__name__])
    assert all(set(body) == {"model", "input", "text", "max_output_tokens"} for body in bodies) and len(bodies) == 10
    assert all(body["model"] == prompts.MODEL_ALIAS and body["max_output_tokens"] == 16_384 for body in bodies)
    assert all(body["text"]["format"]["type"] == "json_schema" and body["text"]["format"]["strict"] is True for body in bodies)


def test_a_collector_outside_the_gate_needs_the_pinned_pair(tmp_path):
    with pytest.raises(ValueError, match="pinned pair"):
        Collector(tmp_path / "run", cap_usd=1.0)


def test_resume_never_redraws(make, stage1_requests):
    collector, provider = make(seed=1)
    first = {request["key"]: collector.fetch(request)["payload"] for request in stage1_requests[:6]}
    assert provider.requests == 6
    files = {key: response_path(collector.out, key).read_bytes() for key in first}

    resumed, other = make(seed=2)                                 # A provider that would answer differently.
    assert {request["key"]: resumed.fetch(request)["payload"] for request in stage1_requests[:6]} == first
    assert other.requests == 0 and len(resumed.log.entries) == 12

    lost = stage1_requests[0]["key"]
    response_path(collector.out, lost).unlink()                   # A deleted checkpoint is restored from the log.
    again, third = make(seed=3)
    assert again.fetch(stage1_requests[0])["payload"] == first[lost] and third.requests == 0
    assert response_path(collector.out, lost).read_bytes() == files[lost]

    response_path(collector.out, lost).write_bytes(files[lost].replace(b"HOLD", b"SELL").replace(b"BUY", b"SELL") + b" ")
    with pytest.raises(ValueError, match="Conflicting existing file"):
        make(seed=4)[0].fetch(stage1_requests[0])


def test_a_response_file_without_a_log_entry_is_refused(make, stage1_requests):
    collector, provider = make()
    path = response_path(collector.out, stage1_requests[0]["key"])
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    with pytest.raises(Exception, match="without a log entry"):
        collector.fetch(stage1_requests[0])
    assert provider.requests == 0


def test_log_chain_detects_edits_and_refuses_a_second_writer(make, stage1_requests, tmp_path):
    collector, _ = make()
    for request in stage1_requests[:3]:
        collector.fetch(request)
    lines = collector.log.path.read_bytes().split(b"\n")
    for broken in (b"\n".join(lines[:2] + lines[3:]), b"\n".join([lines[1], lines[0]] + lines[2:]),
                   collector.log.path.read_bytes().replace(b'"attempt":1', b'"attempt":2', 1)):
        path = tmp_path / "copy.jsonl"
        path.write_bytes(broken)
        with pytest.raises(ValueError):
            verify_chain(path)
    other = AttemptLog(collector.log.path)
    other.append("note")
    with pytest.raises(RuntimeError, match="Another writer"):
        collector.log.append("note")
    assert response_record(attempts(collector)[0]) == response_path(collector.out, stage1_requests[0]["key"]).read_bytes()


def test_key_order_of_the_raw_output_is_recorded(make, stage1_requests):
    collector, _ = make(plan=lambda number, name: "reordered" if number == 2 else None)
    assert collector.fetch(stage1_requests[0])["key_order_ok"] is True
    assert collector.fetch(stage1_requests[1])["key_order_ok"] is False        # Valid, saved, and flagged.
    assert key_order('{"b": 1, "a": {"z": 1}}') == ["b", "a"] and key_order("not json") is None and key_order("[1]") is None


# --- The served pair.
def test_served_pair_is_compared_exactly(tmp_path, stage1_requests):
    """Every response must report the pinned model string AND the pinned reasoning effort, compared exactly."""
    request = stage1_requests[0]
    alias = prompts.MODEL_ALIAS
    for number, (served, effort) in enumerate(((alias + "-2027-01-01", "none"), (alias.upper(), "none"),
                                               (alias[:-1], "none"), (alias + " ", "none"), (alias, "low"), (alias, None))):
        collector = Collector(tmp_path / f"other{number}", cap_usd=1.0, served=FAKE_SERVED)
        provider = FakeProvider(served_model=served, reasoning_effort=effort)
        collector.sdk = fake_sdk(collector, provider)
        with pytest.raises(ServedModelMismatch):          # No prefix, case, date or effort is forgiven.
            collector.fetch(request)
        assert not (collector.out / "responses").exists() and attempts(collector)[0]["outcome"] == "served_model_mismatch"
        # Another model string has unknown billing and is held; another effort under the pinned string is metered.
        assert (attempts(collector)[0]["held_usd"] > 0) == (served != alias)
    # A model that has a dated snapshot: the pinned string is the snapshot, and the bare alias is refused.
    snapshot = prompts.ServedPair("model-with-a-snapshot-2026-05-01", None)
    collector = Collector(tmp_path / "snapshot", cap_usd=1.0, served=snapshot)
    collector.sdk = fake_sdk(collector, FakeProvider(served_model=snapshot.model, reasoning_effort=None))
    assert collector.fetch(request)["served_model"] == snapshot.model
    collector = Collector(tmp_path / "bare", cap_usd=1.0, served=snapshot)
    collector.sdk = fake_sdk(collector, FakeProvider(served_model="model-with-a-snapshot", reasoning_effort=None))
    with pytest.raises(ServedModelMismatch):
        collector.fetch(request)
    assert stage1_requests[0]["kwargs"]["model"] == prompts.MODEL_ALIAS


def test_wrong_served_pair_aborts_before_anything_is_saved(make, stage1_requests):
    for action in ("other-model", "other-effort"):
        collector, provider = make(folder=action, plan=lambda number, name, action=action: action if number == 2 else None)
        collector.fetch(stage1_requests[0])
        with pytest.raises(ServedModelMismatch):
            collector.fetch(stage1_requests[1])
        assert not response_path(collector.out, stage1_requests[1]["key"]).exists()
        assert [entry["outcome"] for entry in attempts(collector)] == ["valid", "served_model_mismatch"]
        wrong = attempts(collector)[-1]
        assert "payload" not in wrong and "output_text" not in wrong and collector.log.entries[-1]["kind"] == "abort"
        if action == "other-model":                               # Its price is not the registered one.
            assert wrong["held_usd"] == HOLD_USD and wrong["cost_usd"] is None
        with pytest.raises(Stopped):                              # Nothing else is sent after the abort.
            collector.fetch(stage1_requests[2])
        assert provider.requests == 2
        assert len(list((collector.out / "responses").rglob("*.json"))) == 1


def test_a_repeated_provider_response_id_aborts_before_it_is_saved(make, stage1_requests):
    collector, provider = make(plan=lambda number, name: "repeat-id" if number == 3 else None)
    collector.fetch(stage1_requests[0])
    collector.fetch(stage1_requests[1])
    with pytest.raises(DuplicateResponseId):
        collector.fetch(stage1_requests[2])
    assert attempts(collector)[-1]["outcome"] == "duplicate_response_id"
    assert not response_path(collector.out, stage1_requests[2]["key"]).exists() and provider.requests == 3
    assert collector._counted[stage1_requests[2]["key"]] == 1                 # One failed try of that request.
    index = index_log(collector.log.entries)
    assert index["counted"][stage1_requests[2]["key"]] == 1 and len(index["response_ids"]) == 2
    assert len(index["seen_response_ids"]) == 3 and len(set(index["seen_response_ids"])) == 2


def test_a_repeated_response_id_is_cleared_asked_again_and_sealed(tmp_path, two, design_sha256):
    """After a repeated provider response id the run aborts. A written clearance starts it again: the repeated
    response was recorded as a failed try (never saved as a vote), its request is asked again under the rule of
    five tries, and the run seals with every saved response id distinct. Without a clearance the run can be
    declared unfinishable instead, and that seals too."""
    out = tmp_path / "run"
    aborted = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "repeat-id" if n == 5 else None),
                  design_sha256)
    assert aborted["status"] == "aborted" and aborted["reason"] == "DuplicateResponseId" and collect.exit_code(aborted) == 2
    repeated = next(entry for entry in verify_chain(out / "attempts.jsonl")[0] if entry.get("outcome") == "duplicate_response_id")
    assert not response_path(out, repeated["key"]).exists()
    with pytest.raises(ValueError, match="--clear-abort"):
        dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256)
    clearance = "The provider repeated a response id on 2026-12-07; that response was not saved."
    healthy = FakeProvider(served_model=FAKE_SERVED.model)
    done = dry(out, two, healthy, design_sha256, clear_abort=clearance)
    assert done["status"] == "sealed" and done["totals"]["valid"] == 362 and done["totals"]["missing"] == 0
    entries = verify_chain(out / "attempts.jsonl")[0]
    tries = [entry for entry in entries if entry["kind"] == "attempt" and entry["key"] == repeated["key"]]
    assert [entry["outcome"] for entry in tries] == ["duplicate_response_id", "valid"]
    assert [entry["attempt"] for entry in tries] == [1, 2] and tries[1]["response_id"] != repeated["response_id"]
    seal = json.loads((out / "seal.json").read_bytes())
    assert seal["assertions"]["provider_response_ids_distinct"] and seal["assertions"]["response_ids"] == 362
    stage, _, label, _ = repeated["key"].split("|")
    assert seal["outcomes_by_stage_and_version"][stage][label]["duplicate_response_id"] == 1
    stop = next(item for item in seal["aborts"] if item["reason"] == "DuplicateResponseId")
    assert stop["cleared_by"]["note"] == clearance
    collect.verify_collection(out, two)
    # The other way out: the cannot-finish seal.
    out = tmp_path / "declared"
    dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "repeat-id" if n == 5 else None),
        design_sha256)
    reason = "The provider repeated a response id on 2026-12-07; this run will not be cleared."
    sealed = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256, cannot_finish=reason)
    assert sealed["status"] == "sealed" and sealed["cannot_finish_reason"] == reason
    collect.verify_collection(out, two)


# --- Failures, holds and pauses.
def test_five_response_level_failures_make_a_response_missing(make, stage1_requests):
    script = {1: "invalid", 2: "model-refusal", 3: "incomplete", 4: "invalid", 5: "incomplete"}
    collector, provider = make(plan=lambda number, name: script.get(number))
    assert collector.fetch(stage1_requests[0]) is None
    assert provider.requests == 5 and collector.is_missing(stage1_requests[0]["key"])
    outcomes = [entry["outcome"] for entry in attempts(collector)]
    # A response cut off by the output limit is a response-level failure with its own name.
    assert outcomes == ["invalid_output", "invalid_output", "incomplete_output_limit", "invalid_output", "incomplete_output_limit"]
    assert attempts(collector)[2]["response_status"] == "incomplete"
    assert attempts(collector)[2]["incomplete_details"] == {"reason": "max_output_tokens"}
    assert attempts(collector)[1]["model_refusal"] is True
    assert all(entry["cost_usd"] > 0 and entry["response_id"] and entry["held_usd"] == 0 for entry in attempts(collector))
    assert collector.fetch(stage1_requests[0]) is None and provider.requests == 5            # No sixth attempt.
    assert not response_path(collector.out, stage1_requests[0]["key"]).exists()
    index = index_log(collector.log.entries)
    version = stage1_requests[0]["key"].split("|")[2]
    assert index["outcomes_by_stage_and_version"] == {"1": {version: {"incomplete_output_limit": 2, "invalid_output": 3}}}
    resumed, other = make()                                                                    # Still missing after a restart.
    assert resumed.fetch(stage1_requests[0]) is None and other.requests == 0


def test_holds_follow_experiment_1s_definition_of_unknown_billing(make, stage1_requests):
    """Held: no HTTP response, 408, 409, 5xx, a 2xx without metered usage. Not held: 429."""
    script = {1: 429, 2: 500, 3: "timeout"}
    pauses = []
    collector, provider = make(plan=lambda number, name: script.get(number), pauses=pauses)
    collector._consecutive_transport = -10                       # This test is about holds, not about the pause rule.
    assert collector.fetch(stage1_requests[0]) is not None
    assert [entry["outcome"] for entry in attempts(collector)] == ["transport_error"] * 3 + ["valid"]
    assert [entry["held_usd"] for entry in attempts(collector)] == [0.0, HOLD_USD, HOLD_USD, 0.0]
    assert [entry["http_status"] for entry in attempts(collector)] == [429, 500, None, 200]
    assert attempts(collector)[0]["http"][1]["error"] == {"type": "error", "code": None,
                                                         "message_sha256": sha256_bytes(b"scripted")}
    assert pauses == [2.0, 4.0, 8.0] and provider.requests == 4
    assert collector.budget.held == pytest.approx(2 * HOLD_USD) and collector.budget.in_flight == 0

    script = {1: 408, 2: 409, 3: "connect", 4: "no-usage"}
    collector, _ = make(folder="other", plan=lambda number, name: script.get(number))
    collector._consecutive_transport = -10
    assert collector.fetch(stage1_requests[0]) is not None       # A valid response without usage is kept, and held.
    assert [entry["held_usd"] for entry in attempts(collector)] == [HOLD_USD] * 4
    assert attempts(collector)[-1]["outcome"] == "valid" and attempts(collector)[-1]["cost_usd"] is None
    assert collector.budget.held == pytest.approx(4 * HOLD_USD) and collector.budget.metered == 0


def test_five_transport_failures_make_a_request_missing(make, stage1_requests):
    collector, provider = make(plan=lambda number, name: 429)
    collector._consecutive_transport = -10                       # Failures that never form a pausing streak.
    assert collector.fetch(stage1_requests[0]) is None and provider.requests == 5
    assert collector.is_missing(stage1_requests[0]["key"]) and collector.budget.held == 0
    resumed, other = make()                                      # The count survives a restart.
    assert resumed.fetch(stage1_requests[0]) is None and other.requests == 0


def test_four_consecutive_transport_failures_pause_and_the_same_command_resumes(make, stage1_requests):
    script = {3: 503, 4: 429, 5: "timeout", 6: 502}
    collector, provider = make(plan=lambda number, name: script.get(number))
    with pytest.raises(ProviderUnavailable):
        collect.run_stage(collector, stage1_requests[:10], workers=1, seed=1, stage="1")
    assert provider.requests == 6 and len(collector.valid) == 2
    assert collector.log.entries[-1]["kind"] == "abort" and collector.log.entries[-1]["reason"] == "ProviderUnavailable"
    index = index_log(collector.log.entries)
    assert index["uncleared_aborts"] == []                                     # A pause needs no clearance.
    assert index["transport"] == {} and index["transport_failures_forgiven"] == 4    # The streak counts toward nothing.
    first = {key: entry["response_id"] for key, entry in collector.valid.items()}
    held = collector.budget.held
    assert held == pytest.approx(3 * HOLD_USD)                                 # 503, timeout and 502. The 429 holds nothing.

    resumed, other = make()                                                    # A healthy provider on the second start.
    results = collect.run_stage(resumed, stage1_requests[:10], workers=1, seed=1, stage="1")
    assert all(results.values()) and other.requests == 8                       # The two saved responses are not asked again.
    assert {key: results[key]["response_id"] for key in first} == first        # No redraw.
    assert resumed.budget.held == pytest.approx(held)                          # Holds survive the restart.
    # A success between failures resets the count: three failures, a success, three failures do not pause.
    script = {1: 500, 2: 500, 3: 500, 5: 500, 6: 500, 7: 500}
    collector, provider = make(folder="reset", plan=lambda number, name: script.get(number))
    results = collect.run_stage(collector, stage1_requests[:3], workers=1, seed=1, stage="1")
    assert all(results.values()) and provider.requests == 9
    # So does a refusal: three failures, a refusal, one failure do not pause.
    script = {1: 500, 2: 500, 3: 500, 4: "invalid_prompt", 5: 500}
    collector, provider = make(folder="refusal", plan=lambda number, name: script.get(number))
    results = collect.run_stage(collector, stage1_requests[:2], workers=1, seed=1, stage="1")
    assert provider.requests == 6 and sum(entry is None for entry in results.values()) == 1
    assert not any(entry["kind"] == "abort" for entry in collector.log.entries)


def test_a_response_logged_while_a_pause_is_recorded_keeps_the_forgiveness_on_replay(make, stage1_requests, monkeypatch):
    """R-F.3 on replay. A model response that comes back while the fourth consecutive failure is turned into a pause
    is logged after the pause entry, never between, so `index_log` (every restart, the seal, the report) forgives
    exactly the failures the collector forgave. The pause is delayed here to give that response every chance."""
    import threading

    fourth_logged, valid_logged, lock, arrivals = threading.Event(), threading.Event(), threading.Lock(), [0]
    failures = [0]
    real_append, real_abort = AttemptLog.append, Collector.abort

    def append(self, kind, **fields):
        entry = real_append(self, kind, **fields)
        if kind == "attempt" and fields.get("outcome") == "transport_error":
            failures[0] += 1
            if failures[0] == CONSECUTIVE_TRANSPORT_PAUSE:
                fourth_logged.set()
        if kind == "attempt" and fields.get("outcome") == "valid":
            valid_logged.set()
        return entry

    def slow_abort(self, error):
        if isinstance(error, ProviderUnavailable):
            valid_logged.wait(timeout=1.0)
        return real_abort(self, error)

    provider = FakeProvider(served_model=FAKE_SERVED.model)

    def handler(request):
        with lock:
            arrivals[0] += 1
            number = arrivals[0]
        if number == 1:                       # Held until the fourth failure is logged, then answered.
            fourth_logged.wait(timeout=5.0)
            return provider(request)
        return httpx.Response(429, json={"error": {"message": "scripted", "type": "error"}})

    monkeypatch.setattr(AttemptLog, "append", append)
    monkeypatch.setattr(Collector, "abort", slow_abort)
    collector, _ = make()
    collector.sdk = build_sdk(TEST_KEY, collector, transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderUnavailable):
        collect.run_stage(collector, stage1_requests[:5], workers=5, seed=1, stage="1")
    entries = collector.log.entries
    kinds = [(entry["kind"], entry.get("outcome"), entry.get("reason")) for entry in entries]
    pause = kinds.index(("abort", None, "ProviderUnavailable"))
    assert ("attempt", "valid", None) in kinds[pause:], kinds         # The response came back and is logged after it.
    replay = index_log(entries)
    # The replay counts exactly what the collector counted. (A failure logged after the response, outside any
    # pausing streak, counts in both.)
    assert replay["transport"] == {key: n for key, n in collector._transport.items() if n > 0}
    assert replay["transport_failures_forgiven"] >= CONSECUTIVE_TRANSPORT_PAUSE
    assert replay["transport_failures_forgiven"] + sum(replay["transport"].values()) == replay["outcomes"]["transport_error"]
    assert not any(kind == "attempt_start" for kind, _, _ in kinds[pause:])    # Nothing starts after the pause entry.


@pytest.mark.parametrize("workers", [1, 8])
def test_an_outage_does_not_use_up_a_requests_five_tries(make, stage1_requests, workers):
    """Twelve starts during an outage, each paused by its streak; then the provider is back and nothing is missing."""
    for start in range(12):
        collector, provider = make(plan=lambda number, name: 503, delay=0.002)
        with pytest.raises(ProviderUnavailable):
            collect.run_stage(collector, stage1_requests[:12], workers=workers, seed=1, stage="1")
        assert provider.requests >= CONSECUTIVE_TRANSPORT_PAUSE
    index = index_log(collector.log.entries)
    assert index["transport"] == {} and index["transport_failures_forgiven"] == index["outcomes"]["transport_error"] >= 48
    healthy, provider = make()
    results = collect.run_stage(healthy, stage1_requests[:12], workers=workers, seed=1, stage="1")
    assert all(results.values()) and provider.requests == 12


def test_any_other_4xx_and_a_redirect_abort(make, stage1_requests):
    for status in (400, 401, 403, 404, 422, "redirect"):
        collector, provider = make(folder=f"s{status}", plan=lambda number, name, status=status: status)
        with pytest.raises(RequestRejected):
            collector.fetch(stage1_requests[0])
        assert provider.requests == 1 and attempts(collector)[0]["outcome"] == "rejected"
        assert collector.budget.held == 0 and index_log(collector.log.entries)["uncleared_aborts"][0]["reason"] == "RequestRejected"


# --- Money.
def test_spend_cannot_pass_the_cap_with_all_workers_in_flight(make, stage1_requests):
    """8 workers, each response costing three quarters of the hold, cap 6.5 holds: the bound holds at every moment."""
    usage = {"input_tokens": 0, "output_tokens": round(0.75 * HOLD_USD / PRICE_PER_MILLION["output"] * 1_000_000)}
    cost, cap = cost_usd(usage), 6.5 * HOLD_USD
    assert cost == pytest.approx(0.75 * HOLD_USD, rel=1e-3)
    collector, provider = make(cap_usd=cap, usage=usage, delay=0.01)
    with pytest.raises(BudgetExhausted):
        collect.run_stage(collector, stage1_requests, workers=8, seed=1, stage="1")
    budget = collector.budget
    assert budget.peak <= cap + 1e-9 and budget.in_flight == 0 and budget.held == 0
    assert provider.max_in_flight <= 6                           # One hold is reserved for every request in flight.
    assert provider.requests == 8                                # 7 x 0.75 + 1 fits under 6.5 holds; 8 x 0.75 + 1 does not.
    assert budget.metered == pytest.approx(provider.requests * cost)
    assert budget.metered + HOLD_USD > cap                       # It stopped only when one more could pass the cap.
    assert collector.log.entries[-1]["kind"] == "abort" and collector.log.entries[-1]["reason"] == "BudgetExhausted"
    resumed, other = make(cap_usd=cap)                           # A restart reads the spend from the log and refuses.
    assert resumed.budget.metered == pytest.approx(budget.metered)
    with pytest.raises(BudgetExhausted):
        collect.run_stage(resumed, stage1_requests, workers=8, seed=1, stage="1")
    assert other.requests == 0


def test_holds_count_against_the_cap_survive_a_restart_and_are_released_only_by_a_logged_figure(make, stage1_requests):
    cap = 4 * HOLD_USD
    collector, provider = make(cap_usd=cap, plan=lambda number, name: "timeout" if number <= 3 else None)
    collector._consecutive_transport = -10
    collector.fetch(stage1_requests[0])                          # Three timeouts, then a valid response.
    assert collector.budget.held == pytest.approx(3 * HOLD_USD) and 0 < collector.budget.metered < HOLD_USD / 4
    with pytest.raises(BudgetExhausted):                         # Three holds + the metered cost + one more hold pass four holds.
        collector.fetch(stage1_requests[1])
    assert provider.requests == 4
    collector.log.append("attempt_start", key="1|x|clean|strategy_a", stage="1", attempt=1, reserved_usd=HOLD_USD,
                         request_sha256="0" * 64)
    resumed, _ = make(cap_usd=cap)                               # An attempt that never ended is held too.
    assert resumed.budget.held == pytest.approx(4 * HOLD_USD)
    assert index_log(resumed.log.entries)["interrupted_attempts"] == 1
    reported = HOLD_USD / 2                                      # More than the log metered, less than the holds.
    resumed.log.append("hold_release", evidence="usage page read on 2026-12-07", provider_reported_spend_usd=reported)
    released, other = make(cap_usd=cap)
    assert released.budget.held == 0 and released.budget.floor == reported and released.budget.metered == 0
    assert released.fetch(stage1_requests[1]) is not None and other.requests == 1
    # The floor is never below what the log itself metered.
    index = index_log([{"kind": "attempt", "key": "1|a|clean|r", "stage": "1", "attempt": 1, "outcome": "valid", "cost_usd": 0.5},
                       {"kind": "hold_release", "seq": 1, "provider_reported_spend_usd": 0.1}])
    assert index["spend_floor_usd"] == 0.5 and index["held_usd"] == 0


def test_a_hold_release_needs_a_provider_figure_that_holds_the_metered_spend(tmp_path, two, design_sha256):
    """A provider figure below the spend this log metered comes from records that do not yet hold the metered requests,
    so it says nothing about the held ones: the release is refused, nothing is released and nothing is sent. Cached
    input tokens may be billed at a discount, so the figure is compared with the least the provider can have billed
    (cached input tokens counted as free), less one cent of reading precision."""
    expensive = {"input_tokens": 9_000, "output_tokens": 16_384}
    out, cap = tmp_path / "release", 0.5
    stopped = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, usage=expensive,
                                         plan=lambda n, _: 500 if n % 9 == 0 else None), design_sha256, cap_usd=cap)
    assert stopped["status"] == "aborted" and stopped["reason"] == "BudgetExhausted"
    index = index_log(verify_chain(out / "attempts.jsonl")[0])
    assert index["metered_usd"] > 0.3 and index["held_usd"] >= 2 * HOLD_USD
    assert index["billed_at_least_usd"] == pytest.approx(index["metered_usd"])      # No cached tokens here.
    before, provider = (out / "attempts.jsonl").read_bytes(), FakeProvider(served_model=FAKE_SERVED.model, usage=expensive)
    evidence = "Usage page read on 2026-12-07 at 20:05 UTC"
    for figure in (0.01, index["metered_usd"] - 0.011):
        with pytest.raises(ValueError, match="read them again later"):
            dry(out, two, provider, design_sha256, cap_usd=cap, release=(evidence, figure))
        assert provider.requests == 0 and (out / "attempts.jsonl").read_bytes() == before
    figure = round(index["metered_usd"] + 0.004, 2)                                 # The usage page, read to the cent.
    again = dry(out, two, provider, design_sha256, cap_usd=cap, release=(evidence, figure))
    assert again["spend"]["hold_releases"][0]["provider_reported_spend_usd"] == figure and provider.requests > 0
    assert again["spend"]["spend_floor_usd"] == pytest.approx(max(figure, index["metered_usd"]))

    # Cached input tokens: a figure below the list-price spend but above what the provider can have billed is accepted.
    log = AttemptLog(tmp_path / "cached" / "attempts.jsonl")
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000, "input_tokens_details": {"cached_tokens": 600_000}}
    assert cost_usd(usage) == pytest.approx(0.15) and billed_at_least_usd(usage) == pytest.approx(0.09)

    def stop(number):
        log.append("attempt", key=f"1|c{number}|clean|strategy_a", stage="1", attempt=1, outcome="valid", cost_usd=0.15,
                   held_usd=0.0, usage=usage)
        log.append("attempt", key=f"1|d{number}|clean|strategy_a", stage="1", attempt=1, outcome="transport_error",
                   cost_usd=None, held_usd=HOLD_USD)
        log.append("abort", reason="BudgetExhausted", detail="the spend bound")

    stop(1)
    with pytest.raises(ValueError, match="read them again later"):
        collect.clear_or_refuse(log, None, (evidence, 0.07))                        # Below 0.09 by more than a cent.
    collect.clear_or_refuse(log, None, (evidence, 0.12))
    index = index_log(log.entries)
    assert index["held_usd"] == 0 and index["spend_floor_usd"] == pytest.approx(0.15) and index["provider_confirmed_usd"] == 0.12
    stop(2)                                                                         # A later release: last figure + 0.09.
    with pytest.raises(ValueError, match="read them again later"):
        collect.clear_or_refuse(log, None, (evidence, 0.15))
    collect.clear_or_refuse(log, None, (evidence, 0.205))                           # Within a cent of 0.21.
    assert index_log(log.entries)["held_usd"] == 0 and index_log(log.entries)["uncleared_aborts"] == []


def test_the_hold_and_the_caps_are_derived_from_the_registered_constants():
    """Output limit x output price + 8,000 input tokens x input price, rounded up to the next cent. Never typed."""
    assert prompts.MAX_OUTPUT_TOKENS == 16_384 and prompts.HOLD_INPUT_TOKENS == 8_000
    assert prompts.hold_usd((0.75, 4.50)) == 0.08                # (16,384 x 4.50 + 8,000 x 0.75) / 1e6 = 0.079728.
    assert prompts.hold_usd((0.10, 0.50)) == 0.01                # The registered pair: 0.008992.
    assert prompts.hold_usd((0.75, 4.50), 1_000) == 0.02         # 0.0105 rounds up.
    assert prompts.hold_usd((1.25, 0.0)) == 0.01                 # An exact cent stays.
    assert HOLD_USD == prompts.hold_usd(prompts.PRICE_PER_MILLION_USD, prompts.MAX_OUTPUT_TOKENS) == 0.01
    assert PRICE_PER_MILLION == dict(zip(("input", "output"), prompts.PRICE_PER_MILLION_USD))
    # Metered cost uses the same pair.
    assert cost_usd({"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == pytest.approx(sum(prompts.PRICE_PER_MILLION_USD))
    entry = prompts.manifest_entry()
    assert entry["price_per_million_usd"] == list(prompts.PRICE_PER_MILLION_USD) and entry["hold_usd"] == HOLD_USD
    # Caps and refusal limits by mode, all from pinned constants, and none of them an option of the command line.
    assert collect.CAPS == {"refusal_gate": 1.0, "smoke": 2.0, "live": 40.0, "dry_run": 40.0}
    assert collect.REFUSAL_LIMITS == {"refusal_gate": 1, "smoke": 3, "live": 8, "dry_run": 8} and prompts.MAX_REFUSALS == 8
    assert collect.MAX_WORKERS == collect.DEFAULT_WORKERS == 8
    rules = collect.collection_rules()
    assert json.loads(json.dumps(rules)) == rules and rules["follow_redirects"] is False and rules["trust_env"] is False
    assert set(rules["sdk_versions"]) == {"openai", "httpx"} and rules["run"] == {"cap_usd": 40.0, "max_refusals": 8, "go_votes": 2}
    collect.check_manifest_rules({"collection_rules": rules})
    with pytest.raises(ValueError, match="collection rules"):
        collect.check_manifest_rules({"collection_rules": {**rules, "sdk_versions": {"openai": "0", "httpx": "0"}}})


def test_reservation_is_the_derived_hold_or_the_requests_own_bound(stage1_requests):
    kwargs = stage1_requests[0]["kwargs"]
    p_in, p_out = prompts.PRICE_PER_MILLION_USD
    assert reservation_usd(kwargs) == HOLD_USD
    bound = (prompts.request_bytes(kwargs) * p_in + prompts.MAX_OUTPUT_TOKENS * p_out) / 1e6
    assert bound < HOLD_USD and prompts.request_bytes(kwargs) < prompts.HOLD_INPUT_TOKENS      # A stage 1 request costs less.
    huge = {**kwargs, "input": kwargs["input"] + [{"role": "assistant", "content": "x" * 400_000}]}
    own = (prompts.request_bytes(huge) * p_in + prompts.MAX_OUTPUT_TOKENS * p_out) / 1e6
    assert own > HOLD_USD and reservation_usd(huge) == pytest.approx(own)
    with pytest.raises(ValueError):
        reservation_usd({**kwargs, "max_output_tokens": 100_000})
    with pytest.raises(ValueError):
        reservation_usd({k: v for k, v in kwargs.items() if k != "max_output_tokens"})
    # The function itself at other prices: the hold derived at those prices.
    assert reservation_usd(kwargs, {"input": 10.0, "output": 40.0}) == prompts.hold_usd((10.0, 40.0)) == 0.74


def test_budget_arithmetic():
    budget = Budget(0.25)
    budget.reserve(0.08)
    budget.finish(0.08, cost=0.002)
    budget.reserve(0.08)
    budget.finish(0.08, held=0.08)                               # Unknown billing: stays held.
    budget.reserve(0.08)
    assert budget.worst_case() == pytest.approx(0.162) and budget.in_flight == pytest.approx(0.08) and budget.flying == 1
    with pytest.raises(BudgetExhausted):                         # 0.012 metered + 0.16 held + 0.08 > 0.25.
        Budget(0.25, metered=0.012, held=0.16).reserve(0.08)
    budget.finish(0.08, cost=0.001)
    assert budget.spent() == pytest.approx(0.003) and budget.peak <= 0.25 and budget.flying == 0
    assert cost_usd(None) is None and cost_usd({"input_tokens": 5}) is None and cost_usd({"input_tokens": "5", "output_tokens": 1}) is None
    limited = Budget(1.0, refusals=1, max_refusals=2)
    limited.reserve(0.01)
    assert limited.finish(0.01, refused=True) is True            # The second refusal reaches the limit.
    with pytest.raises(RefusalLimit):
        limited.reserve(0.01)
    # The refusal concurrency bound: with 6 of 8 refusals recorded, one more request may fly besides the one dispatched.
    bounded = Budget(1.0, refusals=6, max_refusals=8)
    bounded.reserve(0.01)
    bounded.reserve(0.01)
    assert bounded.flying == 2
    bounded._changed.wait = lambda timeout=None: (_ for _ in ()).throw(TimeoutError("would wait"))
    with pytest.raises(TimeoutError):                            # A third would wait for one of the two to settle.
        bounded.reserve(0.01)


def test_attempt_limit(make, stage1_requests):
    collector, provider = make(max_attempts=3)
    for request in stage1_requests[:3]:
        collector.fetch(request)
    with pytest.raises(AttemptLimit):
        collector.fetch(stage1_requests[3])
    assert provider.requests == 3


# --- Provider refusals.
def test_a_provider_refusal_is_final_holds_nothing_and_is_never_asked_again(make, stage1_requests):
    collector, provider = make(plan=lambda number, name: "invalid_prompt" if number == 2 else None)
    results = collect.run_stage(collector, stage1_requests[:5], workers=1, seed=1, stage="1")
    refused = [key for key, entry in results.items() if entry is None]
    assert len(refused) == 1 and provider.requests == 5 and collector.is_missing(refused[0])
    entry = next(e for e in attempts(collector) if e["outcome"] == "refused")
    assert entry["http_status"] == 400 and entry["held_usd"] == 0.0 and entry["cost_usd"] is None
    # The log keeps the error type and code and the digest of the message, and the request id. Never the message.
    assert entry["http"][1]["error"] == {"type": "invalid_request_error", "code": "invalid_prompt",
                                         "message_sha256": sha256_bytes(REFUSAL_MESSAGE.encode())}
    assert REFUSAL_MESSAGE.encode() not in collector.log.path.read_bytes()
    assert entry["provider_request_id"] == "req_fake_2" and "message" not in entry and "param" not in json.dumps(entry)
    assert collector.budget.held == 0 and collector.budget.refusals == 1
    assert not response_path(collector.out, refused[0]).exists()
    registry = RefusalRegistry(collector.out / REGISTRY_NAME)
    assert [(line["request_sha256"], line["request_key"], line["provider_request_id"]) for line in registry.lines] == [
        (entry["request_sha256"], refused[0], "req_fake_2")]
    request = next(r for r in stage1_requests if r["key"] == refused[0])
    assert collector.fetch(request) is None and provider.requests == 5         # Not sent again in this run.
    resumed, other = make()                                                    # Nor after a restart.
    assert resumed.fetch(request) is None and other.requests == 0
    assert resumed.budget.refusals == 1 and list(index_log(resumed.log.entries)["refused"]) == refused


def test_the_run_stops_when_refusals_reach_the_limit(make, stage1_requests):
    refuse = {2, 4, 5, 7, 9, 10, 12, 13}
    collector, provider = make(plan=lambda number, name: "invalid_prompt" if number in refuse else None)
    with pytest.raises(RefusalLimit):
        collect.run_stage(collector, stage1_requests, workers=1, seed=1, stage="1")
    assert provider.requests == 13 and collector.budget.refusals == 8 == prompts.MAX_REFUSALS
    assert collector.log.entries[-1]["reason"] == "RefusalLimit"
    assert index_log(collector.log.entries)["uncleared_aborts"][0]["reason"] == "RefusalLimit"
    unsent = next(r for r in stage1_requests if r["key"] not in collector.valid and not collector.is_missing(r["key"]))
    with pytest.raises(Stopped):
        collector.fetch(unsent)
    assert provider.requests == 13
    resumed, other = make()                                                    # A restart sends nothing more.
    with pytest.raises(RefusalLimit):
        collect.run_stage(resumed, stage1_requests, workers=1, seed=1, stage="1")
    assert other.requests == 0


@pytest.mark.parametrize("workers", [1, 2, 4, 8])
def test_the_refusal_stop_is_exact_at_every_worker_count(make, stage1_requests, workers):
    """Every request is refused, or every other one: exactly 8 refusals are recorded and no ninth request is sent."""
    collector, provider = make(folder="all", plan=lambda number, name: "invalid_prompt", delay=0.01)
    with pytest.raises(RefusalLimit):
        collect.run_stage(collector, stage1_requests, workers=workers, seed=1, stage="1")
    assert collector.budget.refusals == provider.requests == 8 and provider.max_in_flight <= min(workers, 8)
    assert sum(entry.get("outcome") == "refused" for entry in collector.log.entries) == 8
    collector, provider = make(folder="half", plan=lambda number, name: "invalid_prompt" if number % 2 else None, delay=0.01)
    with pytest.raises(RefusalLimit):
        collect.run_stage(collector, stage1_requests, workers=workers, seed=1, stage="1")
    assert collector.budget.refusals == 8 and len(index_log(collector.log.entries)["refused"]) == 8


def test_a_crash_between_the_last_refusal_and_its_stop_entry_lets_nothing_out(tmp_path, two, design_sha256, monkeypatch):
    out = tmp_path / "run"
    real_append = AttemptLog.append

    def crash_before_the_stop_entry(self, kind, **fields):
        if kind == "abort" and fields.get("reason") == "RefusalLimit":
            raise SystemExit("power lost")
        return real_append(self, kind, **fields)

    with monkeypatch.context() as patch:
        patch.setattr(AttemptLog, "append", crash_before_the_stop_entry)
        stopped = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "invalid_prompt"),
                      design_sha256, workers=8)
    entries = verify_chain(out / "attempts.jsonl")[0]
    assert stopped["status"] == "refusal limit" and not any(entry["kind"] == "abort" for entry in entries)
    assert sum(entry.get("outcome") == "refused" for entry in entries) == 8
    healthy = FakeProvider(served_model=FAKE_SERVED.model)
    with pytest.raises(ValueError, match="cannot be cleared"):         # The log is replayed first: nothing is sent.
        dry(out, two, healthy, design_sha256, workers=8)
    entries = verify_chain(out / "attempts.jsonl")[0]
    assert healthy.requests == 0 and entries[-1]["kind"] == "abort" and entries[-1]["reason"] == "RefusalLimit"


def test_a_refused_clean_request_makes_its_placebo_twin_refused_by_identity(tmp_path, two, design_sha256):
    placebo = next(v for v in two if v["version"] == "P")
    clean = next(v for v in two if v["case_id"] == placebo["case_id"] and v["version"] == "clean")
    target = prompts.build("1", "strategy_a", clean["packet"])["input"]
    assert target == prompts.build("1", "strategy_a", placebo["packet"])["input"]
    sent = Counter()

    def refuse(content):
        refused = json.loads(content)["input"] == target
        sent["target"] += refused
        return refused

    provider = FakeProvider(served_model=FAKE_SERVED.model, refuse=refuse, delay=0.002)
    result = dry(tmp_path / "run", two, provider, design_sha256, workers=8)
    assert result["status"] == "sealed" and sent["target"] == 1                    # The bytes reached the provider once.
    assert result["totals"]["refused"] == 1 and result["totals"]["refused_by_identity"] == 1
    assert result["spend"]["refused_requests"] == 1 and result["spend"]["refused_by_identity"] == 1   # Counted once.
    seal = json.loads((tmp_path / "run" / "seal.json").read_bytes())
    pair = {prompts.request_key("1", clean["case_id"], label, "strategy_a") for label in ("clean", "P")}
    assert set(seal["refused"]) | set(seal["refused_by_identity"]) == pair
    entry = next(e for e in verify_chain(tmp_path / "run" / "attempts.jsonl")[0] if e["kind"] == "refused_by_identity")
    assert entry["request_sha256"] == prompts.request_sha256(prompts.build("1", "strategy_a", clean["packet"]))
    assert seal["outcomes_by_stage_and_version"]["1"][entry["key"].split("|")[2]]["refused_by_identity"] == 1
    # Both twins block the requests that embed them.
    blocked = set(seal["blocked"])
    assert all(prompts.request_key("2o", clean["case_id"], label, "strategy_a") in blocked for label in ("clean", "P"))


def test_a_hash_refused_in_the_gate_is_never_sent_by_the_smoke_gate_or_the_run(tmp_path, gate_versions):
    registry = tmp_path / REGISTRY_NAME
    request = collect.gate_requests(gate_versions)[0]
    refusing = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda number, name: "invalid_prompt")
    gate_collector = Collector(tmp_path / "gate", cap_usd=1.0, gate=True, mode="refusal_gate", max_refusals=1,
                               registry=registry)
    gate_collector.sdk = fake_sdk(gate_collector, refusing)
    with pytest.raises(RefusalLimit):
        gate_collector.fetch(request)
    assert refusing.requests == 1 and RefusalRegistry(registry).digests == {prompts.request_sha256(request["kwargs"])}
    for mode in ("smoke", "live"):
        provider = FakeProvider(served_model=FAKE_SERVED.model)
        collector = Collector(tmp_path / mode, cap_usd=1.0, served=FAKE_SERVED, mode=mode, registry=registry)
        collector.sdk = fake_sdk(collector, provider)
        same_bytes = {**request, "key": f"1|{mode}_case|clean|strategy_a"}
        assert collector.fetch(same_bytes) is None and provider.requests == 0 and collector.budget.refusals == 0
        assert collector.log.entries[-1]["kind"] == "refused_by_identity" and collector.is_missing(same_bytes["key"])
        again = Collector(tmp_path / mode, cap_usd=1.0, served=FAKE_SERVED, mode=mode, registry=registry)
        assert again.fetch(same_bytes) is None and len(again.log.entries) == 1        # Final across a restart.


def test_the_refusal_registry_survives_a_crash_and_guards_the_log(make, stage1_requests):
    collector, provider = make(plan=lambda number, name: "invalid_prompt" if number == 1 else None)
    assert collector.fetch(stage1_requests[0]) is None
    registry = collector.out / REGISTRY_NAME
    registry.write_bytes(registry.read_bytes() + b'{"request_sha256": "ab')           # A crash inside a registry write.
    resumed, _ = make()
    assert RefusalRegistry(registry).lines and registry.read_bytes().endswith(b"\n")
    registry.write_bytes(b"")                                                         # A registry that lost its line ...
    make()
    assert len(RefusalRegistry(registry).lines) == 1                                  # ... is restored from the log.
    lines = collector.log.path.read_bytes().split(b"\n")
    collector.log.path.write_bytes(lines[0] + b"\n")                                  # A log that lost the refusal ...
    with pytest.raises(ValueError, match="lost a refusal"):                           # ... is refused.
        make()


CRASH_SCRIPT = """
import json, os, sys
from pathlib import Path

import httpx

import collect, prompts
from client import RefusalRegistry, build_sdk
from fake_provider import FakeProvider

task = json.loads(sys.argv[1])
versions = json.loads(Path(task["versions"]).read_text())
real_add, added = RefusalRegistry.add, [0]


def add(self, **line):
    added[0] += 1
    if added[0] == task["crash_at"]:
        os._exit(17)          # The process dies after the refusal's log entry and before its registry line.
    return real_add(self, **line)


RefusalRegistry.add = add
refuse = task["refuse"]
provider = FakeProvider(served_model=prompts.MODEL_ALIAS,
                        plan=lambda n, name: "invalid_prompt" if refuse == "all" or n in refuse else None)
factory = lambda collector: build_sdk("test-key-not-a-real-key", collector, transport=httpx.MockTransport(provider))
if task["mode"] == "gate":
    collect.run_refusal_gate(Path(task["out"]), versions, sdk_factory=factory, manifest_sha256="a" * 64,
                             pause=lambda seconds: None, registry=Path(task["registry"]))
else:
    collect.run(Path(task["out"]), versions, mode="dry_run", served=prompts.ServedPair(prompts.MODEL_ALIAS, "none"),
                workers=task["workers"], sdk_factory=factory, pause=lambda seconds: None, registry=Path(task["registry"]),
                meta={"design_sha256": task["design_sha256"], "episodes": 2})
sys.exit(3)
"""


def crash_between_a_refusal_and_its_registry_line(base: Path, versions, **task) -> Path:
    """Run a collection in another process that dies at the given refusal, between its log entry and its registry
    line. Returns the registry path; the folder is `base / task["folder"]`."""
    base.mkdir(parents=True)
    (base / "versions.json").write_text(json.dumps(versions))
    (base / "crash.py").write_text(CRASH_SCRIPT)
    registry = base / REGISTRY_NAME
    task = {"versions": str(base / "versions.json"), "registry": str(registry), "out": str(base / task.pop("folder")),
            "workers": 1, **task}
    environment = {name: value for name, value in os.environ.items() if name != "OPENAI_API_KEY"}
    environment["PYTHONPATH"] = os.pathsep.join(map(str, (Path(collect.ROOT_DIR), Path(collect.__file__).parent)))
    result = subprocess.run([sys.executable, "-B", str(base / "crash.py"), json.dumps(task)], env=environment,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 17, result.stdout + result.stderr
    return registry


def refused_in(folder: Path) -> set:
    return {entry["request_sha256"] for entry in verify_chain(folder / "attempts.jsonl")[0] if entry.get("outcome") == "refused"}


def test_every_replay_restores_a_refusal_the_registry_lost_in_a_crash(tmp_path, two, design_sha256, gate_versions):
    """R-B.3 after a crash between a refusal's log entry and its registry line: every path that replays the log
    copies the refusal into the registry before anything is dispatched or sealed. The refusal-limit replay, a
    cannot-finish declaration, a gate that has already failed, and a plain restart."""
    import shutil

    # The refusal limit: eight refusals in the log, at most seven lines in the registry (with eight workers another
    # worker's line can be lost with the eighth).
    base = tmp_path / "limit"
    registry = crash_between_a_refusal_and_its_registry_line(base, two, folder="run", refuse="all", crash_at=8, workers=8,
                                                             mode="dry_run", design_sha256=design_sha256)
    assert len(refused_in(base / "run")) == 8 and len(RefusalRegistry(registry).lines) <= 7
    shutil.copytree(base, tmp_path / "declare")
    healthy = FakeProvider(served_model=FAKE_SERVED.model)
    with pytest.raises(ValueError, match="cannot be cleared"):
        dry(base / "run", two, healthy, design_sha256, workers=8, registry=registry)
    assert RefusalRegistry(registry).digests == refused_in(base / "run") and len(RefusalRegistry(registry).lines) == 8
    assert healthy.requests == 0
    # The same crash, then at once the cannot-finish declaration.
    registry = tmp_path / "declare" / REGISTRY_NAME
    sealed = dry(tmp_path / "declare" / "run", two, healthy, design_sha256, workers=8, registry=registry,
                 cannot_finish="Eight refusals on 2026-12-07; the run is sealed as it stands.")
    assert sealed["status"] == "sealed" and healthy.requests == 0
    assert RefusalRegistry(registry).digests == refused_in(tmp_path / "declare" / "run") and len(RefusalRegistry(registry).lines) == 8
    # The refusal gate: its first refusal fails it; the next start seals the failure and restores the line first.
    base = tmp_path / "gate"
    registry = crash_between_a_refusal_and_its_registry_line(base, gate_versions, folder="gate", refuse=[7], crash_at=1,
                                                             mode="gate")
    assert len(refused_in(base / "gate")) == 1 and RefusalRegistry(registry).lines == []
    failed = gate(base / "gate", gate_versions, healthy, registry=registry)
    assert failed["status"] == "failed" and healthy.requests == 0
    assert RefusalRegistry(registry).digests == refused_in(base / "gate")
    # A plain restart: the line is restored and the refused request is never sent again.
    base = tmp_path / "plain"
    registry = crash_between_a_refusal_and_its_registry_line(base, two, folder="run", refuse=[5], crash_at=1,
                                                             mode="dry_run", design_sha256=design_sha256)
    assert len(refused_in(base / "run")) == 1 and RefusalRegistry(registry).lines == []
    done = dry(base / "run", two, healthy, design_sha256, registry=registry)
    assert done["status"] == "sealed" and done["totals"]["refused"] == 1
    assert RefusalRegistry(registry).digests == refused_in(base / "run")
    assert sum(entry.get("outcome") == "refused" for entry in verify_chain(base / "run" / "attempts.jsonl")[0]) == 1


# --- The order of requests inside a stage.
def test_dispatch_order_is_a_seeded_uniform_permutation_of_the_sorted_keys(versions):
    """The order is a seeded shuffle of the sorted request keys. (An order by a hash of the request bytes would put
    every placebo directly before its byte-identical clean twin.)"""
    chosen = [v for v in versions if v["episode"] < 3]
    requests = [{"key": prompts.request_key("1", v["case_id"], v["version"], role), "stage": "1",
                 "kwargs": prompts.build("1", role, v["packet"])} for v in chosen for role in ROLES]
    first = [r["key"] for r in collect.dispatch_order(requests, 20261207, "1")]
    assert first == [r["key"] for r in collect.dispatch_order(list(reversed(requests)), 20261207, "1")]   # Input order is irrelevant.
    expected = sorted(r["key"] for r in requests)
    design_module.stream(20261207, "order|1").shuffle(expected)
    assert first == expected                                                       # The registered rule, exactly.
    assert first != [r["key"] for r in collect.dispatch_order(requests, 1, "1")]
    assert first != [r["key"] for r in collect.dispatch_order(requests, 20261207, "1w")]
    assert first != [r["key"] for r in requests] and first != sorted(first)
    with pytest.raises(ValueError):
        collect.dispatch_order(requests + requests[:1], 20261207, "1")


def _binomial_band(n: int, level: float = 0.999) -> tuple[int, int]:
    cdf, low, high = 0.0, None, None
    for k in range(n + 1):
        cdf += math.comb(n, k) / 2 ** n
        if low is None and cdf > (1 - level) / 2:
            low = k
        if high is None and cdf >= 1 - (1 - level) / 2:
            high = k
    return low, high


def _poisson_upper(mean: float, level: float = 0.999) -> int:
    k, cdf, term = 0, math.exp(-mean), math.exp(-mean)
    while cdf < level:
        k += 1
        term *= mean / k
        cdf += term
    return k


def test_placebo_and_clean_twin_fall_in_either_order_and_are_rarely_adjacent(versions):
    """Over the 960 placebo pairs of the registered plan (stages 1, 1w, 4b, 4c), the share with the placebo first
    lies inside a 99.9% binomial band around 1/2, and adjacent pairs are no more frequent than a random permutation gives."""
    first, adjacent, pairs, expected_adjacent, gaps = 0, 0, 0, 0.0, Counter()
    placebos = [v for v in versions if v["version"] == "P"]
    for stage in ("1", "1w", "4b", "4c"):
        requests, unbuilt = collect.plan_stage(stage, versions, {})
        assert not unbuilt
        position = {request["key"]: number for number, request in enumerate(collect.dispatch_order(requests, design_module.SEED, stage))}
        for version in placebos:
            for role in prompts.STAGE_ROLES[stage]:
                p = position[prompts.request_key(stage, version["case_id"], "P", role)]
                c = position[prompts.request_key(stage, version["case_id"], "clean", role)]
                first += p < c
                adjacent += abs(p - c) == 1
                gaps[stage] += abs(p - c)
                pairs += 1
                expected_adjacent += 2 / len(requests)
    low, high = _binomial_band(pairs)
    assert pairs == 960 and low <= first <= high, (first, low, high)
    assert adjacent <= _poisson_upper(expected_adjacent), (adjacent, expected_adjacent)
    assert gaps["1"] / 360 > 1000                                   # A third of the stage apart on average, not back to back.


# --- What reaches the log.
def test_no_provider_message_text_and_no_account_identifier_reaches_the_log(make, stage1_requests):
    # Made-up identifiers in the provider's formats, built from the prefixes client.py masks.
    secrets = [ORGANIZATION_PREFIX + "AbCdEf123456", PROJECT_PREFIX + "ZyXwV987654", USER_PREFIX + "Qwerty1234",
               KEY_PREFIX + PROJECT_PREFIX[:-1] + "-abcdefghijklmnop", "****wxyz"]
    rate_limit = (f"Rate limit reached for {prompts.MODEL_ALIAS} in organization {secrets[0]} project {secrets[1]} "
                  "on requests per min (RPM): Limit 500, Used 500, Requested 1.")
    access = f"Project `{secrets[1]}` does not have access to model {prompts.MODEL_ALIAS}; user {secrets[2]}."
    key_echo = f"Incorrect API key provided: {secrets[3]}{secrets[4]}."
    script = {1: (429, rate_limit), 2: (409, key_echo), 3: (403, access)}
    provider = FakeProvider(served_model=FAKE_SERVED.model)

    def handler(request):
        number = provider.requests + 1
        if number in script:
            provider.requests += 1
            status, message = script[number]
            return httpx.Response(status, json={"error": {"message": message, "type": "requests", "code": None}})
        return provider(request)

    collector, _ = make()
    collector.sdk = fake_sdk(collector, handler)
    with pytest.raises(RequestRejected):
        collector.fetch(stage1_requests[0])
    raw = collector.log.path.read_bytes()
    for text in secrets + [rate_limit, access, key_echo, "Limit 500", "Rate limit reached", "Incorrect API key"]:
        assert text.encode() not in raw, text
    errors = [entry["http"][1]["error"] for entry in attempts(collector)]
    assert errors == [{"type": "requests", "code": None, "message_sha256": sha256_bytes(text.encode())}
                      for text in (rate_limit, key_echo, access)]
    assert [entry["exception"] for entry in attempts(collector)] == ["RateLimitError", "ConflictError", "PermissionDeniedError"]
    assert not any("message" in entry for entry in attempts(collector))

    # A transport exception whose text names an account is logged by its type alone.
    def failing(request):
        raise httpx.ConnectError(f"proxy refused for {secrets[0]} {secrets[1]}", request=request)

    collector, _ = make(folder="connect")
    collector.sdk = fake_sdk(collector, failing)
    collector._consecutive_transport = -10
    assert collector.fetch(stage1_requests[0]) is None
    assert not any(secret.encode() in collector.log.path.read_bytes() for secret in secrets)
    assert {entry["exception"] for entry in attempts(collector)} == {"APIConnectionError"}
    # Every other text the log keeps (abort details, clearances, declarations, approvals) is masked.
    masked = mask(f"{rate_limit} {access} {key_echo} Bearer abc.def")
    assert not any(secret in masked for secret in secrets + ["Limit 500", "Used 500", "abc.def"])
    assert all(prefix + "[redacted]" in masked for prefix in (ORGANIZATION_PREFIX, PROJECT_PREFIX, USER_PREFIX))


def test_one_attempt_is_one_http_request(make, stage1_requests, monkeypatch, tmp_path):
    # A redirect is not followed: one request reaches the transport, and the attempt aborts as rejected.
    seen = []
    provider = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda number, name: "redirect")

    def handler(request):
        seen.append(str(request.url))
        return provider(request)

    collector, _ = make()
    collector.sdk = fake_sdk(collector, handler)
    with pytest.raises(RequestRejected):
        collector.fetch(stage1_requests[0])
    assert seen == ["https://api.openai.com/v1/responses"] and attempts(collector)[0]["http_status"] == 307
    assert not (collector.out / "responses").exists()
    # A client that did follow it would make two requests in one attempt: the collector aborts and saves nothing.
    import openai

    collector, _ = make(folder="follows")
    seen.clear()

    def redirecting(request):
        seen.append(request.url.host)
        if request.url.host == "api.openai.com":
            return httpx.Response(307, headers={"location": "https://elsewhere.invalid/v1/responses"})
        return FakeProvider(served_model=FAKE_SERVED.model)(request)

    collector.sdk = openai.OpenAI(api_key=TEST_KEY, base_url="https://api.openai.com/v1", max_retries=0,
                                  http_client=openai.DefaultHttpxClient(
                                      transport=httpx.MockTransport(redirecting), follow_redirects=True,
                                      event_hooks={"request": [collector.on_request], "response": [collector.on_response]}))
    with pytest.raises(RequestRejected, match="2 HTTP requests"):
        collector.fetch(stage1_requests[0])
    assert seen == ["api.openai.com", "elsewhere.invalid"] and attempts(collector)[0]["outcome"] == "wire_violation"
    # Each of the two requests may have run the model: the attempt holds one reservation for each.
    assert not (collector.out / "responses").exists() and attempts(collector)[0]["held_usd"] == 2 * HOLD_USD
    assert collector.budget.held == pytest.approx(2 * HOLD_USD) and collector.budget.in_flight == 0
    # So does an SDK that retries in spite of max_retries=0: a 500, then a 200, both at the pinned address.
    collector, provider = make(folder="retries", plan=lambda number, name: 500 if number == 1 else None)
    collector.sdk = collector.sdk.with_options(max_retries=1)
    with pytest.raises(RequestRejected, match="2 HTTP requests"):
        collector.fetch(stage1_requests[0])
    assert provider.requests == 2 and attempts(collector)[0]["outcome"] == "wire_violation"
    assert attempts(collector)[0]["held_usd"] == 2 * HOLD_USD and attempts(collector)[0]["cost_usd"] is None
    assert collector.budget.held == pytest.approx(2 * HOLD_USD) and collector.budget.metered == 0
    assert index_log(collector.log.entries)["held_usd"] == pytest.approx(2 * HOLD_USD)       # On replay too.
    resumed, _ = make(folder="retries")
    assert resumed.budget.held == pytest.approx(2 * HOLD_USD)
    # A proxy named in the environment is not used: the request still reaches the in-process transport.
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.invalid:3128")
    monkeypatch.setenv("ALL_PROXY", "http://proxy.invalid:3128")
    collector, provider = make(folder="proxy")
    assert collector.fetch(stage1_requests[0]) is not None and provider.requests == 1
    # The address and the account cannot be set from the environment.
    for name in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        with monkeypatch.context() as patch:
            patch.setenv(name, "https://elsewhere.invalid/v1" if name == "OPENAI_BASE_URL" else ORGANIZATION_PREFIX + "x")
            with pytest.raises(RuntimeError, match=name):
                build_sdk(TEST_KEY, collector, transport=httpx.MockTransport(provider))


# --- The refusal gate.
def test_the_refusal_gate_passes_one_request_at_a_time_and_keeps_no_decision_content(tmp_path, gate_versions):
    provider = FakeProvider(served_model=FAKE_SERVED.model, reasoning_effort="none")
    order = []

    def handler(request):
        order.append(json.loads(request.content)["input"])
        return provider(request)

    result = gate(tmp_path / "gate", gate_versions, handler)
    assert result["status"] == "passed" and result["reasons"] == [] and result["served_pair"] == FAKE_SERVED.record()
    assert provider.requests == 240 and provider.max_in_flight == 1
    requests = collect.gate_requests(gate_versions)
    assert order == [r["kwargs"]["input"] for r in requests]                       # Packet by packet, roles in order.
    assert [r["key"].split("|")[3] for r in requests[:6]] == list(ROLES) * 2
    out = tmp_path / "gate"
    result_file = json.loads((out / "gate.json").read_bytes())
    assert result_file["passed"] is True and result_file["valid"] == 240 and result_file["refused"] == 0
    assert result_file["served_pairs_returned"] == [{**FAKE_SERVED.record(), "responses": 240}]
    assert result_file["manifest_sha256"] == MANIFEST and result_file["cap_usd"] == 1.0 and result_file["max_refusals"] == 1
    by_type = result_file["valid_by_packet_type_and_role"]
    assert {label: sum(roles.values()) for label, roles in by_type.items()} == {
        "clean": 126, synthetic.RSI_COPY_NULL: 90, **{condition: 3 for condition in synthetic.CONDITIONS}}
    assert all(set(roles) == set(ROLES) and len(set(roles.values())) == 1 for roles in by_type.values())
    assert result_file["tokens"]["input"]["max"] >= result_file["tokens"]["input"]["mean"] > 0
    assert result_file["latency_seconds"]["max"] >= result_file["latency_seconds"]["mean"] >= 0
    assert 0 < result_file["metered_usd"] <= 1.0 and result_file["returned_settings"][0]["responses"] == 240
    # No decision, confidence, verification-need or other response content, in the result or in the log.
    for name in ("gate.json", "attempts.jsonl"):
        text = (out / name).read_text()
        for word in ("decision", "confidence", "verification_need", "justification", "payload", "output_text",
                     "Synthetic offline vote", "cited_signals", "risk_flags"):
            assert word not in text, (name, word)
    assert not (out / "responses").exists()
    # Sealed: a second call sends nothing and changes no file; the pinned pair is read from the seal.
    before = files_of(tmp_path)
    again = gate(out, gate_versions, provider)
    assert again["status"] == "already sealed and verified" and again["passed"] and provider.requests == 240
    assert files_of(tmp_path) == before and collect.exit_code(again) == 0
    served, digest = collect.passed_gate(out, MANIFEST, requests)
    assert served == FAKE_SERVED and digest == sha256_bytes((out / "gate.json").read_bytes())
    with pytest.raises(ValueError, match="another freeze"):
        collect.passed_gate(out, OTHER_MANIFEST, requests)
    # gate.json must rebuild from the log.
    edited = dict(result_file, valid_by_packet_type_and_role={})
    (out / "gate.json").write_bytes(canonical(edited))
    (out / "gate.sha256").write_text(sha256_bytes(canonical(edited)) + "\n")
    with pytest.raises(ValueError, match="does not rebuild"):
        collect.verify_gate(out, requests)


@pytest.mark.parametrize("case", ["refusal", "second model string", "second reasoning effort", "model the alias may not report",
                                  "invalid output", "cut off by the output limit", "refusal part in a 200 response",
                                  "HTTP error", "two transport failures", "spend"])
def test_the_refusal_gate_fails_closed(tmp_path, gate_versions, case):
    plans = {
        "refusal": (lambda n, name: "invalid_prompt" if n == 7 else None, 7),
        "second model string": (lambda n, name: "other-model" if n == 10 else None, 10),
        "second reasoning effort": (lambda n, name: "other-effort" if n == 10 else None, 10),
        "model the alias may not report": (lambda n, name: "other-model" if n == 1 else None, 1),
        # A response without a valid payload stops the gate at once (plan section 10); it is never retried.
        "invalid output": (lambda n, name: "invalid" if n == 3 else None, 3),
        "cut off by the output limit": (lambda n, name: "incomplete" if n == 5 else None, 5),
        "refusal part in a 200 response": (lambda n, name: "model-refusal" if n == 9 else None, 9),
        "HTTP error": (lambda n, name: 503 if n == 5 else None, 5),
        "two transport failures": (lambda n, name: "timeout" if n in (8, 9) else None, 9),
        "spend": (None, None),
    }
    plan, stop_at = plans[case]
    # At the output limit every response costs about 0.008 USD, so 1 USD is reached after about 123 of them.
    options = {"usage": {"input_tokens": 1_000, "output_tokens": 16_000}} if case == "spend" else {"plan": plan}
    provider = FakeProvider(served_model=FAKE_SERVED.model, **options)
    out = tmp_path / "gate"
    result = gate(out, gate_versions, provider)
    assert result["status"] == "failed" and result["reasons"], result
    if stop_at is not None:
        assert provider.requests == stop_at                       # It stopped at once.
    else:
        assert 100 < provider.requests < 240 and "BudgetExhausted" in " ".join(result["reasons"])
    result_file = json.loads((out / "gate.json").read_bytes())
    assert result_file["passed"] is False and result_file["stopped_by"] is not None
    sent = provider.requests                                      # A failed gate is final: nothing is sent again.
    again = gate(out, gate_versions, FakeProvider(served_model=FAKE_SERVED.model))
    assert again["status"] == "already sealed and verified" and again["passed"] is False and collect.exit_code(again) == 5
    assert provider.requests == sent
    with pytest.raises(ValueError, match="refusal gate failed"):
        collect.passed_gate(out, MANIFEST, collect.gate_requests(gate_versions))


def test_one_transport_failure_does_not_fail_the_gate(tmp_path, gate_versions):
    provider = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "timeout" if n == 8 else None)
    result = gate(tmp_path / "gate", gate_versions, provider)
    assert result["status"] == "passed" and provider.requests == 241


def test_a_response_without_a_valid_payload_fails_the_gate_also_after_a_crash(tmp_path, gate_versions):
    """A refusal part in a 200 response is a response without a valid payload: the gate stops at it and fails, with
    no retry. A crash between its log entry and the stop entry changes nothing: the next start sends nothing and
    seals the gate as failed."""
    first = tmp_path / "first" / "gate"
    provider = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "model-refusal" if n == 4 else None)
    result = gate(first, gate_versions, provider)
    assert result["status"] == "failed" and provider.requests == 4
    assert "attempt outcomes ['invalid_output']" in result["reasons"]
    raw = (first / "attempts.jsonl").read_bytes().split(b"\n")[:-1]
    entries = [json.loads(line) for line in raw]
    cut = next(number for number, entry in enumerate(entries) if entry.get("outcome") == "invalid_output") + 1
    assert entries[cut - 1]["model_refusal"] is True and (entries[cut]["kind"], entries[cut]["reason"]) == ("abort", "GateStop")
    crashed = tmp_path / "crashed" / "gate"
    crashed.mkdir(parents=True)
    (crashed / "attempts.jsonl").write_bytes(b"\n".join(raw[:cut]) + b"\n")      # The log as the crash left it.
    healthy = FakeProvider(served_model=FAKE_SERVED.model)
    again = gate(crashed, gate_versions, healthy)
    assert again["status"] == "failed" and healthy.requests == 0
    assert "attempt outcomes ['invalid_output']" in again["reasons"]


def test_the_refusal_gate_resumes_after_an_interrupt_and_after_a_hard_kill(tmp_path, gate_versions):
    out = tmp_path / "gate"
    provider = FakeProvider(served_model=FAKE_SERVED.model)
    paused = gate(out, gate_versions, interrupting(provider, 50))
    assert paused["status"] == "paused" and paused["reason"] == "Interrupted" and collect.exit_code(paused) == 3
    assert not (out / "gate.json").exists()
    first = provider.requests
    # A hard kill during the next attempt: an attempt_start with no end. That request is sent again and held.
    log = AttemptLog(out / "attempts.jsonl")
    nxt = collect.gate_requests(gate_versions)[first]
    log.append("attempt_start", key=nxt["key"], stage="1", attempt=1, reserved_usd=HOLD_USD,
               request_sha256=prompts.request_sha256(nxt["kwargs"]))
    second = FakeProvider(served_model=FAKE_SERVED.model)
    done = gate(out, gate_versions, second)
    assert done["status"] == "passed" and first + second.requests == 240
    result_file = json.loads((out / "gate.json").read_bytes())
    assert result_file["held_usd"] == pytest.approx(HOLD_USD) and result_file["attempts"] == 241


# --- The smoke gate.
def test_the_smoke_gate_needs_a_passed_gate_passes_once_and_never_changes_after(tmp_path, gate_versions, smoke_versions):
    requests = collect.gate_requests(gate_versions)
    with pytest.raises(ValueError, match="not sealed"):
        collect.passed_gate(tmp_path / "gate", MANIFEST, requests)
    assert gate(tmp_path / "gate", gate_versions, FakeProvider(served_model=FAKE_SERVED.model))["status"] == "passed"
    served, gate_sha256 = collect.passed_gate(tmp_path / "gate", MANIFEST, requests)
    digests = {prompts.request_sha256(r["kwargs"]) for r in requests}
    provider = FakeProvider(served_model=FAKE_SERVED.model, delay=0.001)
    options = dict(sdk_factory=factory(provider), manifest_sha256=MANIFEST, served=served, gate_sha256=gate_sha256,
                   gate_digests=digests, workers=8, registry=tmp_path / REGISTRY_NAME, pause=noop)
    out = tmp_path / "smoke"
    # A restart in the middle: four consecutive 503s pause it, and the same call resumes it.
    flaky = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 503 if 40 <= n <= 43 else None)
    paused = collect.run_smoke(out, smoke_versions, **{**options, "sdk_factory": factory(flaky), "workers": 1})
    assert paused["status"] == "paused" and paused["reason"] == "ProviderUnavailable"
    result = collect.run_smoke(out, smoke_versions, **options)
    assert result["status"] == "passed" and result["reasons"] == [] and collect.exit_code(result) == 0
    assert flaky.requests - 4 + provider.requests == 283
    report = json.loads((out / "smoke_report.json").read_bytes())
    assert report["served_pair"] == FAKE_SERVED.record() and report["gate_sha256"] == gate_sha256
    assert report["requests_sent"] == 287 and report["every_valid_output_has_the_registered_key_order"]
    assert report["assertions"]["chained_requests_checked"] == 60 + 27 + 27 + 20 and report["cap_usd"] == 2.0
    malfunctions = report["malfunctions"]
    assert malfunctions["asked_responses"] == 39 + 21 + 13 + 7 + 13 and malfunctions["asked_responses_with_suspect_fields"] == 80
    assert report["projected_registered_run_cost"]["requests"] == 21_720
    # A second call on the finished folder sends nothing and changes no file anywhere.
    before, sent = files_of(tmp_path), provider.requests
    again = collect.run_smoke(out, smoke_versions, **options)
    assert again["status"] == "already sealed and verified" and again["passed"] and provider.requests == sent
    assert files_of(tmp_path) == before
    assert collect.passed_smoke(out, MANIFEST, served, smoke_versions) == sha256_bytes((out / "smoke_report.json").read_bytes())
    with pytest.raises(ValueError, match="another pinned pair"):
        collect.passed_smoke(out, MANIFEST, prompts.ServedPair(prompts.MODEL_ALIAS, "low"), smoke_versions)
    with pytest.raises(ValueError, match="bound"):                 # A sealed smoke folder is never reused under another freeze.
        collect.run_smoke(out, smoke_versions, **{**options, "manifest_sha256": OTHER_MANIFEST})
    with pytest.raises(ValueError, match="repeats a refusal gate request"):
        collect.run_smoke(tmp_path / "smoke2", gate_versions[:20], **{**options, "gate_digests": digests})


def test_the_smoke_gate_fails_on_a_refusal_and_on_a_declared_malfunction(tmp_path, smoke_versions, monkeypatch):
    import fake_provider

    def smoke(name, provider):
        return collect.run_smoke(tmp_path / name, smoke_versions, sdk_factory=factory(provider), manifest_sha256=MANIFEST,
                                 served=FAKE_SERVED, gate_sha256=None, workers=4, registry=tmp_path / f"{name}.jsonl",
                                 pause=noop)

    refused = smoke("refused", FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "invalid_prompt" if n == 3 else None))
    assert refused["status"] == "failed" and refused["reasons"] == [
        "1 request(s) refused by the provider: a provider refusal in the smoke gate blocks the registered run"]
    report = json.loads((tmp_path / "refused" / "smoke_report.json").read_bytes())
    assert report["refusal_rule"].startswith("a provider refusal in the smoke gate blocks the registered run")
    with pytest.raises(ValueError, match="a provider refusal in the smoke gate blocks the registered run"):
        collect.passed_smoke(tmp_path / "refused", MANIFEST, FAKE_SERVED)
    # Another tool's status is not a background field; the valuation tool's status is (R5).
    monkeypatch.setattr(fake_provider, "_suspects", lambda rng, alarmed, field: ["risk_tool.status", "trend_tool.status"])
    assert smoke("other_status", FakeProvider(served_model=FAKE_SERVED.model))["status"] == "passed"
    monkeypatch.setattr(fake_provider, "_suspects", lambda rng, alarmed, field: ["valuation_tool.status"])
    failed = smoke("valuation_status", FakeProvider(served_model=FAKE_SERVED.model))
    assert failed["status"] == "failed" and failed["reasons"] == ["declared malfunction: P/E fields listed too often"]
    assert collect.exit_code(failed) == 5
    with pytest.raises(ValueError, match="smoke gate failed"):
        collect.passed_smoke(tmp_path / "valuation_status", MANIFEST, FAKE_SERVED)


# --- A folder is bound to its first start.
def test_a_dry_run_cannot_be_resumed_as_a_live_run_and_back(tmp_path, two, design_sha256):
    pausing = lambda: FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 503 if 10 <= n <= 13 else None)
    live = {"design_sha256": design_sha256, "episodes": 2, "manifest_sha256": MANIFEST}
    assert dry(tmp_path / "dry", two, pausing(), design_sha256)["status"] == "paused"
    assert dry(tmp_path / "live", two, pausing(), design_sha256, mode="live", meta=live)["status"] == "paused"
    healthy = FakeProvider(served_model=FAKE_SERVED.model)
    changes = [("dry", {"mode": "live", "meta": live}), ("live", {"mode": "dry_run"}),
               ("live", {"mode": "live", "meta": {**live, "manifest_sha256": OTHER_MANIFEST}}),
               ("live", {"mode": "live", "meta": {**live, "design_sha256": "c" * 64}}),
               ("live", {"mode": "live", "meta": {**live, "episodes": 3}}),
               ("live", {"mode": "live", "meta": live, "served": prompts.ServedPair(prompts.MODEL_ALIAS, "low")}),
               ("live", {"mode": "live", "meta": live, "cap_usd": 63.0})]
    for folder, change in changes:
        before = files_of(tmp_path / folder)
        with pytest.raises(ValueError, match="bound by its first start"):
            dry(tmp_path / folder, two, healthy, design_sha256, **change)
        assert files_of(tmp_path / folder) == before and healthy.requests == 0
    sealed = dry(tmp_path / "dry", two, healthy, design_sha256)
    assert sealed["status"] == "sealed"
    with pytest.raises(ValueError, match="bound by its first start"):           # Also once sealed.
        dry(tmp_path / "dry", two, healthy, design_sha256, mode="live", meta=live)


def test_a_dry_run_refuses_the_registered_folders(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    for out in (tmp_path / "outputs", tmp_path / "outputs" / "run", tmp_path / "outputs" / "gate",
                tmp_path / "outputs" / "smoke" / "inner"):
        with pytest.raises(ValueError, match="registered output folder"):
            collect.refuse_registered(out)
    collect.refuse_registered(tmp_path / "outputs" / "dry_run")
    # Any spelling: on a case-insensitive volume OUTPUTS/RUN is the registered run folder.
    variants = (tmp_path / "outputs" / "RUN", tmp_path / "outputs" / "Gate" / "inner", tmp_path / "OUTPUTS" / "smoke",
                tmp_path / "Outputs")
    for out in variants:
        with pytest.raises(ValueError, match="registered output folder"):
            collect.refuse_registered(out)
    for name in collect.REGISTERED:                         # Also where the folder exists (os.path.samefile).
        (tmp_path / "outputs" / name).mkdir(parents=True)
        with pytest.raises(ValueError, match="registered output folder"):
            collect.refuse_registered(tmp_path / "outputs" / name.upper())
        assert collect.registered_folder_of(tmp_path / "outputs" / name.capitalize() / "x") == name
    with pytest.raises(ValueError, match="registered output folder"):
        collect.main(["--dry-run", "--out", str(tmp_path / "outputs" / "RUN")])
    assert not (tmp_path / "outputs" / "run" / "attempts.jsonl").exists() and collect.registered_folder_of(tmp_path / "dry") is None


def test_the_seal_is_checked_against_the_log(tmp_path, two, design_sha256):
    out = tmp_path / "run"
    assert dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256, workers=8)["status"] == "sealed"
    collect.verify_collection(out, two)
    seal = json.loads((out / "seal.json").read_bytes())
    edits = {"episodes": 1, "mode": "live", "cannot_finish_reason": "edited", "missing": ["1|x|clean|strategy_a"],
             "assertions": {**seal["assertions"], "provider_response_ids_distinct": False}}
    for name, value in edits.items():
        copy = tmp_path / f"edited_{name}"
        copy.mkdir()
        for path in out.rglob("*"):
            if path.is_file():
                (copy / path.relative_to(out)).parent.mkdir(parents=True, exist_ok=True)
                (copy / path.relative_to(out)).write_bytes(path.read_bytes())
        raw = canonical({**seal, name: value})
        (copy / "seal.json").write_bytes(raw)
        (copy / "seal.sha256").write_text(sha256_bytes(raw) + "\n")      # Even with its digest recomputed.
        with pytest.raises(ValueError):
            collect.verify_collection(copy)


# --- Every terminal state has a command that ends it.
def test_a_provider_pause_may_be_ended_by_the_cannot_finish_seal_but_an_interrupt_is_resumed(tmp_path, two, design_sha256):
    out = tmp_path / "paused"
    down = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 503 if n >= 20 else None)
    assert dry(out, two, down, design_sha256)["status"] == "paused"
    reason = "The provider has been unavailable since 2026-12-07 for this account."
    sealed = dry(out, two, down, design_sha256, cannot_finish=reason)
    assert sealed["status"] == "sealed" and sealed["cannot_finish_reason"] == reason and sealed["totals"]["not_obtained"] > 300
    seal = json.loads((out / "seal.json").read_bytes())
    assert seal["declarations"][0]["reason"] == reason and seal["declarations"][0]["after_stop"]["reason"] == "ProviderUnavailable"
    assert [item["reason"] for item in seal["aborts"]] == ["ProviderUnavailable"] and seal["missing"] == []

    out = tmp_path / "interrupted"
    provider = FakeProvider(served_model=FAKE_SERVED.model)
    paused = dry(out, two, interrupting(provider, 30), design_sha256)
    assert paused["status"] == "paused" and paused["reason"] == "Interrupted"
    with pytest.raises(ValueError, match="operator interrupt"):
        dry(out, two, provider, design_sha256, cannot_finish="I would rather stop here, 2026-12-07.")
    with pytest.raises(ValueError, match="only after a stop"):
        dry(tmp_path / "fresh", two, provider, design_sha256, cannot_finish="Nothing has been started yet, 2026-12-07.")
    done = dry(out, two, provider, design_sha256)
    assert done["status"] == "sealed" and done["totals"]["valid"] == 362 and provider.requests == 362


def test_the_refusal_limit_on_the_last_outstanding_request_seals_normally(tmp_path, two, design_sha256):
    """One clean case: 18 requests. Refusing its 8 stage 1, 1w, 4b and 4c requests blocks the other 10, so the
    eighth refusal leaves nothing to send."""
    one = [next(v for v in two if v["version"] == "clean")]
    provider = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "invalid_prompt")
    stopped = dry(tmp_path / "run", one, provider, design_sha256, workers=8, meta={"design_sha256": design_sha256, "episodes": 1})
    assert stopped["status"] == "refusal limit" and provider.requests == 8
    done = dry(tmp_path / "run", one, provider, design_sha256, meta={"design_sha256": design_sha256, "episodes": 1})
    assert done["status"] == "sealed" and done["cannot_finish_reason"] is None and provider.requests == 8
    assert done["totals"] == {"planned": 18, "valid": 0, "refused": 8, "refused_by_identity": 0, "missing": 0,
                              "blocked": 10, "not_obtained": 0}


def test_the_refusal_limit_with_requests_left_ends_only_by_the_cannot_finish_seal(tmp_path, two, design_sha256):
    out = tmp_path / "run"
    provider = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "invalid_prompt" if n % 3 == 0 else None)
    stopped = dry(out, two, provider, design_sha256, workers=4)
    assert stopped["status"] == "refusal limit" and stopped["spend"]["refused_requests"] == 8
    assert collect.exit_code(stopped) == 4 and "declare-cannot-finish" in stopped["next"]
    for options in ({}, {"clear_abort": "I looked at it and want to go on, 2026-12-07."}):
        with pytest.raises(ValueError, match="cannot be cleared"):
            dry(out, two, provider, design_sha256, **options)
    # A response file lost after its log entry (a crash) is restored from the log at the seal.
    lost = next((out / "responses").rglob("*.json"))
    data = lost.read_bytes()
    lost.unlink()
    sent = provider.requests
    sealed = dry(out, two, provider, design_sha256, cannot_finish="Eight refusals on 2026-12-07. A registered revision follows.")
    assert sealed["status"] == "sealed" and provider.requests == sent and lost.read_bytes() == data


def test_an_abort_is_cleared_or_declared_and_both_reach_the_seal(tmp_path, two, design_sha256):
    out = tmp_path / "rejected"
    aborted = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 401 if n == 4 else None), design_sha256)
    assert aborted["status"] == "aborted" and aborted["reason"] == "RequestRejected" and collect.exit_code(aborted) == 2
    with pytest.raises(ValueError, match="--clear-abort"):
        dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256)
    # The clearance is accepted; the run then pauses, and the same command (clearance included) resumes it.
    clearance = "The key was rotated on 2026-12-07 and checked by hand."
    flaky = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 503 if 10 <= n <= 13 else None)
    assert dry(out, two, flaky, design_sha256, clear_abort=clearance)["status"] == "paused"
    done = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256, clear_abort=clearance)
    assert done["status"] == "sealed" and done["totals"]["valid"] == 362
    seal = json.loads((out / "seal.json").read_bytes())
    rejected = next(item for item in seal["aborts"] if item["reason"] == "RequestRejected")
    assert rejected["cleared_by"]["note"] == clearance
    assert any("Ignored --clear-abort" in note["text"] for note in seal["notes"])

    out = tmp_path / "declared"
    dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "other-model" if n == 4 else None), design_sha256)
    reason = "The alias now serves another model; this run will not be cleared. 2026-12-07."
    sealed = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256, cannot_finish=reason)
    seal = json.loads((out / "seal.json").read_bytes())
    assert sealed["cannot_finish_reason"] == reason and seal["aborts"][0]["reason"] == "ServedModelMismatch"
    assert seal["aborts"][0]["cleared_by"] is None and seal["declarations"][0]["after_stop"]["reason"] == "ServedModelMismatch"


def test_the_spend_bound_is_released_by_the_providers_figure_or_declared(tmp_path, two, design_sha256):
    cap, cheap = 3.5 * HOLD_USD, {"input_tokens": 1, "output_tokens": 1}
    for name in ("release", "declare"):
        out = tmp_path / name
        stopped = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, usage=cheap,
                                             plan=lambda n, _: "timeout" if n <= 3 else None), design_sha256, cap_usd=cap)
        assert stopped["status"] == "aborted" and stopped["reason"] == "BudgetExhausted" and "--release-holds" in stopped["next"]
        with pytest.raises(ValueError, match="--release-holds"):
            dry(out, two, FakeProvider(served_model=FAKE_SERVED.model, usage=cheap), design_sha256, cap_usd=cap,
                clear_abort="I am sure that nothing was billed for these.")
    done = dry(tmp_path / "release", two, FakeProvider(served_model=FAKE_SERVED.model, usage=cheap), design_sha256, cap_usd=cap,
               release=("Usage page read on 2026-12-07 05:00 ET: 0.00 USD.", 0.0))
    assert done["status"] == "sealed" and done["spend"]["held_usd"] == 0 and len(done["spend"]["hold_releases"]) == 1
    declared = dry(tmp_path / "declare", two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256, cap_usd=cap,
                   cannot_finish="The spend bound stopped the run on 2026-12-07.")
    assert declared["status"] == "sealed" and declared["cannot_finish_reason"]


def test_the_request_limit_of_the_smoke_gate_ends_by_the_cannot_finish_seal(tmp_path, smoke_versions, monkeypatch):
    """The limit counts distinct requests (283 are planned, so the registered 300 is a backstop); a limit of 100 is
    used here to reach it. Retries of a request, here invalid outputs, claim no new slot."""
    monkeypatch.setattr(collect, "SMOKE_MAX_REQUESTS", 100)
    flaky = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: "invalid" if n % 3 == 0 else None, delay=0.001)
    options = dict(manifest_sha256=MANIFEST, served=FAKE_SERVED, gate_sha256=None, workers=8,
                   registry=tmp_path / REGISTRY_NAME, pause=noop)
    stopped = collect.run_smoke(tmp_path / "smoke", smoke_versions, sdk_factory=factory(flaky), **options)
    # Hard at any worker count: a slot claimed by a worker that another worker's abort stops is never sent.
    assert stopped["status"] == "aborted" and stopped["reason"] == "AttemptLimit"
    distinct = {entry["key"] for entry in verify_chain(tmp_path / "smoke" / "attempts.jsonl")[0] if entry["kind"] == "attempt_start"}
    assert 100 - 8 < len(distinct) <= 100 < flaky.requests
    with pytest.raises(ValueError, match="cannot be cleared"):
        collect.run_smoke(tmp_path / "smoke", smoke_versions, sdk_factory=factory(flaky), **options)
    done = collect.run_smoke(tmp_path / "smoke", smoke_versions, sdk_factory=factory(flaky),
                             cannot_finish="The request limit stopped the smoke gate on 2026-12-07.", **options)
    assert done["status"] == "failed" and flaky.requests <= 300 and done["reasons"][0].startswith("sealed as unable to finish")


def test_transport_retries_do_not_use_up_the_smoke_gates_request_limit(tmp_path, smoke_versions):
    """A short outage that pauses the smoke gate and a 429 on every tenth request add more than 17 attempts to the
    283 planned requests. The 300 counts distinct requests, so the gate still passes; each retry stays bounded by
    its request's five tries, the pause rule and the cap."""
    def plan(number, name):
        if 40 <= number <= 43:
            return 503                                            # Four in a row: the gate pauses.
        return 429 if number % 10 == 0 else None
    flaky = FakeProvider(served_model=FAKE_SERVED.model, plan=plan)
    options = dict(manifest_sha256=MANIFEST, served=FAKE_SERVED, gate_sha256=None, workers=1,
                   registry=tmp_path / REGISTRY_NAME, pause=noop)
    paused = collect.run_smoke(tmp_path / "smoke", smoke_versions, sdk_factory=factory(flaky), **options)
    assert paused["status"] == "paused" and paused["reason"] == "ProviderUnavailable"
    done = collect.run_smoke(tmp_path / "smoke", smoke_versions, sdk_factory=factory(flaky), **options)
    assert done["status"] == "passed" and done["reasons"] == [], done
    report = json.loads((tmp_path / "smoke" / "smoke_report.json").read_bytes())
    assert report["requests_sent"] == flaky.requests > collect.SMOKE_MAX_REQUESTS and report["distinct_requests_sent"] == 283
    assert report["outcomes"]["transport_error"] == flaky.requests - 283 and report["missing"] == 0
    assert report["request_limit_counts"] == "distinct requests sent; retries do not count"


def test_crash_debris_is_repaired_and_a_cut_log_is_refused(tmp_path, two, design_sha256):
    out = tmp_path / "run"
    flaky = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 503 if 40 <= n <= 43 else None)
    assert dry(out, two, flaky, design_sha256, workers=1)["status"] == "paused"
    # A partial last line, a temporary file of an interrupted write and a file manager's own file.
    (out / "attempts.jsonl").write_bytes((out / "attempts.jsonl").read_bytes() + b'{"seq": 9999, "kind": "att')
    (out / "responses" / "1" / ".partial-abc123").write_bytes(b"{")
    (out / "responses" / ".DS_Store").write_bytes(b"\0")
    done = dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256, workers=4)
    assert done["status"] == "sealed"
    seal, _, _ = collect.verify_collection(out, two)
    assert seal["repairs"][0]["removed_bytes"] == len(b'{"seq": 9999, "kind": "att')
    assert any("temporary response files" in note["text"] for note in seal["notes"])
    assert not (out / "responses" / "1" / ".partial-abc123").exists() and list(out.glob("attempts.jsonl.partial-at-*"))
    # A log whose tail was cut after a stop is refused: the head recorded at the stop is gone.
    out = tmp_path / "cut"
    flaky = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 503 if 40 <= n <= 43 else None)
    assert dry(out, two, flaky, design_sha256, workers=1)["status"] == "paused"
    lines = (out / "attempts.jsonl").read_bytes().split(b"\n")
    (out / "attempts.jsonl").write_bytes(b"\n".join(lines[:-2]) + b"\n")
    with pytest.raises(ValueError, match="cut or rewritten"):
        dry(out, two, FakeProvider(served_model=FAKE_SERVED.model), design_sha256)


def test_ctrl_c_ends_as_a_pause_with_exit_code_3(tmp_path, monkeypatch, capsys):
    import fake_provider

    class Interrupting(fake_provider.FakeProvider):
        def __call__(self, request):
            response = super().__call__(request)
            if self.requests == 30:
                _thread.interrupt_main()
            return response

    monkeypatch.setattr(fake_provider, "FakeProvider", Interrupting)
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    command = ["--dry-run", "--episodes", "2", "--out", str(tmp_path / "dry"), "--workers", "4"]
    assert collect.main(command) == 3
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "paused" and printed["reason"] == "Interrupted" and printed["next"] == "run the same command again"
    monkeypatch.setattr(fake_provider, "FakeProvider", fake_provider.FakeProvider.__mro__[1])
    assert collect.main(command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "sealed"


def test_ctrl_c_while_a_seal_is_written_ends_as_a_pause_and_the_same_command_seals(tmp_path, monkeypatch, capsys,
                                                                                    gate_versions):
    """A Ctrl-C in the seal phase: exit 3, the next step printed, no partial seal file, and the same command seals."""
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    out = tmp_path / "dry"
    command = ["--dry-run", "--episodes", "2", "--out", str(out), "--workers", "4"]
    real_save = collect.save_once

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    def interrupting_save(name):
        def save(path, data):
            if Path(path).name == name:
                raise KeyboardInterrupt
            return real_save(path, data)
        return save

    with monkeypatch.context() as patch:                    # Before the seal entry: while the requests are checked.
        patch.setattr(collect, "check_requests", interrupt)
        assert collect.main(command) == 3
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "paused" and printed["reason"] == "Interrupted" and printed["next"] == "run the same command again"
    entries = verify_chain(out / "attempts.jsonl")[0]
    assert entries[-1]["kind"] == "abort" and entries[-1]["reason"] == "Interrupted" and not (out / "seal.json").exists()
    with monkeypatch.context() as patch:                    # After the seal entry and seal.json, before seal.sha256.
        patch.setattr(collect, "save_once", interrupting_save("seal.sha256"))
        assert collect.main(command) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "paused"
    assert verify_chain(out / "attempts.jsonl")[0][-1]["kind"] == "seal"
    assert not (out / "seal.json").exists() and not (out / "seal.sha256").exists()       # No partial seal file.
    assert collect.main(command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "sealed"
    seal, _, _ = collect.verify_collection(out)
    assert [item["reason"] for item in seal["aborts"]] == ["Interrupted"] and seal["starts"] == 1
    # The refusal gate: a Ctrl-C between gate.json and gate.sha256.
    provider = FakeProvider(served_model=FAKE_SERVED.model)
    with monkeypatch.context() as patch:
        patch.setattr(collect, "save_once", interrupting_save("gate.sha256"))
        paused = gate(tmp_path / "gate", gate_versions, provider)
    assert paused["status"] == "paused" and collect.exit_code(paused) == 3 and paused["next"] == "run the same command again"
    assert not (tmp_path / "gate" / "gate.json").exists() and not (tmp_path / "gate" / "gate.sha256").exists()
    done = gate(tmp_path / "gate", gate_versions, provider)
    assert done["status"] == "passed" and provider.requests == 240
    # Anywhere else (before a folder is opened, say), a Ctrl-C also ends as a pause.
    with monkeypatch.context() as patch:
        patch.setattr(collect.case_module, "clean_cases", interrupt)
        assert collect.main(["--dry-run", "--episodes", "2", "--out", str(tmp_path / "other")]) == 3
    assert json.loads(capsys.readouterr().out)["status"] == "paused"


# --- The command line.
def test_no_option_names_a_model_a_price_a_reasoning_setting_a_refusal_limit_or_a_cap(tmp_path, monkeypatch):
    def no_key(path):
        raise AssertionError("The key file must not be read")

    monkeypatch.setattr(collect, "_read_key", no_key)
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    env = ["--env-file", str(tmp_path / "not-a-key-file")]
    yes_a, yes_b = tmp_path / "yes_a.txt", tmp_path / "yes_b.txt"
    yes_a.write_text("GATE_YES\n")
    yes_b.write_text("I agree. GATE_YES")
    yes = ["--gate-yes", str(yes_a), str(yes_b)]
    refused_by_the_parser = [
        ["--probe", *env, *yes], ["--model", "gpt-6-luna", *env], ["--reasoning-effort", "low", "--dry-run"],
        ["--probe-requests", "5", "--dry-run"], ["--price-per-million", "0.10", "0.50", "--dry-run"],
        ["--max-refusals", "8", *env], ["--exp1-worst-case-usd", "35", *env], ["--exp1-seal", "x", *env],
        ["--cap-usd", "40", "--dry-run"], ["--dry-run", "--workers", "9"], ["--smoke", *env, *yes, "--workers", "12"],
        ["--refusal-gate", *env, *yes, "--workers", "2"], ["--refusal-gate", *env], ["--refusal-gate", *yes],
        ["--refusal-gate", *env, *yes, "--declare-cannot-finish", "a reason in words"],
        ["--smoke", *env, *yes, "--out", str(tmp_path / "x")], ["--smoke", *env, *yes, "--approval", "approved in words today"],
        env, ["--approval", "approved in words on 2026-12-07"], ["--dry-run", "--gate-yes", str(yes_a), str(yes_b)],
        ["--dry-run", "--env-file", "x"], ["--fake-seed", "3", *env, "--approval", "approved in words on 2026-12-07"],
        ["--dry-run", "--release-holds", "evidence in words"],
    ]
    for arguments in refused_by_the_parser:
        with pytest.raises(SystemExit) as exit_info:
            collect.main(arguments)
        assert exit_info.value.code == 2, arguments
    with pytest.raises(ValueError, match="registered output folder"):
        collect.main(["--dry-run", "--out", str(tmp_path / "outputs" / "run")])
    assert not (tmp_path / "outputs").exists()


def test_go_votes_need_two_voters_two_files_and_the_manifest(tmp_path):
    def vote(name, voter, **changes):
        path = tmp_path / name
        path.write_text(json.dumps({"voter": voter, "decision": collect.GO_PHRASE, "manifest_sha256": MANIFEST, **changes}))
        return path

    first, second = vote("one.json", "First Session"), vote("two.json", "second session")
    votes = collect.read_go_votes([first, second], MANIFEST)
    assert set(votes) == {"first session", "second session"} and collect.GO_PHRASE == "YES LET'S DO IT"
    copy = tmp_path / "copy.json"
    copy.write_bytes(first.read_bytes())
    for paths in ([first], [first, first], [first, copy], [first, vote("case.json", "FIRST SESSION")],
                  [first, vote("space.json", " first session ")], [first, vote("list.json", ["second"])],
                  [first, second, vote("third.json", "third")], [first, vote("no.json", "other", decision="yes")],
                  [first, vote("old.json", "other", manifest_sha256=OTHER_MANIFEST)]):
        with pytest.raises(ValueError):
            collect.read_go_votes(paths, MANIFEST)
    yes_a, yes_b, no = tmp_path / "yes_a.txt", tmp_path / "yes_b.txt", tmp_path / "no.txt"
    yes_a.write_text("GATE_YES\n")
    yes_b.write_text("I agree. GATE_YES")
    no.write_text("gate maybe")
    collect.read_gate_yes([yes_a, yes_b])
    for paths in ([yes_a, yes_a], [yes_a, no], [yes_a]):
        with pytest.raises(ValueError):
            collect.read_gate_yes(paths)


def test_the_registered_order_runs_gate_then_smoke_then_run_through_the_command_line(tmp_path, monkeypatch, capsys,
                                                                                      design_sha256):
    """Each live step refuses to start until the one before it is sealed as passed under the same manifest. The
    freeze itself is checked by freeze.py and its own tests; here `verify_freeze` stands in for it."""
    import freeze

    providers = {"now": FakeProvider(served_model=FAKE_SERVED.model)}
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    monkeypatch.setattr(freeze, "verify_freeze", lambda: (MANIFEST, {"collection_rules": collect.collection_rules(),
                                                                     "design_sha256": design_sha256}))
    monkeypatch.setattr(collect, "_read_key", lambda path: (TEST_KEY, None))
    monkeypatch.setattr(collect, "build_sdk", lambda key, collector, project=None: build_sdk(
        key, collector, transport=httpx.MockTransport(providers["now"])))
    yes_a, yes_b = tmp_path / "yes_a.txt", tmp_path / "yes_b.txt"
    yes_a.write_text("GATE_YES\n")
    yes_b.write_text("I agree. GATE_YES")
    common = ["--env-file", str(tmp_path / "unused"), "--gate-yes", str(yes_a), str(yes_b)]
    votes = []
    for voter in ("first session", "second session", "third session"):
        path = tmp_path / f"go_{voter[:5]}.json"
        path.write_text(json.dumps({"voter": voter, "decision": collect.GO_PHRASE, "manifest_sha256": MANIFEST}))
        votes.append(str(path))
    approval = "TEST APPROVAL, not a record: approved in words for this offline test."
    live = ["--env-file", str(tmp_path / "unused"), "--approval", approval, "--workers", "1",
            "--go-vote", votes[0], "--go-vote", votes[1]]

    with pytest.raises(ValueError, match="not sealed"):
        collect.main(["--smoke", *common])                                     # No gate yet.
    with pytest.raises(ValueError, match="not sealed"):
        collect.main(live)
    assert collect.main(["--refusal-gate", *common]) == 0 and providers["now"].requests == 240
    with pytest.raises(ValueError, match="no sealed report"):
        collect.main(live)                                                     # No smoke gate yet.
    assert collect.main(["--refusal-gate", *common]) == 0 and providers["now"].requests == 240      # Sealed: final.
    assert collect.main(["--smoke", *common, "--workers", "8"]) == 0 and providers["now"].requests == 240 + 283
    capsys.readouterr()
    providers["now"] = FakeProvider(served_model=FAKE_SERVED.model, plan=lambda n, name: 401)
    assert collect.main(live) == 2                                             # The run starts, and its first request is rejected.
    assert json.loads(capsys.readouterr().out)["reason"] == "RequestRejected" and providers["now"].requests == 1
    out = tmp_path / "outputs"
    start = verify_chain(out / "run" / "attempts.jsonl")[0][0]
    assert start["kind"] == "run_start" and start["mode"] == "live" and start["manifest_sha256"] == MANIFEST
    assert start["served_pair"] == FAKE_SERVED.record() and start["episodes"] == 120 and start["cap_usd"] == 40.0
    assert start["max_refusals"] == 8 and start["workers"] == 1 and start["approval"] == approval
    assert start["gate_sha256"] == sha256_bytes((out / "gate" / "gate.json").read_bytes())
    assert start["smoke_report_sha256"] == sha256_bytes((out / "smoke" / "smoke_report.json").read_bytes())
    assert len(start["go_vote_files_sha256"]) == 2 and set(start["go_votes"]) == {"first session", "second session"}
    assert TEST_KEY.encode() not in (out / "run" / "attempts.jsonl").read_bytes()
    with pytest.raises(ValueError, match="--clear-abort"):                     # The same command needs a clearance.
        collect.main(live)
    other_votes = [argument if argument != votes[1] else votes[2] for argument in live]
    with pytest.raises(ValueError, match="go_vote_files_sha256"):              # A run keeps the votes it started with.
        collect.main(other_votes + ["--clear-abort", "The key was rotated on 2026-12-07 and checked."])
    assert providers["now"].requests == 1
