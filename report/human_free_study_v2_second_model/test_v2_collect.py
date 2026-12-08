"""Collection, the missing-vote rule, the seal and tamper detection on a temporary synthetic cohort."""
import hashlib
import json
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import prompt_register
from attempt_log import AttemptLog, index_attempts
import collect_logged
from collect_logged import GO_PHRASE, clear_or_refuse, collect_run, read_go_votes, seal_collection
from integrity_v2 import checkpoint_digest, first_missing_vote, verify_collection
from logged_client import BudgetExhausted, LoggedClient, ServedModelMismatch, sha256_text
from score_v2 import score
from src import llm
from src.benchmark import prospective as study
from src.benchmark.models import BenchmarkStrategyPayload
from src.benchmark.prospective_review import public_evidence
from src.strategy_agents import STRATEGY_CONFIGS

SNAPSHOT = "fixture-model-2026-01-01"


@pytest.fixture
def frozen(tmp_path):
    market = tmp_path / "market"
    market.mkdir()
    days = pd.bdate_range("2026-01-02", periods=175)
    close = 90 + 3 * np.sin(np.arange(len(days)) / 1.4)
    pd.DataFrame({"Open": close, "High": close + 0.3, "Low": close - 0.3, "Close": close, "Volume": 1000},
                 index=days).to_csv(market / "TEST.csv")
    run = tmp_path / "study"
    study.freeze(run, market, start=days[110].date().isoformat(), end=days[174].date().isoformat(),
                 development_through="2026-05-22", episode_count=8, seed=17, model="fixture-model",
                 review_cost=0.1, fixture=True)
    protocol, identity = study._protocol(run)
    return run, protocol, identity


def payload_for(role, user_prompt):
    """A deterministic synthetic vote. It depends on the role and the evidence only."""
    number = int(hashlib.sha256(f"{role}|{user_prompt}".encode()).hexdigest(), 16)
    return {"decision": ("BUY", "HOLD", "SELL", "HOLD")[number % 4], "confidence": 4 + number % 5,
            "verification_need": ("low", "medium", "high")[number % 3], "cited_signals": ["rsi_14"], "risk_flags": [],
            "justification": "Synthetic vote derived from a hash of the supplied evidence, for offline tests.",
            "mandate_compliance_note": "Synthetic forecast given independently of execution."}


class FakeProvider:
    """In-process stand-in for the SDK client. `plan(call_number, case_id, role)` scripts failures."""

    def __init__(self, client, plan=lambda n, case_id, role: None):
        self.client, self.plan, self.calls = client, plan, []
        self.responses = SimpleNamespace(parse=self.parse)

    def parse(self, **kwargs):
        system, user = (m["content"] for m in kwargs["input"])
        case_id, role = self.client.register[(sha256_text(system), sha256_text(user))]
        self.calls.append((case_id, role))
        number = len(self.calls)
        mode = self.plan(number, case_id, role)
        self.client.on_request(SimpleNamespace(method="POST", url=SimpleNamespace(host="provider.test", path="/v1/responses")))
        status = 503 if mode == "transport" else 400 if mode == "refuse" else 200
        self.client.on_response(SimpleNamespace(status_code=status, headers={"x-request-id": f"req_{number}"}))
        if mode == "transport":
            error = RuntimeError("service unavailable")
            error.status_code = 503
            raise error
        if mode == "refuse":
            error = RuntimeError("Error code: 400 - {'error': {'code': 'invalid_prompt'}}")
            error.status_code, error.code = 400, "invalid_prompt"
            raise error
        if mode == "invalid":
            raise ValueError("The model output failed schema validation")
        return SimpleNamespace(
            id=f"resp_{number}", model="another-model" if mode == "wrong-model" else SNAPSHOT,
            created_at=1796600000 + number, status="completed", usage={"input_tokens": 700, "output_tokens": 250},
            output_parsed=BenchmarkStrategyPayload(**payload_for(role, user)))


def start(run, protocol, monkeypatch, plan=None, log=None, **options):
    rows = prompt_register.register_rows(run, protocol)
    log = log or AttemptLog(run / "private" / "attempts.jsonl")
    client = LoggedClient(log, prompt_register.as_register(rows), model_alias="fixture-model",
                          pinned_snapshot=SNAPSHOT, schema=BenchmarkStrategyPayload, **options)
    provider = FakeProvider(client, plan) if plan else FakeProvider(client)
    client.inner = provider
    monkeypatch.setattr(llm, "_CLIENT", client)
    monkeypatch.setattr(llm, "ensure_openai_api_key", lambda: "not-a-key")
    return client, log, provider


def seal(run, protocol, identity, log, **options):
    return seal_collection(run, protocol, identity, log, revision="test-revision", manifest_sha256=None,
                           pinned_snapshot=SNAPSHOT, **options)


def no_pause(seconds):
    return None


def test_register_lists_every_request_once_and_ignores_executed_actions(frozen):
    run, protocol, _ = frozen
    rows = prompt_register.register_rows(run, protocol)
    assert len(rows) == 8 * 4 * 3 and len(prompt_register.as_register(rows)) == len(rows)
    assert len({user for _, _, _, user in rows}) == 32 and len({system for _, _, system, _ in rows}) == 3
    hold = prompt_register.capture_prompts(run, protocol)
    for action in ("BUY", "SELL"):
        assert prompt_register.capture_prompts(run, protocol, executed_action=lambda step, case: action) == hold
    assert prompt_register.load(_write(run.parent / "register.csv", prompt_register.encode(rows))) == \
        prompt_register.as_register(rows)
    assert not (run / "private" / "votes").exists()


def _write(path, data):
    path.write_bytes(data)
    return path


def test_complete_collection_seals_the_same_bytes_as_the_pinned_collector(frozen, monkeypatch):
    run, protocol, identity = frozen
    twin = run.parent / "twin"
    shutil.copytree(run, twin)
    _, log, provider = start(run, protocol, monkeypatch)
    collect_run(run, protocol, identity, workers=4, pause=no_pause)
    result = seal(run, protocol, identity, log)

    def pinned_vote(role, observation, *, model):
        user = json.dumps(public_evidence(observation), sort_keys=True, allow_nan=False)
        return {"name": STRATEGY_CONFIGS[role]["name"], "strategy_key": role, **payload_for(role, user)}

    study.collect(twin, fixture_vote=pinned_vote)
    assert (run / "private/episodes.json").read_bytes() == (twin / "private/episodes.json").read_bytes()
    assert len(provider.calls) == 96 and len(set(provider.calls)) == 96
    assert (result["complete_episodes"], result["affected_episodes"], result["estimable"]) == (8, 0, True)
    assert result["attempts"]["attempts_by_outcome"] == {"valid": 96}
    assert result["attempts"]["http_requests"] == 96 and result["attempts"]["input_tokens"] == 96 * 700
    assert result["attempts"]["served_models"] == {SNAPSHOT: 96}
    assert log.entries[-1]["kind"] == "seal" and result["attempt_log_head"] == log.head
    episodes, affected, provenance = verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)
    assert affected == [] and provenance["checkpoint_digest"] == checkpoint_digest(run)
    scored = score(episodes, seed=11, replicates=200)
    assert scored["cohort"]["episodes"] == 8 and scored["estimable"] is True
    twin_log = AttemptLog(twin / "private" / "attempts.jsonl")
    with pytest.raises(ValueError, match="seals normally"):   # A complete run cannot be declared unfinished.
        seal(run, protocol, identity, AttemptLog(log.path), cannot_finish_reason="Operator would rather stop here.")
    assert twin_log.entries == []
    # Sealing again is harmless and changes nothing. The sealed log accepts no further entries.
    assert seal(run, protocol, identity, AttemptLog(log.path)) == result
    with pytest.raises(RuntimeError, match="sealed"):
        log.append("attempt", outcome="valid")


def test_interruptions_resume_and_every_attempt_is_recorded(frozen, monkeypatch):
    run, protocol, identity = frozen
    plan = lambda n, case_id, role: {3: "transport", 5: "invalid", 10: "transport"}.get(n)  # noqa: E731
    _, log, provider = start(run, protocol, monkeypatch, plan)
    collect_run(run, protocol, identity, workers=1, pause=no_pause)
    result = seal(run, protocol, identity, log)
    assert result["attempts"]["attempts_by_outcome"] == {"invalid_output": 1, "transport_error": 2, "valid": 96}
    assert len(provider.calls) == 99 and result["complete_episodes"] == 8
    index = index_attempts(log.entries)
    assert max(index["started"].values()) == 2 and sum(index["counted_failures"].values()) == 1
    assert sum(index["transport_failures"].values()) == 2
    verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)


def test_vote_that_never_validates_is_missing_and_its_episode_is_affected(frozen, monkeypatch):
    run, protocol, identity = frozen
    entry = protocol["roster"][2]
    target = (entry["case_ids"][1], "strategy_b")
    plan = lambda n, case_id, role: "invalid" if (case_id, role) == target else None  # noqa: E731
    _, log, provider = start(run, protocol, monkeypatch, plan)
    collect_run(run, protocol, identity, workers=2, pause=no_pause)
    assert provider.calls.count(target) == 5
    assert first_missing_vote(run, entry) == target
    # The episode stopped there: its later forecasts were never requested.
    assert not {case for case, _ in provider.calls} & set(entry["case_ids"][2:])
    result = seal(run, protocol, identity, log)
    assert (result["complete_episodes"], result["affected_episodes"]) == (7, 1)
    episodes, affected, _ = verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)
    assert affected == [{"episode_id": entry["spec"]["episode_id"], "ticker": "TEST",
                         "start_date": entry["spec"]["start_date"],
                         "missing": {"case_id": target[0], "role": target[1]}}]
    assert entry["spec"]["episode_id"] not in {ep["episode_id"] for ep in episodes}
    scored = score(episodes, affected=affected, seed=11, replicates=200)
    assert scored["cohort"]["episodes"] == 8 and scored["cohort"]["complete_episodes"] == 7
    assert scored["estimable"] is False  # One of eight exceeds the 5% limit.
    assert no_default_anywhere(run, target)


def test_request_with_no_model_response_twenty_times_is_missing_and_its_saved_votes_stay_checked(frozen, monkeypatch):
    run, protocol, identity = frozen
    entry = protocol["roster"][5]
    target = (entry["case_ids"][2], "strategy_a")
    plan = lambda n, case_id, role: "transport" if (case_id, role) == target else None  # noqa: E731
    _, log, provider = start(run, protocol, monkeypatch, plan, transport_cap=4, max_consecutive_transport=1000)
    collect_run(run, protocol, identity, workers=1, pause=no_pause)
    assert provider.calls.count(target) == 4
    with pytest.raises(ValueError, match="unfinished"):      # Under the production cap of 20 it is still obtainable.
        seal(run, protocol, identity, log)
    result = seal(run, protocol, identity, log, transport_cap=4)
    assert (result["complete_episodes"], result["affected_episodes"]) == (7, 1)
    episodes, incomplete, provenance = verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT,
                                                         transport_cap=4)
    assert incomplete[0]["missing"] == {"case_id": target[0], "role": target[1]}
    assert provenance["affected_episodes"] == 1 and provenance["cannot_finish_reason"] is None
    # The six votes saved before the stop are unused in scoring. Changing one is still detected.
    saved = run / "private/votes" / entry["case_ids"][0] / "strategy_b.json"
    value = json.loads(saved.read_bytes())
    value["vote"]["confidence"] = 10 if value["vote"]["confidence"] != 10 else 9
    value["vote_sha256"] = study._digest(study._json(value["vote"]))
    saved.write_bytes(study._json(value))
    with pytest.raises(ValueError):
        verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT, transport_cap=4)


def test_a_run_stopped_by_a_hard_limit_gets_a_sealed_cannot_finish_record(frozen, monkeypatch):
    run, protocol, identity = frozen
    _, log, provider = start(run, protocol, monkeypatch, max_total_attempts=30)
    with pytest.raises(BudgetExhausted):
        collect_run(run, protocol, identity, workers=1, pause=no_pause)
    assert len(provider.calls) == 30
    with pytest.raises(ValueError, match="unfinished"):
        seal(run, protocol, identity, log)
    with pytest.raises(ValueError, match="cannot be cleared"):
        clear_or_refuse(log, "The operator would like to continue anyway.")
    reason = "The attempt limit was reached after 30 attempts."
    result = seal(run, protocol, identity, log, cannot_finish_reason=reason)
    assert result["estimable"] is False and result["cannot_finish_reason"] == reason
    assert (result["complete_episodes"], result["affected_episodes"], result["unfinished_episodes"]) == (2, 0, 6)
    assert result["attempts"]["aborts"][0]["reason"] == "AttemptLimitReached"
    episodes, incomplete, provenance = verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)
    assert len(episodes) == 2 and len(incomplete) == 6 and provenance["cannot_finish_reason"] == reason
    scored = score(episodes, affected=incomplete, cannot_finish=provenance["cannot_finish_reason"],
                   seed=11, replicates=200)
    assert scored["estimable"] is False and scored["cohort"]["episodes"] == 8
    assert {step["status"] for step in scored["confirmatory_sequence"]} == {"not estimable"}


def test_after_a_wrong_snapshot_abort_a_restart_needs_a_written_logged_clearance(frozen, monkeypatch):
    run, protocol, identity = frozen
    plan = lambda n, case_id, role: "wrong-model" if n == 4 else None  # noqa: E731
    _, log, provider = start(run, protocol, monkeypatch, plan)
    with pytest.raises(ServedModelMismatch):
        collect_run(run, protocol, identity, workers=1, pause=no_pause)
    with pytest.raises(ValueError, match="clear-abort"):
        clear_or_refuse(log, None)
    with pytest.raises(ValueError, match="clear-abort"):
        clear_or_refuse(log, "ok")
    clear_or_refuse(log, "Provider confirmed the alias points at the pinned snapshot again.")
    assert log.entries[-1]["kind"] == "clearance" and log.entries[-1]["cleared_reason"] == "ServedModelMismatch"
    with pytest.raises(ValueError, match="only after the worst-case bound"):   # No release without that abort.
        clear_or_refuse(log, None, ("Usage page for the project shows 0.01 USD so far.", 0.01))
    clear_or_refuse(log, None)                                # Nothing pending any more.
    with pytest.raises(ValueError, match="no abort to clear"):
        clear_or_refuse(log, "A reason given when nothing is pending.")
    _, log, second = start(run, protocol, monkeypatch, log=AttemptLog(log.path))
    collect_run(run, protocol, identity, workers=1, pause=no_pause)
    result = seal(run, protocol, identity, log)
    assert result["attempts"]["attempts_by_outcome"] == {"served_model_mismatch": 1, "valid": 96}
    assert len(result["attempts"]["aborts"]) == 1 and len(result["attempts"]["clearances"]) == 1
    assert result["attempts"]["uncleared_aborts"] == []
    _, _, provenance = verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)
    assert provenance["attempts"]["aborts"][0]["reason"] == "ServedModelMismatch"   # The report shows it.


def test_holds_at_the_authorized_amount_are_cleared_only_by_a_release_with_the_provider_figure(frozen, monkeypatch):
    run, protocol, identity = frozen
    plan = lambda n, case_id, role: "transport" if n <= 3 else None  # noqa: E731
    _, log, provider = start(run, protocol, monkeypatch, plan, authorized_total=3.0, max_consecutive_transport=1000)
    with pytest.raises(BudgetExhausted):
        collect_run(run, protocol, identity, workers=1, pause=no_pause)
    # Three failed attempts leave three holds (1.80). A fourth attempt would need 1.80 more: 3.60 passes 3.00.
    assert log.entries[-1]["reason"] == "WorstCaseBoundReached" and len(provider.calls) == 3
    with pytest.raises(ValueError, match="release-holds"):
        clear_or_refuse(log, "A written reason alone does not release holds.")
    for evidence, figure in (("short", 0.0), ("Usage page for the project shows 80 USD.", 80.0)):
        with pytest.raises(ValueError, match="written evidence"):
            clear_or_refuse(log, None, (evidence, figure))
    clear_or_refuse(log, None, ("Usage page for the project shows 0.00 USD.", 0.0))
    kinds = [entry["kind"] for entry in log.entries[-2:]]
    assert kinds == ["hold_release", "clearance"] and log.entries[-1]["cleared_reason"] == "WorstCaseBoundReached"
    _, log, second = start(run, protocol, monkeypatch, plan=lambda n, c, r: None, log=AttemptLog(log.path),
                           authorized_total=3.0)
    collect_run(run, protocol, identity, workers=1, pause=no_pause)
    result = seal(run, protocol, identity, log)
    assert result["complete_episodes"] == 8 and len(result["attempts"]["hold_releases"]) == 1
    assert result["attempts"]["uncleared_aborts"] == []


def test_refusal_rule_resuming_the_real_situation_one_logged_refusal_then_a_clearance(frozen, monkeypatch):
    """Eleven votes, then a refusal logged as `rejected` and an abort, as on 2026-12-07. The amended collector resumes."""
    run, protocol, identity = frozen
    entry = protocol["roster"][1]
    target = (entry["case_ids"][0], "strategy_c")
    stop_after = {"n": 0}

    def first_run(n, case_id, role):
        return "old-style-refusal" if (case_id, role) == target else None

    # First run, written the way the frozen collector logged it: outcome `rejected`, then an abort.
    client, log, provider = start(run, protocol, monkeypatch)
    original = provider.parse

    def parse(**kwargs):
        system, user = (m["content"] for m in kwargs["input"])
        if client.register[(sha256_text(system), sha256_text(user))] == target:
            error = RuntimeError("Error code: 400 - {'error': {'code': 'invalid_prompt', 'message': 'flagged'}}")
            error.status_code = 400
            client.on_request(SimpleNamespace(method="POST", url=SimpleNamespace(host="provider.test", path="/v1/responses")))
            client.on_response(SimpleNamespace(status_code=400, headers={}))
            raise error
        return original(**kwargs)

    provider.responses = SimpleNamespace(parse=parse)
    monkeypatch.setattr("logged_client.classify_failure", lambda exc, events: "rejected")   # The older outcome word, as in the primary arm's log.
    with pytest.raises(Exception, match="rejected"):
        collect_run(run, protocol, identity, workers=1, pause=no_pause)
    monkeypatch.undo()
    assert log.entries[-1]["kind"] == "abort" and log.entries[-1]["reason"] == "RequestRejected"
    assert index_attempts(log.entries)["refused"] == {target: log.entries[-2]["seq"]}
    with pytest.raises(ValueError, match="clear-abort"):
        clear_or_refuse(log, None)
    clear_or_refuse(log, "Refusal rule: the provider refused this request. It is recorded as missing and not sent again.")
    # Second run under the refusal rule: the refused request must never reach the provider.
    _, log, second = start(run, protocol, monkeypatch, plan=lambda n, c, r: pytest.fail("refused request was sent")
                           if (c, r) == target else None, log=AttemptLog(log.path))
    collect_run(run, protocol, identity, workers=2, pause=no_pause)
    result = seal(run, protocol, identity, log)
    assert (result["complete_episodes"], result["affected_episodes"], result["estimable"]) == (7, 1, True)
    assert [r["case_id"] for r in result["attempts"]["provider_refusals"]] == [target[0]]
    episodes, incomplete, _ = verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)
    assert incomplete[0]["missing"] == {"case_id": target[0], "role": target[1]}
    assert not {case for case, _ in second.calls} & set(entry["case_ids"][1:])   # The episode stopped there.


def test_refusal_rule_a_refusal_during_collection_affects_one_episode_and_the_run_goes_on(frozen, monkeypatch):
    run, protocol, identity = frozen
    target = (protocol["roster"][4]["case_ids"][2], "strategy_b")
    plan = lambda n, case_id, role: "refuse" if (case_id, role) == target else None  # noqa: E731
    _, log, provider = start(run, protocol, monkeypatch, plan)
    collect_run(run, protocol, identity, workers=2, pause=no_pause)
    assert provider.calls.count(target) == 1                      # Sent once, never again.
    result = seal(run, protocol, identity, log)
    assert (result["complete_episodes"], result["affected_episodes"]) == (7, 1)
    assert result["attempts"]["attempts_by_outcome"]["provider_refusal"] == 1 and result["attempts"]["aborts"] == []
    verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)


def no_default_anywhere(run, target):
    return not (run / "private/votes" / target[0] / f"{target[1]}.json").exists()


def test_deleting_a_checkpoint_cannot_redraw_a_vote(frozen, monkeypatch):
    run, protocol, identity = frozen
    _, log, provider = start(run, protocol, monkeypatch)
    collect_run(run, protocol, identity, workers=1, pause=no_pause)
    checkpoint = sorted((run / "private/votes").rglob("*.json"))[7]
    original = checkpoint.read_bytes()
    checkpoint.rename(checkpoint.with_suffix(".set-aside"))
    # A later run, even with a provider that would now answer differently, restores the first vote.
    client, log, second = start(run, protocol, monkeypatch, log=AttemptLog(log.path))
    second.parse = None
    client.inner = SimpleNamespace(responses=SimpleNamespace(parse=lambda **kw: pytest.fail("provider was called")))
    collect_run(run, protocol, identity, workers=1, pause=no_pause)
    assert checkpoint.read_bytes() == original
    assert sum(entry["kind"] == "replay" for entry in log.entries) >= 1
    assert index_attempts(log.entries)["summary"]["attempts_started"] == 96
    checkpoint.with_suffix(".set-aside").unlink()
    seal(run, protocol, identity, log)
    verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)


def test_wrong_served_model_saves_nothing_and_blocks_the_seal(frozen, monkeypatch):
    run, protocol, identity = frozen
    plan = lambda n, case_id, role: "wrong-model" if n == 4 else None  # noqa: E731
    _, log, provider = start(run, protocol, monkeypatch, plan)
    with pytest.raises(ServedModelMismatch):
        collect_run(run, protocol, identity, workers=1, pause=no_pause)
    assert len(list((run / "private/votes").rglob("*.json"))) == 3
    rejected = provider.calls[3]
    assert not (run / "private/votes" / rejected[0] / f"{rejected[1]}.json").exists()
    with pytest.raises(ValueError, match="unfinished"):
        seal(run, protocol, identity, log)
    assert not (run / "private/episodes.json").exists()


def test_an_interrupt_stops_new_requests_and_the_run_resumes_from_the_log(frozen, monkeypatch):
    run, protocol, identity = frozen

    def interrupt_once(n, case_id, role):
        if n == 6:
            raise KeyboardInterrupt
        return None

    _, log, provider = start(run, protocol, monkeypatch, interrupt_once)
    with pytest.raises(BaseException):
        collect_run(run, protocol, identity, workers=2, pause=no_pause)
    made = len(provider.calls)
    assert made < 96 and len(list((run / "private/votes").rglob("*.json"))) < 96
    # Resume with a fresh client on the same log. Nothing already logged as valid is requested again.
    _, log, second = start(run, protocol, monkeypatch, log=AttemptLog(log.path))
    collect_run(run, protocol, identity, workers=2, pause=no_pause)
    logged_valid = set(index_attempts(log.entries)["valid"])
    assert len(logged_valid) == 96 and not (set(second.calls) & set(provider.calls[:5]))
    seal(run, protocol, identity, log)
    verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)


def test_the_run_needs_a_go_vote_from_both_agents_for_this_manifest(tmp_path):
    def write(name, **fields):
        vote = {"voter": name, "decision": GO_PHRASE, "manifest_sha256": "m" * 64, "utc": "2026-12-07T09:00:00Z"}
        (tmp_path / f"vote_{name}.json").write_text(json.dumps({**vote, **fields}))

    with pytest.raises(ValueError, match="No go vote on file from codex"):
        read_go_votes(tmp_path, "m" * 64)
    write("codex")
    with pytest.raises(ValueError, match="No go vote on file from fable"):
        read_go_votes(tmp_path, "m" * 64)
    for bad in ({"decision": "yes"}, {"decision": "NOT YET"}, {"manifest_sha256": "x" * 64}, {"voter": "codex"}):
        write("fable", **bad)
        with pytest.raises(ValueError, match="not a go for this manifest"):
            read_go_votes(tmp_path, "m" * 64)
    write("fable")
    votes = read_go_votes(tmp_path, "m" * 64)
    assert set(votes) == {"codex", "fable"} and len(votes["fable"]["vote_file_sha256"]) == 64
    with pytest.raises(ValueError, match="not a go for this manifest"):
        read_go_votes(tmp_path, "n" * 64)   # A vote for another freeze does not carry over.


@pytest.fixture
def production(frozen, monkeypatch, tmp_path):
    """Point `collect_logged.main` at the synthetic cohort and a fake provider. No real setting is used."""
    run, protocol, identity = frozen
    folder = tmp_path / "frozen-folder"
    folder.mkdir()
    (folder / "prompt_register.csv").write_bytes(prompt_register.encode(prompt_register.register_rows(run, protocol)))
    order, providers = [], []

    def fake_builder(key, client, *, timeout, project):
        order.append("client built")
        provider = FakeProvider(client)
        providers.append(provider)
        return provider

    patches = {"RUN": run, "HERE": folder, "PARENT": identity, "SERVED_MODEL_ID": SNAPSHOT,
               "MODEL_ALIAS": "fixture-model", "REASONING_EFFORT": None,
               "VOTE_FOLDER": run / "private" / "coordination",
               "verify_recall_gate": lambda run, protocol, manifest, **checks: {
                   "status": "passed", "result_sha256": "0" * 64},
               "require_source_only_imports": lambda: order.append("imports checked"),
               "verify_freeze": lambda: (order.append("freeze verified"), (protocol, "f" * 64, {}))[1],
               "verify_loaded_modules": lambda: order.append("modules checked"),
               "_read_key": lambda path: (order.append("key read"), ("not-a-key", None))[1],
               "build_openai_client": fake_builder}
    for name, value in patches.items():
        monkeypatch.setattr(collect_logged, name, value)
    monkeypatch.setattr(llm, "_CLIENT", None)
    monkeypatch.setattr(llm, "ensure_openai_api_key", lambda: "not-a-key")
    return run, protocol, identity, order, providers


def write_votes(run, manifest="f" * 64):
    folder = run / "private" / "coordination"
    folder.mkdir(parents=True, exist_ok=True)
    for voter in ("codex", "fable"):
        (folder / f"vote_{voter}.json").write_text(json.dumps(
            {"voter": voter, "decision": GO_PHRASE, "manifest_sha256": manifest, "utc": "2026-12-07T09:00:00Z"}))


APPROVAL = ["--approval", "Synthetic test record of an authorization, dated 2026-12-07.",
            "--public-commitment", "https://example.invalid/commit/0000000"]


def test_main_checks_everything_before_the_first_request_then_collects_and_seals(production, capsys):
    run, protocol, identity, order, providers = production
    with pytest.raises(ValueError, match="No go vote on file from codex"):
        collect_logged.main(APPROVAL)
    assert order == ["imports checked", "freeze verified"] and providers == []
    assert not (run / "private" / "attempts.jsonl").exists()
    write_votes(run)
    order.clear()
    assert collect_logged.main(APPROVAL + ["--workers", "2"]) == 0
    assert order == ["imports checked", "freeze verified", "key read", "client built", "modules checked"]
    assert len(providers[0].calls) == 96
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "sealed" and printed["complete_episodes"] == 8 and printed["estimable"] is True
    log = AttemptLog(run / "private" / "attempts.jsonl")
    first = log.entries[0]
    assert first["kind"] == "run_start" and first["approval"].startswith("Synthetic test record")
    assert set(first["go_votes"]) == {"codex", "fable"} and first["manifest_sha256"] == "f" * 64
    assert first["authorized_total_usd"] == collect_logged.AUTHORIZED_TOTAL and first["attempt_cap"] == 5 and first["transport_cap"] == 5
    assert first["public_commitment"] == "https://example.invalid/commit/0000000"
    assert first["recall_gate"] == {"status": "passed", "result_sha256": "0" * 64}
    assert "not-a-key" not in (run / "private" / "attempts.jsonl").read_text()
    # A later start finds the seal, verifies it and makes no request.
    assert collect_logged.main(APPROVAL) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "already sealed and verified"}
    assert len(providers) == 1


def test_main_recovers_when_the_process_died_between_the_two_seal_files(production, capsys):
    run, protocol, identity, order, providers = production
    write_votes(run)
    assert collect_logged.main(APPROVAL) == 0
    capsys.readouterr()
    private = run / "private"
    for name in ("collection_seal.json", "collection_seal.sha256"):
        (private / name).rename(private / f"{name}.set-aside")     # As if the crash came before they were written.
    assert collect_logged.main(APPROVAL) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "sealed"
    assert (private / "collection_seal.json").read_bytes() == (private / "collection_seal.json.set-aside").read_bytes()
    assert len(providers) == 1                                     # No new client and no new request.


def test_main_refuses_a_restart_after_an_abort_until_it_is_cleared_and_can_seal_cannot_finish(production, capsys,
                                                                                               monkeypatch):
    run, protocol, identity, order, providers = production
    write_votes(run)

    def builder(key, client, *, timeout, project):
        first_run = not providers
        provider = FakeProvider(client, lambda n, case_id, role: "wrong-model" if n == 2 and first_run else None)
        providers.append(provider)
        return provider

    monkeypatch.setattr(collect_logged, "build_openai_client", builder)
    assert collect_logged.main(APPROVAL + ["--workers", "1"]) == 2
    assert json.loads(capsys.readouterr().out)["reason"] == "ServedModelMismatch"
    with pytest.raises(ValueError, match="clear-abort"):
        collect_logged.main(APPROVAL)
    assert len(providers) == 1
    stopped = run.parent / "stopped-copy"
    shutil.copytree(run, stopped)
    assert collect_logged.main(APPROVAL + ["--clear-abort", "Alias confirmed back on the pinned snapshot."]) == 0
    assert json.loads(capsys.readouterr().out)["attempts"]["clearances"][0]["clears_seq"] is not None
    # The other choice, on the copy: seal the stopped run as it stands.
    monkeypatch.setattr(collect_logged, "RUN", stopped)
    monkeypatch.setattr(collect_logged, "VOTE_FOLDER", stopped / "private" / "coordination")
    assert collect_logged.main(APPROVAL + ["--declare-cannot-finish", "Provider served another snapshot."]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["estimable"] is False and printed["cannot_finish_reason"] == "Provider served another snapshot."
    assert printed["complete_episodes"] == 0 and printed["unfinished_episodes"] == 8 and len(providers) == 2


def test_seal_refuses_an_unfinished_collection_and_bad_worker_counts(frozen, monkeypatch):
    run, protocol, identity = frozen
    _, log, _ = start(run, protocol, monkeypatch)
    with pytest.raises(ValueError, match="unfinished"):
        seal(run, protocol, identity, log)
    # A run that merely has not been collected yet, or was paused, cannot be buried as "cannot finish".
    with pytest.raises(ValueError, match="only after an abort"):
        seal(run, protocol, identity, log, cannot_finish_reason="The operator would rather not continue.")
    assert not (run / "private/episodes.json").exists()
    for workers in (0, 5, True, 2.0):
        with pytest.raises(ValueError, match="workers"):
            collect_run(run, protocol, identity, workers=workers)


def test_votes_collected_outside_the_log_cannot_be_sealed(frozen, monkeypatch):
    run, protocol, identity = frozen

    def unlogged(role, observation, *, model):
        user = json.dumps(public_evidence(observation), sort_keys=True, allow_nan=False)
        return {"name": STRATEGY_CONFIGS[role]["name"], "strategy_key": role, **payload_for(role, user)}

    for entry in protocol["roster"]:
        history = study._history((run / "private/market/TEST.csv").read_bytes(), "TEST")
        study._collect_episode(run, entry, history, protocol, identity, unlogged)
    with pytest.raises(ValueError, match="No logged provider response"):
        seal(run, protocol, identity, AttemptLog(run / "private/attempts.jsonl"))
    assert not (run / "private/episodes.json").exists()


@pytest.mark.parametrize("fault", ["checkpoint", "log", "extra", "seal", "episodes", "vote-swap", "appended"])
def test_tampering_after_the_seal_is_detected(frozen, monkeypatch, fault):
    run, protocol, identity = frozen
    _, log, _ = start(run, protocol, monkeypatch)
    collect_run(run, protocol, identity, workers=4, pause=no_pause)
    seal(run, protocol, identity, log)
    verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)
    private = run / "private"
    checkpoints = sorted((private / "votes").rglob("*.json"))
    if fault == "checkpoint":
        saved = json.loads(checkpoints[0].read_bytes())
        saved["vote"]["confidence"] = 10 if saved["vote"]["confidence"] != 10 else 9
        saved["vote_sha256"] = study._digest(study._json(saved["vote"]))
        checkpoints[0].write_bytes(study._json(saved))
    elif fault == "log":
        raw = (private / "attempts.jsonl").read_bytes()
        (private / "attempts.jsonl").write_bytes(raw.replace(b'"confidence":', b'"confidence" :', 1))
    elif fault == "extra":
        shutil.copy(checkpoints[0], checkpoints[0].with_name("strategy_z.json"))
    elif fault == "seal":
        value = json.loads((private / "collection_seal.json").read_bytes())
        value["complete_episodes"] = 7
        (private / "collection_seal.json").write_bytes(study._json(value))
    elif fault == "episodes":
        value = json.loads((private / "episodes.json").read_bytes())
        value["episodes"][0]["steps"][0]["realized_outcome"] = "BUY" if \
            value["episodes"][0]["steps"][0]["realized_outcome"] != "BUY" else "SELL"
        raw = study._json(value)
        (private / "episodes.json").write_bytes(raw)
        (private / "episodes.sha256").write_text(study._digest(raw) + "\n")
    elif fault == "vote-swap":
        first, second = checkpoints[0].read_bytes(), checkpoints[3].read_bytes()
        checkpoints[0].write_bytes(second), checkpoints[3].write_bytes(first)
    elif fault == "appended":
        with (private / "attempts.jsonl").open("ab") as handle:
            handle.write(b'{"kind":"attempt"}\n')
    with pytest.raises((ValueError, KeyError)):
        verify_collection(run, protocol, identity, pinned_snapshot=SNAPSHOT)


def test_main_refuses_to_start_without_the_sealed_recall_gate(production, monkeypatch):
    run, protocol, identity, order, providers = production
    write_votes(run)
    import recall_gate

    monkeypatch.setattr(collect_logged, "verify_recall_gate", recall_gate.verify_recall_gate)
    with pytest.raises(ValueError, match="recall gate has not been run"):
        collect_logged.main(APPROVAL)
    assert providers == [] and not (run / "private" / "attempts.jsonl").exists()
