"""Replacement for `src.llm._CLIENT` that records every attempt and guards the collection.

The pinned collector calls `client.responses.parse(model=..., input=[system, user],
text_format=schema)` and keeps only `output_parsed`. This object sits in that client's
place. It is installed from outside the pinned method files, so the parent protocol digest
holds. It adds these guarantees:

1. Every attempt is written to the hash-chained attempts log, once when it starts and once
   when it ends, with the provider's response id, served model, creation time, token usage,
   request id and each HTTP exchange, so the SDK's own retries are visible. The id, model
   and usage are read from the raw body of every HTTP 200, so they are kept even when the
   SDK then fails to parse the payload.
2. A response whose served model differs from the pinned snapshot, or that comes from a
   project other than the expected one, aborts the collection before any vote is saved.
   This holds whether or not the payload is valid.
3. The first valid response for a case and role is final. A repeated request for it is
   answered from the log and never reaches the provider, so deleting a checkpoint cannot
   redraw a vote.
4. A case and role stops after ATTEMPT_CAP responses without a valid vote, or after
   TRANSPORT_CAP attempts without a model response. The vote is then missing. It never
   receives a default.
5. Requests that are not one of the registered study prompts are refused.
6. Spend is bounded twice before every dispatch: by cost estimated from logged usage, and
   by a worst-case bound that reserves the ceiling price for every request in flight and
   keeps holding it for every request whose billing is unknown.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from types import SimpleNamespace

from attempt_log import PRICE_PER_MILLION, REFUSAL_CODE, AttemptLog, index_attempts, utc_now

BASE_URL = "https://api.openai.com/v1"
ATTEMPT_CAP = 5                    # Response-level failures allowed per case and role.
TRANSPORT_CAP = 5                  # Transport-level failures allowed per case and role. Their holds are at most 1.05 USD.
MAX_TOTAL_ATTEMPTS = 2880          # Collector attempts. Twice the planned 1,440. Each may issue SDK_TRIES requests.
MAX_CONSECUTIVE_TRANSPORT_FAILURES = 4     # Across all workers. Reaching it pauses the run.
SDK_TRIES = 3                      # One request plus the pinned client's two retries.
MAX_ESTIMATED_COST = 6.00          # USD, from logged token usage. At least three times the expected cost.
AUTHORIZED_TOTAL = 7.50            # USD. The votes' worst-case bound. With the gate's 2.50 it is the 10 USD approved.
WORST_CASE_PER_REQUEST = 0.07      # USD. 128,000 output tokens at list price is 0.064, plus the fixed input.
HELD_STATUSES = (408, 409)         # With every 5xx: a model run may have preceded the error.
MAX_PROVIDER_REFUSALS = 7          # The seventh refused request stops the run for good.
_SECRET = re.compile(r"(sk-|Bearer\s+)[A-Za-z0-9_\-\*\.]+")


class CollectionAbort(RuntimeError):
    """Stops the whole collection. Nothing is saved for the request that raised it."""


class ServedModelMismatch(CollectionAbort):
    pass


class ProjectMismatch(CollectionAbort):
    pass


class SettingsMismatch(CollectionAbort):
    """A response was served with a reasoning effort other than the registered one. Its vote is not saved."""


class RequestRejected(CollectionAbort):
    """A rejected request, or a failure that cannot be classified."""


class OffProtocolRequest(CollectionAbort):
    pass


class BudgetExhausted(CollectionAbort):
    pass


class AttemptLimitReached(BudgetExhausted):
    pass


class SpendLimitReached(BudgetExhausted):
    pass


class RefusalLimitReached(CollectionAbort):
    """The provider's input filter refused too many registered requests. Never cleared."""


class WorstCaseBoundReached(BudgetExhausted):
    """Holds on requests with unknown billing fill the authorized amount. Cleared only by a logged release."""


class ProviderUnavailable(CollectionAbort):
    """Too many consecutive transport failures. The run pauses and can be resumed."""


class AttemptCapReached(RuntimeError):
    """This case and role has no vote and will get none: a cap was reached, or the provider refused it."""

    def __init__(self, case_id: str, role: str):
        super().__init__(f"Attempt cap reached for {case_id}/{role}")
        self.case_id, self.role = case_id, role


class InvalidModelOutput(RuntimeError):
    """A provider response arrived and held no valid vote. Counts toward ATTEMPT_CAP."""


class TransportFailure(RuntimeError):
    """No model response arrived. Logged. Counts toward TRANSPORT_CAP only."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mask(text) -> str:
    """Remove anything shaped like a credential before text is logged or printed."""
    return _SECRET.sub(lambda match: match.group(1) + "[redacted]", str(text))[:500]


def classify_failure(exc: BaseException, events: list) -> str:
    """Decide from the exception and the HTTP record whether a model response arrived."""
    try:
        import openai

        if isinstance(exc, openai.APIConnectionError):   # Includes timeouts, also while reading a 200 body.
            return "transport_error"
    except ImportError:  # pragma: no cover
        pass
    responses = [event for event in events if event.get("event") == "response"]
    last = responses[-1]["status"] if responses else None
    refused_code = (responses[-1].get("error") or {}).get("code") if responses else None
    if last == 400 and REFUSAL_CODE in (refused_code, getattr(exc, "code", None)):
        return "provider_refusal"           # The input filter refused it before any model run.
    if last is not None and 200 <= last < 300:
        # A 2xx whose body is not a provider record (a proxy page, a cut-off body) is no model response.
        return "transport_error" if responses[-1].get("body_error") else "invalid_output"
    status = getattr(exc, "status_code", None) or last
    if status in (408, 409, 429) or (status is not None and status >= 500):
        return "transport_error"
    if status is not None and 400 <= status < 500:
        return "rejected"
    return "unclassified"


def cost_of(tokens: dict) -> float:
    return sum(int(tokens.get(kind) or 0) * PRICE_PER_MILLION[kind] for kind in PRICE_PER_MILLION) / 1_000_000


def usage_is_metered(usage) -> bool:
    return (isinstance(usage, dict) and type(usage.get("input_tokens")) is int
            and type(usage.get("output_tokens")) is int)


def held_requests(events: list, *, final_usage=None, origin_ok: bool = True) -> int:
    """HTTP requests of one attempt whose billing is unknown. Each keeps a hold at the ceiling price.

    Held: a request with no HTTP response; a 408, 409 or 5xx response, since a model run may
    have preceded it; every 2xx response of the attempt except the one whose usage was read
    and metered from the registered model and project. An SDK retry after a timeout while
    reading a 2xx body leaves one such response per physical request, and each may be billed,
    so each holds on its own (correction of 3aefa0f4, found by the Codex thread). Not held: a
    429 or another 4xx, and the one 2xx with metered usage, which is charged at its logged cost.
    """
    requests = sum(event.get("event") == "request" for event in events)
    responses = [event for event in events if event.get("event") == "response"]
    held = max(0, requests - len(responses))
    held += sum(event["status"] in HELD_STATUSES or event["status"] >= 500 for event in responses)
    answered = [event for event in responses if 200 <= event["status"] < 300]
    held += len(answered)
    if answered and origin_ok and usage_is_metered(final_usage):
        held -= 1                    # Only the single metered response settles one physical request.
    return held


class LoggedClient:
    def __init__(self, log: AttemptLog, register: dict, *, model_alias: str, pinned_snapshot: str, schema,
                 expect_project: str | None = None, inner=None, base_url: str = BASE_URL,
                 attempt_cap: int = ATTEMPT_CAP, transport_cap: int = TRANSPORT_CAP,
                 max_total_attempts: int = MAX_TOTAL_ATTEMPTS, max_estimated_cost: float | None = None,
                 authorized_total: float | None = None,
                 max_consecutive_transport: int = MAX_CONSECUTIVE_TRANSPORT_FAILURES,
                 reasoning_effort: str | None = None, max_provider_refusals: int = MAX_PROVIDER_REFUSALS):
        # The two spend limits default to the module constants, read when the client is built.
        self.log, self.register, self.inner = log, dict(register), inner
        self.model_alias, self.pinned_snapshot, self.schema = model_alias, pinned_snapshot, schema
        self.expect_project, self.base_url = expect_project, base_url
        self.attempt_cap, self.transport_cap = attempt_cap, transport_cap
        self.max_total_attempts = max_total_attempts
        self.max_estimated_cost = MAX_ESTIMATED_COST if max_estimated_cost is None else max_estimated_cost
        self.authorized_total = AUTHORIZED_TOTAL if authorized_total is None else authorized_total
        self.max_consecutive_transport = max_consecutive_transport
        self.reasoning_effort, self.max_provider_refusals = reasoning_effort, max_provider_refusals
        self.responses = SimpleNamespace(parse=self._parse)
        self._state = threading.Condition()
        self._local = threading.local()
        self._in_flight: set = set()
        self._aborted: CollectionAbort | None = None
        self._consecutive_transport = 0
        index = index_attempts(log.entries)
        if index["duplicate_valid"]:
            raise ValueError("The attempts log holds two valid responses for one case and role")
        self._valid = {key: entry["payload"] for key, entry in index["valid"].items()}
        self._counted = dict(index["counted_failures"])
        self._transport = dict(index["transport_failures"])
        self._started = dict(index["started"])
        self._refused = set(index["refused"])
        self._total = sum(self._started.values())
        summary = index["summary"]
        self._tokens = {"input": summary["input_tokens"], "output": summary["output_tokens"]}
        # Worst-case accounting restarts at the last logged hold release, if any.
        self._floor = summary["spend_floor_usd"]
        self._tokens_since_floor = dict(summary["tokens_since_floor"])
        self._held = summary["held_requests"] + SDK_TRIES * summary["interrupted_attempts_since_floor"]
        if len(self._refused) >= self.max_provider_refusals:
            # The limit was reached by an earlier process. If it died before logging its stop, the stop is logged now.
            error = RefusalLimitReached(f"The provider refused {len(self._refused)} registered requests")
            if any(item["reason"] == "RefusalLimitReached" for item in summary["aborts"]):
                self._aborted = error
            else:
                self._abort(error)

    # httpx event hooks. They run in the thread that issued the request.
    def on_request(self, request) -> None:
        events = getattr(self._local, "events", None)
        if events is not None:
            events.append({"event": "request", "utc": utc_now(), "method": request.method,
                           "host": request.url.host, "path": request.url.path})

    def on_response(self, response) -> None:
        events = getattr(self._local, "events", None)
        if events is None:
            return
        headers = response.headers
        event = {"event": "response", "utc": utc_now(), "status": response.status_code,
                 "request_id": headers.get("x-request-id"), "project": headers.get("openai-project"),
                 "processing_ms": headers.get("openai-processing-ms")}
        events.append(event)                 # Recorded before the body is read, so a read timeout keeps it.
        if response.status_code == 400 and hasattr(response, "read"):
            try:                             # The provider's error fields, so a refusal is told from other 400s.
                response.read()
                error = json.loads(response.content).get("error") or {}
                event["error"] = {name: error.get(name) for name in ("type", "code", "param")}
            except (ValueError, AttributeError):
                pass
        if 200 <= response.status_code < 300 and hasattr(response, "read"):
            # Read the body here so the provider's own record survives a later parsing failure.
            event["body_error"] = "unread"
            response.read()
            try:
                body = json.loads(response.content)
                event["body"] = {name: body.get(name) for name in
                                 ("id", "model", "created_at", "status", "usage", "service_tier", "incomplete_details", "reasoning")}
                del event["body_error"]
            except (ValueError, AttributeError) as exc:
                event["body_error"] = type(exc).__name__

    def estimated_cost(self) -> float:
        return cost_of(self._tokens)

    def worst_case_cost(self, extra_in_flight: int = 0) -> float:
        """Metered spend, plus the ceiling price for every request that is held or still in flight."""
        pending = SDK_TRIES * (len(self._in_flight) + extra_in_flight)
        return (self._floor + cost_of(self._tokens_since_floor)
                + WORST_CASE_PER_REQUEST * (self._held + pending))

    def _abort(self, error: CollectionAbort, **fields):
        if self._aborted is None:           # The first abort is the one the run reports.
            self._aborted = error
        self.log.append("abort", reason=type(error).__name__, detail=mask(error), **fields)
        return error

    def _identify(self, kwargs):
        messages = kwargs.get("input")
        if (set(kwargs) != {"model", "input", "text_format"} or kwargs["model"] != self.model_alias
                or kwargs["text_format"] is not self.schema or not isinstance(messages, list) or len(messages) != 2
                or [m.get("role") for m in messages] != ["system", "user"]
                or not all(isinstance(m.get("content"), str) for m in messages)):
            return None, None
        hashes = (sha256_text(messages[0]["content"]), sha256_text(messages[1]["content"]))
        return self.register.get(hashes), hashes

    def _settle(self, base: dict, record: dict, events: list, usage, *, check_origin: bool) -> None:
        """Replace this attempt's in-flight reservation by its metered usage and its holds. Lock held."""
        origin_ok = not check_origin or (
            record.get("response_model") == self.pinned_snapshot
            and (self.expect_project is None or record.get("project") == self.expect_project))
        record["held_requests"] = held_requests(events, final_usage=usage, origin_ok=origin_ok)
        self._held += record["held_requests"]
        if usage_is_metered(usage):
            for kind in ("input", "output"):
                self._tokens[kind] += usage[f"{kind}_tokens"]
                if origin_ok:
                    self._tokens_since_floor[kind] += usage[f"{kind}_tokens"]

    def _check_origin(self, base: dict, record: dict):
        """Rule 2. Called with the state lock held, for every response that carried a provider record."""
        record = {name: value for name, value in record.items() if name != "message"}   # No content is kept.
        if record["response_model"] != self.pinned_snapshot:
            self.log.append("attempt", outcome="served_model_mismatch", **base, **record)
            raise self._abort(ServedModelMismatch(
                f"Served model {record['response_model']!r} is not {self.pinned_snapshot!r}"))
        if self.expect_project is not None and record["project"] != self.expect_project:
            self.log.append("attempt", outcome="project_mismatch", **base, **record)
            raise self._abort(ProjectMismatch("The response came from an unexpected project"))

    def _check_effort(self, base: dict, record: dict):
        """Rule 2, continued: the registered reasoning effort. Lock held. Applies whether or not the payload is valid."""
        record = {name: value for name, value in record.items() if name != "message"}   # No content is kept.
        effort = (record.get("reasoning") or {}).get("effort")
        if self.reasoning_effort is not None and effort != self.reasoning_effort:
            self.log.append("attempt", outcome="settings_mismatch", **base, **record)
            raise self._abort(SettingsMismatch(
                f"Reasoning effort {effort!r} is not the registered {self.reasoning_effort!r}"))

    def _parse(self, **kwargs):
        key, hashes = self._identify(kwargs)
        with self._state:
            while (self._aborted is None and self._in_flight
                   and len(self._refused) + len(self._in_flight) >= self.max_provider_refusals):
                self._state.wait()     # Exact refusal stop: in flight never exceeds the refusals still allowed.
            if self._aborted is not None:
                raise type(self._aborted)(str(self._aborted))
            if key is None:
                raise self._abort(OffProtocolRequest("The request is not a registered study prompt"))
            case_id, role = key
            if key in self._valid:
                self.log.append("replay", case_id=case_id, role=role)
                return SimpleNamespace(output_parsed=self.schema.model_validate(self._valid[key]), replayed=True)
            if (key in self._refused or self._counted.get(key, 0) >= self.attempt_cap
                    or self._transport.get(key, 0) >= self.transport_cap):
                self.log.append("cap_refused", case_id=case_id, role=role)
                raise AttemptCapReached(case_id, role)
            if key in self._in_flight:
                raise self._abort(OffProtocolRequest(f"Concurrent duplicate request for {case_id}/{role}"))
            if self._total >= self.max_total_attempts:
                raise self._abort(AttemptLimitReached(f"{self._total} attempts reached the limit"))
            if self.estimated_cost() >= self.max_estimated_cost:
                raise self._abort(SpendLimitReached(f"Estimated spend reached {self.max_estimated_cost:.2f} USD"))
            if self.worst_case_cost(extra_in_flight=1) > self.authorized_total + 1e-9:
                raise self._abort(WorstCaseBoundReached(
                    f"Worst-case spend would pass the authorized {self.authorized_total:.2f} USD"))
            self._in_flight.add(key)
            self._started[key] = self._started.get(key, 0) + 1
            self._total += 1
            base = {"case_id": case_id, "role": role, "attempt": self._started[key]}
            self.log.append("attempt_start", model_requested=kwargs["model"], system_prompt_sha256=hashes[0],
                            user_prompt_sha256=hashes[1], base_url=self.base_url, **base)
        events = self._local.events = []
        try:
            try:
                response = self.inner.responses.parse(**kwargs)
            except Exception as exc:  # noqa: BLE001 - every failure is classified and logged
                outcome = classify_failure(exc, events)
                answered = next((e for e in reversed(events) if e.get("event") == "response" and "body" in e), None)
                body = (answered or {}).get("body") or {}
                record = {"exception": type(exc).__name__, "message": mask(exc), "http": events}
                if answered is not None:
                    record.update({"response_id": body.get("id"), "response_model": body.get("model"),
                                   "response_created_at": body.get("created_at"),
                                   "response_status": body.get("status"), "usage": body.get("usage"),
                                   "service_tier": body.get("service_tier"), "reasoning": body.get("reasoning"),
                                   "request_id": answered.get("request_id"),
                                   "project": answered.get("project")})
                with self._state:
                    self._settle(base, record, events, body.get("usage"), check_origin=answered is not None)
                    if outcome == "invalid_output":
                        if answered is not None:
                            self._check_origin(base, record)      # Rule 2 comes before rule 3.
                            self._check_effort(base, record)
                        self.log.append("attempt", outcome=outcome, **base, **record)
                        self._counted[key] = self._counted.get(key, 0) + 1
                        self._consecutive_transport = 0
                        raise InvalidModelOutput(f"{case_id}/{role}: {type(exc).__name__}") from exc
                    self.log.append("attempt", outcome=outcome, **base, **record)
                    if outcome == "provider_refusal":
                        self._refused.add(key)          # Final. This request is never sent again.
                        self._consecutive_transport = 0
                        if len(self._refused) >= self.max_provider_refusals:
                            raise self._abort(RefusalLimitReached(
                                f"The provider refused {len(self._refused)} registered requests")) from exc
                        raise AttemptCapReached(case_id, role) from exc
                    if outcome == "transport_error":
                        self._transport[key] = self._transport.get(key, 0) + 1
                        self._consecutive_transport += 1
                        if self._consecutive_transport >= self.max_consecutive_transport:
                            raise self._abort(ProviderUnavailable(
                                f"{self._consecutive_transport} consecutive transport failures")) from exc
                        raise TransportFailure(f"{case_id}/{role}: {type(exc).__name__}") from exc
                    raise self._abort(RequestRejected(f"{case_id}/{role}: {outcome} {type(exc).__name__}")) from exc
            usage = getattr(response, "usage", None)
            usage = usage.model_dump() if hasattr(usage, "model_dump") else (usage if isinstance(usage, dict) else None)
            reasoning = getattr(response, "reasoning", None)
            last = next((e for e in reversed(events) if e.get("event") == "response"), {})
            record = {
                "response_id": getattr(response, "id", None), "response_model": getattr(response, "model", None),
                "response_created_at": getattr(response, "created_at", None),
                "response_status": getattr(response, "status", None),
                "request_id": getattr(response, "_request_id", None) or last.get("request_id"),
                "project": last.get("project"), "usage": usage,
                "reasoning": reasoning.model_dump() if hasattr(reasoning, "model_dump") else None,
                "temperature": getattr(response, "temperature", None), "top_p": getattr(response, "top_p", None),
                "service_tier": getattr(response, "service_tier", None), "http": events,
            }
            parsed = getattr(response, "output_parsed", None)
            with self._state:
                self._settle(base, record, events, usage, check_origin=True)
                self._check_origin(base, record)
                self._check_effort(base, record)
                self._consecutive_transport = 0
                if not isinstance(parsed, self.schema):
                    self.log.append("attempt", outcome="invalid_output", reason="no parsed payload", **base, **record)
                    self._counted[key] = self._counted.get(key, 0) + 1
                    raise InvalidModelOutput(f"{case_id}/{role}: no parsed payload")
                payload = parsed.model_dump()
                self.log.append("attempt", outcome="valid", payload=payload, **base, **record)
                self._valid[key] = payload
            return response
        finally:
            self._local.events = None
            with self._state:
                self._in_flight.discard(key)
                self._state.notify_all()


def build_openai_client(api_key: str, hooks: LoggedClient, *, timeout: float, project: str | None = None,
                        transport=None, base_url: str = BASE_URL):
    """The pinned client settings (timeout, max_retries=2) plus HTTP event hooks."""
    import openai

    options = {"event_hooks": {"request": [hooks.on_request], "response": [hooks.on_response]}}
    if transport is not None:
        options["transport"] = transport
    return openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=SDK_TRIES - 1,
                         project=project, organization=None, http_client=openai.DefaultHttpxClient(**options))


def install(client: LoggedClient) -> None:
    """Put the logged client where the pinned `src.llm._get_client` looks first."""
    import src.llm as llm

    llm._CLIENT = client
