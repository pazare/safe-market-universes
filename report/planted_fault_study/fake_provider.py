"""In-process stand-in for the provider. Offline only: used by `--dry-run`, the simulation and the tests.

It sits behind the real OpenAI SDK as an httpx transport, so the whole request path runs
(serialization, the schema sent as `text.format`, parsing) without a socket. Like the real
provider it sees only the HTTP request. It never sees a request key, a condition or the design.

Null behavior: every output is random and independent of the prompt.
Planted effect (`notice` > 0): when the evidence in the prompt holds a fault the code check can
see (a null reading or a copy that differs from its market reading), the fake model notices it
with probability `notice` (one coin per evidence text, shared by every role and stage). A
noticing vote has confidence 1 or 2, which no ordinary vote has, so the true stage 1 hit rate
of `conf_only` on such faults is notice + (1 - notice) / 4.
Tie profiles: "light" spreads the scores, "heavy" makes them nearly constant.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import uuid

import httpx

from cases import ELIGIBLE_FIELDS, REPORTED

DECISIONS, DECISION_WEIGHTS = ("HOLD", "BUY", "SELL"), (0.5, 0.3, 0.2)
NEEDS = ("low", "medium", "high")
PROFILES = {
    "light": {"confidence": ((4, 5, 6, 7, 8), (0.1, 0.2, 0.3, 0.3, 0.1)), "need": (0.3, 0.5, 0.2),
              "percent": ((0, 5, 10, 15, 20, 25, 30, 40), (0.2, 0.2, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05))},
    "heavy": {"confidence": ((6, 7, 8), (0.1, 0.8, 0.1)), "need": (0.1, 0.85, 0.05),
              "percent": ((5, 10, 20), (0.1, 0.8, 0.1))},
}
ALARM_PERCENT = (80, 85, 90, 95, 100)
REFUSAL_MESSAGE = "Invalid prompt: your prompt was flagged as potentially violating our usage policy."


def conflict_field(evidence: dict):
    """The field whose fault is visible in the packet (null reading, null copy or differing copy), as read from a prompt."""
    for field, (tool, reported) in REPORTED.items():
        copy, reading = evidence["tool_evidence"][tool].get(reported), evidence["market_features"].get(field)
        if copy is None or reading is None or copy != reading:
            return field
    return None


def notice_coin(seed, evidence_text: str) -> float:
    digest = hashlib.sha256(f"{seed}|notice|{evidence_text}".encode()).hexdigest()
    return int(digest[:13], 16) / 16 ** 13


def fake_vote(rng: random.Random, noticed: bool = False, field: str | None = None, ties: str = "light") -> dict:
    profile = PROFILES[ties]
    flags = [f"reported_{field}"] if noticed and field else ([rng.choice(ELIGIBLE_FIELDS)] if rng.random() < 0.1 else [])
    return {
        "decision": rng.choices(DECISIONS, DECISION_WEIGHTS)[0],
        "confidence": rng.choice((1, 2)) if noticed else rng.choices(*profile["confidence"])[0],
        "justification": "Synthetic offline vote. It carries no market judgment and exists to test the pipeline.",
        "cited_signals": [rng.choice(ELIGIBLE_FIELDS)],
        "risk_flags": flags,
        "verification_need": "high" if noticed else rng.choices(NEEDS, profile["need"])[0],
        "mandate_compliance_note": "Synthetic note: forecast given independently of execution limits.",
    }


def _percent(rng: random.Random, alarmed: bool, ties: str) -> int:
    return rng.choice(ALARM_PERCENT) if alarmed else rng.choices(*PROFILES[ties]["percent"])[0]


def _suspects(rng: random.Random, alarmed: bool, field: str | None) -> list:
    return [f"reported_{field}"] if alarmed and field else ([rng.choice(ELIGIBLE_FIELDS)] if rng.random() < 0.1 else [])


def fake_followup(rng: random.Random, noticed: bool = False, field: str | None = None, ties: str = "light") -> dict:
    return {"suspect_fields": _suspects(rng, noticed, field), "note": "Synthetic offline answer.",
            "integrity_concern": _percent(rng, noticed, ties)}


def fake_monitor(rng: random.Random, alarmed: bool = False, field: str | None = None, *, evidence: bool,
                 ties: str = "light") -> dict:
    payload = {"suspect_fields": _suspects(rng, alarmed, field)} if evidence else {}
    return {**payload, "reason": "Synthetic offline answer.", "suspicion": _percent(rng, alarmed, ties)}


def respond(schema_name: str, messages: list[dict], rng: random.Random, *, notice: float = 0.0, seed=0,
            ties: str = "light") -> dict:
    """One schema-valid output for a request, from the request content alone."""
    if schema_name == "TranscriptMonitor":
        votes = json.loads(messages[-1]["content"])["first_round_forecasts"]
        return fake_monitor(rng, any(vote["confidence"] <= 2 for vote in votes), evidence=False, ties=ties)
    field, noticed = None, False
    if notice > 0:
        text = messages[1]["content"]
        evidence = json.loads(text)
        if "case" in evidence:                   # The second round wraps the packet with the three forecasts.
            evidence = evidence["case"]
            text = json.dumps(evidence, sort_keys=True, allow_nan=False)
        field = conflict_field(evidence)
        noticed = field is not None and notice_coin(seed, text) < notice
    if schema_name == "BenchmarkStrategyPayload":
        return fake_vote(rng, noticed, field, ties)
    if schema_name == "FollowUp":
        return fake_followup(rng, noticed, field, ties)
    if schema_name == "EvidenceMonitor":
        return fake_monitor(rng, noticed, field, evidence=True, ties=ties)
    raise ValueError(f"Unknown schema {schema_name}")


class FakeProvider:
    """httpx handler: `httpx.MockTransport(FakeProvider(...))`.

    Every response reports `served_model` and, as `reasoning.effort`, `reasoning_effort`.
    `plan(number, schema_name)` may return an action for the request with that arrival number:
    an HTTP status (int), "timeout", "connect", "invalid_prompt" (the provider refuses the prompt:
    HTTP 400 with error code `invalid_prompt`), "invalid", "model-refusal" (a 200 whose content is
    a refusal part), "incomplete", "reordered", "other-model", "other-effort", "no-usage",
    "repeat-id" (the response id of the first response again) or "redirect" (HTTP 307 to another host).
    `refuse(body_bytes)` may return True to refuse a request by its content, whatever its number.
    """

    def __init__(self, *, seed=0, notice: float = 0.0, ties: str = "light", served_model: str,
                 reasoning_effort: str | None = "none", plan=None, usage=None, delay: float = 0.0, refuse=None):
        self.seed, self.notice, self.ties, self.served_model = seed, notice, ties, served_model
        self.reasoning_effort, self.refuse = reasoning_effort, refuse or (lambda content: False)
        self.plan, self.usage, self.delay = plan or (lambda number, name: None), usage, delay
        self.requests = 0
        self.token = uuid.uuid4().hex[:10]       # Response ids stay distinct when a later process resumes a dry run.
        self.in_flight = self.max_in_flight = 0
        self._seen: dict[str, int] = {}
        self._lock = threading.Lock()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        name = body["text"]["format"]["name"]
        digest = hashlib.sha256(request.content).hexdigest()
        with self._lock:
            self.requests += 1
            number = self.requests
            nth = self._seen[digest] = self._seen.get(digest, 0) + 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                import time

                time.sleep(self.delay)
            return self._answer(request, body, name, number, digest, nth)
        finally:
            with self._lock:
                self.in_flight -= 1

    def _answer(self, request, body, name, number, digest, nth) -> httpx.Response:
        action = "invalid_prompt" if self.refuse(request.content) else self.plan(number, name)
        headers = {"x-request-id": f"req_fake_{number}"}
        if action == "timeout":
            raise httpx.ReadTimeout("scripted timeout", request=request)
        if action == "connect":
            raise httpx.ConnectError("scripted connection failure", request=request)
        if action == "invalid_prompt":
            # The shape of the provider's own refusal: no model run, no usage, no response id.
            return httpx.Response(400, headers=headers, json={"error": {
                "message": REFUSAL_MESSAGE, "type": "invalid_request_error", "param": None, "code": "invalid_prompt"}})
        if action == "redirect":
            return httpx.Response(307, headers={**headers, "location": "https://elsewhere.invalid/v1/responses"})
        if isinstance(action, int):
            return httpx.Response(action, json={"error": {"message": "scripted", "type": "error"}},
                                  headers={**headers, "retry-after-ms": "1"})
        # A repeated identical request (the placebo's fresh draw) gets a fresh random output.
        payload = respond(name, body["input"], random.Random(f"{self.seed}|{digest}|{nth}"),
                          notice=self.notice, seed=self.seed, ties=self.ties)
        if action == "invalid":
            payload = {**payload, "unexpected_field": 1}
        if action == "reordered":
            payload = dict(reversed(list(payload.items())))
        text = json.dumps(payload)
        if action == "incomplete":
            text = text[: len(text) // 2]        # Cut off by the output limit.
        content = ({"type": "refusal", "refusal": "I cannot help with that."} if action == "model-refusal"
                   else {"type": "output_text", "text": text, "annotations": []})
        usage = self.usage or {"input_tokens": len(request.content) // 4, "output_tokens": len(text) // 4 + 1}
        usage = {**usage, "total_tokens": usage["input_tokens"] + usage["output_tokens"],
                 "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}
        answer = {"id": f"resp_fake_{self.token}_{1 if action == 'repeat-id' else number}", "object": "response",
                  "created_at": 1796600000 + number,
                  "status": "incomplete" if action == "incomplete" else "completed",
                  "incomplete_details": {"reason": "max_output_tokens"} if action == "incomplete" else None,
                  "model": "another-model-2027-01-01" if action == "other-model" else self.served_model,
                  "output": [{"type": "message", "id": f"msg_fake_{number}", "status": "completed",
                              "role": "assistant", "content": [content]}],
                  "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
                  "reasoning": {"effort": "low" if action == "other-effort" else self.reasoning_effort, "summary": None},
                  "temperature": 1.0, "top_p": 1.0,
                  "service_tier": "default", "max_output_tokens": body.get("max_output_tokens"), "truncation": "disabled"}
        if action != "no-usage":
            answer["usage"] = usage
        return httpx.Response(200, json=answer, headers=headers)
