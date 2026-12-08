"""Append-only, hash-chained record of every collection attempt.

One JSON object per line. Each entry names the SHA-256 of the previous line, so removing,
reordering or editing an entry breaks the chain. The chain head is written into the
collection seal, and the seal is what gets an outside timestamp. A self-computed chain can
be rebuilt by whoever holds the file. The outside stamp and the provider's own usage records
are what make a rewrite detectable.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

GENESIS = "0" * 64
PRICE_PER_MILLION = {"input": 0.10, "output": 0.50}   # USD per million tokens, gpt-6-luna list price read on 2026-12-07.
FAILURES_THAT_COUNT = ("invalid_output",)  # A provider response arrived and held no valid vote.
REFUSAL_CODE = "invalid_prompt"            # The provider's input filter refused the request before any model run.


def is_provider_refusal(entry: dict) -> bool:
    """True for an attempt the provider refused with HTTP 400 `invalid_prompt`.

    The primary arm's log holds one such entry under the older outcome word `rejected`. That
    form is recognized by the provider's error text, so both arms share one definition.
    """
    if entry.get("kind") != "attempt":
        return False
    if entry.get("outcome") == "provider_refusal":
        return True
    return entry.get("outcome") == "rejected" and f"'code': '{REFUSAL_CODE}'" in (entry.get("message") or "")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _encode(entry: dict) -> bytes:
    return json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True).encode()


def verify_chain(path: Path):
    """Return (entries, head). Raise if any line breaks the sequence or the hash chain."""
    raw = Path(path).read_bytes()
    if raw and not raw.endswith(b"\n"):
        raise ValueError("The attempts log ends in a partial line")
    entries, head = [], GENESIS
    for number, line in enumerate(raw.split(b"\n")[:-1]):
        entry = json.loads(line)
        if _encode(entry) != line:
            raise ValueError(f"Attempts log line {number} is not in canonical form")
        if entry.get("seq") != number or entry.get("prev") != head:
            raise ValueError(f"The attempts log chain breaks at line {number}")
        head = hashlib.sha256(line).hexdigest()
        entries.append(entry)
    return entries, head


class AttemptLog:
    """Single writer. Appends are serialized in-process and guarded by an advisory file lock."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        if self.path.exists():
            self.entries, self.head = verify_chain(self.path)
            self._size = self.path.stat().st_size
        else:
            self.entries, self.head, self._size = [], GENESIS, 0

    def append(self, kind: str, **fields) -> dict:
        with self._lock:
            if self.entries and self.entries[-1]["kind"] == "seal":
                raise RuntimeError("The attempts log is sealed")
            entry = {"seq": len(self.entries), "prev": self.head, "kind": kind, "utc": utc_now(), **fields}
            line = _encode(entry)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                if os.fstat(descriptor).st_size != self._size:
                    raise RuntimeError("Another writer changed the attempts log")
                os.write(descriptor, line + b"\n")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            self._size += len(line) + 1
            self.head = hashlib.sha256(line).hexdigest()
            self.entries.append(entry)
            return entry


def index_attempts(entries) -> dict:
    """Summarize the log per (case, role) and overall."""
    valid, counted, transport, started, ended = {}, Counter(), Counter(), Counter(), Counter()
    outcomes, kinds = Counter(), Counter()
    http_requests = http_ok = unanswered = input_tokens = output_tokens = held = 0
    served, response_ids, duplicates, aborts, clearances, releases = Counter(), set(), [], [], [], []
    floor, since = 0.0, {"input": 0, "output": 0}
    refused = {}
    started_since, ended_since = Counter(), Counter()
    settings = {name: Counter() for name in ("reasoning_effort", "temperature", "top_p", "service_tier")}
    for entry in entries:
        kinds[entry["kind"]] += 1
        if entry["kind"] == "abort":
            aborts.append({"seq": entry["seq"], "reason": entry.get("reason")})
        elif entry["kind"] == "clearance":
            clearances.append({"seq": entry["seq"], "clears_seq": entry.get("clears_seq")})
        elif entry["kind"] == "attempt_start":
            started[(entry["case_id"], entry["role"])] += 1
            started_since[(entry["case_id"], entry["role"])] += 1
        elif entry["kind"] == "hold_release":
            # The operator supplied the provider's own spend figure. Holds before this point are released.
            metered = floor + sum(since[kind] * PRICE_PER_MILLION[kind] for kind in since) / 1_000_000
            floor = max(float(entry["provider_reported_spend_usd"]), metered)
            held, since = 0, {"input": 0, "output": 0}
            started_since, ended_since = Counter(), Counter()
            releases.append({"seq": entry["seq"], "provider_reported_spend_usd": entry["provider_reported_spend_usd"]})
        if entry["kind"] != "attempt":
            continue
        key = (entry["case_id"], entry["role"])
        ended[key] += 1
        ended_since[key] += 1
        outcomes[entry["outcome"]] += 1
        held += int(entry.get("held_requests") or 0)
        events = entry.get("http") or []
        requests = sum(event.get("event") == "request" for event in events)
        responses = sum(event.get("event") == "response" for event in events)
        http_requests += requests
        unanswered += max(0, requests - responses)
        http_ok += sum(event.get("event") == "response" and 200 <= event.get("status", 0) < 300 for event in events)
        usage = entry.get("usage") or {}
        input_tokens += int(usage.get("input_tokens") or 0)
        output_tokens += int(usage.get("output_tokens") or 0)
        if entry["outcome"] in ("valid", "invalid_output", "settings_mismatch"):   # Metered at the registered price.
            since["input"] += int(usage.get("input_tokens") or 0)
            since["output"] += int(usage.get("output_tokens") or 0)
        if entry.get("response_model"):
            served[entry["response_model"]] += 1
        if entry.get("response_id"):
            response_ids.add(entry["response_id"])
        if entry["outcome"] == "valid":
            if key in valid:
                duplicates.append(key)
            valid[key] = entry
            settings["reasoning_effort"][str((entry.get("reasoning") or {}).get("effort"))] += 1
            for name in ("temperature", "top_p", "service_tier"):
                settings[name][str(entry.get(name))] += 1
        elif is_provider_refusal(entry):
            refused.setdefault(key, entry["seq"])
        elif entry["outcome"] in FAILURES_THAT_COUNT:
            counted[key] += 1
        elif entry["outcome"] == "transport_error":
            transport[key] += 1
    interrupted = sum(max(0, started[key] - ended[key]) for key in started)
    interrupted_since = sum(max(0, started_since[key] - ended_since[key]) for key in started_since)
    cleared = {item["clears_seq"] for item in clearances}
    return {
        "valid": valid, "counted_failures": counted, "transport_failures": transport, "started": started,
        "duplicate_valid": duplicates, "refused": refused,
        "summary": {
            "entries": len(entries), "entries_by_kind": dict(sorted(kinds.items())),
            "attempts_started": sum(started.values()), "attempts_ended": sum(ended.values()),
            "interrupted_attempts": interrupted, "attempts_by_outcome": dict(sorted(outcomes.items())),
            "valid_votes": len(valid), "http_requests": http_requests, "http_responses_2xx": http_ok,
            "http_requests_without_response": unanswered,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "held_requests": held, "interrupted_attempts_since_floor": interrupted_since,
            "spend_floor_usd": floor, "tokens_since_floor": since, "hold_releases": releases,
            "served_models": dict(sorted(served.items())), "distinct_response_ids": len(response_ids),
            "provider_settings_on_valid_votes": {name: dict(sorted(c.items())) for name, c in settings.items()},
            "provider_refusals": [{"seq": seq, "case_id": key[0], "role": key[1]} for key, seq in refused.items()],
            "aborts": aborts, "clearances": clearances,
            "uncleared_aborts": [a for a in aborts if a["seq"] not in cleared and a["reason"] != "ProviderUnavailable"],
        },
    }


def vote_is_missing(index: dict, key, *, attempt_cap: int, transport_cap: int) -> bool:
    """A vote is missing when its case and role has no valid response and either reached a cap
    or was refused by the provider (a refused request is final and never sent again)."""
    return key not in index["valid"] and (key in index["refused"]
                                           or index["counted_failures"].get(key, 0) >= attempt_cap
                                           or index["transport_failures"].get(key, 0) >= transport_cap)
