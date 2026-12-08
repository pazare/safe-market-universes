"""Logged, budgeted client for the planted-fault collection (analysis plan sections 9 and 10).

One `Collector` sends the requests of one output folder: the refusal gate, the smoke gate, the
registered run or an offline dry run. Guarantees, each covered by a test in test_pf_client.py:

1. One attempt is one HTTP request. The SDK runs with max_retries=0, the HTTP client follows no
   redirect and reads nothing from the environment (no proxy, `trust_env=False`), and the base URL
   is pinned. An attempt that makes a second request, or a request to another address, aborts.
   Every attempt is written to a hash-chained JSONL log twice: before dispatch and at the end.
2. Spend bound, checked under one lock before every dispatch: metered spend, plus the
   reservation of every request whose billing is unknown, plus the reservation of every request
   in flight, stays at or below the cap. The reservation is derived from the registered price
   pair and the output limit (`prompts.hold_usd`), never typed. Billing is unknown, as Experiment 1
   defines it, after no HTTP response, a 408, 409 or 5xx response, a 2xx without metered usage, or
   a 2xx with another model string. A 429 or another 4xx holds nothing. An attempt that made more
   than one HTTP request (a wire violation) holds one reservation for each of them. Holds survive a
   restart and are released only by a logged `hold_release` entry that carries the provider's own
   spend figure, and only a figure that holds this collection's metered spend is accepted: at least
   the last such figure plus the least the provider can have billed for the requests metered since
   (`billed_at_least_usd`), less one cent of reading precision.
3. The served pair. Every provider response must report the pinned model string and reasoning
   effort (`prompts.ServedPair`), or the collection aborts before anything is saved. In the
   refusal gate the first valid response pins the pair (a `served_pair` log entry); every other
   collector is given the pair the sealed gate recorded.
4. The first valid response for a request key is final. Its file is never rewritten and a
   resumed run never asks again.
5. Five response-level failures (a provider response with no valid payload, including one cut
   off by the output limit and one that repeats the id of an earlier response) make that response
   missing. So do five transport-level failures (connection error, timeout, 408, 409, 429, 5xx).
   Four consecutive transport-level failures across workers pause the run, and the failures of
   that streak do not count toward any request's five, so an outage cannot use them up. A model
   response or a refusal breaks a streak. The pause entry is logged under the same lock as the
   failure that reached it, so a replay of the log forgives exactly what the collector forgave.
   A request limit (`max_attempts`, the smoke gate's 300) counts distinct requests sent, never
   the retries of one request.
6. A provider refusal (HTTP 400 with error code `invalid_prompt`) is final: the response is
   missing, nothing is held, and the request is never sent again. A refusal is remembered by the
   SHA-256 of the request bytes in a registry file that the gates and the run share, so a request
   whose bytes equal a refused one is recorded as `refused_by_identity` without being sent and is
   not counted again. Two requests with equal bytes are never in flight together. The refusal stop
   is exact at any worker count: before a dispatch at most `max_refusals - 1 - refused` other
   requests may be in flight, so no more than `max_refusals` refusals can ever be recorded.
7. Provider error messages are never logged: an error is logged by its HTTP status, error type,
   error code and the SHA-256 of its message. Organization, project and user identifiers and key
   fragments are masked in every other text the log keeps.
8. Gate mode (the refusal gate) logs no decision content and saves no response file. It stops at
   the first refusal, at any other HTTP error, at two consecutive transport failures and at the
   first response without a valid payload (one response-level failure, a refusal part in a 200
   response included), so it is never retried past one.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import tempfile
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from cases import canonical, sha256_bytes
from prompts import (
    KEY_ORDER, MAX_OUTPUT_TOKENS, MAX_REFUSALS, PRICE_PER_MILLION_USD, ServedPair, hold_usd, request_bytes,
    request_sha256, served_model_allowed,
)

BASE_URL = "https://api.openai.com/v1"
TIMEOUT_SECONDS = 120.0                      # Per request (plan section 9); pinned in collection_rules.
# USD per million tokens and the hold, both from the registered constants of prompts.py. Nothing here is typed.
PRICE_PER_MILLION = dict(zip(("input", "output"), PRICE_PER_MILLION_USD))
HOLD_USD = hold_usd()                        # One request at the output limit plus 8,000 input tokens, rounded up to a cent.
FAILURE_CAP = 5                              # Response-level failures before a response is missing.
TRANSPORT_CAP = 5                            # Transport-level failures of one request before it is missing.
CONSECUTIVE_TRANSPORT_PAUSE = 4              # Across all workers. Reaching it pauses the run (exit code 3).
GATE_CONSECUTIVE_TRANSPORT_STOP = 2          # The refusal gate stops, and fails, at two in a row.
HELD_STATUSES = (408, 409)                   # With every 5xx: a model run may have preceded the error.
PROVIDER_FIGURE_RESOLUTION_USD = 0.01        # A provider's usage records are read to the cent.
# A provider response that cannot be saved as a vote. Each counts toward the response's five; a repeated response id
# is recorded so and also stops the collection until a written clearance.
RESPONSE_FAILURES = ("invalid_output", "incomplete_output_limit", "duplicate_response_id")
REFUSAL_STATUS, REFUSAL_CODE = 400, "invalid_prompt"   # The provider refuses the prompt before any model run.
PAUSES = ("ProviderUnavailable", "Interrupted")        # Stops the same command resumes without a clearance.
NEVER_CLEARED = ("AttemptLimit", "RefusalLimit")       # Ended only by the cannot-finish seal.
HOLD_ABORT = "BudgetExhausted"                         # Cleared only by a logged release of holds.
REGISTRY_NAME = "refused_requests.jsonl"               # The registry of refused request digests.
PARTIAL_PREFIX = ".partial-"                           # Temporary files of `save_once`; never part of a folder's data.
GENESIS = "0" * 64
BODY_FIELDS = ("id", "model", "created_at", "status", "usage", "incomplete_details", "reasoning", "temperature",
               "top_p", "service_tier", "max_output_tokens", "truncation")
SETTINGS = ("reasoning", "temperature", "top_p", "service_tier", "max_output_tokens", "truncation")
# Identifiers and key fragments that may appear in a provider's text or in an exception. The text is masked
# before it is logged or printed; a provider's own error message is never logged at all (only its SHA-256).
# The prefixes are written as two joined literals, so that a scan of the published files for these prefixes
# finds only a real identifier.
KEY_PREFIX, ORGANIZATION_PREFIX, PROJECT_PREFIX, USER_PREFIX = "s" "k-", "o" "rg-", "pro" "j_", "us" "er-"
_IDENTIFIERS = (
    (re.compile(re.escape(KEY_PREFIX) + r"[A-Za-z0-9_\-*.]+"), KEY_PREFIX + "[redacted]"),
    (re.compile(r"(?i)bearer\s+[^\s\"',;]+"), "Bearer [redacted]"),
    (re.compile(r"\b" + re.escape(ORGANIZATION_PREFIX) + r"[A-Za-z0-9_\-]+"), ORGANIZATION_PREFIX + "[redacted]"),
    (re.compile(r"\b" + re.escape(PROJECT_PREFIX) + r"[A-Za-z0-9_\-]+"), PROJECT_PREFIX + "[redacted]"),
    (re.compile(r"\b" + re.escape(USER_PREFIX) + r"[A-Za-z0-9_\-]+"), USER_PREFIX + "[redacted]"),
    (re.compile(r"\*{2,}[A-Za-z0-9_\-]*"), "[redacted]"),
    (re.compile(r"(?i)\b(limit|used|requested)(\s*:?\s*)\d[\d,.]*"), r"\1\2[redacted]"),
)


class CollectionAbort(RuntimeError):
    """Stops the whole collection. Nothing is saved for the request that raised it."""


class ServedModelMismatch(CollectionAbort):
    """A response reported another model string or another reasoning effort than the pinned pair."""


class RequestRejected(CollectionAbort):
    """A rejected request, a failure that cannot be classified, or an attempt that was not one HTTP request."""


class DuplicateResponseId(CollectionAbort):
    """A provider response repeated the id of an earlier one. Nothing is saved for it: the attempt counts as a
    response-level failure of its request, which is asked again (five tries in all) once the abort is cleared."""


class BudgetExhausted(CollectionAbort):
    """The spend bound would be passed. Cleared only by a logged release of holds, if holds are the cause."""


class AttemptLimit(CollectionAbort):
    """The number of distinct requests sent reached the collector's limit. Never cleared."""


class RefusalLimit(CollectionAbort):
    """The number of provider refusals reached the registered limit. Never cleared."""


class ProviderUnavailable(CollectionAbort):
    """Four consecutive transport-level failures. The run pauses and the same command resumes it."""


class Interrupted(CollectionAbort):
    """The operator interrupted the run. The same command resumes it."""


class GateStop(CollectionAbort):
    """The refusal gate met an HTTP error, two consecutive transport failures, a response without a valid payload or a
    missing response."""


class Stopped(RuntimeError):
    """Raised in workers once another worker has aborted the collection."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def mask(text) -> str:
    """Remove credentials, account identifiers and rate-limit figures before text is logged or printed."""
    text = str(text)
    for pattern, replacement in _IDENTIFIERS:
        text = pattern.sub(replacement, text)
    return text[:500]


def message_sha256(message) -> str | None:
    """How a provider error message is logged: by its digest, never by its text."""
    return sha256_bytes(message.encode("utf-8")) if isinstance(message, str) else None


def save_once(path: Path, data: bytes) -> None:
    """Publish a complete file once. First write wins; an identical retry is harmless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=PARTIAL_PREFIX, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Conflicting existing file: {path.name}")
    finally:
        temporary.unlink(missing_ok=True)


def sdk_versions() -> dict:
    """The installed SDK and HTTP library. The freeze pins them and every live start compares them."""
    import httpx
    import openai

    return {"openai": openai.__version__, "httpx": httpx.__version__}


# --- Hash-chained attempts log. `_encode`, `verify_chain` and `AttemptLog` are copied from
# --- report/human_free_study_v2/attempt_log.py (Experiment 1), unchanged.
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
# --- End of the copied part.


def repair_partial_tail(path: Path) -> dict | None:
    """A crash while a line was written leaves a partial last line, which no start could read. Move those
    bytes to a side file, cut the log back to its last complete line, and return what the caller logs as a
    `repair` entry. Every complete line, and so the chain up to that point, is kept as it was."""
    path = Path(path)
    if not path.is_file():
        return None
    raw = path.read_bytes()
    if not raw or raw.endswith(b"\n"):
        return None
    keep = raw.rfind(b"\n") + 1
    partial = raw[keep:]
    side = path.with_name(f"{path.name}.partial-at-{keep}")
    side.write_bytes(partial)
    with path.open("r+b") as handle:
        handle.truncate(keep)
        handle.flush()
        os.fsync(handle.fileno())
    verify_chain(path)
    return {"removed_bytes": len(partial), "removed_sha256": sha256_bytes(partial), "kept_bytes": keep,
            "side_file": side.name}


def head_after(path: Path, count: int) -> str | None:
    """The chain head after the first `count` lines of a log, or None if it has fewer lines."""
    head = GENESIS
    lines = Path(path).read_bytes().split(b"\n")[:-1] if Path(path).is_file() else []
    if len(lines) < count:
        return None
    for line in lines[:count]:
        head = hashlib.sha256(line).hexdigest()
    return head


# --- The registry of refused requests.
class RefusalRegistry:
    """Append-only JSONL file of refused request digests, read by the gates and the run before any dispatch.

    One line per refusal: `request_sha256`, `mode`, `folder` (the output folder's name), `request_key`,
    `provider_request_id` and `utc`. A crash can leave a partial last line; it is cut on the next read,
    and the refusal it held is restored from the folder's attempts log, which is written first.
    """

    FIELDS = ("request_sha256", "mode", "folder", "request_key", "provider_request_id", "utc")

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self.lines = self._read()
        self.digests = {line["request_sha256"] for line in self.lines}

    def _read(self) -> list:
        if not self.path.is_file():
            return []
        raw = self.path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            with self.path.open("r+b") as handle:
                handle.truncate(raw.rfind(b"\n") + 1)
            raw = raw[: raw.rfind(b"\n") + 1]
        lines = []
        for number, text in enumerate(raw.split(b"\n")[:-1]):
            line = json.loads(text)
            if not isinstance(line, dict) or set(line) != set(self.FIELDS) or not isinstance(line["request_sha256"], str):
                raise ValueError(f"Line {number} of the refusal registry is not a registry line")
            lines.append(line)
        return lines

    def holds(self, folder: str, request_key: str) -> bool:
        return any(line["folder"] == folder and line["request_key"] == request_key for line in self.lines)

    def add(self, *, request_sha256: str, mode: str, folder: str, request_key: str, provider_request_id, utc: str) -> None:
        with self._lock:
            if self.holds(folder, request_key):
                return
            line = {"request_sha256": request_sha256, "mode": mode, "folder": folder, "request_key": request_key,
                    "provider_request_id": provider_request_id, "utc": utc}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
                os.write(descriptor, _encode(line) + b"\n")
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            self.lines.append(line)
            self.digests.add(request_sha256)


def restore_refusals(registry: Path, folder: str, mode: str, entries) -> int:
    """Bring the registry in line with one folder's log before anything is dispatched or sealed.

    The log entry of a refusal is written before its registry line, so a crash between the two leaves a
    refusal that only the log holds: it is copied into the registry. A refusal that only the registry
    holds means that the log lost entries, and the start is refused. Returns the number of lines added.
    Every path that replays the log calls this first: a plain restart, the replay of the refusal limit,
    a cannot-finish declaration, a gate that has already failed, and each seal.
    """
    refused = index_log(entries)["refused"]
    book = RefusalRegistry(registry)
    for line in book.lines:
        if line["folder"] == folder and line["mode"] == mode and line["request_key"] not in refused:
            raise ValueError(f"The attempts log has lost a refusal that the refusal registry holds: {line['request_key']}")
    added = 0
    for key, entry in refused.items():
        if not book.holds(folder, key):
            book.add(request_sha256=entry["request_sha256"], mode=mode, folder=folder, request_key=key,
                     provider_request_id=entry.get("provider_request_id"), utc=entry["utc"])
            added += 1
    return added


# --- Money.
def usage_is_metered(usage) -> bool:
    """Experiment 1's rule: both token counts are present as integers."""
    return (isinstance(usage, dict) and type(usage.get("input_tokens")) is int
            and type(usage.get("output_tokens")) is int and min(usage["input_tokens"], usage["output_tokens"]) >= 0)


def cost_usd(usage, prices: dict = PRICE_PER_MILLION) -> float | None:
    """Cost of a recorded usage at list price, or None when the usage is not metered."""
    if not usage_is_metered(usage):
        return None
    return sum(usage[f"{kind}_tokens"] * prices[kind] for kind in ("input", "output")) / 1_000_000


def billed_at_least_usd(usage, prices: dict = PRICE_PER_MILLION) -> float:
    """The least the provider can have billed for a metered usage: every token at list price, except the cached
    input tokens, which a provider may bill at a discount and which count here as free. 0 when not metered.

    `cost_usd` (list price for every token) bounds a request's bill from above; this bounds it from below. A
    release of holds needs a provider figure that reaches this lower bound (`collect.clear_or_refuse`)."""
    if not usage_is_metered(usage):
        return 0.0
    details = usage.get("input_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else 0
    cached = min(max(cached, 0), usage["input_tokens"]) if type(cached) is int else 0
    return ((usage["input_tokens"] - cached) * prices["input"] + usage["output_tokens"] * prices["output"]) / 1_000_000


def reservation_usd(kwargs: dict, prices: dict = PRICE_PER_MILLION) -> float:
    """What one request holds while in flight, and keeps holding if its billing stays unknown.

    The derived hold (`prompts.hold_usd` at these prices). A request whose own byte bound is
    larger (a token is at least one byte, the output is capped by `max_output_tokens`) reserves
    that bound instead, so the reservation is never below the most the request can cost.
    """
    if kwargs.get("max_output_tokens") != MAX_OUTPUT_TOKENS:
        raise ValueError("Every request carries the registered output limit")
    bound = (request_bytes(kwargs) * prices["input"] + MAX_OUTPUT_TOKENS * prices["output"]) / 1_000_000
    return max(hold_usd((prices["input"], prices["output"])), bound)


class Budget:
    """floor + metered + held + in_flight never passes the cap, and refusals never pass their limit.

    `flying` counts requests between `reserve` and `finish`. With a refusal limit L and r refusals
    recorded, a dispatch waits until at most L - 1 - r other requests are in flight: even if every
    request in flight is refused, the count stops at L exactly.
    """

    def __init__(self, cap: float, *, floor: float = 0.0, metered: float = 0.0, held: float = 0.0,
                 refusals: int = 0, max_refusals: int | None = None):
        self.cap, self.floor, self.metered, self.held, self.in_flight = float(cap), floor, metered, held, 0.0
        self.refusals, self.max_refusals, self.flying = refusals, max_refusals, 0
        self.peak = self.worst_case()
        self._changed = threading.Condition()
        self._stopped = False

    def spent(self) -> float:
        return self.floor + self.metered

    def worst_case(self) -> float:
        return self.floor + self.metered + self.held + self.in_flight

    def reserve(self, amount: float) -> None:
        with self._changed:
            while True:
                if self._stopped:
                    raise Stopped
                if self.max_refusals is not None and self.refusals >= self.max_refusals:
                    raise RefusalLimit(f"{self.refusals} requests were refused by the provider; the limit is {self.max_refusals}")
                if self.spent() + self.held + amount > self.cap + 1e-9:
                    raise BudgetExhausted(f"Metered {self.spent():.4f} + held {self.held:.4f} + {amount:.4f} USD "
                                          f"would pass the cap of {self.cap:.2f} USD")
                room = self.max_refusals is None or self.flying <= self.max_refusals - 1 - self.refusals
                if room and self.worst_case() + amount <= self.cap + 1e-9:
                    self.in_flight += amount
                    self.flying += 1
                    self.peak = max(self.peak, self.worst_case())
                    return
                self._changed.wait(timeout=0.5)      # Wait for a request in flight to settle.

    def finish(self, amount: float, *, cost: float | None = None, held: float = 0.0, refused: bool = False) -> bool:
        """Replace a request's in-flight reservation by its metered cost, its hold, or nothing.

        Returns True when this request's refusal brought the count to the limit.
        """
        with self._changed:
            self.in_flight = max(0.0, self.in_flight - amount)
            self.flying -= 1
            self.metered += cost or 0.0
            self.held += held
            self.refusals += refused
            self.peak = max(self.peak, self.worst_case())
            self._changed.notify_all()
            return refused and self.max_refusals is not None and self.refusals >= self.max_refusals

    def stop(self) -> None:
        with self._changed:
            self._stopped = True
            self._changed.notify_all()


def _settings_effort(entry: dict):
    reasoning = (entry.get("settings") or {}).get("reasoning")
    return reasoning.get("effort") if isinstance(reasoning, dict) else None


def index_log(entries) -> dict:
    """What a resumed run, the seal and the scorer need from the log.

    `transport` counts each request's transport-level failures that are not part of a streak that
    paused the run: the failures logged before a `ProviderUnavailable` abort since the last model
    response or refusal, and those logged after it until the next one, are forgiven.
    """
    valid, counted, transport, started, refused, by_identity = {}, Counter(), Counter(), Counter(), {}, {}
    outcomes, by_stage = Counter(), {}
    open_reservations, aborts, releases, seen_ids = {}, [], [], []
    declarations, notes, repairs, run_starts, served_pairs = [], [], [], [], []
    floor = metered = held = 0.0
    confirmed = billed_since = 0.0      # The last provider figure, and the least billed (metered) since it.
    tokens = Counter()
    streak, streak_paused, forgiven = [], False, 0
    for entry in entries:
        kind = entry["kind"]
        if kind == "run_start":
            run_starts.append(entry)
            streak, streak_paused = [], False
        elif kind == "attempt_start":
            started[entry["key"]] += 1
            open_reservations[(entry["key"], entry["attempt"])] = entry["reserved_usd"]
        elif kind == "attempt":
            open_reservations.pop((entry["key"], entry["attempt"]), None)
            outcome = entry["outcome"]
            outcomes[outcome] += 1
            version = entry["key"].split("|")[2]
            by_stage.setdefault(entry["stage"], {}).setdefault(version, Counter())[outcome] += 1
            metered += entry.get("cost_usd") or 0.0
            held += entry.get("held_usd") or 0.0
            if entry.get("cost_usd") is not None:
                billed_since += billed_at_least_usd(entry.get("usage"))
            usage = entry.get("usage") or {}
            for name in PRICE_PER_MILLION:
                tokens[name] += int(usage.get(f"{name}_tokens") or 0)
            tokens["reasoning"] += int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
            if entry.get("response_id"):
                seen_ids.append(entry["response_id"])
            if outcome == "transport_error":
                if streak_paused:
                    forgiven += 1
                else:
                    transport[entry["key"]] += 1
                    streak.append(entry["key"])
            else:
                streak, streak_paused = [], False        # A model response, a refusal or a rejection breaks it.
            if outcome == "valid":
                if entry["key"] in valid:
                    raise ValueError(f"Two valid responses are logged for {entry['key']}")
                valid[entry["key"]] = entry
            elif outcome in RESPONSE_FAILURES:
                counted[entry["key"]] += 1
            elif outcome == "refused":
                refused[entry["key"]] = entry
        elif kind == "refused_by_identity":
            by_identity[entry["key"]] = entry
            version = entry["key"].split("|")[2]
            by_stage.setdefault(entry["stage"], {}).setdefault(version, Counter())["refused_by_identity"] += 1
        elif kind == "served_pair":
            served_pairs.append({"served_model": entry["served_model"], "reasoning_effort": entry["reasoning_effort"]})
        elif kind == "hold_release":
            # The operator supplied the provider's own spend figure, which `collect.clear_or_refuse` accepts only
            # when it reaches `provider_confirmed_usd + billed_at_least_usd`. Holds before this point are released;
            # the floor is never below what the log itself metered.
            confirmed, billed_since = float(entry["provider_reported_spend_usd"]), 0.0
            floor = max(confirmed, floor + metered)
            metered = held = 0.0
            open_reservations.clear()
            releases.append({"seq": entry["seq"], "provider_reported_spend_usd": entry["provider_reported_spend_usd"],
                             "evidence": entry.get("evidence")})
        elif kind == "abort":
            if entry.get("reason") == "ProviderUnavailable":
                for key in streak:
                    transport[key] -= 1
                    forgiven += 1
                streak, streak_paused = [], True
            aborts.append({"seq": entry["seq"], "reason": entry.get("reason"), "detail": entry.get("detail"),
                           "utc": entry["utc"], "cleared_by": None})
        elif kind == "clearance":
            for item in aborts:
                if item["seq"] == entry.get("clears_seq"):
                    item["cleared_by"] = {"seq": entry["seq"], "note": entry.get("note"), "utc": entry["utc"]}
        elif kind == "declaration":
            declarations.append({"seq": entry["seq"], "reason": entry.get("reason"),
                                 "after_stop": entry.get("after_stop"), "utc": entry["utc"]})
        elif kind == "note":
            notes.append({"seq": entry["seq"], "text": entry.get("text"), "utc": entry["utc"]})
        elif kind == "repair":
            repairs.append({name: entry.get(name) for name in ("seq", "removed_bytes", "removed_sha256", "utc")})
    last_start = run_starts[-1]["seq"] if run_starts else -1
    # The ids of the saved responses. A rejected repeat of an id stays in the log, among `seen_response_ids`.
    response_ids = [entry["response_id"] for entry in valid.values() if entry.get("response_id")]
    stops = [item for item in aborts if item["seq"] > last_start]
    return {
        "valid": valid, "counted": counted, "transport": +transport, "started": started, "refused": refused,
        "refused_by_identity": by_identity, "attempts": sum(started.values()), "outcomes": dict(sorted(outcomes.items())),
        "outcomes_by_stage_and_version": {stage: {version: dict(sorted(c.items())) for version, c in sorted(item.items())}
                                          for stage, item in sorted(by_stage.items())},
        "spend_floor_usd": floor, "metered_usd": metered, "held_usd": held + sum(open_reservations.values()),
        "provider_confirmed_usd": confirmed, "billed_at_least_usd": billed_since,
        "interrupted_attempts": len(open_reservations), "hold_releases": releases,
        "input_tokens": tokens["input"], "output_tokens": tokens["output"], "reasoning_tokens": tokens["reasoning"],
        "response_ids": response_ids, "seen_response_ids": seen_ids, "transport_failures_forgiven": forgiven,
        "aborts": aborts, "uncleared_aborts": [a for a in aborts if a["cleared_by"] is None and a["reason"] not in PAUSES],
        "last_stop": stops[-1] if stops else None, "declarations": declarations, "notes": notes, "repairs": repairs,
        "run_starts": run_starts, "served_pair": served_pairs[0] if served_pairs else None, "served_pairs": served_pairs,
    }


def spend_summary(index: dict) -> dict:
    return {"refused_requests": len(index["refused"]), "refused_by_identity": len(index["refused_by_identity"]),
            **{name: index[name] for name in ("attempts", "outcomes", "spend_floor_usd", "metered_usd", "held_usd",
                                              "interrupted_attempts", "hold_releases", "input_tokens", "output_tokens",
                                              "reasoning_tokens", "transport_failures_forgiven")}}


RECORD_FIELDS = ("key", "stage", "attempt", "request_sha256", "payload", "output_text", "response_id", "served_model",
                 "created_at", "usage", "settings", "provider_request_id")


def response_record(entry: dict) -> bytes:
    """The bytes of a response file, a function of its valid log entry alone."""
    return canonical({name: entry.get(name) for name in RECORD_FIELDS})


def response_path(out: Path, key: str) -> Path:
    stage, case_id, version, role = key.split("|")
    return Path(out) / "responses" / stage / f"{case_id}.{version}.{role}.json"


def key_order(text: str):
    """Top-level keys of a raw JSON output text, in the order the model wrote them. None if it is no JSON object."""
    try:
        pairs = json.loads(text, object_pairs_hook=list)
    except (TypeError, ValueError):
        return None
    if not isinstance(pairs, list) or not all(isinstance(pair, (list, tuple)) and len(pair) == 2 for pair in pairs):
        return None
    return [pair[0] for pair in pairs]


def _pinned_address(url) -> bool:
    import httpx

    base = httpx.URL(BASE_URL)
    return ((url.scheme, url.host, url.port) == (base.scheme, base.host, base.port)
            and url.path.startswith(base.path.rstrip("/") + "/"))


class Collector:
    """Sends the requests of one output folder and logs every attempt.

    `served` is the pinned pair every response must report. Only the refusal gate (`gate=True`) starts
    without one: its first valid response pins it. `mode` names the folder's step in the refusal
    registry, which is `registry` (default: a file inside the output folder).
    """

    def __init__(self, out: Path, *, cap_usd: float, served: ServedPair | None = None, gate: bool = False,
                 mode: str = "test", max_attempts: int | None = None, max_refusals: int = MAX_REFUSALS,
                 pause=time.sleep, log: AttemptLog | None = None, registry: Path | None = None):
        if served is None and not gate:
            raise ValueError("Every collector except the refusal gate's is given the pinned pair")
        self.out, self.gate, self.mode = Path(out), gate, mode
        self.folder = self.out.name
        self.max_attempts, self.pause = max_attempts, pause
        self.failure_cap, self.transport_cap = FAILURE_CAP, TRANSPORT_CAP
        self.log = log or AttemptLog(self.out / "attempts.jsonl")
        index = index_log(self.log.entries)
        if gate and index["served_pair"] is not None:
            served = ServedPair.from_record(index["served_pair"])
        self.served = served
        self._valid, self._counted, self._transport = index["valid"], index["counted"], index["transport"]
        self._started, self._total, self._refused = index["started"], index["attempts"], index["refused"]
        self._claimed = set(index["started"])   # Distinct requests sent (or being sent): what `max_attempts` limits.
        self._by_identity = index["refused_by_identity"]
        self._response_ids = set(index["seen_response_ids"])
        registry = Path(registry) if registry is not None else self.out / REGISTRY_NAME
        restore_refusals(registry, self.folder, mode, self.log.entries)
        self.registry = RefusalRegistry(registry)
        self._refused_digests = set(self.registry.digests)
        self.budget = Budget(cap_usd, floor=index["spend_floor_usd"], metered=index["metered_usd"], held=index["held_usd"],
                             refusals=len(self._refused), max_refusals=max_refusals)
        self.sdk = None                        # Set by the caller: `build_sdk(key, collector)`.
        self._state = threading.Condition(threading.RLock())
        self._local = threading.local()
        self._abort: CollectionAbort | None = None
        self._consecutive_transport = 0
        self._streak: list = []
        self._flying_digests: Counter = Counter()

    # httpx event hooks. They run in the thread that issued the request.
    def on_request(self, request) -> None:
        events = getattr(self._local, "events", None)
        if events is not None:
            events.append({"event": "request", "utc": utc_now(), "host": request.url.host, "path": request.url.path,
                           "pinned_address": _pinned_address(request.url)})

    def on_response(self, response) -> None:
        events = getattr(self._local, "events", None)
        if events is None:
            return
        event = {"event": "response", "utc": utc_now(), "status": response.status_code,
                 "request_id": response.headers.get("x-request-id")}
        events.append(event)                   # Recorded before the body is read, so a read timeout keeps it.
        if 200 <= response.status_code < 300:
            # Read the body here so the provider's own record survives a later parsing failure.
            event["body_error"] = "unread"
            response.read()
            try:
                body = json.loads(response.content)
                event["body"] = {name: body.get(name) for name in BODY_FIELDS}
                parts = [part for item in body.get("output") or [] for part in item.get("content") or []]
                event["text"] = "".join(part.get("text") or "" for part in parts if part.get("type") == "output_text")
                event["model_refusal"] = any(part.get("type") == "refusal" for part in parts)
                del event["body_error"]
            except (ValueError, AttributeError, TypeError) as exc:
                event["body_error"] = type(exc).__name__
        elif response.status_code >= 400:
            # Of an error body the log keeps the error type and code and the SHA-256 of the message, never its text.
            response.read()
            try:
                error = json.loads(response.content).get("error") or {}
                event["error"] = {"type": error.get("type"), "code": error.get("code"),
                                  "message_sha256": message_sha256(error.get("message"))}
            except (ValueError, AttributeError, TypeError) as exc:
                event["error"] = {"type": None, "code": None, "message_sha256": sha256_bytes(response.content),
                                  "unreadable": type(exc).__name__}

    def abort(self, error: CollectionAbort) -> CollectionAbort:
        """Record the first abort and stop every worker. The entry is appended under the state lock, so no attempt
        entry of another worker falls between the event that caused the abort and the abort itself, and no
        attempt starts after it."""
        with self._state:
            if self._abort is None:
                self._abort = error
                try:
                    self.log.append("abort", reason=type(error).__name__, detail=mask(error))
                finally:
                    self.budget.stop()
                    self._state.notify_all()
        return error

    @property
    def aborted(self) -> CollectionAbort | None:
        return self._abort

    @property
    def valid(self) -> dict:
        """Request key -> valid log entry, for every response obtained so far."""
        return self._valid

    def is_missing(self, key: str) -> bool:
        return key not in self._valid and (key in self._refused or key in self._by_identity
                                           or self._counted.get(key, 0) >= self.failure_cap
                                           or self._transport.get(key, 0) >= self.transport_cap)

    def final(self, key: str):
        """The valid log entry of a request key, restoring its response file from the log if needed."""
        entry = self._valid.get(key)
        if self.gate:
            return entry                       # The gate saves no response file.
        path = response_path(self.out, key)
        if entry is None:
            if path.exists():
                raise self.abort(CollectionAbort(f"A response file exists without a log entry: {key}"))
            return None
        data = response_record(entry)
        if sha256_bytes(data) != entry["response_sha256"]:
            raise self.abort(CollectionAbort(f"The log entry for {key} does not rebuild its response file"))
        save_once(path, data)                  # Raises if a different file is already there.
        return entry

    def fetch(self, request: dict):
        """Return the final response (its log entry) for this request, or None when it is missing."""
        key, kwargs = request["key"], request["kwargs"]
        saved = self.final(key)
        if saved is not None:
            return saved
        digest = request_sha256(kwargs)
        while True:
            with self._state:
                while True:
                    if self._abort is not None:
                        raise Stopped
                    if self.is_missing(key):
                        if self.gate:
                            raise self.abort(GateStop(f"{key} is missing"))
                        return None
                    if digest in self._refused_digests:
                        self._by_identity[key] = self.log.append("refused_by_identity", key=key, stage=request["stage"],
                                                                 request_sha256=digest)
                        if self.gate:
                            raise self.abort(GateStop(f"{key} repeats a refused request"))
                        return None
                    if not self._flying_digests[digest]:
                        break
                    self._state.wait(timeout=0.5)  # Its twin is in flight: wait for that answer first.
                # The limit counts distinct requests: a retry of a request already sent claims no new slot.
                new = key not in self._claimed
                over_limit = new and self.max_attempts is not None and len(self._claimed) >= self.max_attempts
                if not over_limit:
                    self._claimed.add(key)     # Claimed under the lock: no worker count can pass the limit.
                    self._total += 1
                    self._flying_digests[digest] += 1
            if over_limit:
                raise self.abort(AttemptLimit(f"{len(self._claimed)} distinct requests were sent; the limit is "
                                              f"{self.max_attempts}"))
            try:
                outcome, entry = self._attempt(request, digest)
            finally:
                with self._state:
                    self._flying_digests[digest] -= 1
                    self._state.notify_all()
            if outcome in ("valid", "refused"):
                return entry                   # A refused request is final: missing, never sent again.
            if outcome == "transport_error":
                self.pause(min(30.0, 2.0 ** self._transport.get(key, 1)))

    def _attempt(self, request: dict, digest: str):
        key, kwargs = request["key"], request["kwargs"]
        reserved = reservation_usd(kwargs)
        try:
            self.budget.reserve(reserved)      # Spend bound, refusal count and refusal concurrency, under one lock.
        except (BudgetExhausted, RefusalLimit, Stopped) as exc:
            self._unclaim(key)                 # Nothing was sent.
            raise exc if isinstance(exc, Stopped) else self.abort(exc)
        with self._state:
            stopped = self._abort is not None  # An abort logged while this worker waited: nothing more starts.
            if not stopped:
                self._started[key] += 1
                base = {"key": key, "stage": request["stage"], "attempt": self._started[key], "reserved_usd": reserved,
                        "request_sha256": digest}
                try:
                    self.log.append("attempt_start", model_requested=kwargs["model"], base_url=BASE_URL, **base)
                except BaseException:
                    self.budget.finish(reserved)       # Nothing was sent.
                    raise
        if stopped:
            self.budget.finish(reserved)
            self._unclaim(key)
            raise Stopped
        events = self._local.events = []
        response = error = None
        started = time.monotonic()
        try:
            response = self.sdk.responses.parse(**kwargs)
        except Exception as exc:  # noqa: BLE001 - every failure is classified and logged
            error = exc
        finally:
            self._local.events = None
        elapsed = round(time.monotonic() - started, 3)
        return self._finish(request, base, events, response, error, elapsed)

    def _unclaim(self, key: str) -> None:
        """Undo a dispatch that sent nothing."""
        with self._state:
            self._total -= 1
            if not self._started.get(key):
                self._claimed.discard(key)

    def _pair_check(self, body: dict) -> tuple[bool, bool]:
        """(model string is the pinned one, whole pair is the pinned one) for a provider record."""
        model, effort = ServedPair.reported(body)
        if self.served is None:                # The refusal gate before its first valid response.
            allowed = served_model_allowed(model) and (effort is None or isinstance(effort, str))
            return allowed, allowed
        return model == self.served.model, self.served.matches(body)

    def _finish(self, request, base, events, response, error, elapsed):
        reserved = base["reserved_usd"]
        wire = [event for event in events if event["event"] == "request"]
        sent = bool(wire)
        answered = next((event for event in reversed(events) if event["event"] == "response"), None)
        status = answered["status"] if answered else None
        body = answered.get("body") if answered else None
        usage = body.get("usage") if body else None
        model_ok, pair_ok = self._pair_check(body) if body is not None else (True, True)
        one_request = len(wire) <= 1 and all(event["pinned_address"] for event in wire)
        # Billing is unknown exactly where Experiment 1 holds a request (`held_requests` in its logged_client.py).
        unknown = ((sent and answered is None) or (status is not None and (status in HELD_STATUSES or status >= 500))
                   or (status is not None and 200 <= status < 300 and (not usage_is_metered(usage) or not model_ok))
                   or not one_request)
        cost = None if unknown else cost_usd(usage)
        # Each HTTP request of the attempt may have run the model once: a wire violation that made two requests
        # holds two reservations. Every other attempt made at most one request and holds at most one.
        hold = reserved * max(1, len(wire)) if unknown else 0.0
        outcome = None
        if not one_request:
            outcome = "wire_violation"
        elif body is None:
            outcome = _classify(error, status, answered)
        settled: list = []

        def settle() -> bool:
            """Hand the attempt's cost, hold or refusal to the budget once, after its log entry is written: no other
            worker can act on it (and, say, stop the run) before the log holds it. True when this refusal reached
            the refusal limit."""
            if not settled:
                settled.append(self.budget.finish(reserved, cost=cost, held=hold, refused=outcome == "refused"))
            return settled[0]

        record = {"http_status": status, "provider_request_id": answered.get("request_id") if answered else None,
                  "elapsed_seconds": elapsed, "cost_usd": cost, "held_usd": hold,
                  "http": [{k: v for k, v in event.items() if k not in ("body", "text")} for event in events]}
        if error is not None:
            record["exception"] = type(error).__name__   # Its message can quote the provider's: never logged.
        try:
            return self._record(request, base, record, answered, body, response, error, status, outcome, pair_ok,
                                len(wire), settle)
        finally:
            settle()

    def _record(self, request, base, record, answered, body, response, error, status, outcome, pair_ok, requests_made,
                settle):
        """Log the attempt's end and update the collector's state, both under the state lock; then raise the abort it
        calls for, if any."""
        key, digest = base["key"], base["request_sha256"]
        if outcome == "wire_violation":
            with self._state:
                self._consecutive_transport, self._streak = 0, []
                self.log.append("attempt", outcome=outcome, **base, **record)
                settle()
                raise self.abort(RequestRejected(f"{key}: one attempt made {requests_made} HTTP requests or left the "
                                                 "pinned address"))
        if body is None:
            with self._state:
                entry = self.log.append("attempt", outcome=outcome, **base, **record)
                at_limit = settle()
                if outcome == "transport_error":
                    self._transport[key] += 1
                    self._consecutive_transport += 1
                    self._streak.append(key)
                    if self.gate:
                        if status is not None and not 200 <= status < 300:
                            raise self.abort(GateStop(f"{key}: HTTP status {status}"))
                        if self._consecutive_transport >= GATE_CONSECUTIVE_TRANSPORT_STOP:
                            raise self.abort(GateStop(f"{GATE_CONSECUTIVE_TRANSPORT_STOP} consecutive transport failures"))
                    elif self._consecutive_transport >= CONSECUTIVE_TRANSPORT_PAUSE:
                        # The failures of a pausing streak count toward no request's five. The pause entry is
                        # appended here, under the same lock as the failure that reached the streak, so that no
                        # other entry falls between them and `index_log` forgives exactly these failures.
                        if self._abort is None or isinstance(self._abort, ProviderUnavailable):
                            for item in self._streak:
                                self._transport[item] -= 1
                            self._streak = []
                        raise self.abort(ProviderUnavailable(f"{CONSECUTIVE_TRANSPORT_PAUSE} consecutive transport-level "
                                                             "failures"))
                    return outcome, None
                self._consecutive_transport, self._streak = 0, []      # A refusal or a rejection breaks the streak.
                if outcome == "refused":
                    self._refused[key] = entry
                    self._refused_digests.add(digest)
            if outcome == "refused":
                self.registry.add(request_sha256=digest, mode=self.mode, folder=self.folder, request_key=key,
                                  provider_request_id=record["provider_request_id"], utc=entry["utc"])
                if at_limit:
                    raise self.abort(RefusalLimit(f"{self.budget.refusals} requests were refused by the provider; "
                                                  f"the limit is {self.budget.max_refusals}"))
                return outcome, None
            raise self.abort(RequestRejected(f"{key}: {outcome}, HTTP status {status}, {type(error).__name__}"))
        usage = body.get("usage")
        metered = usage if isinstance(usage, dict) else {}
        record.update({"response_id": body.get("id"), "served_model": body.get("model"),
                       "created_at": body.get("created_at"), "response_status": body.get("status"),
                       "incomplete_details": body.get("incomplete_details"),
                       "usage": {name: metered.get(name) for name in ("input_tokens", "output_tokens", "total_tokens",
                                                                      "input_tokens_details", "output_tokens_details")},
                       "settings": {name: body.get(name) for name in SETTINGS}})
        if not pair_ok:
            model, effort = ServedPair.reported(body)
            pinned = self.served.record() if self.served else "a model string the alias may report"
            with self._state:
                self._consecutive_transport, self._streak = 0, []
                if body.get("id"):
                    self._response_ids.add(body["id"])
                self.log.append("attempt", outcome="served_model_mismatch", **base, **record)
                settle()
                raise self.abort(ServedModelMismatch(f"Served model {model!r} with reasoning effort {effort!r} is not "
                                                     f"{pinned}"))
        text = answered.get("text") or ""
        parsed = getattr(response, "output_parsed", None)
        schema = request["kwargs"]["text_format"]
        with self._state:
            self._consecutive_transport, self._streak = 0, []      # A model response arrived.
            if body.get("id") and body.get("id") in self._response_ids:
                # Recorded as a response-level failure of this request and never saved; the request is asked
                # again, under the rule of five tries, once the operator clears the abort.
                self.log.append("attempt", outcome="duplicate_response_id", **base, **record)
                settle()
                self._counted[key] += 1
                raise self.abort(DuplicateResponseId(f"{key}: the provider repeated an earlier response id"))
            if body.get("id"):
                self._response_ids.add(body["id"])
            if error is not None or not isinstance(parsed, schema):
                cut = body.get("status") == "incomplete" and (body.get("incomplete_details") or {}).get("reason") == "max_output_tokens"
                outcome = "incomplete_output_limit" if cut else "invalid_output"
                content = {} if self.gate else {"output_text": text[:2000]}
                self.log.append("attempt", outcome=outcome, model_refusal=answered.get("model_refusal"), **content,
                                **base, **record)
                settle()
                self._counted[key] += 1
                if self.gate:
                    # The gate is not retried past a response without a valid payload, a refusal part in a 200
                    # response included: it stops, and fails, at the first one.
                    raise self.abort(GateStop(f"{key}: a response without a valid payload ({outcome})"))
                return outcome, None
            if self.served is None:
                self.served = ServedPair.first(body)
                self.log.append("served_pair", key=key, **self.served.record())
            entry = {**base, **record, "outcome": "valid", "key_order_ok": key_order(text) == list(KEY_ORDER[schema.__name__])}
            if not self.gate:
                entry.update(payload=parsed.model_dump(), output_text=text)
                entry["response_sha256"] = sha256_bytes(response_record(entry))
            # The log entry comes first. A crash before the file is written is repaired from the log.
            entry = self.log.append("attempt", **entry)
            settle()
            self._valid[key] = entry
        if not self.gate:
            save_once(response_path(self.out, key), response_record(entry))
        return "valid", entry

def _classify(error, status, answered=None) -> str:
    """Outcome of an attempt that produced no readable provider record."""
    import openai

    if isinstance(error, openai.APIConnectionError):     # Includes timeouts, also while reading a 200 body.
        return "transport_error"
    if status is None:
        return "unclassified"
    if 200 <= status < 300:
        return "transport_error"               # A 2xx whose body is not a provider record is no model response.
    if status in (408, 409, 429) or status >= 500:
        return "transport_error"
    if status == REFUSAL_STATUS and ((answered or {}).get("error") or {}).get("code") == REFUSAL_CODE:
        return "refused"
    return "rejected"                          # Every other 4xx, and a 3xx, which is never followed.


def build_sdk(api_key: str, hooks: Collector, *, project: str | None = None, transport=None,
              timeout: float = TIMEOUT_SECONDS):
    """The OpenAI client of Experiment 1 with retries off, the registered timeout and HTTP event hooks.

    The HTTP client follows no redirect and reads no proxy, certificate or other setting from the
    environment. The base URL is passed explicitly, and an organization or project in the environment
    is refused, so nothing outside this call changes where a request goes or whose account it names.
    """
    import openai

    for name in ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID"):
        if os.environ.get(name):
            raise RuntimeError(f"{name} is set in the environment. The collector pins the address and the account.")
    options = {"event_hooks": {"request": [hooks.on_request], "response": [hooks.on_response]},
               "follow_redirects": False, "trust_env": False}
    if transport is not None:
        options["transport"] = transport
    client = openai.OpenAI(api_key=api_key, base_url=BASE_URL, timeout=timeout, max_retries=0, project=project,
                           organization=None, http_client=openai.DefaultHttpxClient(**options))
    if client.organization is not None or client.project != project or str(client.base_url).rstrip("/") != BASE_URL:
        raise RuntimeError("The SDK client does not use the pinned address and account")
    return client
