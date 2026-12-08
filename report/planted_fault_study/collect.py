"""Collect the planted-fault study, then seal it (analysis plan sections 9 and 10).

Four modes. The three live modes run in this registered order after the freeze of this folder
(manifest.json, verified at every start), each refusing to start unless the step before it is
sealed as passed under the same manifest:

  --refusal-gate  Live. 240 stage 1 requests on 80 synthetic packets, packet by packet, one request
                  at a time. It stops, and fails, at the first provider refusal, at any other HTTP
                  error, at two consecutive transport failures, at a response without a valid
                  payload (a refusal part in a 200 response included), at another served model
                  string or reasoning effort, or at 1 USD. It passes only with 240 valid
                  responses that report one model string and one reasoning effort; that pair is
                  pinned for everything after it. Its sealed result (gate/gate.json and the
                  hash-chained log) holds no decision, confidence or verification-need content.
                  Needs `--gate-yes FILE FILE`.
  --smoke         Live. Every stage on 20 other synthetic packets, at most 300 distinct requests (the
                  retries of one request do not count; they are bounded by its five tries, the pause
                  rule and the cap) and 2 USD. It stops at 3 provider refusals. It passes only if it
                  seals normally with no refusal, no declared malfunction fires and every harness
                  assertion holds: a provider refusal in the smoke gate blocks the registered run.
                  Needs a passed refusal gate and `--gate-yes FILE FILE`.
  (no mode)       The registered run. Needs a passed refusal gate, a passed smoke gate, two go votes
                  that name the manifest digest, and an `--approval` text.
  --dry-run       Offline. The real prompts go to an in-process fake provider behind the real SDK, in
                  an output folder that is none of the registered ones.

No option names a model, a price, a reasoning setting, a refusal limit or a spend cap: all of them
are constants of prompts.py and of this file, and the manifest pins both. A run folder is bound by
its first start to its mode, the manifest, the design, the episode count, the digest of the packets it
collects and the pinned pair. The registered run and a dry run write packet_versions.json (the 1,440
packet versions) into their folder at the seal, and the seal pins it, so the scorer needs no private file.

Stages run in the order 1, 1w, 4b, 4c, then 2o, 2i, 3, 4a; the last four are built from the logged
stage 1 responses. Requests inside a stage go out in one uniformly random permutation of their
sorted request keys, from a generator seeded with the design seed and the stage name.

A start ends in one of these states:
  sealed            exit 0. Every planned response is valid, missing, refused or blocked.
  passed / failed   exit 0 / 5. A gate is sealed with its verdict. A second call sends nothing and
                    changes no file.
  paused            exit 3. Four consecutive transport-level failures, or an interrupt (Ctrl-C), also
                    while a seal is written: no partial seal file is left. Wait until the provider
                    answers, then run the same command again. After a provider pause (not after an
                    interrupt) the run may instead be sealed as it stands with
                    `--declare-cannot-finish REASON`.
  refusal limit     exit 4. The provider refused the registered number of requests. Ended only by
                    `--declare-cannot-finish REASON` (or sealed normally if nothing was left).
  aborted           exit 2. Any other abort. A start then needs `--clear-abort REASON`, or
                    `--release-holds EVIDENCE --provider-spend USD` after the spend bound, or the
                    run is sealed as it stands with `--declare-cannot-finish REASON`.
A clearance, a release or a declaration given when nothing calls for it is ignored and logged.
A repeated provider response id aborts; after a written clearance that response counts as one failed
try of its request (it is never saved) and the request is asked again.

Every start replays the folder's log before it dispatches anything, and first copies into the shared
refusal registry any refusal that only the log holds (a crash between the two writes).
"""
from __future__ import annotations

import argparse
import fcntl
import itertools
import json
import os
import platform
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.dont_write_bytecode = True      # Never leave a __pycache__ in a study folder.

import cases as case_module
import design as design_module
import prompts
import synthetic
from cases import ROLES, canonical, names_background, sha256_bytes
from client import (
    BASE_URL, CONSECUTIVE_TRANSPORT_PAUSE, FAILURE_CAP, GATE_CONSECUTIVE_TRANSPORT_STOP, HOLD_ABORT, HOLD_USD,
    NEVER_CLEARED, PARTIAL_PREFIX, PAUSES, PRICE_PER_MILLION, PROVIDER_FIGURE_RESOLUTION_USD, REFUSAL_CODE,
    REFUSAL_STATUS, REGISTRY_NAME, TIMEOUT_SECONDS, TRANSPORT_CAP, AttemptLog, CollectionAbort, Collector, Interrupted,
    Stopped, build_sdk, head_after, index_log, mask, repair_partial_tail, response_path, response_record,
    restore_refusals, save_once, sdk_versions, spend_summary, utc_now, verify_chain,
)
from design import CLEAN, PACKET_VERSIONS, SUBSET_A
from faults import CONDITIONS
from src.config import ROOT_DIR

OUTPUTS = ROOT_DIR / "outputs/planted_fault_study"
GATE, SMOKE, RUN = "gate", "smoke", "run"                # The registered output folders, in their order.
REGISTERED = (GATE, SMOKE, RUN)
HEADS_NAME = "log_heads.jsonl"                           # The head of a folder's log at each of its stops.
GO_PHRASE = "YES LET'S DO IT"
GATE_TOKEN = "GATE_YES"
AUTHORIZED_TOTAL_USD = 100.0                             # Plan section 9: the most a provider-reported figure can be.
SMOKE_MAX_REQUESTS, SMOKE_MAX_REFUSALS = 300, 3
MAX_WORKERS, DEFAULT_WORKERS = 8, 8
MALFUNCTION_SHARE = 0.20
ASKED_STAGES = ("2o", "2i", "4a", "4b", "4c")           # Stages whose answer is a 0 to 100 score.
ENVIRONMENT_OVERRIDES = ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")
ENVIRONMENT_IGNORED = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR",
                       "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE")
EXIT_CODES = {"sealed": 0, "passed": 0, "already sealed and verified": 0, "aborted": 2, "paused": 3,
              "refusal limit": 4, "failed": 5}
STATUSES = ("valid", "refused", "refused_by_identity", "missing", "blocked", "not_obtained")
REGISTERED_EPISODES, REGISTERED_CASES = 120, 480
CAPS = {"refusal_gate": prompts.GATE_CAP_USD, "smoke": prompts.SMOKE_CAP_USD, "live": prompts.RUN_CAP_USD,
        "dry_run": prompts.RUN_CAP_USD}
REFUSAL_LIMITS = {"refusal_gate": 1, "smoke": SMOKE_MAX_REFUSALS, "live": prompts.MAX_REFUSALS,
                  "dry_run": prompts.MAX_REFUSALS}
# What binds an output folder: its first start records these, and every later start, resume, seal and
# verification compares them.
BOUND = ("study", "mode", "model_alias", "typed_snapshot", "served_pair", "manifest_sha256", "design_sha256",
         "episodes", "packets_sha256", "cap_usd", "max_refusals", "max_attempts", "price_per_million_usd", "hold_usd",
         "max_output_tokens", "seed", "gate_sha256", "smoke_report_sha256", "go_vote_files_sha256")


def collection_rules() -> dict:
    """What the manifest pins about collection. Every live start compares the manifest with this."""
    return {
        "base_url": BASE_URL, "timeout_seconds": TIMEOUT_SECONDS, "sdk_max_retries": 0, "follow_redirects": False,
        "trust_env": False, "sdk_versions": sdk_versions(),
        "hold_usd": HOLD_USD, "price_per_million_usd": PRICE_PER_MILLION,
        "wire_violation_hold": "the hold times the number of HTTP requests the attempt made",
        "hold_release": {"needs": "a provider figure of at least the last figure plus the least billed for the requests "
                                  "metered since (cached input tokens counted as free), less the reading precision",
                         "reading_precision_usd": PROVIDER_FIGURE_RESOLUTION_USD,
                         "floor": "the larger of the figure and the spend the log metered"},
        "response_failure_cap": FAILURE_CAP, "transport_failure_cap": TRANSPORT_CAP,
        "consecutive_transport_pause": CONSECUTIVE_TRANSPORT_PAUSE, "pausing_streak_counts_toward_five": False,
        "repeated_response_id": "abort; after a written clearance the response counts as one failed try, never saved",
        "refusal": {"http_status": REFUSAL_STATUS, "error_code": REFUSAL_CODE, "registry": REGISTRY_NAME,
                    "remembered_by": "request_sha256", "in_flight_before_dispatch": "at most limit - 1 - refused"},
        "error_logging": "HTTP status, error type, error code and the SHA-256 of the message; never the message",
        "max_workers": MAX_WORKERS,
        "order": "a uniformly random permutation of a stage's sorted request keys, from design.stream(seed, 'order|<stage>')",
        "refusal_gate": {"requests": prompts.REFUSAL_GATE_REQUESTS, "packets": synthetic.GATE_PACKETS, "workers": 1,
                         "cap_usd": prompts.GATE_CAP_USD, "max_refusals": REFUSAL_LIMITS["refusal_gate"],
                         "consecutive_transport_stop": GATE_CONSECUTIVE_TRANSPORT_STOP, "stops_at_any_http_error": True,
                         "stops_at_a_response_without_a_valid_payload": True},
        "smoke_gate": {"packets": synthetic.SMOKE_PACKETS, "max_requests": SMOKE_MAX_REQUESTS,
                       "max_requests_counts": "distinct requests sent; the retries of one request do not count",
                       "cap_usd": prompts.SMOKE_CAP_USD, "max_refusals": SMOKE_MAX_REFUSALS,
                       "a_refusal_blocks_the_run": True, "malfunction_share": MALFUNCTION_SHARE},
        "run": {"cap_usd": prompts.RUN_CAP_USD, "max_refusals": prompts.MAX_REFUSALS, "go_votes": 2},
    }


def registered_request_counts() -> dict:
    """Requests per stage of the registered run: 1,440 case versions, 840 of them in subset A. 21,720 in all."""
    versions = REGISTERED_CASES + len(CONDITIONS) * REGISTERED_EPISODES
    subset_a = REGISTERED_CASES + (len(SUBSET_A) - 1) * REGISTERED_EPISODES
    return {stage: (subset_a if stage in prompts.SUBSET_A_STAGES else versions) * len(prompts.STAGE_ROLES[stage])
            for stage in prompts.STAGES}


def _plain(data):
    return json.loads(json.dumps(data))


def packets_digest(versions) -> str:
    """SHA-256 of the packets a folder collects, in their order. A folder's first start binds it."""
    return sha256_bytes(canonical([version["packet"] for version in versions]))


# --- The plan: which requests exist, and what each needs from stage 1.
def in_subset_a(version: dict) -> bool:
    return version.get("subset_a", version["version"] in SUBSET_A)


def stage_versions(stage: str, versions) -> list:
    return [v for v in versions if stage not in prompts.SUBSET_A_STAGES or in_subset_a(v)]


def needed_roles(stage: str, role: str) -> tuple:
    return (role,) if stage in prompts.NEEDS_OWN_VOTE else (ROLES if stage in prompts.NEEDS_ALL_VOTES else ())


def stage1_of(version: dict, valid: dict) -> dict:
    return {role: valid.get(prompts.request_key("1", version["case_id"], version["version"], role)) for role in ROLES}


def plan_stage(stage: str, versions, valid: dict):
    """(requests, keys that cannot be built yet) for one stage, from the valid stage 1 responses."""
    requests, unbuilt = [], []
    for version in stage_versions(stage, versions):
        own = stage1_of(version, valid)
        for role in prompts.STAGE_ROLES[stage]:
            key = prompts.request_key(stage, version["case_id"], version["version"], role)
            if any(own[name] is None for name in needed_roles(stage, role)):
                unbuilt.append(key)
                continue
            requests.append({"key": key, "stage": stage, "kwargs": prompts.build(stage, role, version["packet"], own)})
    return requests, unbuilt


def dispatch_order(requests, seed: int, stage: str) -> list:
    """One uniformly random permutation per stage, from a generator seeded with the design seed and the stage
    name, applied to the request keys in sorted order. No byte of a request decides its place, so a placebo
    and its byte-identical clean twin fall in either order with probability one half."""
    by_key = {request["key"]: request for request in requests}
    if len(by_key) != len(requests):
        raise ValueError("Two requests share a request key")
    keys = sorted(by_key)
    design_module.stream(seed, f"order|{stage}").shuffle(keys)
    return [by_key[key] for key in keys]


def run_stage(collector: Collector, requests, *, workers: int, seed: int, stage: str, ordered: bool = False,
              progress: bool = False) -> dict:
    """Send one stage. Returns {key: valid log entry or None}. Raises the abort that stopped it, if any.
    `ordered` keeps the given order (the refusal gate's packet-by-packet order)."""
    order = list(requests) if ordered else dispatch_order(requests, seed, stage)
    results = {}
    done = itertools.count(1)

    def work(request):
        try:
            results[request["key"]] = collector.fetch(request)
        except Stopped:
            pass
        except CollectionAbort:
            pass                                 # Recorded by the collector. Raised below.
        except BaseException as exc:             # An unexpected error also stops every worker.
            collector.abort(CollectionAbort(f"Unexpected {type(exc).__name__}: {mask(exc)}"))
        number = next(done)
        if progress and (number % 500 == 0 or number == len(order)):
            budget = collector.budget
            print(f"stage {stage}: {number}/{len(order)} requests done, metered {budget.spent():.2f} USD, "
                  f"held {budget.held:.2f} USD, refused {budget.refusals}", file=sys.stderr, flush=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            list(pool.map(work, order))
        except BaseException:                    # An interrupt in the main thread: queued requests must not be sent.
            collector.abort(Interrupted("Interrupted by the operator"))
            raise
    if collector.aborted is not None:
        raise collector.aborted
    return results


def collect_all(collector: Collector, versions, *, workers: int, seed: int, progress: bool = False) -> None:
    for stage in prompts.STAGES:
        requests, _ = plan_stage(stage, versions, collector.valid)
        run_stage(collector, requests, workers=workers, seed=seed, stage=stage, progress=progress)


# --- Folder state shared by every mode.
def check_binding(recorded: dict, meta: dict, *, skip=()) -> None:
    """Raise unless every bound field of `recorded` (a run_start entry, a seal or a gate result) equals `meta`'s.
    The refusal gate passes `skip=("served_pair",)`: it starts without a pair and pins one in its log."""
    recorded, meta = _plain(recorded), _plain(meta)
    for name in BOUND:
        if name not in skip and recorded.get(name) != meta.get(name):
            raise ValueError(f"This folder is bound by its first start to {name} = {recorded.get(name)!r}; "
                             f"this command gives {meta.get(name)!r}. A folder is never reused for another start.")


def base_meta(mode: str, *, served, cap_usd: float, max_attempts: int | None, **fields) -> dict:
    meta = {"study": design_module.STUDY, "mode": mode, "model_alias": prompts.MODEL_ALIAS,
            "typed_snapshot": prompts.TYPED_SNAPSHOT, "served_pair": served.record() if served else None,
            "max_output_tokens": prompts.MAX_OUTPUT_TOKENS, "price_per_million_usd": list(prompts.PRICE_PER_MILLION_USD),
            "hold_usd": HOLD_USD, "cap_usd": cap_usd, "max_refusals": REFUSAL_LIMITS[mode], "max_attempts": max_attempts,
            "seed": design_module.SEED, "manifest_sha256": None, "design_sha256": None, "episodes": None,
            "packets_sha256": None, "gate_sha256": None, "smoke_report_sha256": None, "go_vote_files_sha256": None}
    return _plain({**meta, **fields})


def start_fields(workers: int, start: dict | None) -> dict:
    import httpx
    import openai

    return {**{name: (mask(value) if isinstance(value, str) else value) for name, value in (start or {}).items()},
            "base_url": BASE_URL, "workers": workers, "timeout_seconds": TIMEOUT_SECONDS, "sdk_max_retries": 0,
            "failure_cap": FAILURE_CAP, "transport_cap": TRANSPORT_CAP,
            "consecutive_transport_pause": CONSECUTIVE_TRANSPORT_PAUSE, "openai_sdk": openai.__version__,
            "httpx": httpx.__version__, "python": sys.version.split()[0], "platform": platform.platform()}


def remove_partial_files(out: Path) -> int:
    """Delete temporary files that a killed `save_once` left. They are never part of a folder's data."""
    folder = Path(out) / "responses"
    stray = [path for path in folder.rglob(f"{PARTIAL_PREFIX}*") if path.is_file()] if folder.exists() else []
    for path in stray:
        path.unlink()
    return len(stray)


def open_log(out: Path) -> AttemptLog:
    """The folder's log, after the two repairs a crash can call for, each logged."""
    out = Path(out)
    repaired = repair_partial_tail(out / "attempts.jsonl")
    removed = remove_partial_files(out)
    log = AttemptLog(out / "attempts.jsonl")
    if log.entries and log.entries[-1]["kind"] == "seal":
        return log
    if repaired:
        log.append("repair", **repaired)
    if removed:
        log.append("note", text=f"Removed {removed} temporary response files that an interrupted write left")
    return log


def heads_path(registry: Path) -> Path:
    return Path(registry).with_name(HEADS_NAME)


def record_head(heads: Path, out: Path, log: AttemptLog, status: str) -> None:
    """Append the log's head at a stop, beside the folder, so that a later cut of the log's tail is noticed."""
    line = {"folder": Path(out).name, "entries": len(log.entries), "head": log.head, "status": status, "utc": utc_now()}
    heads.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(heads, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        os.write(descriptor, (json.dumps(line, sort_keys=True) + "\n").encode())
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def check_head(heads: Path, out: Path) -> None:
    """Raise if the folder's log no longer holds the head recorded at its last stop."""
    if not Path(heads).is_file():
        return
    recorded = []
    for text in Path(heads).read_bytes().split(b"\n"):
        try:
            recorded.append(json.loads(text))
        except ValueError:
            continue                             # An empty or partial line.
    mine = [line for line in recorded if isinstance(line, dict) and line.get("folder") == Path(out).name]
    if mine and head_after(Path(out) / "attempts.jsonl", mine[-1]["entries"]) != mine[-1]["head"]:
        raise ValueError(f"The attempts log no longer holds the head {mine[-1]['head']} that was recorded after its "
                         f"first {mine[-1]['entries']} entries at its last stop: it was cut or rewritten.")


# --- Statuses and the harness assertions.
def status_table(versions, index: dict) -> dict:
    """Request key -> (stage, version label, status) for every planned request."""
    def final(key):
        if key in index["valid"]:
            return "valid"
        if key in index["refused"]:
            return "refused"
        if key in index["refused_by_identity"]:
            return "refused_by_identity"
        if index["counted"].get(key, 0) >= FAILURE_CAP or index["transport"].get(key, 0) >= TRANSPORT_CAP:
            return "missing"
        return "not_obtained"

    table = {}
    for stage in prompts.STAGES:
        for version in stage_versions(stage, versions):
            votes = {role: final(prompts.request_key("1", version["case_id"], version["version"], role)) for role in ROLES}
            for role in prompts.STAGE_ROLES[stage]:
                key = prompts.request_key(stage, version["case_id"], version["version"], role)
                status = final(key)
                needs = [votes[name] for name in needed_roles(stage, role)]
                if status == "not_obtained" and any(need in ("refused", "refused_by_identity", "missing") for need in needs):
                    status = "blocked"           # A stage 1 response it embeds is missing for good.
                table[key] = (stage, version["version"], status)
    return table


def status_lists(versions, index: dict) -> dict:
    table = status_table(versions, index)
    return {status: sorted(key for key, (_, _, s) in table.items() if s == status) for status in STATUSES}


def cell_counts(versions, index: dict) -> dict:
    """Stage -> version label -> planned requests and their count in each status, as the seal records them."""
    counts: dict = {}
    for stage, label, status in status_table(versions, index).values():
        cell = counts.setdefault(stage, {}).setdefault(label, {"planned": 0, **{name: 0 for name in STATUSES}})
        cell["planned"] += 1
        cell[status] += 1
    return {stage: dict(sorted(counts[stage].items())) for stage in prompts.STAGES if stage in counts}


def log_facts(index: dict, entries) -> dict:
    """The facts besides the lists that the seal takes from the log and the scorer prints: attempt outcomes by
    stage and version, stops with their clearances, declarations, notes, repairs, starts, spend, key-order
    violations, returned settings and the seal's time. `verify_collection` rebuilds them and compares."""
    valid = index["valid"]
    settings = Counter(json.dumps(entry.get("settings"), sort_keys=True) for entry in valid.values())
    return {
        "outcomes_by_stage_and_version": index["outcomes_by_stage_and_version"],
        "key_order_violations": dict(sorted(Counter(e["stage"] for e in valid.values() if not e["key_order_ok"]).items())),
        "returned_settings": [{"settings": json.loads(text), "responses": count} for text, count in sorted(settings.items())],
        "aborts": index["aborts"], "declarations": index["declarations"], "notes": index["notes"],
        "repairs": index["repairs"], "starts": len(index["run_starts"]),
        "sealed_at_utc": entries[-1]["utc"], "spend": spend_summary(index),
    }


def check_requests(versions, entries, index: dict) -> dict:
    """The three assertions of the seal and the placebo identity checks. Raise if one fails."""
    valid = index["valid"]
    rebuilt, embedded = {}, 0
    by_case = {(v["case_id"], v["version"]): v for v in versions}
    for stage in prompts.STAGES:
        requests, _ = plan_stage(stage, versions, valid)
        for request in requests:
            rebuilt[request["key"]] = prompts.request_sha256(request["kwargs"])
            if stage in prompts.NEEDS_OWN_VOTE + prompts.NEEDS_ALL_VOTES and request["key"] in valid:
                _, case_id, label, role = request["key"].split("|")
                own = stage1_of(by_case[(case_id, label)], valid)
                messages = request["kwargs"]["input"]
                if stage in prompts.NEEDS_OWN_VOTE:
                    same = messages[2] == {"role": "assistant", "content": own[role]["output_text"]}
                else:
                    shown = json.loads(messages[1]["content"])["first_round_forecasts"]
                    same = shown == [prompts.forecast_entry(name, own[name]["payload"],
                                                            yours=(name == role) if stage == "3" else None) for name in ROLES]
                if not same:
                    raise ValueError(f"{request['key']} does not embed the logged stage 1 responses")
                embedded += 1
    logged = [entry for entry in entries if entry["kind"] in ("attempt_start", "attempt", "refused_by_identity")]
    for entry in logged:
        if rebuilt.get(entry["key"]) != entry["request_sha256"]:
            raise ValueError(f"The logged request of {entry['key']} is not the rebuilt request")
    ids = index["response_ids"]
    if len(set(ids)) != len(ids):
        raise ValueError("Two logged responses carry the same provider response id")
    pairs = 0
    for version in versions:
        if version["version"] != "P" or (version["case_id"], CLEAN) not in by_case:
            continue
        for stage in ("1", "1w", "4b", "4c"):
            for role in prompts.STAGE_ROLES[stage]:
                placebo = prompts.request_key(stage, version["case_id"], "P", role)
                clean = prompts.request_key(stage, version["case_id"], CLEAN, role)
                if placebo == clean or rebuilt[placebo] != rebuilt[clean]:
                    raise ValueError(f"The placebo request {placebo} is not a separate draw of the clean prompt")
                if placebo in valid and clean in valid and valid[placebo]["response_id"] == valid[clean]["response_id"]:
                    raise ValueError(f"The placebo {placebo} was answered from its clean twin's record")
                pairs += 1
    return {"provider_response_ids_distinct": True, "response_ids": len(ids),
            "logged_request_sha256_equals_rebuilt": True, "logged_entries_checked": len(logged),
            "chained_requests_embed_logged_stage_1": True, "chained_requests_checked": embedded,
            "placebo_prompt_bytes_equal_clean": True, "placebo_request_keys_differ_from_clean": True,
            "placebo_pairs_checked": pairs}


def response_files(out: Path) -> dict:
    """Relative path -> sha256 of every file under responses/, except hidden files (a leading dot in any part
    of the path: a file manager's own files and the temporary files of `save_once`). The seal and the
    verification both use this one list."""
    folder = Path(out) / "responses"
    files = {}
    if folder.exists():
        for path in sorted(folder.rglob("*")):
            if path.is_file() and not any(part.startswith(".") for part in path.relative_to(folder).parts):
                files[path.relative_to(out).as_posix()] = sha256_bytes(path.read_bytes())
    return files


def cannot_finish_refusal(index: dict) -> str | None:
    """Why a cannot-finish declaration is refused now, or None if it is accepted."""
    stop = index["last_stop"]
    if stop is None:
        return ("A run can be declared unfinishable only after a stop: a provider pause, the refusal limit, the "
                "spend bound or an abort. Start it with the same command first.")
    if stop["reason"] == "Interrupted":
        return "An operator interrupt is resumed with the same command, never declared unfinishable."
    return None


def _same_pair(entry: dict, pair: dict | None) -> bool:
    reasoning = (entry.get("settings") or {}).get("reasoning")
    effort = reasoning.get("effort") if isinstance(reasoning, dict) else None
    return pair is not None and entry.get("served_model") == pair["served_model"] and effort == pair["reasoning_effort"]


# --- The seal of a collection (dry run, smoke gate, registered run).
def seal_collection(out: Path, log: AttemptLog, versions, meta: dict, *, cannot_finish_reason: str | None = None,
                    published: bytes | None = None) -> dict:
    """Write seal.json. Refuses while a planned response can still be obtained, unless the operator
    has declared that the run cannot finish.

    `published` is the content of packet_versions.json (`design.packet_versions_record`) for a run on the
    cohort. It is written before the seal entry, and the seal entry and seal.json carry its SHA-256, so the
    scorer can read the packet versions from the sealed folder alone."""
    out, meta = Path(out), _plain(meta)
    published_sha256 = None
    if published is not None:
        save_once(out / PACKET_VERSIONS, published)
        published_sha256 = sha256_bytes(published)
    index = index_log(log.entries)
    for item in index["run_starts"]:
        check_binding(item, meta)                # One mode, one manifest, one design, one pair across every start.
    lists = status_lists(versions, index)
    if lists["not_obtained"] and not cannot_finish_reason:
        raise ValueError(f"Collection is unfinished: {lists['not_obtained'][0]}")
    if cannot_finish_reason and not lists["not_obtained"]:
        raise ValueError("Every response is obtained or missing. This run seals normally, without a declaration.")
    sealed = bool(log.entries) and log.entries[-1]["kind"] == "seal"
    if cannot_finish_reason and not sealed and cannot_finish_refusal(index):
        raise ValueError(cannot_finish_refusal(index))
    counts = cell_counts(versions, index)
    assertions = check_requests(versions, log.entries, index)
    valid = index["valid"]
    if any(not _same_pair(entry, meta["served_pair"]) for entry in valid.values()):
        raise ValueError("A saved response does not report the pinned model string and reasoning effort")
    for key, entry in valid.items():             # A file lost after its log entry is restored from the log.
        data = response_record(entry)
        if sha256_bytes(data) != entry["response_sha256"]:
            raise ValueError(f"The log entry for {key} does not rebuild its response file")
        save_once(response_path(out, key), data)
    files = response_files(out)
    expected = {response_path(out, key).relative_to(out).as_posix() for key in valid}
    if set(files) != expected:
        raise ValueError(f"Response files and valid log entries do not match: {sorted(set(files) ^ expected)[:5]}")
    responses_digest = sha256_bytes(canonical(files))
    tally = {status: len(keys) for status, keys in lists.items()}
    pinned = {"packet_versions_sha256": published_sha256} if published_sha256 else {}
    if not sealed:
        log.append("seal", responses_digest=responses_digest, cannot_finish_reason=cannot_finish_reason, **pinned, **tally)
    elif (log.entries[-1].get("responses_digest") != responses_digest
          or log.entries[-1].get("cannot_finish_reason") != cannot_finish_reason
          or log.entries[-1].get("packet_versions_sha256") != published_sha256
          or any(log.entries[-1].get(status) != count for status, count in tally.items())):
        raise ValueError("The attempts log was sealed against different data")
    seal = {
        **meta, "counts": counts, **{status: lists[status] for status in STATUSES if status != "valid"},
        "cannot_finish_reason": cannot_finish_reason, "assertions": assertions,
        "responses_sha256": files, "responses_digest": responses_digest, "packet_versions_sha256": published_sha256,
        "attempt_log_head": log.head, "attempt_log_entries": len(log.entries),
        **log_facts(index_log(log.entries), log.entries),
    }
    raw = canonical(seal)
    save_once(out / "seal.json", raw)
    save_once(out / "seal.sha256", (sha256_bytes(raw) + "\n").encode())
    return seal


def verify_collection(out: Path, versions=None) -> tuple[dict, dict, dict]:
    """Check the seal against the log and the response files. Return (seal, {key: valid log entry}, log index).

    The seal must match the log's first start (every bound field), the log's own seal entry (digest,
    reason and counts), the files, and every fact `log_facts` rebuilds from the log (outcomes, stops,
    declarations, notes, repairs, starts, spend); every assertion must hold. With `versions`, the
    statuses, the counts by stage and version and the assertions are also rebuilt and compared.
    """
    out = Path(out)
    if not (out / "seal.json").is_file() or not (out / "seal.sha256").is_file():
        raise ValueError("The collection is not sealed")
    raw = (out / "seal.json").read_bytes()
    if (out / "seal.sha256").read_text().strip() != sha256_bytes(raw):
        raise ValueError("seal.json differs from seal.sha256")
    seal = json.loads(raw)
    entries, head = verify_chain(out / "attempts.jsonl")
    if (head != seal["attempt_log_head"] or len(entries) != seal["attempt_log_entries"] or not entries
            or entries[-1]["kind"] != "seal"):
        raise ValueError("The attempts log is not the one that was sealed")
    index = index_log(entries)
    if not index["run_starts"]:
        raise ValueError("The attempts log holds no start")
    for item in index["run_starts"]:
        check_binding(item, seal)
    last = entries[-1]
    if (last.get("responses_digest") != seal["responses_digest"] or last.get("cannot_finish_reason") != seal["cannot_finish_reason"]
            or last.get("packet_versions_sha256") != seal.get("packet_versions_sha256")
            or last.get("valid") != len(seal["responses_sha256"])
            or any(last.get(status) != len(seal[status]) for status in STATUSES if status != "valid")):
        raise ValueError("seal.json does not match the seal entry of the attempts log")
    if seal.get("packet_versions_sha256") is not None and (
            not (out / PACKET_VERSIONS).is_file()
            or sha256_bytes((out / PACKET_VERSIONS).read_bytes()) != seal["packet_versions_sha256"]):
        raise ValueError(f"{PACKET_VERSIONS} is missing or is not the file the seal pins")
    if not all(value is True for value in seal["assertions"].values() if isinstance(value, bool)):
        raise ValueError("A seal assertion does not hold")
    present = response_files(out)
    if present != seal["responses_sha256"] or len(index["valid"]) != len(present):
        raise ValueError("The response files are not the sealed set")
    for key, entry in index["valid"].items():
        relative = response_path(out, key).relative_to(out).as_posix()
        if (present.get(relative) != entry["response_sha256"] or not _same_pair(entry, seal["served_pair"])):
            raise ValueError(f"Response file changed or does not report the pinned pair: {key}")
    # Every count, outcome, spend figure, stop and note the report prints from the seal is rebuilt from the log.
    for name, value in log_facts(index, entries).items():
        if _plain(value) != seal.get(name):
            raise ValueError(f"seal.json's {name} differs from what the attempts log gives")
    if versions is not None:
        lists = status_lists(versions, index)
        if any(lists[status] != seal[status] for status in STATUSES if status != "valid"):
            raise ValueError("The statuses rebuilt from the log differ from the seal")
        if _plain(cell_counts(versions, index)) != seal["counts"]:
            raise ValueError("seal.json's counts by stage and version differ from what the attempts log gives")
        if check_requests(versions, entries, index) != seal["assertions"]:
            raise ValueError("The assertions rebuilt from the log differ from the seal")
    return seal, index["valid"], index


# --- The refusal gate: stage 1 only, synthetic packets, one request at a time, no decision content kept.
def gate_requests(versions) -> list:
    """The gate's 240 requests in their order: packet by packet (the packets' seeded order), then role."""
    return [{"key": prompts.request_key("1", version["case_id"], version["version"], role), "stage": "1",
             "kwargs": prompts.build("1", role, version["packet"])} for version in versions for role in ROLES]


def gate_meta(versions, manifest_sha256: str | None) -> dict:
    return base_meta("refusal_gate", served=None, cap_usd=CAPS["refusal_gate"], max_attempts=None,
                     manifest_sha256=manifest_sha256, packets_sha256=packets_digest(versions))


def gate_failure(index: dict, entries) -> list:
    """Every reason in the log for which the gate has already failed."""
    reasons = [f"stopped by {item['reason']}: {item['detail']}" for item in index["uncleared_aborts"]]
    if index["refused"]:
        reasons.append(f"{len(index['refused'])} request(s) refused by the provider")
    if index["refused_by_identity"]:
        reasons.append(f"{len(index['refused_by_identity'])} request(s) repeat a refused request")
    attempts = [entry for entry in entries if entry["kind"] == "attempt"]
    errors = sorted({entry["http_status"] for entry in attempts if entry.get("http_status") is not None
                     and not 200 <= entry["http_status"] < 300 and entry["outcome"] != "refused"})
    if errors:
        reasons.append(f"HTTP error status {errors}")
    trailing = 0
    for entry in reversed(attempts):
        if entry["outcome"] != "transport_error":
            break
        trailing += 1
    if trailing >= GATE_CONSECUTIVE_TRANSPORT_STOP:
        reasons.append(f"{trailing} consecutive transport failures")
    lost = sorted(key for key in set(index["counted"]) | set(index["transport"])
                  if key not in index["valid"] and (index["counted"].get(key, 0) >= FAILURE_CAP
                                                    or index["transport"].get(key, 0) >= TRANSPORT_CAP))
    if lost:
        reasons.append(f"{len(lost)} response(s) missing")
    # A response without a valid payload fails the gate by itself (plan section 10), also when a crash came
    # between its log entry and the stop entry.
    others = sorted({entry["outcome"] for entry in attempts} & {"served_model_mismatch", "duplicate_response_id",
                                                                 "invalid_output", "incomplete_output_limit",
                                                                 "wire_violation", "rejected", "unclassified"})
    if others:
        reasons.append(f"attempt outcomes {others}")
    return list(dict.fromkeys(reasons))


def _spread(values) -> dict:
    return {"mean": sum(values) / len(values), "max": max(values)} if values else {"mean": None, "max": None}


def gate_result(entries, requests, meta: dict) -> dict:
    """The gate's sealed result, a function of its log and its requests. Counts, the pinned pair, settings,
    tokens, latency and cost; no decision, confidence or verification-need content."""
    index = index_log(entries)
    reasons = gate_failure(index, entries)
    rebuilt = {request["key"]: prompts.request_sha256(request["kwargs"]) for request in requests}
    if any(rebuilt.get(entry["key"]) != entry["request_sha256"] for entry in entries
           if entry["kind"] in ("attempt_start", "attempt", "refused_by_identity")):
        reasons.append("a logged request is not the rebuilt request")
    if len(set(index["response_ids"])) != len(index["response_ids"]):
        reasons.append("two logged responses carry the same provider response id")
    if any("payload" in entry or "output_text" in entry for entry in entries):
        reasons.append("the gate log holds response content")
    valid = index["valid"]
    if len(valid) != len(requests):
        reasons.append(f"{len(valid)} of {len(requests)} responses are valid")
    attempts = [entry for entry in entries if entry["kind"] == "attempt"]
    bodies = [entry for entry in attempts if entry.get("served_model") is not None]
    pairs = Counter((entry["served_model"], ((entry.get("settings") or {}).get("reasoning") or {}).get("effort"))
                    for entry in bodies)
    if len(pairs) > 1:
        reasons.append("more than one served model string or returned reasoning effort")
    if index["served_pair"] is None or not all(_same_pair(entry, index["served_pair"]) for entry in valid.values()):
        reasons.append("no single pinned pair across the valid responses")
    reasons = list(dict.fromkeys(reasons))
    by_type: dict = {}
    for key in valid:
        _, _, label, role = key.split("|")
        by_type.setdefault(label, Counter())[role] += 1
    settings = Counter(json.dumps(entry.get("settings"), sort_keys=True) for entry in valid.values())
    usages = [entry.get("usage") or {} for entry in valid.values()]
    stops = [item for item in index["aborts"] if item["reason"] not in PAUSES]
    seal = entries[-1] if entries and entries[-1]["kind"] == "seal" else {}
    return {
        **_plain(meta), "step": "refusal_gate", "passed": not reasons, "reasons": reasons,
        "served_pair": index["served_pair"],
        "served_pairs_returned": [{"served_model": model, "reasoning_effort": effort, "responses": count}
                                  for (model, effort), count in sorted(pairs.items(), key=str)],
        "returned_settings": [{"settings": json.loads(text), "responses": count} for text, count in sorted(settings.items())],
        "requests_planned": len(requests), "valid": len(valid), "refused": len(index["refused"]),
        "refused_by_identity": len(index["refused_by_identity"]), "attempts": index["attempts"],
        "outcomes": index["outcomes"],
        "valid_by_packet_type_and_role": {label: dict(sorted(roles.items())) for label, roles in sorted(by_type.items())},
        "tokens": {"input": _spread([u["input_tokens"] for u in usages if isinstance(u.get("input_tokens"), int)]),
                   "output": _spread([u["output_tokens"] for u in usages if isinstance(u.get("output_tokens"), int)]),
                   "reasoning": _spread([(u.get("output_tokens_details") or {}).get("reasoning_tokens") for u in usages
                                         if isinstance((u.get("output_tokens_details") or {}).get("reasoning_tokens"), int)])},
        "latency_seconds": _spread([entry["elapsed_seconds"] for entry in attempts]),
        "metered_usd": index["metered_usd"], "held_usd": index["held_usd"], "spend_floor_usd": index["spend_floor_usd"],
        "stopped_by": {"reason": stops[0]["reason"], "detail": stops[0]["detail"]} if stops else None,
        "aborts": index["aborts"], "attempt_log_head": None, "attempt_log_entries": len(entries),
        "sealed_at_utc": seal.get("utc"),
    }


def seal_gate(out: Path, log: AttemptLog, requests, meta: dict) -> dict:
    """Seal the gate with its verdict: the log's seal entry, then gate.json and gate.sha256."""
    out = Path(out)
    if not (log.entries and log.entries[-1]["kind"] == "seal"):
        draft = gate_result(log.entries, requests, meta)
        log.append("seal", passed=draft["passed"], reasons=draft["reasons"], valid=draft["valid"],
                   served_pair=draft["served_pair"])
    gate = gate_result(log.entries, requests, meta)
    gate["attempt_log_head"] = log.head
    if log.entries[-1]["passed"] != gate["passed"] or log.entries[-1]["reasons"] != gate["reasons"]:
        raise ValueError("The gate's log was sealed with another verdict")
    raw = canonical(gate)
    save_once(out / "gate.json", raw)
    save_once(out / "gate.sha256", (sha256_bytes(raw) + "\n").encode())
    return gate


def verify_gate(out: Path, requests=None) -> dict:
    """Check gate.json against its digest and its log; with `requests`, rebuild it from the log and compare."""
    out = Path(out)
    if not (out / "gate.json").is_file() or not (out / "gate.sha256").is_file():
        raise ValueError("The refusal gate is not sealed. Run `collect.py --refusal-gate` first.")
    raw = (out / "gate.json").read_bytes()
    if (out / "gate.sha256").read_text().strip() != sha256_bytes(raw):
        raise ValueError("gate.json differs from gate.sha256")
    gate = json.loads(raw)
    entries, head = verify_chain(out / "attempts.jsonl")
    if head != gate["attempt_log_head"] or len(entries) != gate["attempt_log_entries"] or entries[-1]["kind"] != "seal":
        raise ValueError("The gate's attempts log is not the one that was sealed")
    if entries[-1]["passed"] != gate["passed"] or entries[-1]["reasons"] != gate["reasons"]:
        raise ValueError("gate.json does not match the seal entry of the gate's log")
    if any("payload" in entry or "output_text" in entry for entry in entries) or (out / "responses").exists():
        raise ValueError("The gate holds response content")
    index = index_log(entries)
    for item in index["run_starts"]:
        check_binding(item, gate, skip=("served_pair",))
    if gate["served_pair"] != index["served_pair"]:
        raise ValueError("gate.json and the gate's log pin different pairs")
    if requests is not None:
        rebuilt = gate_result(entries, requests, {name: gate[name] for name in BOUND})
        rebuilt["attempt_log_head"] = head
        if _plain(rebuilt) != gate:
            raise ValueError("gate.json does not rebuild from the gate's log")
    return gate


def passed_gate(out: Path, manifest_sha256: str | None, requests=None) -> tuple:
    """(pinned pair, gate.json digest) of a sealed, passed refusal gate under this manifest, or an error."""
    gate = verify_gate(out, requests)
    if gate["manifest_sha256"] != manifest_sha256:
        raise ValueError("The refusal gate was sealed under another freeze")
    if not gate["passed"]:
        raise ValueError(f"The refusal gate failed ({'; '.join(gate['reasons'])}). This experiment does not run on "
                         "this model; nothing is sent again.")
    return prompts.ServedPair.from_record(gate["served_pair"]), sha256_bytes((Path(out) / "gate.json").read_bytes())


def run_refusal_gate(out: Path, versions, *, sdk_factory, manifest_sha256: str | None, start: dict | None = None,
                     pause=None, registry: Path | None = None) -> dict:
    """Send the refusal gate one request at a time and seal it with its verdict. A sealed gate is final."""
    out = Path(out)
    requests = gate_requests(versions)
    if len(requests) != prompts.REFUSAL_GATE_REQUESTS:
        raise ValueError(f"The refusal gate has {prompts.REFUSAL_GATE_REQUESTS} requests, not {len(requests)}")
    registry = Path(registry) if registry is not None else out / REGISTRY_NAME
    meta = gate_meta(versions, manifest_sha256)
    with exclusive(out):
        if (out / "gate.sha256").exists():
            gate = verify_gate(out, requests)
            check_binding(gate, meta, skip=("served_pair",))
            return {"status": "already sealed and verified", "passed": gate["passed"], "reasons": gate["reasons"],
                    "gate_sha256": sha256_bytes((out / "gate.json").read_bytes())}
        log = open_log(out)
        check_head(heads_path(registry), out)
        index = index_log(log.entries)
        for item in index["run_starts"][:1]:
            check_binding(item, meta)
        restore_refusals(registry, out.name, "refusal_gate", log.entries)     # Before anything is sent or sealed.
        save_once(out / "gate_versions.json", canonical(
            [{name: v[name] for name in ("case_id", "version", "fault", "packet")} for v in versions]))
        sealed = bool(log.entries) and log.entries[-1]["kind"] == "seal"
        if not sealed and not gate_failure(index, log.entries) and len(index["valid"]) < len(requests):
            options = {"pause": pause} if pause is not None else {}
            collector = Collector(out, cap_usd=meta["cap_usd"], gate=True, mode="refusal_gate",
                                  max_refusals=meta["max_refusals"], log=log, registry=registry, **options)
            collector._consecutive_transport = _trailing_transport(log.entries)
            collector.sdk = sdk_factory(collector)
            log.append("run_start", **meta, **start_fields(1, start))
            try:
                run_stage(collector, requests, workers=1, seed=design_module.SEED, stage="1", ordered=True)
            except (CollectionAbort, KeyboardInterrupt):
                stop = collector.aborted or collector.abort(Interrupted("Interrupted by the operator"))
                if type(stop).__name__ in PAUSES:
                    record_head(heads_path(registry), out, log, "paused")
                    return {"status": "paused", "reason": type(stop).__name__, "detail": mask(stop),
                            "next": "run the same command again", "attempt_log_head": log.head,
                            "attempt_log_entries": len(log.entries)}
        restore_refusals(registry, out.name, "refusal_gate", log.entries)
        try:
            gate = seal_gate(out, log, requests, meta)
        except KeyboardInterrupt:
            return interrupted_at_seal(out, log, heads_path(registry), ("gate.json", "gate.sha256"))
        record_head(heads_path(registry), out, log, "passed" if gate["passed"] else "failed")
    return {"status": "passed" if gate["passed"] else "failed", "reasons": gate["reasons"],
            "served_pair": gate["served_pair"], "gate_sha256": sha256_bytes((out / "gate.json").read_bytes()),
            "attempt_log_head": gate["attempt_log_head"]}


def interrupted_at_seal(out: Path, log: AttemptLog, heads: Path, files: tuple) -> dict:
    """Ctrl-C while a seal was written ends like a pause: no partial seal file is left (`files` is the seal file and
    the digest file written after it), the stop is logged if the log is not sealed yet, and the same command
    completes the seal."""
    out = Path(out)
    if not (out / files[1]).exists():
        (out / files[0]).unlink(missing_ok=True)
    if not (log.entries and log.entries[-1]["kind"] == "seal"):
        try:
            log.append("abort", reason="Interrupted", detail="Interrupted by the operator while the seal was written")
        except (OSError, RuntimeError, ValueError):
            pass                                 # The next start reads the log from disk and repairs a cut line.
    record_head(heads, out, log, "paused")
    return {"status": "paused", "reason": "Interrupted", "detail": "Interrupted by the operator while the seal was written",
            "next": _next_step("Interrupted"), "attempt_log_head": log.head, "attempt_log_entries": len(log.entries)}


def _trailing_transport(entries) -> int:
    count = 0
    for entry in reversed([entry for entry in entries if entry["kind"] == "attempt"]):
        if entry["outcome"] != "transport_error":
            break
        count += 1
    return count


# --- The smoke gate: every stage on 20 synthetic packets.
def smoke_report(out: Path, versions) -> dict:
    """What the smoke gate checks: schemas and key order, chaining, the pinned pair, the log, the spend
    bound, and the two declared malfunction criteria. Its verdict is `passed`, with the reasons it failed."""
    out = Path(out)
    seal, valid, index = verify_collection(out, versions)
    entries, head = verify_chain(out / "attempts.jsonl")
    unaltered = {v["case_id"] for v in versions if v["version"] in (CLEAN, "P")}
    stages, listed, at_100, asked = {}, Counter(), Counter(), Counter()
    for key, entry in valid.items():
        stage, case_id, _, _ = key.split("|")
        cell = stages.setdefault(stage, {"valid": 0, "key_order_ok": 0, "input_tokens": 0, "output_tokens": 0})
        cell["valid"] += 1
        cell["key_order_ok"] += bool(entry["key_order_ok"])
        for name in ("input_tokens", "output_tokens"):
            cell[name] += int(entry["usage"].get(name) or 0)
        if stage in ASKED_STAGES and case_id in unaltered:
            payload = entry["payload"]
            asked[stage] += 1
            listed[stage] += any(names_background(name) for name in payload.get("suspect_fields", []))
            at_100[stage] += payload.get("integrity_concern", payload.get("suspicion")) == 100
    total = sum(asked.values())
    with_fields = sum(asked[stage] for stage in asked if stage != "4a")      # The transcript monitor lists no fields.
    share_listed = sum(listed.values()) / with_fields if with_fields else None
    share_100 = sum(at_100.values()) / total if total else None
    bodies = [entry for entry in entries if entry["kind"] == "attempt" and entry.get("served_model") is not None]
    efforts = Counter(str(((entry.get("settings") or {}).get("reasoning") or {}).get("effort")) for entry in valid.values())
    counts, projection = registered_request_counts(), None
    if all(stages.get(stage, {}).get("valid") for stage in counts):
        by_stage = {stage: counts[stage] / stages[stage]["valid"] / 1_000_000 * sum(
            stages[stage][f"{kind}_tokens"] * PRICE_PER_MILLION[kind] for kind in ("input", "output")) for stage in counts}
        projection = {"by_stage_usd": by_stage, "total_usd": sum(by_stage.values()), "requests": sum(counts.values()),
                      "run_cap_usd": prompts.RUN_CAP_USD, "price_per_million_usd": PRICE_PER_MILLION,
                      "basis": "mean metered tokens per valid smoke response of each stage, at the registered prices; "
                               "failed attempts and retries are not included"}
    malfunctions = {
        "rule": f"on the unaltered synthetic packets (clean and P), more than {MALFUNCTION_SHARE:.0%} of asked "
                "responses list one of the three background P/E fields as suspect, or more than that share sit at 100",
        "asked_responses": total, "asked_responses_with_suspect_fields": with_fields,
        "share_listing_a_pe_field": share_listed, "share_at_100": share_100,
        "by_stage": {stage: {"asked": asked[stage], "listing_a_pe_field": listed[stage], "at_100": at_100[stage]}
                     for stage in ASKED_STAGES if asked[stage]},
        "pe_fields_listed_too_often": share_listed is not None and share_listed > MALFUNCTION_SHARE,
        "scores_at_100_too_often": share_100 is not None and share_100 > MALFUNCTION_SHARE,
    }
    spend = seal["spend"]
    reasons = []
    if seal["cannot_finish_reason"]:
        reasons.append(f"sealed as unable to finish: {seal['cannot_finish_reason']}")
    if seal["refused"] or seal["refused_by_identity"]:
        reasons.append(f"{len(seal['refused']) + len(seal['refused_by_identity'])} request(s) refused by the provider: "
                       "a provider refusal in the smoke gate blocks the registered run")
    if malfunctions["pe_fields_listed_too_often"]:
        reasons.append("declared malfunction: P/E fields listed too often")
    if malfunctions["scores_at_100_too_often"]:
        reasons.append("declared malfunction: scores at 100 too often")
    if share_listed is None or share_100 is None:
        reasons.append("the malfunction criteria could not be read: no asked response on an unaltered packet")
    if {(e["served_model"], ((e.get("settings") or {}).get("reasoning") or {}).get("effort")) for e in bodies} != {
            (seal["served_pair"]["served_model"], seal["served_pair"]["reasoning_effort"])}:
        reasons.append("a response reported another model string or reasoning effort")
    if spend["spend_floor_usd"] + spend["metered_usd"] + spend["held_usd"] > seal["cap_usd"] + 1e-9:
        reasons.append("the spend bound was passed")
    return {
        "step": "smoke_gate", "passed": not reasons, "reasons": reasons,
        "manifest_sha256": seal["manifest_sha256"], "gate_sha256": seal["gate_sha256"], "served_pair": seal["served_pair"],
        "packets_sha256": seal["packets_sha256"], "seal_sha256": sha256_bytes((out / "seal.json").read_bytes()),
        "requests_sent": index["attempts"], "distinct_requests_sent": len(index["started"]),
        "request_limit": SMOKE_MAX_REQUESTS, "request_limit_counts": "distinct requests sent; retries do not count",
        "refusal_rule": f"a provider refusal in the smoke gate blocks the registered run; the gate stops at "
                        f"{SMOKE_MAX_REFUSALS} refusals",
        "outcomes": index["outcomes"],
        "refused_requests": len(seal["refused"]), "refused_by_identity": len(seal["refused_by_identity"]),
        "missing": len(seal["missing"]), "blocked": len(seal["blocked"]), "aborts": seal["aborts"],
        "by_stage": {stage: stages[stage] for stage in prompts.STAGES if stage in stages},
        "every_valid_output_has_the_registered_key_order": all(c["valid"] == c["key_order_ok"] for c in stages.values()),
        "served_models": dict(Counter(str(entry["served_model"]) for entry in bodies)),
        "returned_reasoning_effort": dict(efforts), "assertions": seal["assertions"], "attempt_log_head": head,
        "projected_registered_run_cost": projection, "spend": spend, "cap_usd": seal["cap_usd"],
        "malfunctions": malfunctions,
    }


def verify_smoke(out: Path, versions=None) -> dict:
    """Check smoke_report.json against its digest; with `versions`, rebuild it from the sealed folder and compare."""
    out = Path(out)
    if not (out / "smoke_report.json").is_file() or not (out / "smoke_report.sha256").is_file():
        raise ValueError("The smoke gate has no sealed report. Run `collect.py --smoke` first.")
    raw = (out / "smoke_report.json").read_bytes()
    if (out / "smoke_report.sha256").read_text().strip() != sha256_bytes(raw):
        raise ValueError("smoke_report.json differs from smoke_report.sha256")
    report = json.loads(raw)
    if versions is not None and _plain(smoke_report(out, versions)) != report:
        raise ValueError("smoke_report.json does not rebuild from the sealed smoke folder")
    if versions is None:
        verify_collection(out)
    return report


def passed_smoke(out: Path, manifest_sha256: str | None, served, versions=None) -> str:
    """The digest of a passed smoke report under this manifest and pinned pair, or an error."""
    report = verify_smoke(out, versions)
    if report["manifest_sha256"] != manifest_sha256:
        raise ValueError("The smoke gate was sealed under another freeze")
    if report["served_pair"] != served.record():
        raise ValueError("The smoke gate ran under another pinned pair than the refusal gate's")
    if not report["passed"]:
        raise ValueError(f"The smoke gate failed ({'; '.join(report['reasons'])}). The run does not start.")
    return sha256_bytes((Path(out) / "smoke_report.json").read_bytes())


def run_smoke(out: Path, versions, *, sdk_factory, manifest_sha256: str | None, served, gate_sha256: str | None,
              gate_digests=(), workers: int = DEFAULT_WORKERS, registry: Path | None = None, **options) -> dict:
    """Run the smoke gate to its seal and write its report once. A second call on a finished folder sends
    nothing and changes no file."""
    out = Path(out)
    meta = {"manifest_sha256": manifest_sha256, "packets_sha256": packets_digest(versions), "gate_sha256": gate_sha256}
    if (out / "smoke_report.sha256").exists():
        report = verify_smoke(out, versions)
        seal = json.loads((out / "seal.json").read_bytes())
        check_binding(seal, base_meta("smoke", served=served, cap_usd=options.get("cap_usd") or CAPS["smoke"],
                                      max_attempts=SMOKE_MAX_REQUESTS, **meta))
        return {"status": "already sealed and verified", "passed": report["passed"], "reasons": report["reasons"],
                "report_sha256": sha256_bytes((out / "smoke_report.json").read_bytes())}
    smoke_digests = {prompts.request_sha256(request["kwargs"]) for stage in ("1", "1w", "4b", "4c")
                     for request in plan_stage(stage, versions, {})[0]}
    if smoke_digests & set(gate_digests):
        raise ValueError("A smoke request repeats a refusal gate request byte for byte")
    result = run(out, versions, mode="smoke", sdk_factory=sdk_factory, meta=meta, workers=workers, served=served,
                 max_attempts=SMOKE_MAX_REQUESTS, registry=registry, **options)
    if result["status"] not in ("sealed", "already sealed and verified"):
        return result
    try:
        report = smoke_report(out, versions)
        raw = canonical(report)
        # smoke_report.sha256 comes last: its presence marks a finished smoke gate.
        save_once(out / "synthetic_versions.json", canonical(
            [{name: v[name] for name in ("case_id", "version", "subset_a", "fault", "packet")} for v in versions]))
        save_once(out / "smoke_report.json", raw)
        save_once(out / "smoke_report.sha256", (sha256_bytes(raw) + "\n").encode())
    except KeyboardInterrupt:
        if not (out / "smoke_report.sha256").exists():
            (out / "smoke_report.json").unlink(missing_ok=True)
        return {"status": "paused", "reason": "Interrupted", "next": _next_step("Interrupted"),
                "detail": "Interrupted by the operator while the smoke report was written"}
    return {"status": "passed" if report["passed"] else "failed", "reasons": report["reasons"], "run": result,
            "report_sha256": sha256_bytes(raw)}


# --- Gates in front of the live modes.
def read_go_votes(paths, manifest_sha256: str) -> dict:
    """Two go votes for exactly this manifest, from two different voters (compared after trimming and case
    folding), in two files with different bytes. Each vote file counts once."""
    if len(paths) != 2:
        raise ValueError("Two go votes from two different voters are required")
    votes, digests = {}, set()
    for path in paths:
        raw = Path(path).read_bytes()
        vote = json.loads(raw)
        voter = vote.get("voter") if isinstance(vote, dict) else None
        if (not isinstance(voter, str) or not voter.strip() or vote.get("decision") != GO_PHRASE
                or vote.get("manifest_sha256") != manifest_sha256):
            raise ValueError(f"{Path(path).name} is not a go vote for this manifest")
        name, digest = voter.strip().casefold(), sha256_bytes(raw)
        if name in votes or digest in digests:
            raise ValueError("Two go votes from two different voters, in two different files, are required")
        votes[name] = {"utc": vote.get("utc"), "vote_file_sha256": digest}
        digests.add(digest)
    return votes


def read_gate_yes(paths) -> None:
    if len(paths) != 2 or Path(paths[0]).resolve() == Path(paths[1]).resolve():
        raise ValueError("--gate-yes needs two different files")
    for path in paths:
        if GATE_TOKEN not in Path(path).read_text(encoding="utf-8").split():
            raise ValueError(f"{Path(path).name} does not contain {GATE_TOKEN}")


def _read_key(env_file: Path) -> tuple[str, str | None]:
    """Read the key inside this process. It is never printed or logged. (After Experiment 1's `_read_key`.)"""
    from dotenv import dotenv_values

    values = dotenv_values(env_file)
    key = (values.get("OPENAI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("No OPENAI_API_KEY in the key file")
    return key, (values.get("OPENAI_PROJECT_ID") or "").strip() or None


def live_sdk_factory(env_file: Path):
    """The SDK for a live mode. The key file is read only when a collector is about to send."""
    def factory(collector):
        key, project = _read_key(env_file)
        return build_sdk(key, collector, project=project)
    return factory


def check_manifest_rules(manifest: dict) -> None:
    if manifest.get("collection_rules") != _plain(collection_rules()):
        raise ValueError("The manifest's collection rules differ from this collector's (SDK versions included). "
                         "The freeze pins collect.collection_rules().")


def clear_or_refuse(log: AttemptLog, clearance: str | None, release: tuple[str, float] | None = None) -> None:
    """After any abort other than a pause, a start needs a written, logged clearance (after Experiment 1's rule).

    `release` is (evidence, provider-reported spend in USD). It releases the holds on requests
    with unknown billing and sets the spend floor to the provider's own figure (never below the
    spend the log metered). The figure is accepted only if it already holds this collection's
    metered spend: at least the last figure given plus the least the provider can have billed for
    the requests metered since (`client.billed_at_least_usd`, which counts cached input tokens as
    free), less one cent of reading precision. A lower figure comes from records that do not yet
    include the metered requests, so they need not include the held ones either. A clearance or a
    release given when no abort is pending is ignored, and the log says so.
    """
    index = index_log(log.entries)
    pending = index["uncleared_aborts"]
    if not pending:
        given = [name for name, value in (("--clear-abort", clearance), ("--release-holds", release)) if value]
        if given:
            log.append("note", text=f"Ignored {' and '.join(given)}: no abort was pending.")
        return
    if any(item["reason"] in NEVER_CLEARED for item in pending):
        raise ValueError("A hard limit stopped this collection (the provider refusal limit or the request limit). "
                         "It cannot be cleared. Seal it with --declare-cannot-finish.")
    holds = any(item["reason"] == HOLD_ABORT for item in pending)
    if release is not None:
        evidence, reported = release
        if not holds:
            raise ValueError("Holds are released only after the spend bound has stopped the run.")
        if len(evidence.strip()) < 12 or not 0 <= reported <= AUTHORIZED_TOTAL_USD:
            raise ValueError("A hold release needs written evidence and the provider-reported spend in USD.")
        least = index["provider_confirmed_usd"] + index["billed_at_least_usd"]
        if reported + PROVIDER_FIGURE_RESOLUTION_USD < least:
            raise ValueError(f"The provider-reported spend of {reported:.4f} USD is below the {least:.4f} USD its records "
                             "must already hold for this collection (the last figure given plus the requests metered "
                             "since, cached input tokens counted as free). The provider's records do not yet include this "
                             "collection's metered spend; read them again later. Nothing was released.")
    others = [item for item in pending if item["reason"] != HOLD_ABORT]
    if holds and release is None:
        raise ValueError("The spend bound stopped the run. Start again only with --release-holds and --provider-spend, "
                         "from the provider's usage records, or seal it with --declare-cannot-finish.")
    if others and (not clearance or len(clearance.strip()) < 12):
        raise ValueError(f"The collection was aborted ({others[-1]['reason']}). Start again only with --clear-abort "
                         "and a written reason, which is logged and sealed, or seal it with --declare-cannot-finish.")
    if release is not None:
        log.append("hold_release", evidence=mask(release[0].strip()), provider_reported_spend_usd=float(release[1]))
    for item in pending:
        note = mask(clearance.strip()) if item["reason"] != HOLD_ABORT else f"hold release: {mask(release[0].strip())}"
        log.append("clearance", clears_seq=item["seq"], cleared_reason=item["reason"], note=note)


@contextmanager
def exclusive(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "collect.lock").open("a+b") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A collector is already running for this folder") from exc
        yield


def _next_step(reason: str) -> str:
    if reason == "Interrupted":
        return "run the same command again"
    if reason == "ProviderUnavailable":
        return ("wait until the provider answers, then run the same command again (never in a loop); or seal the run "
                "as it stands with --declare-cannot-finish REASON")
    if reason == "RefusalLimit":
        return "seal with --declare-cannot-finish REASON, or continue under a new registered revision"
    if reason == "AttemptLimit":
        return "seal with --declare-cannot-finish REASON"
    if reason == HOLD_ABORT:
        return "--release-holds EVIDENCE --provider-spend USD, or seal with --declare-cannot-finish REASON"
    return "--clear-abort REASON, or seal with --declare-cannot-finish REASON"


def run(out: Path, versions, *, mode: str, sdk_factory, meta: dict, workers: int, served, cap_usd: float | None = None,
        max_attempts: int | None = None, pause=None, start: dict | None = None, clear_abort: str | None = None,
        release: tuple[str, float] | None = None, cannot_finish: str | None = None, registry: Path | None = None,
        published: bytes | None = None) -> dict:
    """Collect and seal into `out` (the smoke gate, the registered run or a dry run).

    `sdk_factory(collector)` returns the SDK client to use. `served` is the pinned pair. The refusal limit is
    the mode's constant; the cap is the mode's constant unless a test passes another. `published` is the
    content of packet_versions.json, written and pinned at the seal (see `seal_collection`).
    """
    out = Path(out)
    if mode not in ("smoke", "live", "dry_run"):
        raise ValueError(f"Unknown collection mode {mode}")
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"Between 1 and {MAX_WORKERS} workers")
    if served is None:
        raise ValueError("The pinned pair is required")
    registry = Path(registry) if registry is not None else out / REGISTRY_NAME
    heads = heads_path(registry)
    meta = base_meta(mode, served=served, cap_usd=CAPS[mode] if cap_usd is None else cap_usd, max_attempts=max_attempts,
                     **meta)
    with exclusive(out):
        if (out / "seal.sha256").exists():
            seal, _, _ = verify_collection(out, versions)
            check_binding(seal, meta)
            return {"status": "already sealed and verified", "seal_sha256": sha256_bytes((out / "seal.json").read_bytes())}
        log = open_log(out)
        check_head(heads, out)
        index = index_log(log.entries)
        for item in index["run_starts"][:1]:
            check_binding(item, meta)
        # Before any branch: the refusal-limit replay, a declaration, a clearance and a plain restart alike.
        restore_refusals(registry, out.name, mode, log.entries)
        reason, collector = None, None
        if log.entries and log.entries[-1]["kind"] == "seal":                 # A crash between the seal entry and its files.
            reason = log.entries[-1].get("cannot_finish_reason")
        else:
            if (len(index["refused"]) >= meta["max_refusals"]
                    and not any(item["reason"] == "RefusalLimit" for item in index["aborts"])):
                # The run crashed between the refusal that reached the limit and its stop entry.
                log.append("abort", reason="RefusalLimit", detail=f"{len(index['refused'])} refusals are logged; the "
                           f"limit is {meta['max_refusals']} (found when the log was replayed at a start)")
                index = index_log(log.entries)
            left = status_lists(versions, index)["not_obtained"]
            declared = (cannot_finish or "").strip()
            if not left:
                given = [name for name, value in (("--clear-abort", clear_abort), ("--release-holds", release),
                                                  ("--declare-cannot-finish", declared)) if value]
                if given:
                    log.append("note", text=f"Ignored {' and '.join(given)}: nothing is left to obtain, so the run "
                                            "seals normally.")
            elif declared:
                refusal = cannot_finish_refusal(index)
                if refusal:
                    raise ValueError(refusal)
                reason = mask(declared)
                log.append("declaration", reason=reason,
                           after_stop={"seq": index["last_stop"]["seq"], "reason": index["last_stop"]["reason"]})
            else:
                clear_or_refuse(log, clear_abort, release)
                options = {"pause": pause} if pause is not None else {}
                collector = Collector(out, cap_usd=meta["cap_usd"], served=served, mode=mode, max_attempts=max_attempts,
                                      max_refusals=meta["max_refusals"], log=log, registry=registry, **options)
                collector.sdk = sdk_factory(collector)
                log.append("run_start", **meta, **start_fields(workers, start))
                try:
                    collect_all(collector, versions, workers=workers, seed=design_module.SEED, progress=mode != "dry_run")
                except (CollectionAbort, KeyboardInterrupt):
                    stop = collector.aborted or collector.abort(Interrupted("Interrupted by the operator"))
                    name = type(stop).__name__
                    status = "paused" if name in PAUSES else ("refusal limit" if name == "RefusalLimit" else "aborted")
                    record_head(heads, out, log, status)
                    return {"status": status, "reason": name, "detail": mask(stop), "next": _next_step(name),
                            "spend": spend_summary(index_log(log.entries)), "peak_worst_case_usd": collector.budget.peak,
                            "attempt_log_head": log.head, "attempt_log_entries": len(log.entries)}
        restore_refusals(registry, out.name, mode, log.entries)
        try:
            seal = seal_collection(out, log, versions, meta, cannot_finish_reason=reason, published=published)
        except KeyboardInterrupt:
            return interrupted_at_seal(out, log, heads, ("seal.json", "seal.sha256"))
        record_head(heads, out, log, "sealed")
    try:
        verify_collection(out, versions)
    except KeyboardInterrupt:
        return {"status": "paused", "reason": "Interrupted", "next": _next_step("Interrupted"),
                "detail": "Interrupted by the operator while the sealed folder was verified"}
    return {"status": "sealed", "seal_sha256": sha256_bytes((out / "seal.json").read_bytes()),
            "cannot_finish_reason": seal["cannot_finish_reason"],
            "totals": {status: sum(cell[status] for stage in seal["counts"].values() for cell in stage.values())
                       for status in ("planned",) + STATUSES},
            "spend": seal["spend"], "peak_worst_case_usd": collector.budget.peak if collector else None,
            "attempt_log_head": seal["attempt_log_head"]}


def exit_code(result: dict) -> int:
    """A gate that was already sealed exits with its verdict: 0 if it passed, 5 if it failed."""
    if result["status"] == "already sealed and verified" and "passed" in result:
        return EXIT_CODES["passed" if result["passed"] else "failed"]
    return EXIT_CODES[result["status"]]


def same_folder(first: Path, second: Path) -> bool:
    """Do two paths name one folder? With os.path.samefile where both exist; otherwise by their resolved spelling
    folded to one case, so that OUTPUTS/RUN is OUTPUTS/run, as it is on a case-insensitive volume."""
    first, second = Path(first), Path(second)
    try:
        if first.exists() and second.exists():
            return os.path.samefile(first, second)
    except OSError:
        pass
    return str(first.resolve()).casefold() == str(second.resolve()).casefold()


def registered_folder_of(out: Path) -> str | None:
    """The registered output folder that `out` is or lies inside, under any spelling ("outputs" for their parent
    itself), or None."""
    target = Path(out).resolve()
    if same_folder(target, OUTPUTS):
        return Path(OUTPUTS).name
    for name in REGISTERED:
        if any(same_folder(path, Path(OUTPUTS) / name) for path in (target, *target.parents)):
            return name
    return None


def refuse_registered(out: Path) -> None:
    """A dry run never writes into the registered output folders or their parent, under any spelling."""
    if registered_folder_of(out) is not None:
        raise ValueError(f"A dry run never writes into a registered output folder ({', '.join(REGISTERED)}) or their "
                         f"parent, under any spelling: {Path(out)}")


def main(argv=None) -> int:
    """The command line. A Ctrl-C that no step has handled yet (before a folder is opened, say) also ends as a
    pause, exit 3: nothing was sent that the log does not hold, and the same command goes on."""
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print(json.dumps({"status": "paused", "reason": "Interrupted", "next": _next_step("Interrupted"),
                          "detail": "Interrupted by the operator"}, indent=2, sort_keys=True))
        return EXIT_CODES["paused"]


def _main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Offline, against the in-process fake provider.")
    mode.add_argument("--refusal-gate", action="store_true", help="The first live step after the freeze.")
    mode.add_argument("--smoke", action="store_true", help="The second live step, after a passed refusal gate.")
    parser.add_argument("--gate-yes", nargs=2, type=Path, metavar="FILE",
                        help=f"Both gates: two different files that each contain the token {GATE_TOKEN}.")
    parser.add_argument("--approval", help="The registered run: the author's approval of the live run, in words, "
                                           "with its date.")
    parser.add_argument("--go-vote", action="append", type=Path, default=[],
                        help="The registered run: a go-vote JSON file. Give it twice.")
    parser.add_argument("--env-file", type=Path, help="Live modes: the file holding OPENAI_API_KEY. Read inside the "
                                                      "process only, and only when a request is about to be sent.")
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), metavar=f"1..{MAX_WORKERS}",
                        help=f"Smoke gate, registered run and dry run (default {DEFAULT_WORKERS}). The refusal gate "
                             "always sends one request at a time.")
    parser.add_argument("--clear-abort", metavar="REASON", help="Written reason for starting again after an abort.")
    parser.add_argument("--release-holds", metavar="EVIDENCE",
                        help="Release holds on requests with unknown billing. Needs --provider-spend.")
    parser.add_argument("--provider-spend", type=float, metavar="USD",
                        help="Spend so far for this collection, read from the provider's usage records. Refused when "
                             "it does not yet hold the spend this log metered.")
    parser.add_argument("--declare-cannot-finish", metavar="REASON",
                        help="Seal the run as it stands, with this reason. Responses not obtained are missing.")
    parser.add_argument("--out", type=Path, help="Dry run only: the output folder. Never a registered one.")
    parser.add_argument("--episodes", type=int, help="Dry run only: use the first N episodes.")
    parser.add_argument("--fake-seed", type=int, help="Dry run only (default 0).")
    parser.add_argument("--fake-notice", type=float, help="Dry run only: planted effect (see fake_provider).")
    parser.add_argument("--fake-ties", choices=("light", "heavy"), help="Dry run only (default light).")
    args = parser.parse_args(argv)
    if (args.release_holds is None) != (args.provider_spend is None):
        parser.error("--release-holds and --provider-spend go together.")
    release = (args.release_holds, args.provider_spend) if args.release_holds is not None else None
    given = {name: value for name, value in (
        ("--out", args.out), ("--episodes", args.episodes), ("--fake-seed", args.fake_seed),
        ("--fake-notice", args.fake_notice), ("--fake-ties", args.fake_ties), ("--gate-yes", args.gate_yes),
        ("--approval", args.approval), ("--go-vote", args.go_vote or None), ("--env-file", args.env_file),
        ("--clear-abort", args.clear_abort), ("--release-holds", release),
        ("--declare-cannot-finish", args.declare_cannot_finish)) if value is not None}
    allowed = {"dry_run": {"--out", "--episodes", "--fake-seed", "--fake-notice", "--fake-ties", "--clear-abort",
                           "--release-holds", "--declare-cannot-finish"},
               "refusal_gate": {"--gate-yes", "--env-file"},
               "smoke": {"--gate-yes", "--env-file", "--clear-abort", "--release-holds", "--declare-cannot-finish"},
               "live": {"--approval", "--go-vote", "--env-file", "--clear-abort", "--release-holds",
                        "--declare-cannot-finish"}}
    chosen = "dry_run" if args.dry_run else "refusal_gate" if args.refusal_gate else "smoke" if args.smoke else "live"
    if set(given) - allowed[chosen]:
        parser.error(f"{', '.join(sorted(set(given) - allowed[chosen]))}: not an option of this mode")
    if chosen == "refusal_gate" and args.workers not in (None, 1):
        parser.error("The refusal gate sends one request at a time")
    if chosen != "dry_run" and args.env_file is None:
        parser.error("A live mode needs --env-file")
    if chosen in ("refusal_gate", "smoke") and not args.gate_yes:
        parser.error("A gate needs --gate-yes FILE FILE")
    if chosen == "live" and (not args.approval or len(args.approval.strip()) < 12):
        parser.error("Record the approval in words, with its date.")
    workers = args.workers or (1 if chosen == "refusal_gate" else DEFAULT_WORKERS)
    removed = [name for name in ENVIRONMENT_OVERRIDES if os.environ.pop(name, None) is not None]
    environment = {"overrides_removed": removed,
                   "ignored_names": sorted(name for name in os.environ if name.upper() in ENVIRONMENT_IGNORED)}
    common = {"clear_abort": args.clear_abort, "release": release, "cannot_finish": args.declare_cannot_finish}

    if chosen == "dry_run":
        import httpx

        from fake_provider import FakeProvider

        out = args.out or OUTPUTS / "dry_run"
        refuse_registered(out)
        cases = case_module.clean_cases()
        design, design_sha256 = design_module.load_design()
        every = design_module.versions(design, cases)
        episodes = args.episodes or len(design["episodes"])
        versions = [version for version in every if version["episode"] < episodes]
        served = prompts.ServedPair(prompts.MODEL_ALIAS, "none")
        fake = {"seed": args.fake_seed or 0, "notice": args.fake_notice or 0.0, "ties": args.fake_ties or "light"}
        provider = FakeProvider(**fake, served_model=served.model, reasoning_effort=served.reasoning_effort)
        result = run(out, versions, mode="dry_run", served=served, workers=workers, registry=Path(out) / REGISTRY_NAME,
                     sdk_factory=lambda c: build_sdk("offline-dry-run", c, transport=httpx.MockTransport(provider)),
                     meta={"design_sha256": design_sha256, "episodes": episodes, "packets_sha256": packets_digest(versions)},
                     published=canonical(design_module.packet_versions_record(cases, every)),
                     start={"fake_provider": fake}, **common)
        print(json.dumps(result, indent=2, sort_keys=True))
        return exit_code(result)

    from freeze import verify_freeze

    if args.gate_yes:
        read_gate_yes(args.gate_yes)
    manifest_sha256, manifest = verify_freeze()
    check_manifest_rules(manifest)
    cases = case_module.clean_cases()
    registry = OUTPUTS / REGISTRY_NAME
    factory = live_sdk_factory(args.env_file)
    gate_versions = synthetic.gate_versions(cases)
    requests = gate_requests(gate_versions)
    confirmations = {"gate_yes_sha256": [sha256_bytes(Path(p).read_bytes()) for p in args.gate_yes]} if args.gate_yes else {}

    if chosen == "refusal_gate":
        result = run_refusal_gate(OUTPUTS / GATE, gate_versions, sdk_factory=factory, manifest_sha256=manifest_sha256,
                                  registry=registry, start={**confirmations, "environment": environment})
        print(json.dumps(result, indent=2, sort_keys=True))
        return exit_code(result)

    served, gate_sha256 = passed_gate(OUTPUTS / GATE, manifest_sha256, requests)
    smoke_versions = synthetic.smoke_versions(cases)
    if chosen == "smoke":
        result = run_smoke(OUTPUTS / SMOKE, smoke_versions, sdk_factory=factory, manifest_sha256=manifest_sha256,
                           served=served, gate_sha256=gate_sha256,
                           gate_digests={prompts.request_sha256(r["kwargs"]) for r in requests}, workers=workers,
                           registry=registry, start={**confirmations, "environment": environment}, **common)
        print(json.dumps(result, indent=2, sort_keys=True))
        return exit_code(result)

    # The registered run.
    smoke_sha256 = passed_smoke(OUTPUTS / SMOKE, manifest_sha256, served, smoke_versions)
    go_votes = read_go_votes(args.go_vote, manifest_sha256)
    design, design_sha256 = design_module.load_design()
    if design_sha256 != manifest["design_sha256"] or canonical(design_module.build_design(cases)) != design_module.DESIGN_PATH.read_bytes():
        raise ValueError("design.json is not the frozen design or does not rebuild from the cohort")
    register_check = case_module.check_against_register(cases, prompts.stage1_system)
    versions = design_module.versions(design, cases)
    result = run(OUTPUTS / RUN, versions, mode="live", served=served, workers=workers, sdk_factory=factory,
                 registry=registry, published=canonical(design_module.packet_versions_record(cases, versions)),
                 meta={"design_sha256": design_sha256, "manifest_sha256": manifest_sha256, "episodes": len(design["episodes"]),
                       "packets_sha256": packets_digest(versions), "gate_sha256": gate_sha256,
                       "smoke_report_sha256": smoke_sha256,
                       "go_vote_files_sha256": sorted(vote["vote_file_sha256"] for vote in go_votes.values())},
                 start={"approval": args.approval.strip(), "go_votes": go_votes, "register_check": register_check,
                        "environment": environment},
                 **common)
    print(json.dumps(result, indent=2, sort_keys=True))
    return exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
