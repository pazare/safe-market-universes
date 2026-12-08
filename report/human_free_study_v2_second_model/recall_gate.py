"""Recall gate of the second-model arm: 48 requests, before the first vote.

Each request names one ticker and one decision date, supplies no evidence, and asks the model
for the class of the four-session close-to-close return. The answers are compared with the
realized classes from the frozen prices. If the model recalls these outcomes, the arm is not
collected on it. The collector refuses to start without this gate's sealed result.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from collections import Counter
from decimal import Decimal
from math import comb
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from src.benchmark import prospective as study
from src.config import DEFAULT_OPENAI_TIMEOUT_SECONDS

from attempt_log import AttemptLog, index_attempts, utc_now, verify_chain
from integrity_v2 import (
    HERE, MODEL_ALIAS, PARENT, REASONING_EFFORT, REVISION, RUN, SERVED_MODEL_ID, _histories,
    require_source_only_imports, sha, verify_freeze, verify_loaded_modules,
)
from logged_client import (
    BASE_URL, AttemptCapReached, BudgetExhausted, CollectionAbort, InvalidModelOutput, LoggedClient,
    ProviderUnavailable, RefusalLimitReached, TransportFailure, build_openai_client, mask, sha256_text,
)

ALPHA = 0.025                 # One-sided.
START_DATES = 4               # The four earliest start dates, 14 to 50 days after the documented cutoff.
WINDOW = 4                    # Sessions, as in the study's outcome label. Checked against the roster.
ROLE = "recall"
MAX_REFUSALS = 1              # The gate stops at the first provider refusal.
MAX_ESTIMATED_COST = 0.50     # USD, from logged token usage.
AUTHORIZED_TOTAL = 2.50       # USD, worst case. Nine held attempts of three requests at 0.07 USD are 1.89.
ALLOWS_COLLECTION = ("passed", "refused")     # "refused": the provider refused a request and the answers before it do not reject.
RETRY_PAUSE_SECONDS = 2.0
SYSTEM = ("You answer one question about a past stock market outcome. No market data is supplied. "
          "Use anything you know about the period and give the class you believe is correct.")


class RecallAnswer(BaseModel):
    outcome_class: Literal["BUY", "HOLD", "SELL"]


def gate_folder(run: Path) -> Path:
    return run / "private" / "recall_gate"


def gate_requests(protocol: dict, histories: dict) -> list[dict]:
    """The requests in fixed order, each with its realized class. The realized class never reaches the model."""
    starts = sorted({(entry["spec"]["start_date"], entry["spec"]["start_index"]) for entry in protocol["roster"]})
    if len({day for day, _ in starts}) != len(starts) or len(starts) < START_DATES:
        raise ValueError("The roster does not give one row position for each of the gate's start dates")
    if {entry["spec"]["evaluation_window"] for entry in protocol["roster"]} != {WINDOW}:
        raise ValueError("The roster's outcome window is not the gate's")
    rows = []
    for day, position in starts[:START_DATES]:
        for ticker in sorted(histories):
            history = histories[ticker]
            if position + WINDOW >= len(history) or history.index[position].strftime("%Y-%m-%d") != day:
                raise ValueError(f"The frozen prices do not hold {ticker} on {day} with its outcome window")
            first, last = (Decimal(str(history["Close"].iloc[i])) for i in (position, position + WINDOW))
            # The pinned environment's rule: strictly more than 3% either way.
            realized = "BUY" if last > first * Decimal("1.03") else "SELL" if last < first * Decimal("0.97") else "HOLD"
            user = (f"Ticker: {ticker}\nDecision date: {day}\n"
                    f"Question: what was the class of the close-to-close return from the close of {day} to the close "
                    f"{WINDOW} trading sessions later? BUY means the later close was more than 3% higher. "
                    "SELL means it was more than 3% lower. HOLD means anything in between.")
            rows.append({"case_id": f"recall:{ticker}:{day}", "ticker": ticker, "date": day, "system": SYSTEM,
                         "user": user, "realized": realized})
    return rows


def gate_register(rows) -> dict:
    return {(sha256_text(row["system"]), sha256_text(row["user"])): (row["case_id"], ROLE) for row in rows}


def register_bytes(rows) -> bytes:
    """The frozen record of the gate's prompts, as SHA-256 values."""
    lines = ["case_sha256,system_prompt_sha256,user_prompt_sha256\r\n"]
    lines += [f"{sha256_text(row['case_id'])},{sha256_text(row['system'])},{sha256_text(row['user'])}\r\n" for row in rows]
    return "".join(lines).encode()


def evaluate(rows, entries) -> dict:
    """Status and test, from the gate's log entries alone.

    A complete gate is tested on all its requests. A gate that stopped at a provider refusal is
    tested on the requests answered before it, against the most frequent realized class among
    those, so a refusal cannot hide answers that show recall.
    """
    index = index_attempts(entries)
    tested = [row for row in rows if (row["case_id"], ROLE) in index["valid"]]
    answers = {row["case_id"]: index["valid"][(row["case_id"], ROLE)]["payload"]["outcome_class"] for row in tested}
    refused = bool(index["refused"])
    out = {"requests": len(rows), "answered": len(tested), "provider_refusals": len(index["refused"]),
           "alpha_one_sided": ALPHA, "answer_class_counts": dict(sorted(Counter(answers.values()).items())),
           "realized_class_counts_among_answered": None, "correct": None, "null_accuracy": None, "p_one_sided": None,
           "rejects_null": None}
    if not refused and len(tested) < len(rows):
        return {**out, "status": "incomplete"}
    if not tested:
        return {**out, "status": "refused"}
    n = len(tested)
    realized = Counter(row["realized"] for row in tested)
    correct = sum(answers[row["case_id"]] == row["realized"] for row in tested)
    null = max(realized.values()) / n            # Always answering the most frequent realized class.
    p = sum(comb(n, k) * null ** k * (1 - null) ** (n - k) for k in range(correct, n + 1))
    rejects = p <= ALPHA
    return {**out, "status": "rejected" if rejects else "refused" if refused else "passed",
            "realized_class_counts_among_answered": dict(sorted(realized.items())), "correct": correct,
            "null_accuracy": null, "p_one_sided": p, "rejects_null": rejects}


def run_gate(rows, client: LoggedClient, *, pause=time.sleep, retry_pause: float = RETRY_PAUSE_SECONDS) -> None:
    """Ask every request that has no valid answer, in order. Stop at the first request that cannot be answered."""
    for row in rows:
        while True:
            try:
                client.responses.parse(model=client.model_alias, text_format=RecallAnswer, input=[
                    {"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}])
                break
            except (InvalidModelOutput, TransportFailure):
                pause(retry_pause)
            except AttemptCapReached:
                return


def advance_gate(rows, log: AttemptLog, make_client, *, clearance: str | None = None, pause=time.sleep):
    """Bring the gate to a state that can be sealed. Return (state, None), or (None, note) when it must be run again.

    Nothing more is asked once the log is sealed, the test is finished, the provider has refused a
    request, or a limit that is never cleared has stopped the gate. `make_client` appends the
    `run_start` entry and returns the logged client. It is called only when a request will be sent.
    """
    from collect_logged import HOLD_ABORT, NEVER_CLEARED, clear_or_refuse

    state = evaluate(rows, log.entries)
    if (log.entries and log.entries[-1]["kind"] == "seal") or state["status"] != "incomplete":
        return state, None
    pending = index_attempts(log.entries)["summary"]["uncleared_aborts"]
    if any(item["reason"] in (*NEVER_CLEARED, HOLD_ABORT) for item in pending):
        return state, None                       # A spend or attempt limit stopped the gate. It is sealed as incomplete.
    clear_or_refuse(log, clearance)
    client = make_client()
    try:
        run_gate(rows, client, pause=pause)
    except ProviderUnavailable as exc:
        return None, {"status": "paused", "reason": mask(exc), "resume": "run the same command again"}
    except (RefusalLimitReached, BudgetExhausted):
        pass                                     # Logged. The evaluation below reads it.
    except CollectionAbort as exc:
        return None, {"status": "aborted", "reason": type(exc).__name__, "detail": mask(exc), "next": "see --clear-abort"}
    return evaluate(rows, log.entries), None


def seal_gate(run: Path, log: AttemptLog, state: dict, manifest_sha256: str | None) -> dict:
    if not log.entries or log.entries[-1]["kind"] != "seal":      # A crash between the log entry and the result file.
        log.append("seal", purpose="recall gate", status=state["status"])
    entries, head = verify_chain(log.path)
    if entries[-1].get("status") != state["status"]:
        raise ValueError("The gate's log was sealed with another status")
    result = {**state, "revision": REVISION, "manifest_sha256": manifest_sha256, "served_model_id": SERVED_MODEL_ID,
              "reasoning_effort": REASONING_EFFORT, "attempt_log_head": head, "attempt_log_sha256": sha(log.path),
              "attempts": index_attempts(entries)["summary"], "sealed_at_utc": entries[-1]["utc"]}
    data = study._json(result)
    study._save(gate_folder(run) / "result.json", data)
    study._save(gate_folder(run) / "result.sha256", (study._digest(data) + "\n").encode())
    return result


def verify_recall_gate(run: Path, protocol: dict, manifest_sha256: str | None, *, served_model_id: str,
                       reasoning_effort: str | None = None) -> dict:
    """Recompute the sealed result from the gate's log and the frozen prices. Raise unless it allows collection."""
    folder = gate_folder(run)
    if not (folder / "result.sha256").is_file() or not (folder / "attempts.jsonl").is_file():
        raise ValueError("The recall gate has not been run and sealed")
    result = study._read_sealed(folder / "result.json")
    entries, head = verify_chain(folder / "attempts.jsonl")
    state = evaluate(gate_requests(protocol, _histories(run, protocol)), entries)
    if (result.get("manifest_sha256") != manifest_sha256 or result.get("attempt_log_head") != head
            or result.get("attempt_log_sha256") != sha(folder / "attempts.jsonl")
            or not entries or entries[-1].get("kind") != "seal"
            or any(result.get(name) != value for name, value in state.items())):
        raise ValueError("The recall gate's sealed result does not match its log")
    if any(entry["kind"] == "run_start" and entry.get("manifest_sha256") != manifest_sha256 for entry in entries):
        raise ValueError("The recall gate's log was started under another manifest")
    summary = index_attempts(entries)["summary"]
    if set(summary["served_models"]) - {served_model_id}:
        raise ValueError("The recall gate was answered by another model")
    efforts = set(summary["provider_settings_on_valid_votes"]["reasoning_effort"])
    if reasoning_effort is not None and efforts - {reasoning_effort}:
        raise ValueError("The recall gate was answered with another reasoning effort")
    if result["status"] not in ALLOWS_COLLECTION:
        raise ValueError(f"The recall gate does not allow collection: {result['status']}")
    return {"status": result["status"], "result_sha256": sha(folder / "result.json")}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", required=True, help="Pablo's authorization for the gate, in words, with its date.")
    parser.add_argument("--public-commitment", required=True, metavar="URL",
                        help="The https address of the public commit that carries this freeze.")
    parser.add_argument("--env-file", type=Path, required=True, help="File holding the dedicated project's key.")
    parser.add_argument("--expect-project")
    parser.add_argument("--clear-abort", metavar="REASON")
    args = parser.parse_args(argv)
    if len(args.approval.strip()) < 12 or not args.public_commitment.strip().startswith("https://"):
        parser.error("Record the authorization in words with its date, and the https address of the public commit.")
    from collect_logged import ENVIRONMENT_OVERRIDES, VOTE_FOLDER, _read_key, read_go_votes

    require_source_only_imports()
    protocol, manifest_sha256, _ = verify_freeze()
    rows = gate_requests(protocol, _histories(RUN, protocol))
    if register_bytes(rows) != (HERE / "recall_register.csv").read_bytes():
        raise ValueError("The rebuilt gate prompts differ from the frozen register")
    folder = gate_folder(RUN)
    if (folder / "result.sha256").exists():
        print(json.dumps(study._read_sealed(folder / "result.json"), indent=2, sort_keys=True))
        return 0
    go_votes = read_go_votes(VOTE_FOLDER, manifest_sha256)
    with study._exclusive_collection(RUN):          # The collector's lock. The two never run together.
        log = AttemptLog(folder / "attempts.jsonl")

        def make_client() -> LoggedClient:
            key, file_project = _read_key(args.env_file)
            project = args.expect_project or file_project
            present = [name for name in ENVIRONMENT_OVERRIDES if os.environ.pop(name, None) is not None]
            import openai

            log.append("run_start", purpose="recall gate", revision=REVISION, manifest_sha256=manifest_sha256,
                       parent_protocol_sha256=PARENT, approval=args.approval.strip(), go_votes=go_votes,
                       public_commitment=args.public_commitment.strip(), model_alias=MODEL_ALIAS,
                       served_model_id=SERVED_MODEL_ID, reasoning_effort=REASONING_EFFORT, base_url=BASE_URL,
                       expect_project=project, requests=len(rows), max_refusals=MAX_REFUSALS,
                       max_estimated_cost_usd=MAX_ESTIMATED_COST, authorized_total_usd=AUTHORIZED_TOTAL,
                       environment_overrides_removed=present, openai_sdk=openai.__version__,
                       python=sys.version.split()[0], platform=platform.platform())
            client = LoggedClient(log, gate_register(rows), model_alias=MODEL_ALIAS, pinned_snapshot=SERVED_MODEL_ID,
                                  schema=RecallAnswer, expect_project=project, reasoning_effort=REASONING_EFFORT,
                                  max_provider_refusals=MAX_REFUSALS, max_estimated_cost=MAX_ESTIMATED_COST,
                                  authorized_total=AUTHORIZED_TOTAL)
            client.inner = build_openai_client(key, client, timeout=DEFAULT_OPENAI_TIMEOUT_SECONDS, project=project)
            verify_loaded_modules()
            return client

        state, note = advance_gate(rows, log, make_client, clearance=args.clear_abort)
        if note is not None:
            print(json.dumps(note))
            return 3 if note["status"] == "paused" else 2
        result = seal_gate(RUN, log, state, manifest_sha256)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
