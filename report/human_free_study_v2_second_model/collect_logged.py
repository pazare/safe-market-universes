"""Collect the committee votes through the logged client, then seal the collection.

This file calls the provider only from `main`, and `main` refuses to start without a
record of Pablo's authorization and a go vote from each of the two agents. Everything
else here runs offline.

Collection ends in exactly one of three states.

1. Complete. Every case and role has one valid vote from the pinned snapshot.
2. Complete with affected episodes. A case and role that receives ATTEMPT_CAP provider
   responses without a valid vote, or TRANSPORT_CAP attempts without a model response, is
   missing. Its episode stops there and is listed as affected. With at most
   MAX_AFFECTED_EPISODES of them the study is scored under the missing-vote rule.
3. Cannot finish. More than MAX_AFFECTED_EPISODES affected episodes, or a hard limit, or
   an abort that is not cleared. The operator then seals the run with
   `--declare-cannot-finish`. The seal records the counts and the reason. No confirmatory
   result exists, and nothing is collected again, replaced or rescored.

A pause after repeated transport failures is none of these. The same command resumes it.
Any other abort stops every later start until the operator clears it with `--clear-abort`
and a written reason. The log records every start, abort and clearance.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from src.benchmark import prospective as study
from src.benchmark.models import BenchmarkStrategyPayload
from src.benchmark.prospective_committee import run_prospective_vote
from src.config import DEFAULT_OPENAI_TIMEOUT_SECONDS, ROOT_DIR

import prompt_register
from recall_gate import verify_recall_gate
from attempt_log import AttemptLog, index_attempts, utc_now, vote_is_missing
from integrity_v2 import (
    ATTEMPT_CAP, HERE, MODEL_ALIAS, PARENT, REASONING_EFFORT, REVISION, RUN, SERVED_MODEL_ID, TRANSPORT_CAP, _histories,
    _missing_vote, checkpoint_digest, first_missing_vote, replay, require_source_only_imports, sha,
    verify_collection, verify_freeze, verify_loaded_modules,
)
from logged_client import (
    AUTHORIZED_TOTAL, BASE_URL, MAX_CONSECUTIVE_TRANSPORT_FAILURES, MAX_ESTIMATED_COST, MAX_TOTAL_ATTEMPTS,
    AttemptCapReached, CollectionAbort, InvalidModelOutput, LoggedClient, ProviderUnavailable, TransportFailure,
    build_openai_client, install, mask,
)

MAX_AFFECTED_EPISODES = 6          # 5% of 120.
MAX_WORKERS = 4
DEFAULT_WORKERS = 4                # The refusal stop is exact at any worker count (see logged_client).
RETRY_PAUSE_SECONDS = 2.0
GO_PHRASE = "YES LET'S DO IT"
VOTERS = ("codex", "fable")       # The two agents whose agreement Pablo made the condition of the run.
VOTE_FOLDER = RUN / "private" / "coordination"
NEVER_CLEARED = ("AttemptLimitReached", "SpendLimitReached", "RefusalLimitReached")
HOLD_ABORT = "WorstCaseBoundReached"   # Cleared only by a logged release of holds with the provider's figure.
ENVIRONMENT_OVERRIDES = ("OPENAI_BASE_URL", "OPENAI_ORG_ID", "OPENAI_PROJECT_ID")


def collect_run(run: Path, protocol: dict, identity: str, *, workers: int = MAX_WORKERS, pause=time.sleep,
                retry_pause: float = RETRY_PAUSE_SECONDS) -> None:
    """Request every vote that has no checkpoint. The logged client must already be installed."""
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError("Use between one and four episode workers.")
    histories = _histories(run, protocol)
    stop = Event()
    failures: list[BaseException] = []

    class Stopped(Exception):
        pass

    def vote(name, observation, *, model):
        # A call already in flight finishes and is logged. No new call starts once a stop is known.
        if stop.is_set():
            raise Stopped
        return run_prospective_vote(name, observation, model=model)

    def work(entry):
        history = histories[entry["spec"]["ticker"]].copy(deep=True)
        while not stop.is_set():
            try:
                study._collect_episode(run, entry, history, protocol, identity, vote)
                return
            except (AttemptCapReached, Stopped):
                return                      # The episode stops at its missing vote, or the run is stopping.
            except (InvalidModelOutput, TransportFailure):
                pause(retry_pause)          # Already logged. Resume this episode from its checkpoints.
            except BaseException as exc:    # An abort or an unexpected error stops every worker.
                failures.append(exc)
                stop.set()
                return

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            list(pool.map(work, protocol["roster"]))
        except BaseException:               # An interrupt in the main thread also stops the workers.
            stop.set()
            raise
    if failures:
        raise failures[0]


def seal_collection(run: Path, protocol: dict, identity: str, log: AttemptLog, *, revision: str,
                    manifest_sha256: str | None, pinned_snapshot: str, attempt_cap: int = ATTEMPT_CAP,
                    transport_cap: int = TRANSPORT_CAP, cannot_finish_reason: str | None = None) -> dict:
    """Write the sealed episodes and the collection seal.

    Raise before writing anything if a vote is still obtainable, unless the operator has
    declared that the run cannot finish, or if any saved vote differs from the provider
    response recorded for it in the attempts log.
    """
    private = run / "private"
    index = index_attempts(log.entries)
    histories = _histories(run, protocol)
    episodes, affected, unfinished = [], [], []
    for entry in protocol["roster"]:
        spec = entry["spec"]
        missing = first_missing_vote(run, entry)
        if missing is None:
            episodes.append(study._collect_episode(run, entry, histories[spec["ticker"]], protocol, identity,
                                                   _missing_vote))
            continue
        record = {"episode_id": spec["episode_id"], "ticker": spec["ticker"], "start_date": spec["start_date"],
                  "missing": {"case_id": missing[0], "role": missing[1]}}
        if vote_is_missing(index, missing, attempt_cap=attempt_cap, transport_cap=transport_cap):
            affected.append(record)
        elif cannot_finish_reason:
            unfinished.append(record)
        else:
            raise ValueError(f"Collection is unfinished: {missing[0]}/{missing[1]} has no vote "
                             "and has not reached an attempt cap")
    if cannot_finish_reason and not unfinished:
        raise ValueError("Every vote is collected or missing. This run seals normally, without a declaration.")
    if cannot_finish_reason and not index["summary"]["uncleared_aborts"]:
        raise ValueError("A run can be declared unfinishable only after an abort that has not been cleared. "
                         "A paused or interrupted run is resumed with the same command.")
    replay(run, protocol, identity, episodes, affected, index, pinned_snapshot=pinned_snapshot,
           unfinished=unfinished, attempt_cap=attempt_cap, transport_cap=transport_cap)
    data = {"protocol_sha256": identity, "episodes": episodes}
    if affected:
        data["affected"] = affected
    if cannot_finish_reason:
        data["unfinished"], data["cannot_finish_reason"] = unfinished, cannot_finish_reason
    # With no affected or unfinished episode these are the bytes the pinned collector writes.
    raw = study._json(data)
    study._save(private / "episodes.json", raw)
    study._save(private / "episodes.sha256", (study._digest(raw) + "\n").encode())
    digest = checkpoint_digest(run)
    last = log.entries[-1] if log.entries else {}
    if last.get("kind") != "seal":
        log.append("seal", episodes_sha256=study._digest(raw), checkpoint_digest=digest,
                   complete_episodes=len(episodes), affected_episodes=len(affected),
                   unfinished_episodes=len(unfinished), cannot_finish_reason=cannot_finish_reason)
    elif last.get("episodes_sha256") != study._digest(raw) or last.get("checkpoint_digest") != digest:
        raise ValueError("The attempts log was sealed against different data")
    summary = index_attempts(log.entries)["summary"]
    seal = {
        "revision": revision, "manifest_sha256": manifest_sha256, "parent_protocol_sha256": identity,
        "sealed_at_utc": log.entries[-1]["utc"], "episodes_sha256": study._digest(raw),
        "checkpoint_digest": digest, "attempt_log_sha256": sha(log.path), "attempt_log_head": log.head,
        "complete_episodes": len(episodes), "affected_episodes": len(affected),
        "unfinished_episodes": len(unfinished), "cannot_finish_reason": cannot_finish_reason,
        "estimable": not cannot_finish_reason and len(affected) <= MAX_AFFECTED_EPISODES, "attempts": summary,
    }
    raw_seal = study._json(seal)
    study._save(private / "collection_seal.json", raw_seal)
    study._save(private / "collection_seal.sha256", (study._digest(raw_seal) + "\n").encode())
    return seal


def read_go_votes(folder: Path, manifest_sha256: str) -> dict:
    """Both agents' go votes for exactly this frozen manifest, or an error. Nothing starts on one vote."""
    votes = {}
    for voter in VOTERS:
        path = folder / f"vote_{voter}.json"
        if not path.is_file():
            raise ValueError(f"No go vote on file from {voter}")
        vote = json.loads(path.read_bytes())
        if (not isinstance(vote, dict) or vote.get("voter") != voter or vote.get("decision") != GO_PHRASE
                or vote.get("manifest_sha256") != manifest_sha256):
            raise ValueError(f"The vote on file from {voter} is not a go for this manifest")
        votes[voter] = {"utc": vote.get("utc"), "vote_file_sha256": sha(path)}
    return votes


def clear_or_refuse(log: AttemptLog, clearance: str | None, release: tuple[str, float] | None = None) -> None:
    """After any abort other than the transport pause, a start needs a written, logged clearance.

    `release` is (evidence, provider-reported spend in USD). It releases the holds on requests
    with unknown billing and sets the spend floor to the provider's own figure.
    """
    pending = index_attempts(log.entries)["summary"]["uncleared_aborts"]
    if release is not None:
        evidence, reported = release
        if not any(item["reason"] == HOLD_ABORT for item in pending):
            raise ValueError("Holds are released only after the worst-case bound has stopped the run.")
        if len(evidence.strip()) < 12 or not 0 <= reported <= AUTHORIZED_TOTAL:
            raise ValueError("A hold release needs written evidence and the provider-reported spend in USD, "
                             f"which cannot exceed the authorized {AUTHORIZED_TOTAL:.2f}.")
        log.append("hold_release", evidence=evidence.strip(), provider_reported_spend_usd=float(reported))
    if not pending:
        if clearance:
            raise ValueError("There is no abort to clear")
        return
    if any(item["reason"] in NEVER_CLEARED for item in pending):
        raise ValueError("A hard limit stopped this collection. It cannot be cleared. Seal it with "
                         "--declare-cannot-finish.")
    others = [item for item in pending if item["reason"] != HOLD_ABORT]
    if len(others) < len(pending) and release is None:
        raise ValueError("Holds on requests with unknown billing reached the authorized amount. Start again "
                         "only with --release-holds and --provider-spend, from the provider's usage records.")
    if others and (not clearance or len(clearance.strip()) < 12):
        raise ValueError(f"The collection was aborted ({others[-1]['reason']}). Start again only with "
                         "--clear-abort and a written reason, which is logged and reported.")
    for item in pending:
        note = clearance.strip() if item["reason"] != HOLD_ABORT else f"hold release: {release[0].strip()}"
        log.append("clearance", clears_seq=item["seq"], cleared_reason=item["reason"], note=note)


def _read_key(env_file: Path) -> tuple[str, str | None]:
    from dotenv import dotenv_values

    values = dotenv_values(env_file)
    key = (values.get("OPENAI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(f"No OPENAI_API_KEY in {env_file}")
    return key, (values.get("OPENAI_PROJECT_ID") or "").strip() or None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--approval", required=True,
                        help="Pablo's authorization of the live run, in his words, with its date. Recorded in the log.")
    parser.add_argument("--env-file", type=Path, default=ROOT_DIR / ".env",
                        help="File holding OPENAI_API_KEY. Use the dedicated project's key file when one exists.")
    parser.add_argument("--expect-project",
                        help="Project id every response must carry. Abort before saving a vote if it differs.")
    parser.add_argument("--workers", type=int, choices=range(1, MAX_WORKERS + 1), default=DEFAULT_WORKERS)
    parser.add_argument("--public-commitment", required=True, metavar="URL",
                        help="Where this freeze was made public before the first vote (commit or registry URL).")
    parser.add_argument("--clear-abort", metavar="REASON",
                        help="Written reason for starting again after an abort. Logged and reported.")
    parser.add_argument("--release-holds", metavar="EVIDENCE",
                        help="Release holds on requests with unknown billing. Needs --provider-spend.")
    parser.add_argument("--provider-spend", type=float, metavar="USD",
                        help="Spend so far for this collection, read from the provider's usage records.")
    parser.add_argument("--declare-cannot-finish", metavar="REASON",
                        help="Seal the run as it stands, with this reason. No confirmatory result will exist.")
    args = parser.parse_args(argv)
    if len(args.approval.strip()) < 12:
        parser.error("Record the authorization in words, with its date.")
    if (args.release_holds is None) != (args.provider_spend is None):
        parser.error("--release-holds and --provider-spend go together.")
    release = (args.release_holds, args.provider_spend) if args.release_holds is not None else None
    if not args.public_commitment.strip().startswith("https://"):
        parser.error("--public-commitment takes the https address of the public commit or registry entry.")
    require_source_only_imports()
    protocol, manifest_sha256, _ = verify_freeze()
    private = RUN / "private"
    if (private / "collection_seal.sha256").exists():
        verify_collection(RUN, protocol, PARENT, pinned_snapshot=SERVED_MODEL_ID, reasoning_effort=REASONING_EFFORT)
        print(json.dumps({"status": "already sealed and verified"}))
        return 0
    go_votes = read_go_votes(VOTE_FOLDER, manifest_sha256)
    gate = verify_recall_gate(RUN, protocol, manifest_sha256, served_model_id=SERVED_MODEL_ID,
                              reasoning_effort=REASONING_EFFORT)
    rebuilt = prompt_register.encode(prompt_register.register_rows(RUN, protocol))
    if rebuilt != (HERE / "prompt_register.csv").read_bytes():
        raise ValueError("The rebuilt prompts differ from the frozen register")
    with study._exclusive_collection(RUN):
        log = AttemptLog(private / "attempts.jsonl")
        sealed = bool(log.entries) and log.entries[-1]["kind"] == "seal"   # A crash between the two seal files.
        reason = (args.declare_cannot_finish or "").strip() or None
        if sealed:
            reason = log.entries[-1].get("cannot_finish_reason")
        elif not reason:
            clear_or_refuse(log, args.clear_abort, release)
            key, file_project = _read_key(args.env_file)
            project = args.expect_project or file_project
            present = [name for name in ENVIRONMENT_OVERRIDES if os.environ.pop(name, None) is not None]
            os.environ["OPENAI_API_KEY"] = key   # The pinned call path checks that a key is set.
            import openai

            log.append("run_start", revision=REVISION, manifest_sha256=manifest_sha256,
                       parent_protocol_sha256=PARENT, approval=args.approval.strip(), go_votes=go_votes, recall_gate=gate,
                       public_commitment=args.public_commitment.strip(),
                       model_alias=MODEL_ALIAS, served_model_id=SERVED_MODEL_ID,
                       reasoning_effort=REASONING_EFFORT, base_url=BASE_URL,
                       expect_project=project, workers=args.workers,
                       timeout_seconds=DEFAULT_OPENAI_TIMEOUT_SECONDS, sdk_max_retries=2,
                       attempt_cap=ATTEMPT_CAP, transport_cap=TRANSPORT_CAP, max_total_attempts=MAX_TOTAL_ATTEMPTS,
                       max_estimated_cost_usd=MAX_ESTIMATED_COST, authorized_total_usd=AUTHORIZED_TOTAL,
                       max_consecutive_transport_failures=MAX_CONSECUTIVE_TRANSPORT_FAILURES,
                       environment_overrides_removed=present, openai_sdk=openai.__version__,
                       python=sys.version.split()[0], platform=platform.platform())
            client = LoggedClient(log, prompt_register.load(HERE / "prompt_register.csv"), model_alias=MODEL_ALIAS,
                                  pinned_snapshot=SERVED_MODEL_ID, schema=BenchmarkStrategyPayload,
                                  expect_project=project, reasoning_effort=REASONING_EFFORT)
            client.inner = build_openai_client(key, client, timeout=DEFAULT_OPENAI_TIMEOUT_SECONDS, project=project)
            install(client)
            verify_loaded_modules()
            try:
                collect_run(RUN, protocol, PARENT, workers=args.workers)
            except ProviderUnavailable as exc:
                print(json.dumps({"status": "paused", "reason": mask(exc), "resume": "run the same command again"}))
                return 3
            except CollectionAbort as exc:
                print(json.dumps({"status": "aborted", "reason": type(exc).__name__, "detail": mask(exc),
                                  "next": "see --clear-abort and --declare-cannot-finish"}))
                return 2
        seal = seal_collection(RUN, protocol, PARENT, log, revision=REVISION, manifest_sha256=manifest_sha256,
                               pinned_snapshot=SERVED_MODEL_ID, cannot_finish_reason=reason)
    verify_collection(RUN, protocol, PARENT, pinned_snapshot=SERVED_MODEL_ID, reasoning_effort=REASONING_EFFORT)
    print(json.dumps({"status": "sealed", "sealed_at_utc": utc_now(), **seal}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
