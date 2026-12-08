"""Verify the second-model arm's freeze and read its sealed collection offline."""
from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

from src.benchmark import prospective as study
from src.benchmark.models import CommitteeVote
from src.benchmark.prospective_review import public_evidence
from src.config import ROOT_DIR
from src.strategy_agents import STRATEGY_CONFIGS

from attempt_log import index_attempts, is_provider_refusal, verify_chain, vote_is_missing

HERE = Path(__file__).resolve().parent
RUN = ROOT_DIR / "outputs/human_audit/prospective_20261207_120_second_model"
PARENT = "dbb7a0977948d734685ab3c708141d762505e93cc8226eebead8ea3265aa8d9c"          # The primary protocol with `model` changed.
PRIMARY_RUN = ROOT_DIR / "outputs/human_audit/prospective_20261207_120"
PRIMARY_PARENT = "73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd"
PRIMARY_PROMPT_REGISTER_SHA256 = "f8d6b745381587f86b347cf787c15fac6bfca48ea7159c490d2346bb53bfb37a"
PRIMARY_PLAN_SHA256 = "c78beb29cf2dcf129d0dad7ebd9c8654df987e406f4f3042ae7a3870cf4a6668"
REVISION = "human-free-error-localization-v2-second-model-r2"
MODEL_ALIAS = "gpt-6-luna"
SERVED_MODEL_ID = "gpt-6-luna"       # The provider lists this one identifier and no dated snapshot.
REASONING_EFFORT = "medium"          # The provider's default for this model. Required on every valid vote.
ATTEMPT_CAP = 5
MAX_PROVIDER_REFUSALS = 7          # As in the logged client. The freeze installer checks they agree.
TRANSPORT_CAP = 5
RESULTS = RUN / "results_human_free_v2_second_model.json"
SEAL_KEYS = {"protocol_sha256", "episodes", "affected", "unfinished", "cannot_finish_reason"}


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def artifact_check(observation):
    """The comparator sees only fields supplied to the committee in its prompt."""
    public = public_evidence(observation)
    raw, tools = public["market_features"], public["tool_evidence"]
    reported_rsi = tools.get("valuation_tool", {}).get("reported_rsi_14")
    reported_trend = tools.get("trend_tool", {}).get("reported_short_vs_long_ma_pct")
    raw_trend = raw.get("short_vs_long_ma_pct")
    rsi_missing = raw.get("rsi_14") is not None and reported_rsi is None
    trend_differs = (raw_trend is not None and reported_trend is not None and
                     not math.isclose(raw_trend, reported_trend, abs_tol=1e-6, rel_tol=0))
    return {"flagged": rsi_missing or trend_differs}


def folder_entries(folder: Path) -> set[str]:
    """Every file and directory below the folder, as relative POSIX paths.

    A top-level `.DS_Store`, which the macOS Finder writes when a folder is opened, is ignored.
    Python never imports it.
    """
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*")} - {".DS_Store"}


def check_folder(folder: Path, manifest: dict) -> None:
    """The frozen folder holds exactly the listed files. An extra module could shadow a pinned one."""
    expected = set(manifest["files_sha256"]) | {"manifest.json", "manifest.sha256"}
    present = folder_entries(folder)
    if present != expected:
        raise ValueError(f"The frozen folder holds unlisted or missing entries: {sorted(present ^ expected)}")
    for name, digest in manifest["files_sha256"].items():
        if Path(name).name != name or sha(folder / name) != digest:
            raise ValueError(f"Frozen analysis file changed: {name}")


def verify_same_cases_as_primary(protocol: dict) -> None:
    """The identical 480 cases and prompts as the primary arm. The two protocols differ in `model` only."""
    raw = (PRIMARY_RUN / "protocol.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != PRIMARY_PARENT:
        raise ValueError("The primary arm's protocol is not the registered one")
    primary = json.loads(raw)
    if primary["model"] == protocol["model"] or study._json({**primary, "model": protocol["model"]}) != study._json(protocol):
        raise ValueError("The second arm's protocol must differ from the primary arm's in the model and nothing else")
    if (sha(HERE / "prompt_register.csv") != PRIMARY_PROMPT_REGISTER_SHA256
            or sha(HERE / "primary_analysis_plan.md") != PRIMARY_PLAN_SHA256):
        raise ValueError("The prompt register or the copy of the primary plan differs from the primary arm's file")


def verify_freeze():
    seal = sha(HERE / "manifest.json")
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    active = json.loads((RUN / "ACTIVE_STUDY.json").read_bytes())
    if ((HERE / "manifest.sha256").read_text().strip() != seal
            or active["active_revision"] != REVISION or active["manifest_sha256"] != seal
            or manifest["active_revision"] != REVISION or manifest["study_votes_at_freeze"] != 0):
        raise ValueError("The second-model freeze or the active revision does not match its recorded digest")
    check_folder(HERE, manifest)
    for relative, digest in manifest["extra_pinned_sha256"].items():
        if sha(ROOT_DIR / relative) != digest:
            raise ValueError(f"Pinned support file changed: {relative}")
    protocol, identity = study._protocol(RUN)
    if manifest["parent_protocol_sha256"] != PARENT or identity != PARENT:
        raise ValueError("The underlying collection protocol differs from the frozen cohort")
    if (protocol["model"] != MODEL_ALIAS or manifest["served_model_id"] != SERVED_MODEL_ID
            or manifest["reasoning_effort"] != REASONING_EFFORT):
        raise ValueError("The model or the reasoning effort named in the protocol or manifest changed")
    verify_same_cases_as_primary(protocol)
    for ticker, digest in protocol["market_sha256"].items():
        if sha(RUN / "private/market" / f"{ticker}.csv") != digest:
            raise ValueError(f"Frozen prices changed for {ticker}")
    return protocol, seal, manifest


def require_source_only_imports() -> None:
    """Production runs ignore cached bytecode beside the sources and write none."""
    prefix = sys.pycache_prefix
    if not sys.dont_write_bytecode or prefix is None or any(Path(prefix).rglob("*.pyc")):
        raise RuntimeError(
            "Run with: python -B -X pycache_prefix=<new empty directory>. Cached bytecode is then ignored.")


def allowed_local_modules() -> set:
    protocol = json.loads((RUN / "protocol.json").read_bytes())
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    return ({(ROOT_DIR / p).resolve() for p in protocol["method_sha256"]}
            | {(ROOT_DIR / p).resolve() for p in manifest["extra_pinned_sha256"]}
            | {(HERE / name).resolve() for name in manifest["files_sha256"]})


def verify_loaded_modules(modules=None, allowed=None) -> None:
    """Every local module in the process is a pinned method file or a listed study file."""
    allowed = allowed if allowed is not None else allowed_local_modules()
    root, environment = ROOT_DIR.resolve(), (ROOT_DIR / ".venv").resolve()
    for name, module in sorted((modules if modules is not None else dict(sys.modules)).items()):
        origin = getattr(module, "__file__", None)
        if not origin:
            continue
        path = Path(origin).resolve()
        if root in path.parents and environment not in path.parents and path not in allowed:
            raise ValueError(f"An unpinned local module is loaded: {name} from {path}")


def checkpoint_digest(run: Path) -> str:
    """One digest over every saved vote checkpoint: sorted 'relative path, sha256' lines."""
    votes = run / "private" / "votes"
    lines = [f"{path.relative_to(run).as_posix()} {sha(path)}\n" for path in sorted(votes.rglob("*.json"))] \
        if votes.exists() else []
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def first_missing_vote(run: Path, entry: dict):
    """The first case and role, in collection order, with no saved checkpoint."""
    for case_id in entry["case_ids"]:
        for role in STRATEGY_CONFIGS:
            if not (run / "private" / "votes" / case_id / f"{role}.json").exists():
                return case_id, role
    return None


def _histories(run, protocol):
    histories = {}
    for ticker, expected in protocol["market_sha256"].items():
        contents = (run / "private/market" / f"{ticker}.csv").read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError("Market history integrity failure")
        histories[ticker] = study._history(contents, ticker)
    return histories


def _missing_vote(*args, **kwargs):
    raise ValueError("Checkpoint missing during offline replay")


def replay(run, protocol, identity, episodes, affected, index, *, pinned_snapshot, unfinished=(),
           attempt_cap=ATTEMPT_CAP, transport_cap=TRANSPORT_CAP):
    """Rebuild every sealed episode from checkpoints and frozen prices, and match it to the attempts log.

    `affected` episodes stopped at a missing vote. `unfinished` episodes exist only in a
    cannot-finish seal: they stopped for another reason and have a vote still obtainable.
    """
    roster = protocol["roster"]
    by_id = {entry["spec"]["episode_id"]: entry for entry in roster}
    incomplete = list(affected) + list(unfinished)
    affected_ids = [item["episode_id"] for item in incomplete]
    if len(set(affected_ids)) != len(affected_ids) or not set(affected_ids) <= set(by_id):
        raise ValueError("The affected-episode list is malformed")
    complete = [entry for entry in roster if entry["spec"]["episode_id"] not in set(affected_ids)]
    if [ep.get("episode_id") for ep in episodes] != [entry["spec"]["episode_id"] for entry in complete]:
        raise ValueError("Incomplete or additional episodes")
    vote_dir = run / "private/votes"

    def files(entries):
        return {vote_dir / case / f"{role}.json" for entry in entries for case in entry["case_ids"]
                for role in STRATEGY_CONFIGS}

    required, optional = files(complete), files([by_id[i] for i in affected_ids])
    present = set(vote_dir.rglob("*.json")) if vote_dir.exists() else set()
    if not required <= present or not present <= required | optional:
        raise ValueError("Missing or unexpected vote checkpoints")
    if index["duplicate_valid"]:
        raise ValueError("The attempts log holds two valid responses for one case and role")
    histories = _histories(run, protocol)
    for entry, actual in zip(complete, episodes):
        spec = entry["spec"]
        history = histories[spec["ticker"]]
        replayed = study._collect_episode(run, entry, history, protocol, identity, _missing_vote)
        if study._json(replayed) != study._json(actual):
            raise ValueError("Sealed episodes disagree with checkpoint and observation replay")
        for offset, step in enumerate(actual["steps"]):
            for role, vote in step["committee_votes"].items():
                CommitteeVote.model_validate(vote)
                if vote["strategy_key"] != role or vote["name"] != STRATEGY_CONFIGS[role]["name"]:
                    raise ValueError("Vote role identity mismatch")
                logged = index["valid"].get((step["case_id"], role))
                if logged is None:
                    raise ValueError(f"No logged provider response for {step['case_id']}/{role}")
                expected = {**logged["payload"], "name": vote["name"], "strategy_key": role}
                if expected != vote or logged.get("response_model") != pinned_snapshot:
                    raise ValueError(f"The saved vote differs from its logged response: {step['case_id']}/{role}")
            counts = Counter(v["decision"] for v in step["committee_votes"].values())
            majority = counts.most_common(1)[0][0] if max(counts.values()) >= 2 else "HOLD"
            t = spec["start_index"] + offset
            close = Decimal(str(history["Close"].iloc[t]))
            future = Decimal(str(history["Close"].iloc[t + 4]))
            outcome = "BUY" if future > close * Decimal("1.03") else (
                "SELL" if future < close * Decimal("0.97") else "HOLD")
            if step["initial_action"] != majority or step["realized_outcome"] != outcome:
                raise ValueError("Majority forecast or independently recomputed outcome mismatch")
    for item in incomplete:
        entry = by_id[item["episode_id"]]
        missing = first_missing_vote(run, entry)
        if (missing is None or item.get("missing") != {"case_id": missing[0], "role": missing[1]}
                or item.get("ticker") != entry["spec"]["ticker"] or item.get("start_date") != entry["spec"]["start_date"]
                or set(item) != {"episode_id", "ticker", "start_date", "missing"}):
            raise ValueError(f"Incomplete episode record is inconsistent: {item['episode_id']}")
        capped = vote_is_missing(index, missing, attempt_cap=attempt_cap, transport_cap=transport_cap)
        if capped != (item in affected):
            raise ValueError(f"The record of {missing[0]}/{missing[1]} disagrees with its attempt counts")
        # Votes saved before the stop are unused in scoring. They must still equal their logged responses.
        for case_id in entry["case_ids"]:
            for role in STRATEGY_CONFIGS:
                checkpoint = vote_dir / case_id / f"{role}.json"
                if checkpoint.exists():
                    saved, logged = json.loads(checkpoint.read_bytes())["vote"], index["valid"].get((case_id, role))
                    if logged is None or {**logged["payload"], "name": saved.get("name"), "strategy_key": role} != saved \
                            or logged.get("response_model") != pinned_snapshot:
                        raise ValueError(f"A saved vote differs from its logged response: {case_id}/{role}")


def verify_refusal_rule(entries) -> None:
    """A refused request is never sent again, and the run stops at exactly the registered number of refusals."""
    refused = set()
    for entry in entries:
        key = (entry.get("case_id"), entry.get("role"))
        if entry["kind"] == "attempt_start" and key in refused:
            raise ValueError("A request was sent again after the provider refused it")
        if is_provider_refusal(entry):
            refused.add(key)
    if len(refused) > MAX_PROVIDER_REFUSALS:
        raise ValueError("More provider refusals are logged than the collector allows")


def verify_collection(run: Path, protocol: dict, identity: str, *, pinned_snapshot: str,
                      attempt_cap: int = ATTEMPT_CAP, transport_cap: int = TRANSPORT_CAP,
                      reasoning_effort: str | None = None):
    """Check the seal, the attempts log chain and every vote.

    Return (episodes, incomplete, provenance). `incomplete` lists affected episodes and, in a
    cannot-finish seal, unfinished ones. Provenance carries `cannot_finish_reason` when set.
    """
    private = run / "private"
    data = study._read_sealed(private / "episodes.json")
    if data.get("protocol_sha256") != identity or not set(data) <= SEAL_KEYS:
        raise ValueError("The sealed episodes belong to another protocol or carry unknown fields")
    episodes, affected, unfinished = data["episodes"], data.get("affected", []), data.get("unfinished", [])
    reason = data.get("cannot_finish_reason")
    if bool(unfinished) != bool(reason):
        raise ValueError("A cannot-finish seal needs both a reason and at least one unfinished episode")
    seal = study._read_sealed(private / "collection_seal.json")
    entries, head = verify_chain(private / "attempts.jsonl")
    last = entries[-1] if entries else {}
    if (seal.get("attempt_log_head") != head or seal.get("attempt_log_sha256") != sha(private / "attempts.jsonl")
            or seal.get("episodes_sha256") != sha(private / "episodes.json")
            or seal.get("checkpoint_digest") != checkpoint_digest(run)
            or last.get("kind") != "seal" or last.get("episodes_sha256") != seal.get("episodes_sha256")
            or last.get("checkpoint_digest") != seal.get("checkpoint_digest")):
        raise ValueError("The collection seal does not match the attempts log, the episodes or the checkpoints")
    index = index_attempts(entries)
    if reasoning_effort is not None and any(
            entry["kind"] == "attempt" and entry.get("outcome") in ("valid", "invalid_output")
            and (entry.get("reasoning") or {}).get("effort") != reasoning_effort for entry in entries):
        raise ValueError("A model response was accepted with a reasoning effort other than the registered one")
    verify_refusal_rule(entries)
    if reason and not index["summary"]["uncleared_aborts"]:
        raise ValueError("A run was sealed as cannot finish without an abort that was left uncleared")
    replay(run, protocol, identity, episodes, affected, index, pinned_snapshot=pinned_snapshot,
           unfinished=unfinished, attempt_cap=attempt_cap, transport_cap=transport_cap)
    provenance = {
        "parent_protocol_sha256": identity, "episodes_sha256": seal["episodes_sha256"],
        "collection_seal_sha256": sha(private / "collection_seal.json"), "attempt_log_head": head,
        "checkpoint_digest": seal["checkpoint_digest"], "attempts": index["summary"],
        "affected_episodes": len(affected), "unfinished_episodes": len(unfinished), "cannot_finish_reason": reason,
    }
    return episodes, list(affected) + list(unfinished), provenance


def load_verified_collection():
    protocol, seal, _ = verify_freeze()
    private = RUN / "private"
    if not (private / "episodes.sha256").is_file() or not (private / "collection_seal.sha256").is_file():
        raise ValueError("Awaiting the committee votes and the collection seal. No result is available.")
    episodes, affected, provenance = verify_collection(
        RUN, protocol, PARENT, pinned_snapshot=SERVED_MODEL_ID, reasoning_effort=REASONING_EFFORT)
    return episodes, affected, {"revision": REVISION, "manifest_sha256": seal, **provenance}


if __name__ == "__main__":
    _, digest, _ = verify_freeze()
    votes = RUN / "private/votes"
    recorded = len(list(votes.rglob("*.json"))) if votes.exists() else 0
    print(f"Verified second-model arm freeze: {digest}. Recorded vote checkpoints: {recorded}/1440.")
