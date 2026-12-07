"""Verify the human-free freeze and read the underlying collected records offline."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from decimal import Decimal
from pathlib import Path

from src.benchmark import prospective as study
from src.benchmark.models import CommitteeVote
from src.benchmark.prospective_review import public_evidence
from src.config import ROOT_DIR
from src.strategy_agents import STRATEGY_CONFIGS

HERE = Path(__file__).resolve().parent
RUN = ROOT_DIR / "outputs/human_audit/prospective_20261207_120"
PARENT = "73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd"
REVISION = "human-free-error-localization-v1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def verify_freeze():
    seal = sha(HERE / "manifest.json")
    manifest = json.loads((HERE / "manifest.json").read_bytes())
    active = json.loads((RUN / "ACTIVE_STUDY.json").read_bytes())
    if ((HERE / "manifest.sha256").read_text().strip() != seal or
            active["active_revision"] != REVISION or active["manifest_sha256"] != seal or
            manifest["active_revision"] != REVISION or manifest["study_votes_at_freeze"] != 0):
        raise ValueError("Human-free freeze or active revision does not match its recorded digest")
    for name, digest in manifest["files_sha256"].items():
        if Path(name).name != name or sha(HERE / name) != digest:
            raise ValueError(f"Frozen analysis file changed: {name}")
    protocol, identity = study._protocol(RUN)
    if manifest["parent_protocol_sha256"] != PARENT or identity != PARENT:
        raise ValueError("The underlying collection protocol differs from the frozen cohort")
    for ticker, digest in protocol["market_sha256"].items():
        if sha(RUN / "private/market" / f"{ticker}.csv") != digest:
            raise ValueError(f"Frozen prices changed for {ticker}")
    return protocol, seal


def _replay(run, protocol, identity, episodes):
    roster = protocol["roster"]
    if len(episodes) != len(roster):
        raise ValueError("Incomplete or additional episodes")
    vote_dir = run / "private/votes"
    expected_files = {vote_dir / case / f"{role}.json"
                      for entry in roster for case in entry["case_ids"] for role in STRATEGY_CONFIGS}
    if set(vote_dir.rglob("*.json")) != expected_files:
        raise ValueError("Missing or unexpected vote checkpoints")
    histories = {}
    for ticker, expected in protocol["market_sha256"].items():
        contents = (run / "private/market" / f"{ticker}.csv").read_bytes()
        if hashlib.sha256(contents).hexdigest() != expected:
            raise ValueError("Market history integrity failure")
        histories[ticker] = study._history(contents, ticker)

    def missing_vote(*args, **kwargs):
        raise ValueError("Checkpoint missing during offline replay")

    for entry, actual in zip(roster, episodes):
        spec = entry["spec"]
        history = histories[spec["ticker"]]
        replayed = study._collect_episode(run, entry, history, protocol, identity, missing_vote)
        if study._json(replayed) != study._json(actual):
            raise ValueError("Sealed episodes disagree with checkpoint and observation replay")
        for offset, step in enumerate(actual["steps"]):
            for role, vote in step["committee_votes"].items():
                CommitteeVote.model_validate(vote)
                if vote["strategy_key"] != role or vote["name"] != STRATEGY_CONFIGS[role]["name"]:
                    raise ValueError("Vote role identity mismatch")
            counts = Counter(v["decision"] for v in step["committee_votes"].values())
            majority = counts.most_common(1)[0][0] if max(counts.values()) >= 2 else "HOLD"
            t = spec["start_index"] + offset
            close = Decimal(str(history["Close"].iloc[t]))
            future = Decimal(str(history["Close"].iloc[t + 4]))
            outcome = "BUY" if future > close * Decimal("1.03") else (
                "SELL" if future < close * Decimal("0.97") else "HOLD")
            if step["initial_action"] != majority or step["realized_outcome"] != outcome:
                raise ValueError("Majority forecast or independently recomputed outcome mismatch")


def load_verified_episodes():
    protocol, seal = verify_freeze()
    if not (RUN / "private/episodes.sha256").is_file():
        raise ValueError("Awaiting all 1,440 model votes and the collection seal. No result is available.")
    episodes = study._records(RUN, PARENT)
    _replay(RUN, protocol, PARENT, episodes)
    return episodes, {"revision": REVISION, "manifest_sha256": seal,
                      "parent_protocol_sha256": PARENT, "episodes_sha256": sha(RUN / "private/episodes.json")}


if __name__ == "__main__":
    _, digest = verify_freeze()
    recorded = len(list((RUN / "private/votes").rglob("*.json")))
    print(f"Verified human-free freeze {digest}. Recorded vote checkpoints: {recorded}/1440.")
