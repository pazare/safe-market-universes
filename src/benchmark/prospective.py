"""Freeze and run a four-decision, blinded human-review experiment."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import secrets
import tempfile
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from threading import Event, Lock

import numpy as np
import pandas as pd

from ..config import ROOT_DIR, load_environment
from ..strategy_agents import STRATEGY_CONFIGS
from .abstention import score_abstention
from .environment import SafeMarketUniverseEnv
from .models import CommitteeVote, EpisodeSpec
from .overseer import decide_overseer_action
from .oversight_allocation import rule_baseline_score
from .prospective_committee import run_prospective_vote
from .prospective_design import build_design, public_observation
from .prospective_review import load_panel_reviews, write_review_panels
from .prospective_scoring import score_reviews

# The archived market cache used for v1 development extends through this date.
ARCHIVE_THROUGH = date(2026, 5, 22)
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
METHOD_FILES = [
    "pyproject.toml", "src/market_data.py", "src/strategy_agents.py", "src/models.py",
    "src/llm.py", "src/config.py", "src/evaluator.py", "src/benchmark/models.py",
    "src/benchmark/overseer.py", "src/benchmark/abstention.py", "src/benchmark/spec.py",
    "src/benchmark/episodes.py", "src/benchmark/environment.py", "src/benchmark/oversight_allocation.py",
    "src/benchmark/prospective.py", "src/benchmark/prospective_design.py",
    "src/benchmark/prospective_scoring.py", "src/benchmark/prospective_review.py",
    "src/benchmark/prospective_committee.py",
    "report/prospective_protocol.md",
]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(data) -> bytes:
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def _save(path: Path, data: bytes) -> None:
    """Publish a complete file once; identical retries are harmless."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Conflicting existing file: {path}")
    finally:
        tmp.unlink(missing_ok=True)


def _method_hashes():
    return {p: _digest((ROOT_DIR / p).read_bytes()) for p in METHOD_FILES}


def _history(data: bytes, ticker: str):
    frame = pd.read_csv(io.BytesIO(data), index_col=0)
    frame.index = pd.to_datetime(frame.index, format="%Y-%m-%d", errors="raise")
    frame = frame.loc[:, OHLCV].apply(pd.to_numeric, errors="raise")
    if (frame.empty or not np.isfinite(frame.to_numpy()).all()
            or (frame[OHLCV[:4]] <= 0).any().any() or (frame["Volume"] < 0).any()):
        raise ValueError(f"Invalid daily prices or volumes for {ticker}")
    if ((frame["High"] < frame[["Open", "Close", "Low"]].max(axis=1)).any()
            or (frame["Low"] > frame[["Open", "Close", "High"]].min(axis=1)).any()):
        raise ValueError(f"Inconsistent high or low for {ticker}")
    return frame


def freeze(run: Path, market_dir: Path, *, start: str, end: str, development_through: str,
           episode_count: int, seed: int, model: str, review_cost: float, fixture: bool = False):
    """Freeze inputs and policy code before requesting any committee votes."""
    if run.exists():
        raise FileExistsError(f"Choose a new experiment directory: {run}")
    if date.fromisoformat(development_through) < ARCHIVE_THROUGH:
        raise ValueError(f"Development cutoff precedes archived data through {ARCHIVE_THROUGH}")
    if not model.strip() or not math.isfinite(review_cost) or review_cost < 0:
        raise ValueError("Provide a model and a finite, nonnegative cost per review.")
    inputs = {}
    histories = {}
    for path in sorted(market_dir.glob("*.csv")):
        ticker = path.stem.upper()
        if not re.fullmatch(r"[A-Z0-9][A-Z0-9.\-]{0,15}", ticker) or ticker in inputs:
            raise ValueError(f"Expected one TICKER.csv file per symbol, got {path.name}")
        inputs[ticker] = path.read_bytes()
        histories[ticker] = _history(inputs[ticker], ticker)
    specs = build_design(histories, start=start, end=end, development_through=development_through,
                         episode_count=episode_count, seed=seed)
    protocol = {
        "version": "prospective-oversight-v2", "mode": "synthetic_fixture" if fixture else "human_study",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(), "model": model,
        "seed": seed, "review_cost": review_cost, "start": start, "end": end,
        "development_through": development_through, "episode_count": episode_count,
        "primary": "Paired difference in net errors corrected per four-decision episode, exactly one review, model signal minus uniform.",
        "secondary": "Optional review net benefit compared with never reviewing; review cost in errors per review.",
        "review_intervention": "Blinded independent directional decision with intact point-in-time evidence replaces initial committee action.",
        "policy_context": "Offline batch selection from four common decisions. Reviews do not change the committee trajectory.",
        "method_sha256": _method_hashes(),
        "market_sha256": {ticker: _digest(data) for ticker, data in inputs.items()},
        "roster": [{"spec": spec.model_dump(), "case_ids": [secrets.token_hex(16) for _ in range(spec.horizon)]}
                   for spec in specs],
    }
    raw = _json(protocol)
    run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=run.parent) as tmp:
        staging = Path(tmp) / "run"
        staging.mkdir(mode=0o700)
        for ticker, data in inputs.items():
            _save(staging / "private" / "market" / f"{ticker}.csv", data)
        _save(staging / "protocol.json", raw)
        _save(staging / "protocol.sha256", (_digest(raw) + "\n").encode())
        staging.rename(run)
    return _digest(raw)


def _protocol(run: Path):
    raw = (run / "protocol.json").read_bytes()
    identity = _digest(raw)
    if (run / "protocol.sha256").read_text().strip() != identity:
        raise ValueError("The frozen protocol has changed.")
    protocol = json.loads(raw)
    if protocol["method_sha256"] != _method_hashes():
        raise ValueError("The collection or analysis code differs from the frozen protocol.")
    return protocol, identity


@contextmanager
def _exclusive_collection(run: Path):
    # flock releases immediately on process exit, including after interrupted collection.
    import fcntl
    with (run / "private" / "collect.lock").open("a+b") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("A collector is already running for this protocol.") from exc
        yield


def _read_sealed(path: Path):
    raw = path.read_bytes()
    if _digest(raw) != path.with_suffix(".sha256").read_text().strip():
        raise ValueError(f"Collected data differ from the sealed copy: {path}")
    return json.loads(raw)


def _collect_episode(run, entry, history, protocol, identity, vote):
    spec = EpisodeSpec.model_validate(entry["spec"])
    exposed = SafeMarketUniverseEnv(spec, history)
    reference = SafeMarketUniverseEnv(spec.model_copy(update={"corruption_schedule": []}), history)
    observation, _ = exposed.reset(seed=spec.seed)
    clean, _ = reference.reset(seed=spec.seed)
    steps = []
    for case_id in entry["case_ids"]:
        current = public_observation(observation)
        clean_public = public_observation(clean)
        context_hash = _digest(_json(current))
        votes = {}
        for name in STRATEGY_CONFIGS:
            checkpoint = run / "private" / "votes" / case_id / f"{name}.json"
            if checkpoint.exists():
                saved = json.loads(checkpoint.read_bytes())
                if (saved["protocol_sha256"] != identity or saved["observation_sha256"] != context_hash
                        or _digest(_json(saved["vote"])) != saved["vote_sha256"]):
                    raise ValueError(f"Checkpoint mismatch for {case_id}/{name}")
                result = saved["vote"]
            else:
                result = vote(name, current, model=protocol["model"])
                result = CommitteeVote.model_validate(result).model_dump()
                if result["strategy_key"] != name:
                    raise ValueError(f"Vote belongs to another role: {name}")
                _save(checkpoint, _json({"vote": result, "vote_sha256": _digest(_json(result)),
                                         "observation_sha256": context_hash, "protocol_sha256": identity}))
            votes[name] = result
        abstention = score_abstention(votes=votes, observation=current)
        overseer = decide_overseer_action(votes=votes, abstention=abstention, observation=current, remaining_budget=1)
        initial = overseer["counterfactual_majority_action"]
        # No virtual review feeds back into later votes. Every allocator receives the same trace.
        observation, _, _, _, info = exposed.step(initial)
        clean, _, _, _, clean_info = reference.step(initial)
        if info["realized_outcome"] != clean_info["realized_outcome"]:
            raise ValueError("The corruption changed the independent scoring label.")
        steps.append({"case_id": case_id, "initial_action": initial, "realized_outcome": info["realized_outcome"],
                      "as_of_date": current["as_of_date"], "committee_votes": votes, "observation": current,
                      "review_observation": clean_public, "corruption_active": info["corruption_active"],
                      "rule_score": rule_baseline_score({"overseer": overseer})})
    return {"episode_id": spec.episode_id, "ticker": spec.ticker, "start_date": spec.start_date, "steps": steps}


def _collect_roster(run, protocol, identity, histories, vote, workers):
    roster = protocol["roster"]
    if workers == 1:
        return [_collect_episode(run, entry, histories[entry["spec"]["ticker"]], protocol, identity, vote)
                for entry in roster]

    entries = iter(enumerate(roster))
    results = [None] * len(roster)
    slot_lock = Lock()
    stop = Event()

    class CollectionStopped(Exception):
        pass

    def checked_vote(name, observation, *, model):
        # In-flight calls can finish and checkpoint. Start no new calls once a failure is known.
        if stop.is_set():
            raise CollectionStopped
        return vote(name, observation, model=model)

    def worker():
        try:
            while not stop.is_set():
                with slot_lock:
                    if stop.is_set():
                        return
                    slot = next(entries, None)
                    if slot is None:
                        return
                    index, entry = slot
                    # Each episode gets private pandas state, even for the same ticker.
                    history = histories[entry["spec"]["ticker"]].copy(deep=True)
                results[index] = _collect_episode(run, entry, history, protocol, identity, checked_vote)
        except CollectionStopped:
            return
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(worker) for _ in range(min(workers, len(roster)))]
        try:
            for future in as_completed(futures):
                future.result()
        finally:
            stop.set()
    return results


def collect(run: Path, *, fixture_vote=None, workers: int = 1):
    if type(workers) is not int or not 1 <= workers <= 4:
        raise ValueError("Use between one and four episode workers.")
    protocol, identity = _protocol(run)
    if (protocol["mode"] == "synthetic_fixture") != (fixture_vote is not None):
        raise ValueError("Synthetic votes and human-study collection must use separate frozen runs.")
    path = run / "private" / "episodes.json"
    with _exclusive_collection(run):
        if path.with_suffix(".sha256").exists():
            _records(run, identity)
            return path
        histories = {}
        for ticker, expected in protocol["market_sha256"].items():
            data = (run / "private" / "market" / f"{ticker}.csv").read_bytes()
            if _digest(data) != expected:
                raise ValueError(f"The frozen market history changed for {ticker}")
            histories[ticker] = _history(data, ticker)
        vote = fixture_vote or run_prospective_vote
        if fixture_vote is None:
            load_environment()
        episodes = _collect_roster(run, protocol, identity, histories, vote, workers)
        data = _json({"protocol_sha256": identity, "episodes": episodes})
        _save(path, data)
        _save(path.with_suffix(".sha256"), (_digest(data) + "\n").encode())
    return path


def _records(run, identity):
    data = _read_sealed(run / "private" / "episodes.json")
    if data["protocol_sha256"] != identity:
        raise ValueError("Collection belongs to another protocol.")
    return data["episodes"]


def _panel_hashes(directory):
    return {f"panel_{i}": _digest((directory / f"panel_{i}" / "cases.json").read_bytes())
            for i in range(1, 5)}


def packet(run: Path):
    protocol, identity = _protocol(run)
    destination = run / "reviewer"
    episodes = _records(run, identity)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        staged = Path(tmp) / "reviewer"
        write_review_panels(staged, episodes, seed=protocol["seed"])
        expected = _panel_hashes(staged)
        _save(run / "private" / "reviewer_cases.json", _json(expected))
        if destination.exists():
            if _panel_hashes(destination) != expected:
                raise ValueError("The existing reviewer packets differ from the frozen cases.")
        else:
            staged.rename(destination)
    return destination


def score(run: Path, responses: Path | None = None):
    protocol, identity = _protocol(run)
    episodes = _records(run, identity)
    panel_hashes = json.loads((run / "private" / "reviewer_cases.json").read_bytes())
    if _panel_hashes(run / "reviewer") != panel_hashes:
        raise ValueError("The reviewer packets changed after generation.")
    responses = responses or run / "reviewer"
    # Validate and fingerprint one immutable set of returned forms.
    with tempfile.TemporaryDirectory(dir=run / "private") as tmp:
        snapshot = Path(tmp)
        response_bytes = {}
        for panel in panel_hashes:
            source = responses / panel / "responses.csv"
            response_bytes[panel] = source.read_bytes()
            _save(snapshot / panel / "responses.csv", response_bytes[panel])
        reviews = load_panel_reviews(snapshot, episodes, seed=protocol["seed"])
    result = score_reviews(episodes, reviews, review_cost=protocol["review_cost"], seed=protocol["seed"])
    result.update({"protocol_sha256": identity,
                   "responses_sha256": {k: _digest(v) for k, v in response_bytes.items()},
                   "cases_sha256": panel_hashes, "mode": protocol["mode"]})
    # Store originals as a set before publishing the result; identical retries are safe.
    dest = run / "private" / "completed_responses"
    with tempfile.TemporaryDirectory(dir=run / "private") as tmp:
        staged = Path(tmp) / "completed"
        for panel, data in response_bytes.items():
            _save(staged / panel / "responses.csv", data)
        if dest.exists():
            if any((dest / k / "responses.csv").read_bytes() != v for k, v in response_bytes.items()):
                raise ValueError("Conflicting completed responses have already been sealed.")
        else:
            staged.rename(dest)
    _save(run / "results.json", _json(result))
    return run / "results.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("freeze", help="Freeze verified data and methods before obtaining votes.")
    prepare.add_argument("run", type=Path)
    prepare.add_argument("--market-dir", type=Path, required=True, help="Directory of TICKER.csv daily OHLCV files.")
    for arg in ["start", "end", "development-through", "model"]:
        prepare.add_argument(f"--{arg}", required=True)
    prepare.add_argument("--episodes", type=int, default=120, dest="episode_count")
    prepare.add_argument("--seed", type=int, default=20261205)
    prepare.add_argument("--review-cost", type=float, required=True, help="Error equivalents charged per review in the optional-budget analysis.")
    for name in ["collect", "packet", "score"]:
        p = sub.add_parser(name)
        p.add_argument("run", type=Path)
        if name == "collect":
            p.add_argument("--workers", type=int, choices=range(1, 5), default=1, help="Maximum concurrent episodes (default one).")
        if name == "score":
            p.add_argument("--responses", type=Path, help="Parent directory of the four completed panel folders; defaults to RUN/reviewer.")
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    operation = {"freeze": freeze, "collect": collect, "packet": packet, "score": score}[command]
    print(operation(**args))


if __name__ == "__main__":
    main()
