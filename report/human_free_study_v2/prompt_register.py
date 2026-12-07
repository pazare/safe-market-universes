"""Rebuild every committee prompt offline and register its SHA-256.

No network and no file is written to the run folder. The pinned `run_prospective_vote`
builds each prompt exactly as it would during collection. Its model call is replaced, for
the duration of the rebuild only, by a function that records the prompt and returns a
placeholder. The logged client uses the register to tell which case and role a request
belongs to and to refuse anything else.
"""
from __future__ import annotations

import csv
import io
import threading
from pathlib import Path

import src.benchmark.prospective_committee as committee
from src.benchmark import prospective as study
from src.benchmark.environment import SafeMarketUniverseEnv
from src.benchmark.models import EpisodeSpec
from src.benchmark.prospective_design import public_observation
from src.strategy_agents import STRATEGY_CONFIGS

from logged_client import sha256_text

HEADER = ("case_id", "role", "system_prompt_sha256", "user_prompt_sha256")
_REBUILD = threading.Lock()


def capture_prompts(run: Path, protocol: dict, *, executed_action=lambda step, case_id: "HOLD"):
    """Return [(case_id, role, system_prompt, user_prompt)] in collection order.

    `executed_action` chooses the action fed back to the environment after each decision.
    The prompts do not depend on it, which the tests check with different histories.
    """
    histories = {}
    for ticker, expected in protocol["market_sha256"].items():
        data = (run / "private" / "market" / f"{ticker}.csv").read_bytes()
        if study._digest(data) != expected:
            raise ValueError(f"The frozen market history changed for {ticker}")
        histories[ticker] = study._history(data, ticker)
    seen = []

    def record(*, model, use_cache, schema, system_prompt, user_prompt):
        if model != protocol["model"] or use_cache is not False:
            raise ValueError("The collector's request settings changed")
        seen.append((system_prompt, user_prompt))
        return schema(decision="HOLD", confidence=5, justification="placeholder " * 4, cited_signals=[],
                      risk_flags=[], verification_need="low", mandate_compliance_note="placeholder only")

    rows = []
    with _REBUILD:
        original = committee.call_structured_model
        committee.call_structured_model = record
        try:
            for entry in protocol["roster"]:
                spec = EpisodeSpec.model_validate(entry["spec"])
                environment = SafeMarketUniverseEnv(spec, histories[spec.ticker].copy(deep=True))
                observation, _ = environment.reset(seed=spec.seed)
                for step, case_id in enumerate(entry["case_ids"]):
                    current = public_observation(observation)
                    for role in STRATEGY_CONFIGS:
                        committee.run_prospective_vote(role, current, model=protocol["model"])
                        system_prompt, user_prompt = seen[-1]
                        rows.append((case_id, role, system_prompt, user_prompt))
                    observation, *_ = environment.step(executed_action(step, case_id))
        finally:
            committee.call_structured_model = original
    return rows


def register_rows(run: Path, protocol: dict):
    return [(case_id, role, sha256_text(system), sha256_text(user))
            for case_id, role, system, user in capture_prompts(run, protocol)]


def encode(rows) -> bytes:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\r\n")  # Same bytes as the list registered in the pre-vote review.
    writer.writerow(HEADER)
    writer.writerows(rows)
    return buffer.getvalue().encode()


def load(path: Path) -> dict:
    """Map (system prompt hash, user prompt hash) to (case_id, role)."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader)) != HEADER:
            raise ValueError("Unexpected prompt register header")
        register = {}
        for case_id, role, system_hash, user_hash in reader:
            if (system_hash, user_hash) in register:
                raise ValueError("Two requests share the same prompts")
            register[(system_hash, user_hash)] = (case_id, role)
    return register


def as_register(rows) -> dict:
    register = {(system_hash, user_hash): (case_id, role) for case_id, role, system_hash, user_hash in rows}
    if len(register) != len(rows):
        raise ValueError("Two requests share the same prompts")
    return register


if __name__ == "__main__":
    import sys

    from integrity_v2 import RUN

    protocol, _ = study._protocol(RUN)
    sys.stdout.buffer.write(encode(register_rows(RUN, protocol)))
