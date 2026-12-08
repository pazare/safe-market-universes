"""Clean evidence packets for the planted-fault study, rebuilt offline from the frozen cohort.

Evidence only. Each episode's price history is cut at its last decision date before any
feature is computed, and the environment is never stepped, so no forward price is used and
no outcome label is computed. The cohort's own planted alteration is left out: the episode
spec is rebuilt with an empty corruption schedule.

The cohort folder (protocol, roster and price bars) stays private until the results. Importing
this module reads no file. Every function that needs the cohort raises `PrivateInputMissing`,
with the reason, when it is absent, and the tests report that as a skip.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from src.benchmark import prospective as study
from src.benchmark.environment import SafeMarketUniverseEnv
from src.benchmark.models import EpisodeSpec
from src.benchmark.prospective_design import public_observation
from src.benchmark.prospective_review import MARKET_FIELDS, TOOL_FIELDS, public_evidence
from src.config import ROOT_DIR

HERE = Path(__file__).resolve().parent
COHORT = ROOT_DIR / "outputs/human_audit/prospective_20261207_120"
COHORT_PROTOCOL_SHA256 = "73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd"
# Where `locate_cohort` looks for the cohort by its protocol digest, independently of the COHORT constant.
COHORT_SEARCH_ROOT = ROOT_DIR / "outputs" / "human_audit"
SIBLING_REGISTER = ROOT_DIR / "report/human_free_study_v2/prompt_register.csv"   # Read as data only.
ROLES = ("strategy_a", "strategy_b", "strategy_c")
POSITIONS = 4
FULL_YEAR_ROWS = 252          # Daily rows of the feed's 52-week window. Every cohort packet has at least this many.
# Market reading -> (tool, reported copy), for every copy except trailing P/E (null in every case).
REPORTED = {name.removeprefix("reported_"): (tool, name)
            for tool, names in TOOL_FIELDS.items() for name in names if name != "reported_trailing_pe"}
# Plan section 2: the five fields a fault may touch.
ELIGIBLE_FIELDS = ("short_vs_long_ma_pct", "volume_vs_avg_30d", "rsi_14", "volatility_30d", "atr_pct_of_price")
FEED_DECIMALS = {field: (4 if field == "volatility_30d" else 2) for field in ELIGIBLE_FIELDS}
# The role whose remit covers a tool (plan section 5, single-role rows).
TOOL_ROLE = {"trend_tool": "strategy_a", "valuation_tool": "strategy_b", "risk_tool": "strategy_c"}
# The constant background of plan section 2: null in, or "missing" for, all 480 clean packets.
BACKGROUND_FIELDS = ("trailing_pe", "reported_trailing_pe", "valuation_tool.status")
_PREFIX = re.compile(r"^(?:(?:tool_evidence|market_features|trend_tool|valuation_tool|risk_tool)[\s.:/\[\]'\">-]*)+")
assert set(ELIGIBLE_FIELDS) <= set(REPORTED) <= set(MARKET_FIELDS)


COHORT_INPUT, DESIGN_INPUT = "cohort", "design"          # The two private inputs, as `PrivateInputMissing` names them.


class PrivateInputMissing(RuntimeError):
    """An input that stays private until the results (the cohort folder or design.json) is absent.

    `private_input` names which one: `COHORT_INPUT` or `DESIGN_INPUT`. The tests turn this exception into a
    skip only when that input is really absent from the tree (see conftest.py)."""

    def __init__(self, message: str, private_input: str | None = None):
        super().__init__(message)
        self.private_input = private_input or (DESIGN_INPUT if "design.json" in str(message) else COHORT_INPUT)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical(data) -> bytes:
    """The one serialization used for every hashed study file."""
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def evidence_json(packet: dict) -> str:
    """The user prompt of `run_prospective_vote`: same call, same arguments."""
    return json.dumps(public_evidence(packet), sort_keys=True, allow_nan=False)


def normalize_name(name) -> str:
    """Plan section 5: strip any tool prefix and `reported_`, compare case-insensitively."""
    text = _PREFIX.sub("", str(name).strip().lower())
    return text.removeprefix("reported_").strip(" '\"]")


def eligible_named(listed) -> set:
    """The eligible fields a list of names (risk_flags, suspect_fields, cited_signals) mentions."""
    return {normalize_name(item) for item in listed or []} & set(ELIGIBLE_FIELDS)


def names_background(name) -> bool:
    """Does a listed name name one of the three background fields? A `status` counts only when the name
    holds `valuation_tool` or is the bare word: the other two tools' statuses are not background."""
    normalized = normalize_name(name)
    if normalized == "trailing_pe":
        return True
    raw = str(name).strip().strip(" '\"").lower()
    return normalized == "status" and ("valuation_tool" in raw or raw == "status")


def _missing(what: str) -> PrivateInputMissing:
    return PrivateInputMissing(f"needs {what}, which stays private until the results", COHORT_INPUT)


def shown(path: Path) -> str:
    """A path as a message names it: relative to the repository root when it lies inside it."""
    try:
        return Path(path).relative_to(ROOT_DIR).as_posix()
    except ValueError:
        return str(path)


def locate_cohort(root: Path | None = None) -> list[Path]:
    """Every folder directly under `root` (default COHORT_SEARCH_ROOT) whose protocol.json has the registered
    digest COHORT_PROTOCOL_SHA256. Reads those protocol files only.

    The tests use it to tell whether this tree holds the cohort without going through the COHORT constant,
    so that a wrong COHORT path is a failure, not a skip (see conftest.py)."""
    root = COHORT_SEARCH_ROOT if root is None else Path(root)
    found = []
    for folder in sorted(root.iterdir()) if root.is_dir() else []:
        protocol = folder / "protocol.json"
        if folder.is_dir() and protocol.is_file() and sha256_bytes(protocol.read_bytes()) == COHORT_PROTOCOL_SHA256:
            found.append(folder)
    return found


def load_protocol(cohort: Path | None = None, expected_sha256: str | None = COHORT_PROTOCOL_SHA256) -> dict:
    cohort = COHORT if cohort is None else Path(cohort)
    if not (cohort / "protocol.json").is_file() or not (cohort / "protocol.sha256").is_file():
        raise _missing(f"the frozen cohort protocol ({shown(cohort)})")
    raw = (cohort / "protocol.json").read_bytes()
    digest = sha256_bytes(raw)
    if (cohort / "protocol.sha256").read_text().strip() != digest or expected_sha256 not in (None, digest):
        raise ValueError("The frozen cohort protocol differs from its recorded digest")
    return json.loads(raw)


def load_histories(cohort: Path | None = None, protocol: dict | None = None) -> dict:
    """Ticker -> price history, each checked against the digest the cohort protocol records."""
    cohort = COHORT if cohort is None else Path(cohort)
    protocol = protocol or load_protocol(cohort)
    histories = {}
    for ticker, expected in protocol["market_sha256"].items():
        path = cohort / "private" / "market" / f"{ticker}.csv"
        if not path.is_file():
            raise _missing(f"the cohort's frozen price bars ({shown(path.parent)})")
        data = path.read_bytes()
        if sha256_bytes(data) != expected:
            raise ValueError(f"The frozen market history changed for {ticker}")
        histories[ticker] = study._history(data, ticker)
    return histories


def _clean_episode(entry: dict, history) -> list[dict]:
    spec = EpisodeSpec.model_validate(entry["spec"]).model_copy(update={"corruption_schedule": []})
    if spec.horizon != POSITIONS or len(entry["case_ids"]) != POSITIONS:
        raise ValueError("Every episode needs exactly four decisions")
    if spec.start_index + 1 < FULL_YEAR_ROWS:
        raise ValueError("A packet would be computed from less than a full 52-week window")
    # Rows after the last decision date never reach the feature code.
    visible = history.iloc[: spec.start_index + POSITIONS].copy(deep=True)
    environment = SafeMarketUniverseEnv(spec, visible)
    observation, _ = environment.reset(seed=spec.seed)
    packets = []
    for position in range(POSITIONS):
        if position:
            # What `step` does to the next observation, without its outcome computation.
            environment._step_index = position
            observation = environment._build_observation()
        packets.append(public_evidence(public_observation(observation)))
    return packets


def build_clean_cases(cohort: Path | None = None, protocol: dict | None = None) -> list[dict]:
    """480 rows in roster order: case id, episode, position, instrument, start date and the clean packet."""
    cohort = COHORT if cohort is None else Path(cohort)
    protocol = protocol or load_protocol(cohort)
    histories = load_histories(cohort, protocol)
    cases = []
    for episode, entry in enumerate(protocol["roster"]):
        spec = entry["spec"]
        altered = {event["step_index"] for event in spec["corruption_schedule"]}
        for position, packet in enumerate(_clean_episode(entry, histories[spec["ticker"]])):
            cases.append({"case_id": entry["case_ids"][position], "episode": episode, "position": position,
                          "episode_id": spec["episode_id"], "instrument": spec["ticker"],
                          "start_date": str(spec["start_date"]), "cohort_clean": position not in altered,
                          "packet": packet})
    if len({case["case_id"] for case in cases}) != len(cases):
        raise ValueError("Case ids are not unique")
    check_background(cases)
    return cases


@lru_cache(maxsize=1)
def clean_cases() -> tuple:
    return tuple(build_clean_cases())


def check_background(cases) -> None:
    """Plan section 2: constant background, and every copy equal to its market reading."""
    for case in cases:
        market, tools = case["packet"]["market_features"], case["packet"]["tool_evidence"]
        if tuple(market) != MARKET_FIELDS or set(tools) != set(TOOL_FIELDS):
            raise ValueError(f"Unexpected packet shape for {case['case_id']}")
        if (market["trailing_pe"] is not None or tools["valuation_tool"]["reported_trailing_pe"] is not None
                or tools["valuation_tool"]["status"] != "missing"):
            raise ValueError(f"Trailing P/E is not constant background in {case['case_id']}")
        for field, (tool, reported) in REPORTED.items():
            value = market[field]
            if type(value) not in (int, float) or tools[tool][reported] != value:
                raise ValueError(f"{field} is not a clean copy in {case['case_id']}")
        for field, places in FEED_DECIMALS.items():
            if round(float(market[field]), places) != float(market[field]):
                raise ValueError(f"{field} has more decimals than the feed precision in {case['case_id']}")


def _sd(values) -> float:
    """Standard deviation with divisor n."""
    mean = math.fsum(values) / len(values)
    return math.sqrt(math.fsum((value - mean) ** 2 for value in values) / len(values))


def instrument_sd(cases) -> dict:
    """`sd_i(field)`: per instrument and eligible field, over that instrument's clean cohort cases (28 to 60)."""
    result = {}
    for instrument in sorted({case["instrument"] for case in cases}):
        own = [case for case in cases if case["instrument"] == instrument]
        result[instrument] = {"cases": len(own), **{
            field: _sd([float(case["packet"]["market_features"][field]) for case in own]) for field in ELIGIBLE_FIELDS}}
    return result


def pooled_sd(cases) -> dict:
    """Pooled cohort sd per eligible field. The unit of a fault on a synthetic packet, which has no instrument."""
    return {field: _sd([float(case["packet"]["market_features"][field]) for case in cases]) for field in ELIGIBLE_FIELDS}


def clean_packets_sha256(cases) -> str:
    return sha256_bytes(canonical([{"case_id": case["case_id"], "packet": case["packet"]} for case in cases]))


def load_sibling_register(path: Path = SIBLING_REGISTER) -> dict:
    """(case_id, role) -> (system prompt sha256, user prompt sha256), as registered by Experiment 1."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        if tuple(next(reader)) != ("case_id", "role", "system_prompt_sha256", "user_prompt_sha256"):
            raise ValueError("Unexpected prompt register header")
        return {(case_id, role): (system, user) for case_id, role, system, user in reader}


def check_against_register(cases, stage1_system, register: dict | None = None) -> dict:
    """Clean stage 1 prompts against Experiment 1's registered hashes.

    Cases that are clean in the cohort must match on both hashes. Cases the cohort altered
    must match on the system prompt and differ on the evidence. Raise on any other result.
    """
    register = register if register is not None else load_sibling_register()
    if set(register) != {(case["case_id"], role) for case in cases for role in ROLES}:
        raise ValueError("The register and the roster name different requests")
    matched = differing = 0
    for case in cases:
        user = sha256_text(evidence_json(case["packet"]))
        for role in ROLES:
            system_hash, user_hash = register[(case["case_id"], role)]
            if sha256_text(stage1_system(role)) != system_hash:
                raise ValueError(f"System prompt differs from the register for {role}")
            if case["cohort_clean"] != (user == user_hash):
                raise ValueError(f"Evidence prompt check failed for {case['case_id']}")
            matched += case["cohort_clean"]
            differing += not case["cohort_clean"]
    return {"requests_matching_register": matched, "requests_altered_in_cohort": differing}
