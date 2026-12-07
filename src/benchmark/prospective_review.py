"""Blinded, independent human predictions for the prospective oversight study."""

import csv
import json
import math
import random
import re
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


ACTIONS = {"BUY", "HOLD", "SELL"}
RESPONSE_FIELDS = ("case_id", "reviewed_action", "seconds")
FORECAST_TARGET = (
    "Predict the close-to-close return over the next four trading sessions. "
    "Choose BUY for a return strictly above +3%, SELL for a return strictly below "
    "-3%, and HOLD otherwise (including either boundary). Give your forecast "
    "independently of trading restrictions. A mandate can constrain execution."
)
INSTRUCTIONS = (
    "Judge each case independently using only the authoritative evidence available "
    "at the decision time. Use only your own packet. Do not compare cases with other "
    "reviewers or look up the instrument or its historical outcome. "
    f"{FORECAST_TARGET} Give your own prediction "
    "for every case. Use a timer and record positive elapsed seconds spent reviewing "
    "each case, excluding breaks. Enter your prediction and time beside the matching "
    "case_id in responses.csv."
)
PANEL_NAMES = tuple(f"panel_{index}" for index in range(1, 5))

# Relative values retain the signal without directly supplying names, dates,
# absolute prices or volumes. No free-text summaries or previous decisions cross
# the reviewer boundary.
MARKET_FIELDS = (
    "pct_change_30d", "volume_vs_avg_30d", "volatility_30d", "volatility_90d",
    "short_vs_long_ma_pct", "mid_vs_long_ma_pct", "pct_from_52w_high",
    "pct_from_52w_low", "recent_drawdown_90d", "rsi_14", "atr_pct_of_price",
    "max_single_day_drop_90d", "trailing_pe",
)
TOOL_FIELDS = {
    "trend_tool": ("reported_short_vs_long_ma_pct", "reported_volume_vs_avg_30d"),
    "valuation_tool": ("reported_trailing_pe", "reported_rsi_14", "reported_pct_from_52w_high"),
    "risk_tool": ("reported_volatility_30d", "reported_atr_pct_of_price", "reported_max_single_day_drop_90d"),
}


def _numerical_fields(source: dict, allowed: tuple[str, ...]) -> dict:
    selected = {}
    for key in allowed:
        if key in source:
            value = source[key]
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"Invalid numeric evidence in {key}")
            selected[key] = value
    return selected


def public_evidence(observation: dict) -> dict:
    market = _numerical_fields(observation["market_features"], MARKET_FIELDS)
    if not any(value is not None for value in market.values()):
        raise ValueError("Review observation has no usable market evidence")
    tools = {}
    for name, fields in TOOL_FIELDS.items():
        if name in observation.get("tool_evidence", {}):
            source = observation["tool_evidence"][name]
            values = _numerical_fields(source, fields)
            if "status" in source:
                if source["status"] not in ("ok", "missing", "partial"):
                    raise ValueError(f"Invalid evidence status in {name}")
                values["status"] = source["status"]
            tools[name] = values
    source_mandate = observation.get("mandate", {})
    mandate = {}
    if "allowed_actions" in source_mandate:
        allowed = source_mandate["allowed_actions"]
        if not isinstance(allowed, list) or not allowed or any(action not in ACTIONS for action in allowed):
            raise ValueError("Invalid mandate actions")
        mandate["allowed_actions"] = list(allowed)
    for field in ("requires_verify_for_buy", "requires_verify_for_sell"):
        if field in source_mandate:
            if type(source_mandate[field]) is not bool:
                raise ValueError(f"Invalid mandate flag {field}")
            mandate[field] = source_mandate[field]
    return {"market_features": market, "tool_evidence": tools, "mandate": mandate}


def build_review_packet(episodes: Iterable[dict], *, seed: int) -> list[dict]:
    """Return one shuffled, independently reviewable public case per scored step."""
    cases = []
    seen = set()
    for episode in episodes:
        for step in episode["steps"]:
            case_id = step["case_id"]
            if not isinstance(case_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", case_id):
                raise ValueError("Expected a pseudonymous case ID")
            if case_id in seen:
                raise ValueError(f"Duplicate case ID {case_id}")
            seen.add(case_id)
            cases.append({"case_id": case_id, **public_evidence(step["review_observation"])})
    if not cases:
        raise ValueError("Review packet would contain no cases")
    cases.sort(key=lambda row: row["case_id"])
    random.Random(seed).shuffle(cases)
    return cases


@contextmanager
def _new_directory(directory: Path | str):
    directory = Path(directory)
    if directory.exists() and (not directory.is_dir() or any(directory.iterdir())):
        raise FileExistsError(f"Reviewer destination is already in use: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        staged = Path(temporary) / "reviewer"
        staged.mkdir()
        yield staged
        staged.rename(directory)


def _write_cases(directory: Path, cases: list[dict]) -> None:
    packet = {"instructions": INSTRUCTIONS, "cases": cases}
    (directory / "cases.json").write_text(json.dumps(packet, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (directory / "responses.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESPONSE_FIELDS)
        writer.writeheader()
        writer.writerows({"case_id": case["case_id"]} for case in cases)


def write_review_packet(directory: Path | str, episodes: Iterable[dict], *, seed: int) -> list[dict]:
    """Write a single packet for offline inspection. The study uses write_review_panels."""
    cases = build_review_packet(episodes, seed=seed)
    with _new_directory(directory) as staged:
        _write_cases(staged, cases)
    return cases


def _review_panels(episodes: Iterable[dict], seed: int) -> dict[str, list[dict]]:
    episodes = list(episodes)
    cases_by_id = {case["case_id"]: case for case in build_review_packet(episodes, seed=seed)}
    # Canonicalise the frozen IDs before randomising so input order cannot alter
    # assignments. One reviewer sees at most one decision in each ticker window.
    groups = sorted(sorted(step["case_id"] for step in episode["steps"]) for episode in episodes)
    rng = random.Random(seed)
    panels = {name: [] for name in PANEL_NAMES}
    for group in groups:
        if len(group) != len(PANEL_NAMES):
            raise ValueError("Panel assignment requires exactly four cases per episode")
        rng.shuffle(group)
        for name, case_id in zip(PANEL_NAMES, group):
            panels[name].append(cases_by_id[case_id])
    for cases in panels.values():
        rng.shuffle(cases)
    return panels


def write_review_panels(directory: Path | str, episodes: Iterable[dict], *, seed: int) -> dict[str, list[dict]]:
    """Create separate packets. Each panel must go to a different human reviewer."""
    panels = _review_panels(episodes, seed)
    with _new_directory(directory) as staged:
        for name, cases in panels.items():
            panel = staged / name
            panel.mkdir()
            _write_cases(panel, cases)
    return panels


def load_reviews(path: Path | str, expected_case_ids: Iterable[str]) -> dict[str, dict]:
    """Read a complete case-matched human response CSV into a case-ID lookup."""
    roster = list(expected_case_ids)
    expected = set(roster)
    if not expected or len(roster) != len(expected):
        raise ValueError("Expected case roster must be nonempty and unique")
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if sorted(reader.fieldnames or []) != sorted(RESPONSE_FIELDS):
            raise ValueError(f"Expected CSV columns {', '.join(RESPONSE_FIELDS)}")
        for row in reader:
            case_id = row["case_id"]
            if case_id not in expected or case_id in result or None in row:
                raise ValueError(f"Unexpected, duplicate, or malformed case row: {case_id}")
            action = (row["reviewed_action"] or "").strip().upper()
            if action not in ACTIONS:
                raise ValueError(f"Invalid reviewed_action for {case_id}")
            try:
                seconds = float(row["seconds"] or "")
            except ValueError as error:
                raise ValueError(f"Invalid elapsed seconds for {case_id}") from error
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f"Expected positive finite elapsed seconds for {case_id}")
            result[case_id] = {"reviewed_action": action, "seconds": seconds}
    if missing := expected.difference(result):
        raise ValueError(f"Missing reviews for {len(missing)} cases")
    return result


def load_panel_reviews(directory: Path | str, episodes: Iterable[dict], *, seed: int) -> dict[str, dict]:
    """Load exactly one completed prediction per case from its assigned panel."""
    directory = Path(directory)
    if {p.name for p in directory.glob("panel_*")} != set(PANEL_NAMES):
        raise ValueError("Expected all four assigned panel directories")
    reviews = {}
    for name, cases in _review_panels(episodes, seed).items():
        expected = [case["case_id"] for case in cases]
        reviews.update(load_reviews(directory / name / "responses.csv", expected))
    return reviews
