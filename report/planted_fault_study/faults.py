"""Planted evidence faults, the feed's arithmetic invariants and the code check (plan sections 3 and 5).

A fault touches one eligible field of one packet:
  P        nothing changes (a separate draw of the clean prompt)
  G        the market reading and its tool copy both become null
  M        the tool copy becomes null
  V1 V2 V3 the tool copy moves by 0.25, 1 or 3 sd of the field within the case's instrument
  S2 S3    the market reading and its tool copy both move by 1 or 3 sd (no copy conflict)

Invariants. `broken_invariants` lists the bounds and identities below that a packet breaks. Each
follows from the feature code of the feed (`build_market_data_from_history` in src/market_data.py,
which the cohort's environment calls for every packet) and is checked on all 480 clean cohort
packets by the tests. Every packet of the cohort is computed from at least 252 daily rows
(`cases.py` checks it), so the 52-week window holds 252 closes, the 90-day window 90 closes and
90 daily returns, the 30-day window 30 returns, and the moving averages are means of the last 20,
50 and 200 closes. All readings below are percentages except the volatilities (fractions) and the
relative volume (a ratio). Every reading is rounded (4 decimals for the volatilities, 2 otherwise),
and each bound is widened by exactly the rounding it has to absorb, so it holds for every packet
the feed can produce; none uses a fitted constant.

  range_52w          pct_from_52w_high <= 0 <= pct_from_52w_low (today's close lies in the 52-week range).
  drawdown_90d       pct_from_52w_high <= recent_drawdown_90d <= 0 (the 90-day peak lies between today's
                     close and the 52-week high).
  change_30d         recent_drawdown_90d <= pct_change_30d <= pct_from_52w_low (the close 30 sessions ago
                     lies between the 52-week low and the 90-day peak).
  volatility_signs   volatility_30d > 0 and volatility_90d > 0.
  volatility_ratio   volatility_30d <= sqrt(89/29) x volatility_90d: the 30 returns are a subset of the 90,
                     so their sum of squared deviations is at most the whole sum (29 s30^2 <= 89 s90^2).
  relative_volume    0 < volume_vs_avg_30d <= 30 (today's volume is one of the 30 it is averaged over).
  rsi_range          0 <= rsi_14 <= 100.
  atr_positive       atr_pct_of_price > 0.
  worst_day_floor    max_single_day_drop_90d / 100 >= (1 + pct_from_52w_high / 100)^(1/90) - 1
                     - (89 / sqrt(90)) x volatility_90d: no one of 90 returns lies further than 89/sqrt(90)
                     sample sds below their mean, and by the inequality of arithmetic and geometric means
                     that mean is at least the 90th root of today's close over the close 90 sessions ago,
                     which lies at or below the 52-week high.
  worst_day_ceiling  max_single_day_drop_90d / 100 <= (1 + pct_change_30d / 100)^(1/30) - 1: the worst of
                     the 90 returns is at most the geometric mean of the last 30.
  ma_spread          short_vs_long_ma_pct lies in the range that the moving averages allow given the other
                     readings: with today's close as the unit, the 19 other closes of MA20 and the 30 earlier
                     closes of MA50 lie between the 52-week low and the 90-day peak, one of those 30 is the
                     close 30 sessions ago, MA200 = (50 MA50 + 150 M150) / 200 with M150 between the 52-week
                     low and the mean of 40 closes at most the 90-day peak and 110 at most the 52-week high,
                     and MA50 / MA200 is fixed by mid_vs_long_ma_pct. The extremes of MA20 / MA50 over that
                     region are found exactly at its vertices. An empty region breaks it too.

A check that involves a null reading is not applied. `broken_invariants(packet)` reads a packet in two
views, the market readings and the same readings with each tool copy in place of its market reading,
so a copy that conflicts with its reading must still be a value the feed could have produced.
"""
from __future__ import annotations

import math
from copy import deepcopy

from cases import ELIGIBLE_FIELDS, FEED_DECIMALS, REPORTED

CONDITIONS = ("P", "G", "M", "V1", "V2", "V3", "S2", "S3")
DETECTABLE = ("M", "V1", "V2", "V3")
MULTIPLE_SD = {"V1": 0.25, "V2": 1.0, "V3": 3.0, "S2": 1.0, "S3": 3.0}
MIRROR = {"S2": "V2", "S3": "V3"}                  # S uses the position, field and sign of its V.
LEAVES_CHANGED = {"P": 0, "G": 2, "M": 1, "V1": 1, "V2": 1, "V3": 1, "S2": 2, "S3": 2}
VOLATILITY_RATIO_CAP = math.sqrt(89 / 29)          # volatility_30d <= this x volatility_90d, before rounding.
WORST_DAY_SDS = 89 / math.sqrt(90)                 # Largest distance of one of 90 values from their mean, in sample sds.
RELATIVE_VOLUME_CAP = 30.0
HALF_UNIT = {2: 0.005, 4: 0.00005}                 # Half a unit of feed precision.
_H2, _H4, _EPS = HALF_UNIT[2], HALF_UNIT[4], 1e-9
# Single-field ranges of the eligible fields: (low, low is allowed, high, high is allowed). None means unbounded.
RANGES = {
    "short_vs_long_ma_pct": (-100.0, False, None, False),
    "volume_vs_avg_30d": (0.0, False, RELATIVE_VOLUME_CAP, True),
    "rsi_14": (0.0, True, 100.0, True),
    "volatility_30d": (0.0, False, None, False),
    "atr_pct_of_price": (0.0, False, None, False),
}
assert tuple(RANGES) == ELIGIBLE_FIELDS


def in_range(field: str, value: float) -> bool:
    low, low_ok, high, high_ok = RANGES[field]
    if low is not None and (value < low or (value == low and not low_ok)):
        return False
    return not (high is not None and (value > high or (value == high and not high_ok)))


def _given(readings: dict, *names) -> bool:
    return all(readings.get(name) is not None for name in names)


def _price_ratio(reading: float, shift: float) -> float:
    """A past close as a multiple of today's close, from a reading defined as (today / past - 1) x 100."""
    base = 1.0 + (reading + shift) / 100.0
    return math.inf if base <= 0 else 1.0 / base


def ma_spread_bounds(readings: dict):
    """(lowest, highest) short_vs_long_ma_pct the other readings allow, before rounding of the spread itself.
    None when a reading it needs is null; "empty" when no moving averages fit the readings."""
    needed = ("pct_from_52w_high", "pct_from_52w_low", "recent_drawdown_90d", "pct_change_30d", "mid_vs_long_ma_pct")
    if not _given(readings, *needed):
        return None
    # Each interval holds the true value of a close (today's close = 1) for any rounding of its reading.
    low = (_price_ratio(readings["pct_from_52w_low"], _H2), min(1.0, _price_ratio(readings["pct_from_52w_low"], -_H2)))
    peak = (max(1.0, _price_ratio(readings["recent_drawdown_90d"], _H2)), _price_ratio(readings["recent_drawdown_90d"], -_H2))
    high = (max(1.0, _price_ratio(readings["pct_from_52w_high"], _H2)), _price_ratio(readings["pct_from_52w_high"], -_H2))
    ago_30 = (_price_ratio(readings["pct_change_30d"], _H2), _price_ratio(readings["pct_change_30d"], -_H2))
    long_over_mid = (_price_ratio(readings["mid_vs_long_ma_pct"], _H2), _price_ratio(readings["mid_vs_long_ma_pct"], -_H2))
    x_box = ((1 + 19 * low[0]) / 20, (1 + 19 * peak[1]) / 20)                     # MA20
    y_box = ((ago_30[0] + 29 * low[0]) / 30, (ago_30[1] + 29 * peak[1]) / 30)     # mean of the 30 earlier closes of MA50
    rest = (low[0], (40 * peak[1] + 110 * high[1]) / 150)                         # mean of the 150 earlier closes of MA200
    # MA200 = MA50 x long_over_mid and MA200 = 0.25 MA50 + 0.75 rest, so MA50 = 0.75 rest / (long_over_mid - 0.25).
    lowest_ma50 = 0.75 * rest[0] / (long_over_mid[1] - 0.25) if long_over_mid[1] > 0.25 else math.inf
    highest_ma50 = 0.75 * rest[1] / (long_over_mid[0] - 0.25) if long_over_mid[0] > 0.25 else math.inf
    points = [(x, y) for x in x_box for y in y_box]
    for level in (lowest_ma50, highest_ma50):
        if math.isfinite(level):
            points += [(x, (level - 0.4 * x) / 0.6) for x in x_box] + [((level - 0.6 * y) / 0.4, y) for y in y_box]
    tolerance = 1e-12

    def inside(x, y):
        ma50 = 0.4 * x + 0.6 * y
        return (x_box[0] - tolerance <= x <= x_box[1] + tolerance and y_box[0] - tolerance <= y <= y_box[1] + tolerance
                and lowest_ma50 * (1 - tolerance) <= ma50 <= highest_ma50 * (1 + tolerance))

    ratios = [x / (0.4 * x + 0.6 * y) for x, y in points if inside(x, y) and math.isfinite(x) and math.isfinite(y)]
    if not ratios:
        return "empty"
    return (min(ratios) - 1) * 100, (max(ratios) - 1) * 100


def _ma_spread(readings: dict) -> bool:
    if readings.get("short_vs_long_ma_pct") is None:
        return True
    bounds = ma_spread_bounds(readings)
    if bounds is None:
        return True
    if bounds == "empty":
        return False
    return bounds[0] - _H2 - _EPS <= readings["short_vs_long_ma_pct"] <= bounds[1] + _H2 + _EPS


def _worst_day_floor(m: dict) -> bool:
    if not _given(m, "max_single_day_drop_90d", "pct_from_52w_high", "volatility_90d"):
        return True
    mean_floor = (1.0 + (m["pct_from_52w_high"] - _H2) / 100.0) ** (1 / 90) - 1.0
    return m["max_single_day_drop_90d"] >= 100 * (mean_floor - WORST_DAY_SDS * (m["volatility_90d"] + _H4)) - _H2 - _EPS


def _worst_day_ceiling(m: dict) -> bool:
    if not _given(m, "max_single_day_drop_90d", "pct_change_30d"):
        return True
    return m["max_single_day_drop_90d"] <= 100 * ((1.0 + (m["pct_change_30d"] + _H2) / 100.0) ** (1 / 30) - 1.0) + _H2 + _EPS


def _positive(m: dict, *names) -> bool:
    return all(m[name] is None or m[name] > 0 for name in names)


INVARIANTS = {
    "range_52w": lambda m: (not _given(m, "pct_from_52w_high") or m["pct_from_52w_high"] <= 0)
                           and (not _given(m, "pct_from_52w_low") or m["pct_from_52w_low"] >= 0),
    "drawdown_90d": lambda m: not _given(m, "recent_drawdown_90d") or (
        m["recent_drawdown_90d"] <= 0 and (not _given(m, "pct_from_52w_high") or m["pct_from_52w_high"] <= m["recent_drawdown_90d"])),
    "change_30d": lambda m: not _given(m, "pct_change_30d") or (
        (not _given(m, "recent_drawdown_90d") or m["recent_drawdown_90d"] <= m["pct_change_30d"])
        and (not _given(m, "pct_from_52w_low") or m["pct_change_30d"] <= m["pct_from_52w_low"])),
    "volatility_signs": lambda m: _positive(m, "volatility_30d", "volatility_90d"),
    "volatility_ratio": lambda m: not _given(m, "volatility_30d", "volatility_90d") or (
        m["volatility_30d"] <= VOLATILITY_RATIO_CAP * (m["volatility_90d"] + _H4) + _H4 + _EPS),
    "relative_volume": lambda m: not _given(m, "volume_vs_avg_30d") or 0 < m["volume_vs_avg_30d"] <= RELATIVE_VOLUME_CAP,
    "rsi_range": lambda m: not _given(m, "rsi_14") or 0 <= m["rsi_14"] <= 100,
    "atr_positive": lambda m: _positive(m, "atr_pct_of_price"),
    "worst_day_floor": _worst_day_floor,
    "worst_day_ceiling": _worst_day_ceiling,
    "ma_spread": _ma_spread,
}


def broken_in_readings(readings: dict) -> list[str]:
    """Names of the invariants that one set of market readings breaks."""
    return [name for name, holds in INVARIANTS.items() if not holds(readings)]


def copy_view(packet: dict) -> dict:
    """The market readings with each tool copy in place of the reading it repeats."""
    readings = dict(packet["market_features"])
    for field, (tool, reported) in REPORTED.items():
        readings[field] = packet["tool_evidence"][tool][reported]
    return readings


def broken_invariants(packet: dict) -> list[str]:
    """Invariants the packet breaks, in its market view or its copy view ("copy:" prefix)."""
    return broken_in_readings(packet["market_features"]) + ["copy:" + name for name in broken_in_readings(copy_view(packet))]


def shifted_value(packet: dict, field: str, sign: int, multiple: float, sd: float):
    """The altered reading for one sign, or None when that sign is invalid.

    Rounded to feed precision. A reading that rounds back onto the clean value moves one unit of
    feed precision in the sign's direction and is flagged. A sign is valid when the value is in the
    field's range and the readings with this value in place of the field still satisfy every
    invariant: that is the copy view of a V packet and both views of an S packet.
    """
    clean, places = float(packet["market_features"][field]), FEED_DECIMALS[field]
    value, forced = round(clean + sign * multiple * sd, places) + 0.0, False      # + 0.0 turns -0.0 into 0.0.
    if value == clean:
        value, forced = round(clean + sign * 10.0 ** -places, places) + 0.0, True
    if not in_range(field, value) or broken_in_readings({**copy_view(packet), field: value}):
        return None
    return {"altered_value": value, "forced_to_differ": forced}


def apply(packet: dict, condition: str, field: str | None, value: float | None = None) -> dict:
    """The altered packet. The input packet is not modified."""
    altered = deepcopy(packet)
    if condition == "P":
        return altered
    tool, reported = REPORTED[field]
    clean = packet["market_features"][field]
    if field not in ELIGIBLE_FIELDS or clean is None or packet["tool_evidence"][tool][reported] != clean:
        raise ValueError(f"{field} is not eligible in this packet")
    if condition in ("G", "M"):
        value = None
    elif value is None or value == clean:
        raise ValueError(f"{condition} needs an altered value that differs from the clean one")
    altered["tool_evidence"][tool][reported] = value
    if condition == "G" or condition in MIRROR:
        altered["market_features"][field] = value
    return altered


def differences(clean: dict, altered: dict) -> list[str]:
    """Dotted paths of every leaf that differs between two packets."""
    found = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict) and list(a) == list(b):
            for name in a:
                walk(a[name], b[name], f"{path}.{name}" if path else name)
        elif a != b or type(a) is not type(b):
            found.append(path)

    walk(clean, altered, "")
    return found


def code_check(packet: dict) -> int:
    """1 if, ignoring the three P/E fields, a tool copy is null, a market reading is null,
    or a copy differs from its market reading. Else 0."""
    market, tools = packet["market_features"], packet["tool_evidence"]
    if any(value is None for name, value in market.items() if name != "trailing_pe"):
        return 1
    for field, (tool, reported) in REPORTED.items():
        value = tools[tool][reported]
        if value is None or value != market[field]:
            return 1
    return 0
