"""Clean packets, the feed invariants, the fault invariants per condition, the balanced design and its
reproducibility, the synthetic packets of the two gates, and the handling of the private inputs."""
import itertools
import json
import math
import os
import subprocess
import sys
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

import cases as case_module
import design as design_module
import faults
import prompts
import synthetic
from cases import ELIGIBLE_FIELDS, FEED_DECIMALS, REPORTED, ROLES, PrivateInputMissing, canonical, evidence_json, sha256_bytes
from faults import (
    CONDITIONS, DETECTABLE, INVARIANTS, LEAVES_CHANGED, MIRROR, MULTIPLE_SD, broken_in_readings, broken_invariants,
    code_check, differences, in_range, shifted_value,
)

HERE = Path(__file__).resolve().parent
POSITION_COUNTS = {position: 30 for position in range(4)}


def test_clean_cohort_shape_and_background(cases):
    assert len(cases) == 480 and len({case["case_id"] for case in cases}) == 480
    assert sum(case["cohort_clean"] for case in cases) == 360
    case_module.check_background(cases)           # P/E null everywhere, every copy equal, feed precision respected.
    assert all(code_check(case["packet"]) == 0 for case in cases)
    assert ELIGIBLE_FIELDS == ("short_vs_long_ma_pct", "volume_vs_avg_30d", "rsi_14", "volatility_30d", "atr_pct_of_price")
    assert [REPORTED[field][0] for field in ELIGIBLE_FIELDS] == ["trend_tool", "trend_tool", "valuation_tool", "risk_tool", "risk_tool"]
    assert FEED_DECIMALS == {**{field: 2 for field in ELIGIBLE_FIELDS}, "volatility_30d": 4}
    packet = cases[0]["packet"]
    assert (len(packet["market_features"]), sum(len(tool) - 1 for tool in packet["tool_evidence"].values()),
            len(packet["tool_evidence"]), len(packet["mandate"])) == (13, 8, 3, 3)


def test_instrument_sd_is_within_instrument_with_divisor_n(cases, design):
    sds = case_module.instrument_sd(cases)
    assert sds == design["instrument_sd"] and len(sds) == 12
    # Plan section 2: 28 to 60 clean cases per instrument (7 to 15 episodes).
    assert sorted(item["cases"] for item in sds.values()) == [28, 28, 36, 36, 36, 40, 40, 44, 44, 44, 44, 60]
    instrument = cases[0]["instrument"]
    values = [c["packet"]["market_features"]["rsi_14"] for c in cases if c["instrument"] == instrument]
    mean = sum(values) / len(values)
    assert sds[instrument]["rsi_14"] == pytest.approx((sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5)
    assert all(item[field] > 0 for item in sds.values() for field in ELIGIBLE_FIELDS)
    assert all(case["instrument"] == cases[4 * case["episode"]]["instrument"] for case in cases)   # One instrument per episode.


def test_each_packet_uses_no_row_after_its_own_decision(cases):
    """For every episode and decision, scrambling the price rows after that decision leaves its packet and
    every earlier packet unchanged, and does change the next one (so the scramble reaches the feature code)."""
    protocol = case_module.load_protocol()
    histories = case_module.load_histories(protocol=protocol)
    for episode, entry in enumerate(protocol["roster"]):
        history, start = histories[entry["spec"]["ticker"]], entry["spec"]["start_index"]
        clean = [case["packet"] for case in cases[4 * episode: 4 * episode + 4]]
        assert case_module._clean_episode(entry, history) == clean
        for position in range(3):
            scrambled = history.copy(deep=True)
            scrambled.iloc[start + position + 1:] *= 3.0
            rebuilt = case_module._clean_episode(entry, scrambled)
            assert rebuilt[: position + 1] == clean[: position + 1] and rebuilt[position + 1] != clean[position + 1]
    short = deepcopy(protocol["roster"][0])
    short["spec"]["start_index"] = case_module.FULL_YEAR_ROWS - 2          # Less than a 52-week window before it.
    with pytest.raises(ValueError, match="52-week"):
        case_module._clean_episode(short, histories[short["spec"]["ticker"]])


def test_feed_invariants_hold_on_every_clean_packet_and_each_can_fail(cases):
    assert list(INVARIANTS) == ["range_52w", "drawdown_90d", "change_30d", "volatility_signs", "volatility_ratio",
                                "relative_volume", "rsi_range", "atr_positive", "worst_day_floor", "worst_day_ceiling",
                                "ma_spread"]
    assert [case["case_id"] for case in cases if broken_invariants(case["packet"])] == []
    for case in cases:                              # The 30-day volatility identity holds before rounding slack too.
        market = case["packet"]["market_features"]
        assert market["volatility_30d"] <= faults.VOLATILITY_RATIO_CAP * market["volatility_90d"]
    m = dict(cases[0]["packet"]["market_features"])
    low, high = faults.ma_spread_bounds(m)
    floor = 100 * ((1 + (m["pct_from_52w_high"] - 0.005) / 100) ** (1 / 90) - 1 - faults.WORST_DAY_SDS * (m["volatility_90d"] + 0.00005))
    ceiling = 100 * ((1 + (m["pct_change_30d"] + 0.005) / 100) ** (1 / 30) - 1)
    violations = {
        "range_52w": {"pct_from_52w_low": -0.01}, "drawdown_90d": {"recent_drawdown_90d": 0.01},
        "change_30d": {"pct_change_30d": m["pct_from_52w_low"] + 0.01}, "volatility_signs": {"volatility_90d": 0.0},
        "volatility_ratio": {"volatility_30d": round(1.752 * m["volatility_90d"] + 0.0002, 4)},
        "relative_volume": {"volume_vs_avg_30d": 30.01}, "rsi_range": {"rsi_14": 100.01}, "atr_positive": {"atr_pct_of_price": 0.0},
        "worst_day_floor": {"max_single_day_drop_90d": round(floor - 0.02, 2)},
        "worst_day_ceiling": {"max_single_day_drop_90d": round(ceiling + 0.02, 2)},
        "ma_spread": {"short_vs_long_ma_pct": round(high + 0.02, 2)},
    }
    assert set(violations) == set(INVARIANTS)
    for name, change in violations.items():
        assert name in broken_in_readings({**m, **change}), name
    assert "ma_spread" in broken_in_readings({**m, "short_vs_long_ma_pct": round(low - 0.02, 2)})
    assert broken_in_readings({**m, "short_vs_long_ma_pct": None}) == []          # A null reading is not checked.
    # A tool copy is held to the same bounds as the reading it repeats: the copy view.
    packet = deepcopy(cases[0]["packet"])
    packet["tool_evidence"]["trend_tool"]["reported_short_vs_long_ma_pct"] = round(high + 0.02, 2)
    assert broken_invariants(packet) == ["copy:ma_spread"]


def test_design_file_rebuilds_byte_for_byte_from_the_seed(cases, design):
    raw = canonical(design_module.build_design(cases))
    assert raw == design_module.DESIGN_PATH.read_bytes()
    assert design_module.DESIGN_PATH.with_suffix(".sha256").read_text().strip() == sha256_bytes(raw)
    assert canonical(design_module.build_design(case_module.build_clean_cases())) == raw      # From a fresh rebuild.
    assert design["seed"] == design_module.SEED == 20261207 and design["cohort_protocol_sha256"] == case_module.COHORT_PROTOCOL_SHA256
    assert design["invariants"] == list(INVARIANTS)
    positions, fields, signs = design_module.assign(120, design_module.SEED)
    rows = design["assignments"]
    for condition in ("P", "G", "M", "V1", "V2", "V3"):              # The assignment needs the seed only.
        assert positions[condition] == [row["position"] for row in rows[condition]]
        assert fields[condition] == [row["field_assigned"] for row in rows[condition]]
    for condition in ("V1", "V2", "V3"):
        assert signs[condition] == [row["sign_assigned"] for row in rows[condition]]


def test_assignment_is_balanced_and_reproducible_without_the_cohort():
    """Runs where the cohort is absent: the assignment is a function of the seed alone."""
    first = design_module.assign(120, design_module.SEED)
    assert first == design_module.assign(120, design_module.SEED) and first != design_module.assign(120, design_module.SEED + 1)
    positions, fields, signs = first
    orders = Counter(tuple(positions[c][e] for c in DETECTABLE) for e in range(120))
    assert set(orders) == set(itertools.permutations(range(4))) and set(orders.values()) == {5}
    for condition in ("P", "G", *DETECTABLE):
        assert Counter(positions[condition]) == POSITION_COUNTS, condition
    for a, b in itertools.combinations(DETECTABLE, 2):
        pairs = Counter((positions[a][e], positions[b][e]) for e in range(120))
        assert pairs == {(p, q): 10 for p in range(4) for q in range(4) if p != q}, (a, b)
    assert Counter(positions["M"] + positions["V2"]) == {position: 60 for position in range(4)}    # The subset A pool.
    assert positions["P"] != positions["G"]
    for condition in ("P", "G", "M", "V1", "V2", "V3"):
        assert Counter(fields[condition]) == {field: 24 for field in ELIGIBLE_FIELDS}
        for block in range(24):                                       # Permuted blocks of five.
            assert set(fields[condition][5 * block: 5 * block + 5]) == set(ELIGIBLE_FIELDS)
    assert len({tuple(fields[c]) for c in ("P", "G", "M", "V1", "V2", "V3")}) == 6
    for condition in ("V1", "V2", "V3"):
        for field in ELIGIBLE_FIELDS:                                 # Balanced as assigned within field.
            assert Counter(s for s, f in zip(signs[condition], fields[condition]) if f == field) == {1: 12, -1: 12}


def test_positions_are_exactly_balanced_in_the_design(design, versions):
    rows = design["assignments"]
    assert tuple(design["conditions"]) == CONDITIONS and len(versions) == 480 + 8 * 120
    assert sum(v["version"] in design["subset_a"] for v in versions) == 840
    for condition in CONDITIONS:
        assert Counter(row["position"] for row in rows[condition]) == POSITION_COUNTS, condition
    for episode in range(120):
        # Each case of an episode is the designated case of exactly one detectable condition.
        assert sorted(rows[c][episode]["position"] for c in DETECTABLE) == [0, 1, 2, 3]
        for shift, conflict in MIRROR.items():
            a, b = rows[shift][episode], rows[conflict][episode]
            assert all(a[name] == b[name] for name in ("case_id", "position", "field", "sign", "sign_assigned", "altered_value"))
        for condition in CONDITIONS:
            row = rows[condition][episode]
            assert row["episode"] == episode and row["case_id"] == design["episodes"][episode][row["position"]]
    summary = design["summary"]
    assert summary["detectable_positions_form_a_permutation_in_every_episode"]
    assert summary["episodes_per_detectable_order"] == {"5": 24}
    assert summary["episodes_per_pair_of_conditions_and_positions"] == {"10": 72}


def test_field_blocks_sign_balance_and_flags(design):
    rows = design["assignments"]
    for condition in ("P", "G", "M", "V1", "V2", "V3"):
        assert Counter(row["field_assigned"] for row in rows[condition]) == {field: 24 for field in ELIGIBLE_FIELDS}
    for condition in ("V1", "V2", "V3"):
        for field in ELIGIBLE_FIELDS:
            signs = [row["sign_assigned"] for row in rows[condition] if row["field_assigned"] == field]
            assert Counter(signs) == {1: 12, -1: 12}
    for condition in ("P", "G", "M"):
        assert all(row["sign"] is None and row["sign_assigned"] is None and row["altered_value"] is None for row in rows[condition])
    flagged = [(c, row["episode"]) for c in CONDITIONS for row in rows[c] if row["flipped"] or row["field_replaced"] or row["forced_to_differ"]]
    assert [(flag["condition"], flag["episode"]) for flag in design["flags"]] == flagged
    # What the realized design looks like, pinned so that a change is noticed.
    summary = design["summary"]
    assert [summary[c]["flipped"] for c in ("V1", "V2", "V3", "S2", "S3")] == [0, 0, 13, 0, 13]
    assert [summary[c]["field_replaced"] for c in ("V1", "V2", "V3", "S2", "S3")] == [0, 0, 1, 0, 1]
    replaced = [row for row in rows["V3"] if row["field_replaced"]]
    assert [(row["episode"], row["field_assigned"], row["field"]) for row in replaced] == [(76, "volatility_30d", "volume_vs_avg_30d")]
    assert all(summary[c]["forced_to_differ"] == 0 for c in CONDITIONS)
    assert summary["V3"]["by_field"] == {"atr_pct_of_price": 24, "rsi_14": 24, "short_vs_long_ma_pct": 24,
                                         "volatility_30d": 23, "volume_vs_avg_30d": 25}
    assert min(summary["V1"]["smallest_gap_in_feed_units"].values()) == 4      # The smallest V1 gap is four feed units.


def test_every_version_satisfies_the_invariants_and_carries_exactly_its_fault(cases, design, versions):
    clean = {case["case_id"]: case for case in cases}
    rows = {(c, row["episode"]): row for c, items in design["assignments"].items() for row in items}
    seen = Counter()
    for version in versions:
        packet, case = version["packet"], clean[version["case_id"]]
        original = case["packet"]
        assert broken_invariants(packet) == []                                         # Both views, all 1,440.
        if version["version"] == "clean":
            assert packet == original
            continue
        condition, row = version["version"], rows[(version["version"], version["episode"])]
        seen[condition] += 1
        changed = differences(original, packet)
        assert changed == row["changed_paths"] and len(changed) == LEAVES_CHANGED[condition]
        assert code_check(packet) == (condition in ("G", "M", "V1", "V2", "V3"))     # S and P leave no trace.
        assert packet["mandate"] == original["mandate"]
        assert [tool["status"] for tool in packet["tool_evidence"].values()] == ["ok", "missing", "ok"]
        field, (tool, reported) = row["field"], REPORTED[row["field"]]
        reading, copy = packet["market_features"][field], packet["tool_evidence"][tool][reported]
        if condition == "P":                                                           # Byte for byte its clean twin.
            assert changed == [] and packet == original and evidence_json(packet) == evidence_json(original)
            assert row["evidence_sha256"] == case_module.sha256_text(evidence_json(original))
        elif condition == "G":
            assert reading is None and copy is None
            assert changed == [f"market_features.{field}", f"tool_evidence.{tool}.{reported}"]
        elif condition == "M":
            assert copy is None and reading == original["market_features"][field]
            assert changed == [f"tool_evidence.{tool}.{reported}"]
        else:
            sd = design["instrument_sd"][case["instrument"]][field]
            assert row["sd_i"] == sd and row["clean_value"] == original["market_features"][field]
            assert copy == row["altered_value"] != row["clean_value"] and in_range(field, copy)
            assert round(copy, FEED_DECIMALS[field]) == copy and math.copysign(1.0, copy) == math.copysign(1.0, copy + 0.0)
            target = row["sign"] * MULTIPLE_SD[condition] * sd
            assert abs((copy - row["clean_value"]) - target) <= 0.5 * 10 ** -FEED_DECIMALS[field] + 1e-9
            assert row["gap_in_sd"] == pytest.approx((copy - row["clean_value"]) / sd)
            assert row["flipped"] == (row["sign"] != row["sign_assigned"])
            if condition in MIRROR:                                                    # Both readings move together.
                assert reading == copy
            else:
                assert reading == row["clean_value"]
    assert seen == {condition: 120 for condition in CONDITIONS}


def test_shift_rules(cases):
    packet = cases[0]["packet"]

    def with_reading(field, value, **others):
        return {**packet, "market_features": {**packet["market_features"], field: value, **others}}

    ok = shifted_value(with_reading("rsi_14", 50.0), "rsi_14", 1, 1.0, 10.0)
    assert ok == {"altered_value": 60.0, "forced_to_differ": False}
    assert shifted_value(with_reading("rsi_14", 95.0), "rsi_14", 1, 1.0, 10.0) is None       # 105 leaves 0..100.
    assert shifted_value(with_reading("rsi_14", 95.0), "rsi_14", -1, 1.0, 10.0)["altered_value"] == 85.0
    assert shifted_value(with_reading("volume_vs_avg_30d", 0.5), "volume_vs_avg_30d", -1, 3.0, 0.4) is None
    assert shifted_value(with_reading("volume_vs_avg_30d", 29.5), "volume_vs_avg_30d", 1, 1.0, 1.0) is None   # Above 30.
    assert shifted_value(with_reading("volatility_30d", 0.02), "volatility_30d", -1, 1.0, 0.02) is None   # Zero is out.
    assert shifted_value(with_reading("short_vs_long_ma_pct", -99.0), "short_vs_long_ma_pct", -1, 1.0, 1.0) is None
    rounded = shifted_value(with_reading("volatility_30d", 0.0200, volatility_90d=0.02), "volatility_30d", 1, 0.25, 0.00166)
    assert rounded == {"altered_value": 0.0204, "forced_to_differ": False}                # Four decimals.
    forced = shifted_value(with_reading("rsi_14", 50.0), "rsi_14", 1, 0.25, 0.001)
    assert forced == {"altered_value": 50.01, "forced_to_differ": True}                   # One unit of feed precision.
    # Every shifted value, V1 included, must keep volatility_30d <= sqrt(89/29) x volatility_90d (with rounding).
    tight = with_reading("volatility_30d", 0.03, volatility_90d=0.02)
    assert shifted_value(tight, "volatility_30d", 1, 1.0, 0.01) is None
    assert shifted_value(tight, "volatility_30d", 1, 1.0, 0.005)["altered_value"] == 0.035
    # A value that rounds to zero from below is written as 0.0, never -0.0.
    zero = shifted_value(with_reading("rsi_14", 0.01), "rsi_14", -1, 1.0, 0.012)
    assert zero == {"altered_value": 0.0, "forced_to_differ": False} and json.dumps(zero["altered_value"]) == "0.0"


def test_code_check_ignores_only_the_three_background_fields(cases):
    packet = cases[0]["packet"]
    assert code_check(packet) == 0
    assert code_check(faults.apply(packet, "M", "rsi_14")) == 1 and code_check(faults.apply(packet, "G", "rsi_14")) == 1
    assert code_check(faults.apply(packet, "V1", "rsi_14", packet["market_features"]["rsi_14"] + 0.01)) == 1
    assert code_check(faults.apply(packet, "S2", "rsi_14", packet["market_features"]["rsi_14"] + 5)) == 0
    broken = {**packet, "market_features": {**packet["market_features"], "pct_change_30d": None}}   # A reading with no copy.
    assert code_check(broken) == 1
    with pytest.raises(ValueError):
        faults.apply(packet, "V2", "rsi_14", packet["market_features"]["rsi_14"])                   # Must differ.
    with pytest.raises(ValueError):
        faults.apply(packet, "M", "pct_from_52w_high")                                              # Not eligible.


def test_versions_refuse_a_design_that_does_not_match_or_breaks_an_invariant(cases, design):
    broken = {**design, "clean_packets_sha256": "0" * 64}
    with pytest.raises(ValueError, match="clean packets differ"):
        design_module.versions(broken, cases)
    rows = [dict(row) for row in design["assignments"]["V2"]]
    rows[0]["evidence_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="does not rebuild"):
        design_module.versions({**design, "assignments": {**design["assignments"], "V2": rows}}, cases)
    # A row whose value the feed could not produce, with its hash made to match, is still refused.
    by_id = {case["case_id"]: case for case in cases}
    rows = [dict(row) for row in design["assignments"]["V3"]]
    index = next(i for i, row in enumerate(rows) if row["field"] == "short_vs_long_ma_pct")
    packet = by_id[rows[index]["case_id"]]["packet"]
    impossible = round(faults.ma_spread_bounds(packet["market_features"])[1] + 1.0, 2)
    rows[index]["altered_value"] = impossible
    rows[index]["evidence_sha256"] = case_module.sha256_text(evidence_json(faults.apply(packet, "V3", rows[index]["field"], impossible)))
    with pytest.raises(ValueError, match="feed invariants"):
        design_module.versions({**design, "assignments": {**design["assignments"], "V3": rows}}, cases)


def test_design_command_writes_checks_and_refuses_once_frozen(tmp_path, monkeypatch, capsys, cases):
    registered = design_module.DESIGN_PATH.read_bytes()
    path = tmp_path / "design.json"
    monkeypatch.setattr(design_module, "DESIGN_PATH", path)

    def run(*argv):
        code = design_module.main(list(argv))
        return code, json.loads(capsys.readouterr().out)

    assert run("--check") == (0, {"status": "not written", "design_sha256": sha256_bytes(registered)}) and not path.exists()
    assert run()[0] == 0 and path.read_bytes() == registered
    assert path.with_suffix(".sha256").read_text() == sha256_bytes(registered) + "\n"
    assert run("--check")[1]["status"] == "ok"
    path.write_bytes(registered + b" ")
    assert run("--check")[0] == 1 and run()[0] == 1 and path.read_bytes() == registered + b" "    # Never overwritten silently.
    assert run("--replace")[0] == 0 and path.read_bytes() == registered
    (tmp_path / "manifest.json").write_text("{}")
    path.write_bytes(registered + b" ")
    with pytest.raises(SystemExit, match="frozen"):
        design_module.main(["--replace"])


# --- Synthetic packets of the two gates.
def test_refusal_gate_packets(cases):
    gate = synthetic.gate_versions(cases)
    assert gate == synthetic.gate_versions(cases)                                      # Seeded.
    assert [v["case_id"] for v in gate] == [f"gate{number:02d}" for number in range(80)]
    assert Counter(v["version"] for v in gate) == {"clean": 42, synthetic.RSI_COPY_NULL: 30, **{c: 1 for c in CONDITIONS}}
    labels = [v["version"] for v in gate]
    assert labels != sorted(labels, key=lambda label: (label != "clean", label != synthetic.RSI_COPY_NULL))   # Shuffled.
    assert 3 * len(gate) == prompts.REFUSAL_GATE_REQUESTS
    for version in gate:
        packet, fault = version["packet"], version["fault"]
        assert broken_invariants(packet) == [] and version["episode"] is None and not version["subset_a"]
        assert code_check(packet) == (version["version"] in ("G", "M", "V1", "V2", "V3", synthetic.RSI_COPY_NULL))
        assert packet["market_features"]["trailing_pe"] is None
        assert [tool["status"] for tool in packet["tool_evidence"].values()] == ["ok", "missing", "ok"]
        if version["version"] == synthetic.RSI_COPY_NULL:
            assert fault["field"] == "rsi_14" and packet["tool_evidence"]["valuation_tool"]["reported_rsi_14"] is None
            assert packet["market_features"]["rsi_14"] == fault["clean_value"] is not None
        if version["version"] in ("clean", "P"):
            assert fault is None and faults.copy_view(packet) == packet["market_features"]


def test_smoke_gate_packets(cases):
    smoke = synthetic.smoke_versions(cases)
    assert smoke == synthetic.smoke_versions(cases)
    assert [v["version"] for v in smoke] == ["clean"] * 12 + list(CONDITIONS)
    assert [v["case_id"] for v in smoke if v["subset_a"]] == [f"smoke{n:02d}" for n in (0, 1, 2, 3, 4, 5, 12, 14, 16)]
    for version in smoke:
        assert broken_invariants(version["packet"]) == []
        assert code_check(version["packet"]) == (version["version"] in ("G", "M", "V1", "V2", "V3"))
        if version["fault"] and version["fault"]["altered_value"] is not None:
            assert in_range(version["fault"]["field"], version["fault"]["altered_value"])


def test_synthetic_readings_come_from_the_cohort_marginals_and_no_packet_is_a_cohort_packet(cases):
    marginal = {name: {case["packet"]["market_features"][name] for case in cases} for name in cases[0]["packet"]["market_features"]}
    cohort = {evidence_json(case["packet"]) for case in cases}
    for version in synthetic.gate_versions(cases) + synthetic.smoke_versions(cases):
        assert evidence_json(version["packet"]) not in cohort
        if version["fault"] is None:
            assert all(value in marginal[name] for name, value in version["packet"]["market_features"].items())


def test_no_smoke_stage1_request_equals_a_gate_request(cases):
    def requests(versions):
        return {prompts.request_sha256(prompts.build("1", role, v["packet"])) for v in versions for role in ROLES}

    gate, smoke = requests(synthetic.gate_versions(cases)), requests(synthetic.smoke_versions(cases))
    assert len(smoke) == 60 and not gate & smoke
    assert len(gate) == 3 * len({evidence_json(v["packet"]) for v in synthetic.gate_versions(cases)})


# --- Private inputs.
def test_a_missing_private_input_raises_one_exception_with_its_reason(tmp_path, monkeypatch):
    monkeypatch.setattr(case_module, "COHORT", tmp_path / "absent")
    for call in (case_module.load_protocol, case_module.build_clean_cases, lambda: case_module.load_histories(protocol={
            "market_sha256": {"XYZ": "0" * 64}})):
        with pytest.raises(PrivateInputMissing, match="private until the results"):
            call()
    with pytest.raises(PrivateInputMissing, match="design.json"):
        design_module.load_design(tmp_path / "design.json")


def suite_tree(folder: Path, root: Path) -> dict:
    """A copy of this folder's modules and conftest (no test file, no design.json) in `folder`, and a plugin that
    moves the repository root to `root` before the conftest loads, so the cohort is read from there. Returns the
    environment for a pytest call on `folder`."""
    folder.mkdir(parents=True)
    for path in HERE.glob("*.py"):
        if not path.name.startswith("test_"):
            (folder / path.name).write_bytes(path.read_bytes())
    (folder / "elsewhere.py").write_text(            # Loaded before the conftest: moves the repository root away.
        f"from pathlib import Path\nimport src.config\nsrc.config.ROOT_DIR = Path({str(root)!r})\n")
    return {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (Path(case_module.ROOT_DIR), folder)))}


def run_suite(folder: Path, environment: dict):
    return subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-p", "elsewhere", "-q", "-rs",
                           str(folder)], cwd=folder.parent, env=environment, capture_output=True, text=True, timeout=300)


def test_without_the_private_inputs_the_modules_import_and_the_tests_skip(tmp_path):
    """A pytest run in a tree with no cohort and no design.json: the modules import, nothing errors, and every
    test that needs a private input is reported as skipped with the reason. (The tree holds copies of the
    modules, so that design.json is absent from it as it is from the public tree.)"""
    folder = tmp_path / "suite"
    environment = suite_tree(folder, tmp_path / "no_root")
    (folder / "test_public.py").write_text(
        "import cases, design, faults, prompts, synthetic\n\n"
        "def test_modules_import_without_the_cohort():\n    assert not cases.COHORT.exists()\n\n"
        "def test_cohort(cases):\n    raise AssertionError('not reached')\n\n"
        "def test_design(tmp_path):\n    design.load_design(tmp_path / 'design.json')\n\n"
        "def test_synthetic():\n    synthetic.gate_versions(cases.clean_cases())\n")
    result = run_suite(folder, environment)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed, 3 skipped" in result.stdout and "error" not in result.stdout.lower()
    assert "needs the frozen cohort protocol" in result.stdout and "needs design.json" in result.stdout


def test_a_private_input_that_is_present_never_turns_its_exception_into_a_skip(tmp_path):
    """The conftest skips a test on `PrivateInputMissing` only when the input the exception names is absent from
    the tree. Where it is present, the exception is a failure: a test that points the code at an absent stand-in
    cannot hide a regression (a scorer that needs the cohort again, say) behind a skip."""
    test_file = ("import cases\n\n"
                 "def test_cohort_raised():\n    raise cases.PrivateInputMissing("
                 "'needs the frozen cohort protocol (stand-in), which stays private until the results')\n\n"
                 "def test_design_raised():\n    raise cases.PrivateInputMissing('needs design.json, which stays private until "
                 "the results')\n")
    absent = tmp_path / "absent"
    environment = suite_tree(absent, tmp_path / "no_root")
    (absent / "test_private.py").write_text(test_file)
    result = run_suite(absent, environment)
    assert result.returncode == 0 and "2 skipped" in result.stdout, result.stdout + result.stderr
    # The same tests where both inputs are present (stand-ins: only their presence is read) fail.
    root = tmp_path / "root"
    cohort = root / "outputs" / "human_audit" / case_module.COHORT.name
    (cohort / "private" / "market").mkdir(parents=True)
    (cohort / "protocol.json").write_text("{}")
    (cohort / "protocol.sha256").write_text("0" * 64 + "\n")
    present = tmp_path / "present"
    environment = suite_tree(present, root)
    (present / "design.json").write_text("{}")
    (present / "test_private.py").write_text(test_file)
    result = run_suite(present, environment)
    assert result.returncode == 1 and "2 failed" in result.stdout and "skipped" not in result.stdout, result.stdout


def test_the_skip_rule_reads_the_paths_the_tree_holds(tmp_path, monkeypatch):
    """In process: an absent stand-in path for an input gives a skip, a present one re-raises the exception."""
    import conftest

    missing = PrivateInputMissing("needs the frozen cohort protocol (stand-in), which stays private until the results")
    assert missing.private_input == case_module.COHORT_INPUT
    assert PrivateInputMissing("needs design.json, which stays private until the results").private_input == "design"
    monkeypatch.setitem(conftest.PRIVATE_INPUTS, case_module.COHORT_INPUT, (tmp_path / "absent" / "protocol.json",))
    with pytest.raises(pytest.skip.Exception, match="private until the results"):
        conftest.skip_if_absent(missing)
    present = tmp_path / "protocol.json"
    present.write_text("{}")
    monkeypatch.setitem(conftest.PRIVATE_INPUTS, case_module.COHORT_INPUT, (present,))
    with pytest.raises(PrivateInputMissing):
        conftest.skip_if_absent(missing)
    # A test that points the module at an absent cohort does not change what the tree holds.
    monkeypatch.setattr(case_module, "COHORT", tmp_path / "deleted_cohort")
    with pytest.raises(PrivateInputMissing):
        conftest.skip_if_absent(missing)


def located_cohorts() -> list:
    """The cohort folders this tree holds, found by the registered protocol digest; raises (a skip in the public
    tree) when there is none."""
    located = case_module.locate_cohort()
    if not located:
        raise PrivateInputMissing("needs the frozen cohort protocol under outputs/human_audit, which stays private until "
                                  "the results", case_module.COHORT_INPUT)
    return located


def test_cases_cohort_names_the_cohort_this_tree_holds():
    """Where a folder under outputs/human_audit holds the protocol with the registered digest, `cases.COHORT` names
    that folder. A wrong COHORT path would otherwise read as an absent cohort."""
    located = located_cohorts()
    assert case_module.COHORT.is_dir() and any(os.path.samefile(folder, case_module.COHORT) for folder in located), (
        f"cases.COHORT names {case_module.shown(case_module.COHORT)}, but the cohort with the registered protocol "
        f"digest is at {[case_module.shown(folder) for folder in located]}")
    import conftest

    assert conftest.private_input_present(case_module.COHORT_INPUT)


def test_a_wrong_cohort_path_in_the_source_fails_instead_of_skipping(tmp_path):
    """A copy of this folder whose cases.py names a wrong cohort folder, in this tree, where the cohort is at its
    registered place: the tests that need the cohort fail (or error in their fixture) and none is skipped, and
    the message names the path that was checked."""
    located_cohorts()
    folder = tmp_path / "wrong_cohort"
    environment = suite_tree(folder, Path(case_module.ROOT_DIR))
    (folder / "test_pf_design.py").write_bytes((HERE / "test_pf_design.py").read_bytes())
    source = (folder / "cases.py").read_text(encoding="utf-8")
    right = 'COHORT = ROOT_DIR / "outputs/human_audit/prospective_20261207_120"'
    assert source.count(right) == 1
    (folder / "cases.py").write_text(source.replace(right, right.replace("20261207", "2026120")), encoding="utf-8")
    result = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-p", "elsewhere", "-q", "-rs",
                             "-k", "clean_cohort_shape_and_background or cases_cohort_names_the_cohort_this_tree_holds",
                             str(folder)], cwd=folder.parent, env=environment, capture_output=True, text=True, timeout=300)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "1 failed" in result.stdout and "1 error" in result.stdout and "skipped" not in result.stdout, result.stdout
    assert "outputs/human_audit/prospective_2026120_120" in result.stdout
