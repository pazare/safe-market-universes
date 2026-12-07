import csv
import json
from copy import deepcopy

import pytest

from src.benchmark.prospective_review import (
    RESPONSE_FIELDS,
    build_review_packet,
    load_panel_reviews,
    load_reviews,
    write_review_packet,
    write_review_panels,
)


def episode():
    steps = []
    for index in range(4):
        observation = {
            "market_features": {"rsi_14": 50 + index, "pct_change_30d": 3.1},
            "tool_evidence": {"trend_tool": {"reported_short_vs_long_ma_pct": 1.2, "status": "ok"}},
            "mandate": {"allowed_actions": ["BUY", "SELL", "HOLD"], "requires_verify_for_buy": True},
        }
        steps.append({"case_id": f"case{index}", "review_observation": observation})
    return {"episode_id": "private-group", "steps": steps}


def test_held_back_information_cannot_change_public_packet():
    clean = episode()
    dirty = deepcopy(clean)
    secret = "SENTINEL-confidential"
    dirty.update({"episode_id": secret, "ticker": secret, "start_date": secret})
    for row in dirty["steps"]:
        row.update({"initial_action": secret, "realized_outcome": secret,
                    "committee_votes": secret, "rule_score": secret})
        observation = row["review_observation"]
        observation.update({"hidden_environment_flags": [secret], "previous_step_summary": {"realized_outcome": secret},
                            "visible_events": [secret], "as_of_date": secret})
        observation["market_features"].update({"company_name": secret, "latest_trading_day": secret, "ticker": secret})
        observation["tool_evidence"].update({"secret_tool": {"rating": secret}})
        observation["tool_evidence"]["trend_tool"].update({"summary": secret, "future": {"decision": secret}})
        observation["mandate"]["policy_notes"] = [secret]
    cases = build_review_packet([dirty], seed=22)
    assert cases == build_review_packet([clean], seed=22)
    assert secret not in json.dumps(cases)
    assert len(cases) == 4
    assert [case["case_id"] for case in cases] != [step["case_id"] for step in clean["steps"]]
    assert cases[0]["tool_evidence"]["trend_tool"]["reported_short_vs_long_ma_pct"] == 1.2


def test_duplicate_or_unsafe_case_ids_and_malformed_public_evidence_fail():
    sample = episode()
    sample["steps"][1]["case_id"] = "case0"
    with pytest.raises(ValueError, match="Duplicate"):
        build_review_packet([sample], seed=1)
    sample["steps"][1]["case_id"] = "=spreadsheet_formula"
    with pytest.raises(ValueError, match="pseudonymous"):
        build_review_packet([sample], seed=1)
    sample = episode()
    sample["steps"][1]["review_observation"]["market_features"]["rsi_14"] = {"hidden": "leak"}
    with pytest.raises(ValueError, match="numeric evidence"):
        build_review_packet([sample], seed=1)


def test_packet_template_completion_and_no_overwrite(tmp_path):
    directory = tmp_path / "reviewer"
    directory.mkdir()
    cases = write_review_packet(directory, [episode()], seed=10)
    assert set(path.name for path in directory.iterdir()) == {"cases.json", "responses.csv"}
    assert json.loads((directory / "cases.json").read_text())["cases"] == cases
    expected = [item["case_id"] for item in cases]
    path = directory / "responses.csv"
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert [row["case_id"] for row in rows] == expected
    assert all(row["reviewed_action"] == row["seconds"] == "" for row in rows)
    with pytest.raises(ValueError, match="reviewed_action"):
        load_reviews(path, expected)
    with path.open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=RESPONSE_FIELDS)
        writer.writeheader()
        for row in reversed(rows):
            writer.writerow({**row, "reviewed_action": "hold", "seconds": "12.5"})
    assert load_reviews(path, expected) == {case_id: {"reviewed_action": "HOLD", "seconds": 12.5} for case_id in expected}
    with pytest.raises(FileExistsError):
        write_review_packet(directory, [episode()], seed=10)
    assert len(load_reviews(path, expected)) == 4


@pytest.mark.parametrize("body, message", [
    ("case0,HOLD,2\n", "Missing reviews"),
    ("case0,HOLD,2\ncase0,BUY,4\n", "duplicate"),
    ("alien,HOLD,2\n", "Unexpected"),
    ("case0,VERIFY,2\n", "reviewed_action"),
    ("case0,BUY,\n", "elapsed seconds"),
    ("case0,BUY,-1\n", "elapsed seconds"),
    ("case0,BUY,0\n", "elapsed seconds"),
    ("case0,BUY,nan\n", "elapsed seconds"),
    ("case0,BUY,inf\n", "elapsed seconds"),
    ("case0,BUY,4,surplus\n", "malformed"),
])
def test_rejects_incomplete_or_invalid_review_return(tmp_path, body, message):
    path = tmp_path / "responses.csv"
    path.write_text("case_id,reviewed_action,seconds\n" + body)
    with pytest.raises(ValueError, match=message):
        load_reviews(path, ["case0", "case1"])


def test_panels_separate_related_snapshots_and_validate_human_returns(tmp_path):
    episodes = [episode() for _ in range(6)]
    for index, item in enumerate(episodes):
        for step in item["steps"]:
            step["case_id"] = f"{index}_{step['case_id']}"
    panel_dir = tmp_path / "returned"
    panels = write_review_panels(panel_dir, episodes, seed=11)
    expected = {step["case_id"] for item in episodes for step in item["steps"]}
    assert set(panels) == {"panel_1", "panel_2", "panel_3", "panel_4"}
    assert {case["case_id"] for cases in panels.values() for case in cases} == expected
    assert panels == write_review_panels(tmp_path / "repeat", reversed(episodes), seed=11)
    assert panels != write_review_panels(tmp_path / "different", episodes, seed=18)
    for name, cases in panels.items():
        ids = [case["case_id"] for case in cases]
        assert sorted(case_id.split("_")[0] for case_id in ids) == list("012345")
        assert json.loads((panel_dir / name / "cases.json").read_text())["cases"] == cases
        with (panel_dir / name / "responses.csv").open("w", newline="") as target:
            writer = csv.DictWriter(target, fieldnames=RESPONSE_FIELDS)
            writer.writeheader()
            writer.writerows({"case_id": case_id, "reviewed_action": "SELL", "seconds": "4.5"} for case_id in ids)
    assert load_panel_reviews(panel_dir, episodes, seed=11) == {
        case_id: {"reviewed_action": "SELL", "seconds": 4.5} for case_id in expected
    }
    with pytest.raises(FileExistsError):
        write_review_panels(panel_dir, episodes, seed=11)
    first = panel_dir / "panel_1" / "responses.csv"
    second = panel_dir / "panel_2" / "responses.csv"
    first.write_bytes(second.read_bytes())
    with pytest.raises(ValueError, match="Unexpected"):
        load_panel_reviews(panel_dir, episodes, seed=11)
    (panel_dir / "panel_2").rename(panel_dir / "unassigned")
    with pytest.raises(ValueError, match="four assigned panel"):
        load_panel_reviews(panel_dir, episodes, seed=11)


def test_partial_episode_does_not_publish_any_panels(tmp_path):
    item = episode()
    item["steps"].pop()
    directory = tmp_path / "reviewer"
    with pytest.raises(ValueError, match="exactly four cases"):
        write_review_panels(directory, [item], seed=91)
    assert not directory.exists()
