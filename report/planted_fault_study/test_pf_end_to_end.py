"""From collection to results, and the folder as a frozen, public artifact.

Covered here: a dry run collected, sealed and scored; restarts, refusals, refusals by identity, the
refusal limit and the cannot-finish seal as the scorer and the report show them; the freeze (what it
pins, what it refuses, its command line, its verification where design.json and the private cohort
are absent); the scorer run from the published files alone, with the private cohort gone; the
repository's single test command for Experiment 1 with this folder present; and a scan of the folder
for what a public file must not hold.

Offline: every provider here is the in-process fake behind the real SDK.
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

import cases as case_module
import client
import collect
import design as design_module
import freeze
import prompts
import score
import synthetic
from cases import HERE, ROLES, canonical, sha256_bytes
from client import HOLD_USD, AttemptLog, build_sdk, index_log, verify_chain
from conftest import FAKE_SERVED, TEST_KEY
from fake_provider import FakeProvider
from faults import CONDITIONS

PER_EPISODE = {"1": 36, "1w": 36, "4b": 7, "4c": 12, "2o": 36, "2i": 21, "3": 21, "4a": 12}       # 181 requests.
APPROVAL = "TEST APPROVAL, not a record: a made-up authorization for an offline test."
OWNER_FILES = {"analysis_plan.md": "Stand-in plan for an offline test.\n", "README.md": "Stand-in README.\n",
               "CHANGELOG.md": "Stand-in changelog.\n"}


def provider_for(**options):
    return FakeProvider(served_model=FAKE_SERVED.model, **options)


def fake_factory(provider):
    """What `collect.run`, `collect.run_refusal_gate` and `collect.run_smoke` take as `sdk_factory`."""
    return lambda collector: build_sdk(TEST_KEY, collector, transport=httpx.MockTransport(provider))


@pytest.fixture(scope="module")
def two(versions):
    """The first two episodes: 24 case versions, 362 requests."""
    return [version for version in versions if version["episode"] < 2]


@pytest.fixture(scope="module")
def published(cases, versions):
    """The content of packet_versions.json, as `collect.main` writes it at the seal."""
    return canonical(design_module.packet_versions_record(cases, versions))


def start(out, versions, provider, published, *, episodes=2, workers=1, mode="dry_run", meta=None, **options):
    """`collect.run` as `collect.main` calls it for a dry run, on the first `episodes` episodes."""
    collected = [version for version in versions if version["episode"] < episodes]
    return collect.run(out, collected, mode=mode, workers=workers, served=FAKE_SERVED, sdk_factory=fake_factory(provider),
                       pause=lambda seconds: None, published=published,
                       meta={"design_sha256": design_module.load_design()[1], "episodes": episodes,
                             "packets_sha256": collect.packets_digest(collected), **(meta or {})}, **options)


def copy_folder(target: Path) -> Path:
    """A copy of this folder with stand-ins for the three files the author writes."""
    shutil.copytree(HERE, target, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "manifest.*", ".DS_Store"))
    for name, text in OWNER_FILES.items():
        (target / name).write_text(text)
    return target


def experiment_1_stand_in(root: Path) -> Path:
    """A stand-in for Experiment 1's run folder with three vote checkpoints. The freeze counts them and never opens one."""
    votes = root / freeze.EXPERIMENT_1_PREFIX / "private" / "votes" / "case_a"
    votes.mkdir(parents=True)
    for role in ROLES:
        (votes / f"{role}.json").write_text("never opened")
    return root


def write_manifest(folder: Path, manifest: dict) -> str:
    raw = canonical(manifest)
    (folder / "manifest.json").write_bytes(raw)
    (folder / "manifest.sha256").write_text(sha256_bytes(raw) + "\n")
    return sha256_bytes(raw)


@pytest.fixture(scope="module")
def frozen(tmp_path_factory, cases):
    """A frozen copy of this folder: (folder, manifest digest, manifest). No registered output exists yet."""
    base = tmp_path_factory.mktemp("frozen")
    folder = copy_folder(base / "planted_fault_study")
    outputs = collect.OUTPUTS
    collect.OUTPUTS = base / "outputs"
    try:
        manifest = freeze.build_manifest(folder, experiment_1_root=experiment_1_stand_in(base / "human_audit"))
    finally:
        collect.OUTPUTS = outputs
    return folder, write_manifest(folder, manifest), manifest


def cohort_gone(monkeypatch, tmp_path):
    """As if the private cohort folder were deleted: every function that needs it raises PrivateInputMissing."""
    monkeypatch.setattr(case_module, "COHORT", tmp_path / "deleted_cohort")
    case_module.clean_cases.cache_clear()


# --- Collect, seal, score.
def test_dry_run_collect_seal_score(tmp_path, capsys, two):
    out = tmp_path / "dry"
    # One worker makes the fake provider's draws, and so this test, fully deterministic.
    command = ["--dry-run", "--episodes", "2", "--out", str(out), "--workers", "1"]
    assert collect.main(command) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "sealed" and report["cannot_finish_reason"] is None
    assert report["totals"] == {"planned": 362, "valid": 362, "refused": 0, "refused_by_identity": 0, "missing": 0,
                                "blocked": 0, "not_obtained": 0}
    assert report["spend"]["attempts"] == 362 and report["spend"]["held_usd"] == 0 and report["spend"]["refused_requests"] == 0
    assert 0 < report["spend"]["metered_usd"] < report["peak_worst_case_usd"] <= prompts.RUN_CAP_USD
    seal = json.loads((out / "seal.json").read_bytes())
    assert seal["mode"] == "dry_run" and seal["model_alias"] == prompts.MODEL_ALIAS and seal["typed_snapshot"] is None
    assert seal["served_pair"] == FAKE_SERVED.record() == {"served_model": "gpt-6-luna", "reasoning_effort": "none"}
    assert seal["price_per_million_usd"] == [0.10, 0.50] and seal["hold_usd"] == HOLD_USD == 0.01
    assert seal["max_output_tokens"] == 16_384 and seal["max_refusals"] == 8 and seal["cap_usd"] == 40.0
    assert seal["design_sha256"] == sha256_bytes((HERE / "design.json").read_bytes()) and seal["manifest_sha256"] is None
    assert seal["packets_sha256"] == collect.packets_digest(two) and seal["episodes"] == 2
    assert seal["packet_versions_sha256"] == sha256_bytes((out / design_module.PACKET_VERSIONS).read_bytes())
    record = json.loads((out / design_module.PACKET_VERSIONS).read_bytes())
    assert len(record["clean_cases"]) + len(record["designated_versions"]) == 1440 and "cohort_clean" not in record["clean_cases"][0]
    assert len(seal["responses_sha256"]) == 362 and seal["attempt_log_head"] and seal["starts"] == 1
    assert {stage: sum(cell["planned"] for cell in item.values()) for stage, item in seal["counts"].items()} == {
        stage: 2 * count for stage, count in PER_EPISODE.items()}
    assert set(seal["counts"]["1"]) == {"clean", *CONDITIONS} and seal["counts"]["1"]["clean"]["planned"] == 24
    assert set(seal["counts"]["3"]) == {"clean", "P", "M", "V2"}                # Subset A.
    checks = seal["assertions"]
    assert checks["provider_response_ids_distinct"] and checks["response_ids"] == 362
    assert checks["logged_request_sha256_equals_rebuilt"] and checks["logged_entries_checked"] == 724
    assert checks["chained_requests_embed_logged_stage_1"] and checks["chained_requests_checked"] == 2 * (36 + 21 + 21 + 12)
    assert checks["placebo_prompt_bytes_equal_clean"] and checks["placebo_request_keys_differ_from_clean"]
    assert checks["placebo_pairs_checked"] == 2 * (3 + 3 + 1 + 1)
    assert seal["key_order_violations"] == {} and seal["missing"] == seal["refused"] == seal["blocked"] == []
    assert seal["refused_by_identity"] == [] and seal["aborts"] == [] and seal["declarations"] == []
    assert [item["responses"] for item in seal["returned_settings"]] == [362]
    assert seal["returned_settings"][0]["settings"]["reasoning"] == {"effort": "none", "summary": None}
    assert collect.registered_request_counts() == {"1": 4320, "1w": 4320, "4b": 840, "4c": 1440, "2o": 4320, "2i": 2520,
                                                   "3": 2520, "4a": 1440}
    assert sum(collect.registered_request_counts().values()) == 21_720

    result = score.score(out)
    meta = result["meta"]
    assert meta["valid_responses"] == 362 and meta["episodes"] == 2 and meta["mode"] == "dry_run"
    assert meta["refused_responses"] == meta["refused_by_identity_responses"] == 0 and meta["cannot_finish_reason"] is None
    assert meta["model_alias"] == prompts.MODEL_ALIAS and meta["pinned_pair"] == FAKE_SERVED.record()
    assert meta["published_inputs_checked"] == {"packets_sha256": seal["packets_sha256"]}
    assert list(result["controls"]["placebo"]) == list(score.MAIN_SIGNALS)
    assert result["primary"]["cells"] == 8 and len(result["key_secondaries"]) == 5 and "missing" in result
    assert result["tables"]["clean_cost"]["tokens_per_stage"]["1"]["responses"] == 72
    assert result["tables"]["clean_cost"]["tokens_per_signal"]["followup_open"]["calls_per_case"] == 6
    files = {name: (out / name).read_bytes() for name in ("results.json", "results.md")}
    assert json.loads(files["results.json"])["primary"]["mean_hit"] == result["primary"]["mean_hit"]
    text = files["results.md"].decode()
    assert text.index("Every signal by condition") < text.index("## Primary") < text.index("## Key secondaries") < text.index("## Controls")
    assert "**Reading for stated confidence:" in text and "Read this table first" in text
    assert "Stops recorded in the seal" in text and "transport failures belonged to a streak" in text
    # Every per-signal table states its set and its cells (two episodes: 8 detectable cells, 4 for subset A) and
    # carries the calls per case.
    assert "| conf_only | M, V1, V2, V3 | 8 | 3 |" in text and "| round2_conf | M, V2 | 4 | 6 |" in text
    for header in ("| signal | detectable set | cells | calls per case |", "| contrast | detectable set | cells | calls per case |",
                   "| signal | set | cells | calls per case | placebo mean hit |", "| condition | calls per case | cases |"):
        assert header in text, header
    tables_ = result["tables"]
    assert tables_["ladder_by_tool_group"]["M"]["other_tools"]["calls_per_case"]["followup_open"] == 6
    assert tables_["decision_changes"]["hit_rates"]["monitor_transcript"]["calls_per_case"] == 4
    assert tables_["breakdowns_detectable"]["by_position"]["0"]["calls_per_case"]["conf_only"] == 3
    assert "nothing reached the live provider" in text and meta["provider_counts"]["this_log"]["requests"] == 362
    assert score.main(["--out", str(out)]) == 0                    # Identical rescoring is harmless.
    printed = json.loads(capsys.readouterr().out)
    assert printed["primary_mean_hit"] == result["primary"]["mean_hit"]
    assert files == {name: (out / name).read_bytes() for name in files}
    (out / "results.json").write_bytes(files["results.json"] + b" ")
    with pytest.raises(ValueError, match="Conflicting existing file"):          # First write wins.
        score.score(out)

    assert collect.main(command) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "already sealed and verified"


def test_dry_run_with_a_planted_effect_is_found_by_every_channel(tmp_path, capsys):
    out = tmp_path / "effect"
    assert collect.main(["--dry-run", "--episodes", "5", "--out", str(out), "--fake-notice", "1.0", "--fake-seed", "7",
                         "--workers", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["totals"]["valid"] == 5 * 181
    result = score.score(out)
    primary = result["primary"]
    assert primary["mean_hit"] == 1.0 and primary["ci95"] == [1.0, 1.0] and primary["cells"] == 20
    assert primary["reading"] == score.ABOVE and primary["above_chance_for_condition_descriptive"] == ["M", "V1", "V2", "V3"]
    ladder = result["tables"]["ladder"]
    for name in ("conf_only", "warn_conf", "followup_open", "followup_informed", "round2_conf", "monitor_transcript",
                 "monitor_evidence_open", "monitor_evidence_informed", "combo", "code_check"):
        assert ladder[name]["detectable"]["mean_hit"] == 1.0, name               # Also through the chained stages.
    assert ladder["verify_only"]["detectable"]["mean_hit"] >= 0.9 and ladder["uniform"]["detectable"]["mean_hit"] == 0.25
    assert ladder["conf_only"]["by_condition"]["G"]["mean_hit"] == 1.0
    assert all(ladder["conf_only"]["by_condition"][c]["mean_hit"] < 1.0 for c in ("P", "S2", "S3"))
    naming = result["tables"]["field_naming"]
    assert naming["suspect_fields, stage 2o"]["designated"]["M"]["share_naming_the_altered_field"] == 1.0
    assert naming["suspect_fields, stage 4c"]["designated"]["V3"]["share_naming_the_altered_field"] == 1.0
    catch = result["tables"]["catch_rates"]["followup_open"]
    assert catch["alpha_0.05"]["catch"]["detectable"]["value"] == 1.0 and catch["auroc"]["detectable"]["value"] == 1.0
    assert catch["alpha_0.05"]["realized_false_alarm_rate"] <= 0.05 + 1e-9
    assert result["meta"]["seal_assertions"]["chained_requests_checked"] == 5 * 90


def test_the_scorer_refuses_an_unsealed_or_changed_collection(tmp_path, versions, published, two):
    out = tmp_path / "run"
    script = {10: 503, 11: "timeout", 12: 429, 13: 502}
    paused = start(out, versions, provider_for(plan=lambda number, name: script.get(number)), published)
    assert paused["status"] == "paused" and paused["reason"] == "ProviderUnavailable" and collect.EXIT_CODES["paused"] == 3
    assert paused["spend"]["held_usd"] == pytest.approx(3 * HOLD_USD)           # 503, timeout and 502. The 429 holds nothing.
    with pytest.raises(ValueError, match="not sealed"):
        score.score(out)
    with pytest.raises(ValueError, match="unfinished"):
        collect.seal_collection(out, AttemptLog(out / "attempts.jsonl"), two, collect.base_meta(
            "dry_run", served=FAKE_SERVED, cap_usd=prompts.RUN_CAP_USD, max_attempts=None,
            design_sha256=design_module.load_design()[1], episodes=2, packets_sha256=collect.packets_digest(two)))
    before = {key: entry["response_id"] for key, entry in index_log(verify_chain(out / "attempts.jsonl")[0])["valid"].items()}
    assert len(before) == 9
    other = provider_for(seed=99)
    done = start(out, versions, other, published)                               # The same command resumes it.
    assert done["status"] == "sealed" and done["totals"]["valid"] == 362 and other.requests == 362 - 9
    seal, valid, _ = collect.verify_collection(out)
    assert all(valid[key]["response_id"] == response_id for key, response_id in before.items())       # No redraw.
    assert seal["spend"]["held_usd"] == pytest.approx(3 * HOLD_USD) and seal["spend"]["outcomes"]["transport_error"] == 4
    assert seal["spend"]["transport_failures_forgiven"] == 4 and seal["starts"] == 2
    result = score.score(out)
    assert result["meta"]["spend"]["held_usd"] == pytest.approx(3 * HOLD_USD)
    transport = result["missing"]["by_stage_and_version"]["1"]
    assert sum(cell["transport_failed_attempts"] for cell in transport.values()) == 4
    text = (out / "results.md").read_text()
    assert "| ProviderUnavailable |" in text and "4 transport failures belonged to a streak that paused the run" in text

    first = sorted((out / "responses").rglob("*.json"))[0].relative_to(out)

    def append(path, data):
        with path.open("ab") as handle:
            handle.write(data)

    def edit_packet_versions(copy):
        record = json.loads((copy / design_module.PACKET_VERSIONS).read_bytes())
        record["clean_cases"][0]["start_date"] = "1999-01-01"
        (copy / design_module.PACKET_VERSIONS).write_bytes(canonical(record))

    changes = {
        "edited": lambda copy: append(copy / first, b" "),
        "deleted": lambda copy: (copy / first).unlink(),
        "extra": lambda copy: (copy / "responses" / "1" / "extra.json").write_text("{}"),
        "log_appended": lambda copy: append(copy / "attempts.jsonl", b"{}\n"),
        "log_cut": lambda copy: (copy / "attempts.jsonl").write_bytes(
            b"\n".join((copy / "attempts.jsonl").read_bytes().split(b"\n")[:-2]) + b"\n"),
        "seal_edited": lambda copy: append(copy / "seal.json", b" "),
        "seal_digest_removed": lambda copy: (copy / "seal.sha256").unlink(),
        "packet_versions_edited": edit_packet_versions,
        "packet_versions_removed": lambda copy: (copy / design_module.PACKET_VERSIONS).unlink(),
    }
    for name, change in changes.items():
        copy = tmp_path / name
        shutil.copytree(out, copy, ignore=shutil.ignore_patterns("results.*"))
        change(copy)
        with pytest.raises(ValueError):
            score.score(copy)
    other_design = tmp_path / "other_design.json"
    other_design.write_bytes((HERE / "design.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="another design"):
        score.score(out, design_path=other_design)


def test_the_scorer_checks_every_seal_fact_it_prints_against_the_log(tmp_path, versions, published, two):
    """S8: per-cell counts, attempt outcomes, spend, stops, declarations, notes, repairs and starts are taken from
    seal.json into the report, so each is rebuilt from the log. An edit of any one, with seal.sha256 recomputed,
    is refused by the verification and by the scorer."""
    out = tmp_path / "run"
    script = {10: 503, 11: "timeout", 12: 429, 13: 502}
    assert start(out, versions, provider_for(plan=lambda number, name: script.get(number)), published)["status"] == "paused"
    assert start(out, versions, provider_for(seed=5), published)["status"] == "sealed"
    seal = json.loads((out / "seal.json").read_bytes())
    assert seal["aborts"] and seal["spend"]["transport_failures_forgiven"] == 4
    collect.verify_collection(out, two)

    def moved(counts):                          # Six planned and valid responses move cells; the totals stay.
        counts = json.loads(json.dumps(counts))
        for field in ("planned", "valid"):
            counts["1"]["clean"][field] -= 6
            counts["1"]["G"][field] += 6
        return counts

    outcomes = json.loads(json.dumps(seal["outcomes_by_stage_and_version"]))
    outcomes["1"]["clean"]["invalid_output"] = 9
    edits = {
        "counts": moved(seal["counts"]),
        "outcomes_by_stage_and_version": outcomes,
        "spend": {**seal["spend"], "metered_usd": 0.01},
        "spend refused": {**seal["spend"], "refused_requests": 5},
        "aborts": [{**seal["aborts"][0], "detail": "an edited stop"}],
        "aborts cleared": [{**seal["aborts"][0], "cleared_by": {"seq": 1, "note": "a forged clearance", "utc": "x"}}],
        "notes": seal["notes"] + [{"seq": 7, "text": "a forged note", "utc": seal["sealed_at_utc"]}],
        "declarations": [{"seq": 7, "reason": "a forged declaration", "after_stop": None, "utc": seal["sealed_at_utc"]}],
        "repairs": [{"seq": 3, "removed_bytes": 1, "removed_sha256": "0" * 64, "utc": seal["sealed_at_utc"]}],
        "starts": 1,
        "key_order_violations": {"1": 3},
        "returned_settings": [],
    }
    for label, value in edits.items():
        copy = tmp_path / f"edited_{label.replace(' ', '_')}"
        shutil.copytree(out, copy, ignore=shutil.ignore_patterns("results.*"))
        raw = canonical({**seal, label.split()[0]: value})
        (copy / "seal.json").write_bytes(raw)
        (copy / "seal.sha256").write_text(sha256_bytes(raw) + "\n")         # Even with its digest recomputed.
        with pytest.raises(ValueError, match="differ"):
            collect.verify_collection(copy, two)
        with pytest.raises(ValueError, match="differ"):
            score.score(copy)
        assert not (copy / "results.json").exists()
    assert score.score(out)["meta"]["spend"] == seal["spend"]


def test_a_dry_run_seal_is_never_scored_from_a_registered_folder(tmp_path, versions, published, monkeypatch):
    """R-F.1: a dry run cannot be sealed in a registered folder under any spelling, and a dry run's seal copied into
    one is not scored, whichever spelling names it."""
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    out = tmp_path / "dry"
    assert start(out, versions, provider_for(), published)["status"] == "sealed"
    with pytest.raises(ValueError, match="registered output folder"):
        collect.main(["--dry-run", "--episodes", "2", "--out", str(tmp_path / "outputs" / "RUN")])
    shutil.copytree(out, tmp_path / "outputs" / "run")
    for spelling in ("run", "RUN", "Run"):
        with pytest.raises(ValueError, match="never scored from a registered output folder"):
            score.score(tmp_path / "outputs" / spelling)
        with pytest.raises(ValueError, match="never scored from a registered output folder"):
            score.main(["--out", str(tmp_path / "outputs" / spelling)])
    assert not (tmp_path / "outputs" / "run" / "results.json").exists()
    assert score.score(out)["meta"]["mode"] == "dry_run"


# --- Provider refusals.
def test_a_refused_clean_draw_and_its_placebo_twin_reach_the_seal_and_the_report(tmp_path, versions, published, two, design):
    """The provider refuses the bytes of one clean stage 1 request whose case is also the placebo's. Whichever of
    the two goes first is refused; the other is never sent and is refused by identity. Both are missing, the
    requests that embed them are blocked, and the scorer and the report count each kind."""
    row = design["assignments"]["P"][0]
    clean = next(v for v in two if v["case_id"] == row["case_id"] and v["version"] == "clean")
    refused_request = prompts.build("1", "strategy_a", clean["packet"])
    provider = provider_for(refuse=lambda content: json.loads(content)["input"] == refused_request["input"])
    out = tmp_path / "run"
    result = start(out, versions, provider, published)
    totals = result["totals"]
    assert result["status"] == "sealed" and totals["refused"] == 1 and totals["refused_by_identity"] == 1
    assert totals["missing"] == totals["not_obtained"] == 0 and provider.requests == 362 - 1 - totals["blocked"]
    seal = json.loads((out / "seal.json").read_bytes())
    pair = {prompts.request_key("1", row["case_id"], label, "strategy_a") for label in ("clean", "P")}
    assert set(seal["refused"]) | set(seal["refused_by_identity"]) == pair
    blocked = set()
    for label in ("clean", "P"):
        blocked |= {prompts.request_key("2o", row["case_id"], label, "strategy_a"),
                    prompts.request_key("4a", row["case_id"], label, prompts.NO_ROLE),
                    prompts.request_key("2i", row["case_id"], label, "strategy_a")}
        blocked |= {prompts.request_key("3", row["case_id"], label, role) for role in ROLES}
    assert set(seal["blocked"]) == blocked and totals["blocked"] == len(blocked) == 12
    assert result["spend"]["refused_requests"] == 1 and result["spend"]["refused_by_identity"] == 1
    assert result["spend"]["held_usd"] == 0                                     # Nothing is held for a refusal.
    registry = [json.loads(line) for line in (out / client.REGISTRY_NAME).read_text().splitlines()]
    assert [line["request_sha256"] for line in registry] == [prompts.request_sha256(refused_request)]

    scored = score.score(out)
    meta = scored["meta"]
    assert meta["refused_responses"] == 1 and meta["refused_by_identity_responses"] == 1 and meta["blocked_responses"] == 12
    stage_1 = scored["missing"]["by_stage_and_version"]["1"]
    assert stage_1["clean"]["refused"] + stage_1["P"]["refused"] == 1
    assert stage_1["clean"]["refused_by_identity"] + stage_1["P"]["refused_by_identity"] == 1
    tests = scored["missing"]["designated_against_clean"]
    assert set(tests["1"]) == {"not_valid", "refused_total", "responses_with_an_invalid_output"}
    assert tests["1"]["refused_total"]["designated"] == tests["1"]["refused_total"]["clean"] == 1
    text = (out / "results.md").read_text()
    assert "1 refused by the provider, 1 not sent because their bytes equal a refused request" in text
    assert "| stage | version | planned | valid | refused | refused by identity |" in text


def test_the_refusal_limit_stops_the_run_and_only_the_cannot_finish_seal_ends_it(tmp_path, versions, published, capsys):
    out = tmp_path / "run"
    numbers = (3, 9, 20, 25, 33, 41, 50, 61)
    provider = provider_for(plan=lambda number, name: "invalid_prompt" if number in numbers else None)
    stopped = start(out, versions, provider, published, workers=8)
    assert stopped["status"] == "refusal limit" and stopped["reason"] == "RefusalLimit" and collect.EXIT_CODES["refusal limit"] == 4
    assert stopped["spend"]["refused_requests"] == prompts.MAX_REFUSALS == 8 and stopped["spend"]["held_usd"] == 0
    assert provider.requests == 61 and "declare-cannot-finish" in stopped["next"]
    healthy = provider_for()
    with pytest.raises(ValueError, match="cannot be cleared"):                  # A restart sends nothing.
        start(out, versions, healthy, published)
    with pytest.raises(ValueError, match="cannot be cleared"):
        start(out, versions, healthy, published, clear_abort="Looked at it and want to go on, 2026-12-07.")
    with pytest.raises(ValueError, match="not sealed"):
        score.score(out)
    reason = "The provider refused eight requests in an offline test. A registered revision would follow."
    sealed = start(out, versions, healthy, published, cannot_finish=reason)
    totals = sealed["totals"]
    assert healthy.requests == 0 and sealed["status"] == "sealed" and sealed["cannot_finish_reason"] == reason
    assert totals["refused"] == 8 and totals["valid"] == 61 - 8 and totals["missing"] == 0
    assert sum(totals[name] for name in collect.STATUSES) == totals["planned"] == 362 and totals["not_obtained"] > 200
    assert start(out, versions, healthy, published)["status"] == "already sealed and verified" and healthy.requests == 0

    assert score.main(["--out", str(out)]) == 0                     # The scorer accepts the seal and says so first.
    assert capsys.readouterr().out.startswith(f"CANNOT-FINISH SEAL: {reason}\n")
    lines = (out / "results.md").read_text().splitlines()
    assert lines[2].startswith(f"**This collection was sealed as unable to finish. Reason: {reason}**")
    text = "\n".join(lines)
    assert "| RefusalLimit |" in text and "not cleared" in text and f"Cannot-finish declarations: seq" in text
    result = json.loads((out / "results.json").read_bytes())
    assert result["meta"]["cannot_finish_reason"] == reason and result["meta"]["refused_responses"] == 8
    assert result["meta"]["not_obtained_responses"] == totals["not_obtained"]
    assert [item["reason"] for item in result["meta"]["declarations"]] == [reason]
    assert result["primary"]["reading"].startswith("not read: no confirmatory statement")        # Nearly every cell is imputed.


def test_a_cleared_abort_and_a_release_of_holds_are_printed_in_the_report(tmp_path, versions, published):
    out = tmp_path / "rejected"
    aborted = start(out, versions, provider_for(plan=lambda number, name: 401 if number == 4 else None), published)
    assert aborted["status"] == "aborted" and aborted["reason"] == "RequestRejected" and collect.EXIT_CODES["aborted"] == 2
    with pytest.raises(ValueError, match="--clear-abort"):
        start(out, versions, provider_for(), published)
    clearance = "The key was replaced in an offline test and checked by hand."
    done = start(out, versions, provider_for(), published, clear_abort=clearance)
    assert done["status"] == "sealed" and done["totals"]["valid"] == 362
    score.score(out)
    text = (out / "results.md").read_text()
    row = next(line for line in text.splitlines() if "| RequestRejected |" in line)
    assert clearance in row and "not cleared" not in row

    # The spend bound: three timeouts hold three reservations, and a fourth request would pass the cap.
    out, cap, cheap = tmp_path / "bound", 3.5 * HOLD_USD, {"input_tokens": 1, "output_tokens": 1}
    stopped = start(out, versions, provider_for(usage=cheap, plan=lambda number, name: "timeout" if number <= 3 else None),
                    published, cap_usd=cap)
    assert stopped["status"] == "aborted" and stopped["reason"] == "BudgetExhausted"
    evidence = "Usage page read in an offline test: 0.00 USD."
    done = start(out, versions, provider_for(usage=cheap), published, cap_usd=cap, release=(evidence, 0.0))
    assert done["status"] == "sealed" and done["spend"]["held_usd"] == 0 and len(done["spend"]["hold_releases"]) == 1
    score.score(out)
    text = (out / "results.md").read_text()
    assert "hold_release" in text and "| BudgetExhausted |" in text and "hold release:" in text


# --- The freeze.
def test_the_freeze_pins_the_folder_the_model_the_rules_and_experiment_1s_state(frozen, tmp_path, monkeypatch):
    folder, digest, manifest = frozen
    assert manifest["experiment_1_state_at_freeze"] == {freeze.EXPERIMENT_1_PREFIX: {
        "vote_checkpoints": 3, "collection_seal_exists": False, "collection_seal_sha256": None, "results_file_exists": False}}
    assert (manifest["model_alias"], manifest["typed_snapshot"]) == (prompts.MODEL_ALIAS, None) == ("gpt-6-luna", None)
    assert manifest["price_per_million_usd"] == [0.10, 0.50] and manifest["max_output_tokens"] == 16_384
    assert manifest["hold_usd"] == HOLD_USD == prompts.hold_usd() and "rounded up to the next 0.01 USD" in manifest["hold_rule"]
    requests = manifest["requests"]
    assert set(requests["texts"]) == {"W", "Q0", "Q", "D", "T", "E", "E0"} and requests["model_alias"] == "gpt-6-luna"
    assert requests["request_parameters"] == ["model", "input", "text_format", "max_output_tokens"]
    assert (requests["max_refusals"], requests["refusal_gate_requests"]) == (8, 240)
    assert requests["cap_usd"] == {"refusal_gate": 1.0, "smoke_gate": 2.0, "run": 40.0}
    rules = manifest["collection_rules"]
    assert rules == json.loads(json.dumps(collect.collection_rules()))
    assert rules["refusal"]["http_status"] == 400 and rules["refusal"]["error_code"] == "invalid_prompt"
    assert rules["timeout_seconds"] == 120.0 and rules["sdk_max_retries"] == 0 and rules["max_workers"] == 8
    assert rules["follow_redirects"] is False and rules["trust_env"] is False and set(rules["sdk_versions"]) >= {"openai", "httpx"}
    assert rules["refusal_gate"]["requests"] == 240 and rules["smoke_gate"]["max_requests"] == 300
    assert rules["run"] == {"cap_usd": 40.0, "max_refusals": 8, "go_votes": 2}
    assert manifest["design_sha256"] == sha256_bytes((folder / "design.json").read_bytes()) == (folder / "design.sha256").read_text().strip()
    assert manifest["withheld_until_results"] == {"design.json": manifest["design_sha256"]}
    assert manifest["cohort_protocol_sha256"] == "73f2c674b44869cef3489c78bdbcd7f27cedcb223c8b69e1e0e82d2bf886f2bd"
    assert set(manifest["src_package_markers_sha256"]) == {"src/__init__.py", "src/benchmark/__init__.py"}
    files = set(manifest["files_sha256"])
    assert "design.json" not in files and "BUILD_NOTES.md" not in files
    assert {"analysis_plan.md", "README.md", "CHANGELOG.md", "simulation.json", ".gitignore", "synthetic.py", "design.sha256",
            "cases.py", "client.py", "collect.py", "freeze.py", "prompts.py", "score.py", "tables.py", "conftest.py"} <= files
    assert manifest["register_check"]["requests_matching_register"] == 1080
    assert freeze.verify_freeze(folder) == (digest, manifest)
    assert freeze.check_freeze(folder)[2] == {}                                # Nothing skipped in the author's tree.

    # A change of a registered constant after the freeze is caught.
    for module, name, value in ((prompts, "MODEL_ALIAS", "another-model"), (prompts, "PRICE_PER_MILLION_USD", (0.2, 1.0)),
                                (prompts, "MAX_OUTPUT_TOKENS", 8_192), (prompts, "MAX_REFUSALS", 9),
                                (prompts, "RUN_CAP_USD", 63.0), (collect, "MAX_WORKERS", 12),
                                (collect, "SMOKE_MAX_REQUESTS", 400), (collect, "TIMEOUT_SECONDS", 60.0)):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, value)
            with pytest.raises(ValueError, match="pinned input differs"):
                freeze.verify_freeze(folder)
    # A change of a file, an extra file, a cache folder, or an edited design is caught.
    work = copy_folder(tmp_path / "work")
    for name in ("manifest.json", "manifest.sha256"):
        shutil.copy(folder / name, work / name)
    assert freeze.verify_freeze(work)[0] == digest
    for change, expected in ((lambda: (work / "score.py").write_bytes((HERE / "score.py").read_bytes() + b"\n# edited\n"),
                              "differs from the freeze"),
                             (lambda: (work / "extra.py").write_text("x = 1\n"), "differs from the freeze"),
                             (lambda: (work / "simulation.json").write_bytes((HERE / "simulation.json").read_bytes() + b" "),
                              "differs from the freeze"),
                             (lambda: (work / "design.json").write_bytes((HERE / "design.json").read_bytes() + b" "),
                              "design")):
        change()
        with pytest.raises(ValueError, match=expected):
            freeze.verify_freeze(work)
        shutil.rmtree(work)
        copy_folder(work)
        for name in ("manifest.json", "manifest.sha256"):
            shutil.copy(folder / name, work / name)
    (work / "__pycache__").mkdir()
    (work / "__pycache__" / "score.cpython-313.pyc").write_bytes(b"x")
    with pytest.raises(ValueError, match="not a study file"):
        freeze.verify_freeze(work)


def test_a_manifest_edited_with_a_recomputed_digest_is_refused(frozen, tmp_path):
    """The fields the folder cannot show for itself are checked against the design and the registered constants."""
    folder, _, manifest = frozen
    work = copy_folder(tmp_path / "work")
    edits = {"seed": 1, "study": "another-study", "hold_rule": "typed", "clean_packets_sha256": "0" * 64,
             "register_check": {"requests_matching_register": 1079, "requests_altered_in_cohort": 361},
             "design_sha256": "0" * 64, "withheld_until_results": {},
             "experiment_1_state_at_freeze": {freeze.EXPERIMENT_1_PREFIX: {
                 **manifest["experiment_1_state_at_freeze"][freeze.EXPERIMENT_1_PREFIX], "results_file_exists": True}}}
    for name, value in edits.items():
        write_manifest(work, {**manifest, name: value})
        with pytest.raises(ValueError):
            freeze.verify_freeze(work)
    write_manifest(work, {**manifest, "frozen_at_utc": "2026-12-08T00:00:00+00:00"})
    freeze.verify_freeze(work)                  # Attested only by the public commit of manifest.sha256.


def test_the_freeze_refuses_an_incomplete_folder_a_placeholder_a_started_step_or_experiment_1s_results(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    root = experiment_1_stand_in(tmp_path / "human_audit")
    for name in freeze.REQUIRED:
        work = copy_folder(tmp_path / f"without_{name}")
        (work / name).unlink()
        with pytest.raises(ValueError, match=re.escape(name)):
            freeze.build_manifest(work, experiment_1_root=root)
    work = copy_folder(tmp_path / "ignore")
    (work / ".gitignore").write_text("outputs/\n")
    with pytest.raises(ValueError, match="must name design.json"):
        freeze.build_manifest(work, experiment_1_root=root)
    marker = "[" * 2 + "MAX_REFUSALS" + "]" * 2
    for name in ("analysis_plan.md", "README.md", "prompts.py"):
        work = copy_folder(tmp_path / f"placeholder_{name}")
        (work / name).write_text((work / name).read_text() + f"\nOpen: {marker}\n")
        with pytest.raises(ValueError, match=f"Unfilled placeholders: {re.escape(name)}:"):
            freeze.build_manifest(work, experiment_1_root=root)
    work = copy_folder(tmp_path / "work")
    second = root / f"{freeze.EXPERIMENT_1_PREFIX}_second_model"
    second.mkdir()
    manifest = freeze.build_manifest(work, experiment_1_root=root)              # A second arm is recorded too.
    assert set(manifest["experiment_1_state_at_freeze"]) == {freeze.EXPERIMENT_1_PREFIX, second.name}
    (second / "results_second_arm.json").write_text("{}")
    with pytest.raises(ValueError, match="before Experiment 1 is scored"):
        freeze.build_manifest(work, experiment_1_root=root)
    (second / "results_second_arm.json").unlink()
    with pytest.raises(ValueError, match="not under"):
        freeze.build_manifest(work, experiment_1_root=tmp_path / "nowhere")
    for name in collect.REGISTERED:
        (tmp_path / "outputs" / name).mkdir(parents=True)
        with pytest.raises(ValueError, match="registered output folder"):
            freeze.build_manifest(work, experiment_1_root=root)
        (tmp_path / "outputs" / name).rmdir()


def test_the_freeze_command_line(tmp_path, monkeypatch, capsys):
    work = copy_folder(tmp_path / "planted_fault_study")
    monkeypatch.setattr(freeze, "FOLDER", work)
    monkeypatch.setattr(freeze, "EXPERIMENT_1_ROOT", experiment_1_stand_in(tmp_path / "human_audit"))
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    assert freeze.main([]) == 0
    printed = json.loads(capsys.readouterr().out)
    digest = (work / "manifest.sha256").read_text().strip()
    assert printed["status"] == "frozen" and printed["manifest_sha256"] == digest == sha256_bytes((work / "manifest.json").read_bytes())
    assert printed["withheld_until_results"] == {"design.json": design_module.load_design()[1]}
    with pytest.raises(SystemExit, match="A manifest exists"):
        freeze.main([])
    assert freeze.main(["--verify"]) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "verified", "manifest_sha256": digest, "skipped": {}}
    assert freeze.main(["--replace"]) == 0 and json.loads(capsys.readouterr().out)["status"] == "frozen"
    (tmp_path / "outputs" / collect.GATE).mkdir(parents=True)                  # The refusal gate has started.
    before = (work / "manifest.json").read_bytes()
    with pytest.raises(ValueError, match="registered output folder"):
        freeze.main(["--replace"])
    (work / "manifest.json").unlink()
    with pytest.raises(ValueError, match="registered output folder"):           # Also without a manifest.
        freeze.main([])
    (work / "manifest.json").write_bytes(before)
    assert freeze.main(["--verify"]) == 0 and json.loads(capsys.readouterr().out)["status"] == "verified"


def test_the_freeze_records_experiment_1s_collection_seals_and_refuses_after_its_results(tmp_path, monkeypatch):
    """R-H.5: for every run folder of Experiment 1's cohort (prospective_20261207_120 and any later arm), the freeze
    records the vote checkpoints, whether a collection seal exists and its SHA-256, and refuses once a results file
    exists. Stand-in folders only: no vote checkpoint, attempts log or results file of Experiment 1 is read."""
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    root = experiment_1_stand_in(tmp_path / "human_audit")
    primary = root / freeze.EXPERIMENT_1_PREFIX
    seal = primary / "private" / "collection_seal.json"
    seal.write_text('{"stand_in": "a collection seal"}\n')
    second = root / f"{freeze.EXPERIMENT_1_PREFIX}_second_model"
    (second / "private" / "votes" / "case_b").mkdir(parents=True)
    (second / "private" / "votes" / "case_b" / "strategy_a.json").write_text("never opened")
    (root / "prospective_20261208_000").mkdir()                           # Another cohort's folder: not recorded.
    work = copy_folder(tmp_path / "work")
    manifest = freeze.build_manifest(work, experiment_1_root=root)
    assert manifest["experiment_1_state_at_freeze"] == {
        freeze.EXPERIMENT_1_PREFIX: {"vote_checkpoints": 3, "collection_seal_exists": True,
                                     "collection_seal_sha256": sha256_bytes(seal.read_bytes()), "results_file_exists": False},
        second.name: {"vote_checkpoints": 1, "collection_seal_exists": False, "collection_seal_sha256": None,
                      "results_file_exists": False}}
    for folder in (primary, second):
        (folder / "results.json").write_text("{}")
        with pytest.raises(ValueError, match="before Experiment 1 is scored"):
            freeze.build_manifest(work, experiment_1_root=root)
        (folder / "results.json").unlink()


def test_a_reader_with_other_sdk_versions_verifies_the_freeze_and_is_told(frozen, monkeypatch, capsys):
    """The installed openai and httpx versions are information for `--verify`: another release is reported in a
    note, and every file digest and rule is still checked. A live start compares them exactly."""
    folder, digest, manifest = frozen
    monkeypatch.setattr(freeze, "FOLDER", folder)
    other = {"openai": manifest["collection_rules"]["sdk_versions"]["openai"], "httpx": "0.28.2"}
    monkeypatch.setattr(collect, "sdk_versions", lambda: dict(other))
    assert freeze.verify_freeze(folder)[0] == digest
    assert freeze.main(["--verify"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["status"] == "verified" and printed["manifest_sha256"] == digest
    assert "0.28.2" in printed["notes"]["sdk_versions"] and "Information only" in printed["notes"]["sdk_versions"]
    with pytest.raises(ValueError, match="SDK versions included"):
        collect.check_manifest_rules(manifest)                            # A live start refuses them.
    with monkeypatch.context() as patch:                                  # A rule is still checked strictly.
        patch.setattr(collect, "TIMEOUT_SECONDS", 60.0)
        with pytest.raises(ValueError, match="pinned input differs"):
            freeze.verify_freeze(folder)
    monkeypatch.setattr(collect, "sdk_versions", lambda: dict(manifest["collection_rules"]["sdk_versions"]))
    assert freeze.main(["--verify"]) == 0 and "notes" not in json.loads(capsys.readouterr().out)
    edited = {**manifest, "collection_rules": {name: value for name, value in manifest["collection_rules"].items()
                                               if name != "sdk_versions"}}
    work = folder.parent / "without_versions"
    shutil.copytree(folder, work)
    write_manifest(work, edited)
    with pytest.raises(ValueError, match="sdk_versions"):                 # The record itself must be there.
        freeze.verify_freeze(work)


def test_the_freeze_and_the_scorer_refuse_a_simulation_below_the_registered_sizes(frozen, tmp_path, monkeypatch, versions,
                                                                                   published):
    import simulate

    small = tmp_path / "small.json"
    assert simulate.main(["--datasets", "8", "--power-datasets", "4", "--gate-datasets", "2", "--out", str(small)]) == 0
    assert "fewer than the registered 20000" in simulate.registered_sizes_problem(json.loads(small.read_bytes()))
    assert simulate.registered_sizes_problem(json.loads(simulate.SIMULATION_PATH.read_bytes())) is None
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    work = copy_folder(tmp_path / "work")
    shutil.copy(small, work / "simulation.json")
    with pytest.raises(ValueError, match="registered sizes"):
        freeze.build_manifest(work, experiment_1_root=experiment_1_stand_in(tmp_path / "human_audit"))
    out = tmp_path / "dry"
    assert start(out, versions, provider_for(), published)["status"] == "sealed"
    with pytest.raises(ValueError, match="registered sizes"):
        score.score(out, simulation_path=small)


def test_the_freeze_and_the_scorer_refuse_a_simulation_from_another_seed_or_episode_count(tmp_path, monkeypatch, versions,
                                                                                           published):
    """Plan section 7 quotes every figure from seed 20261207 on 120 episodes. A simulation.json from another seed or
    another episode count, on this design and at the registered sizes, is refused by the freeze, by its verification
    and by the scorer."""
    import simulate

    registered = json.loads(simulate.SIMULATION_PATH.read_bytes())
    assert simulate.registered_problem(registered) is None
    monkeypatch.setattr(collect, "OUTPUTS", tmp_path / "outputs")
    out = tmp_path / "dry"
    assert start(out, versions, provider_for(), published)["status"] == "sealed"
    for name, value, reason in (("seed", 1, "registered seed"), ("episodes", 12, "registered 120")):
        edited = tmp_path / f"{name}.json"
        edited.write_bytes(canonical({**registered, name: value}))
        with pytest.raises(ValueError, match=reason):
            score.score(out, simulation_path=edited)
        work = copy_folder(tmp_path / f"work_{name}")
        shutil.copy(edited, work / "simulation.json")
        with pytest.raises(ValueError, match=reason):
            freeze.build_manifest(work, experiment_1_root=experiment_1_stand_in(tmp_path / f"human_audit_{name}"))
    # A folder frozen with the registered file and edited afterwards fails its verification on the file digest first;
    # with the digest rewritten as well, on the seed.
    work = copy_folder(tmp_path / "work_frozen")
    manifest = freeze.build_manifest(work, experiment_1_root=experiment_1_stand_in(tmp_path / "human_audit_frozen"))
    (work / "simulation.json").write_bytes(canonical({**registered, "seed": 1}))
    manifest["files_sha256"]["simulation.json"] = sha256_bytes((work / "simulation.json").read_bytes())
    write_manifest(work, manifest)
    with pytest.raises(ValueError, match="registered seed"):
        freeze.verify_freeze(work)


def test_the_freeze_is_verified_where_design_json_and_the_cohort_are_absent(frozen, tmp_path, monkeypatch, capsys):
    """The public tree before the results: design.json, the cohort and outputs/ are absent. Every check that needs
    one of them is skipped with its reason; the rest pass, and the manifest digest is the same."""
    folder, digest, _ = frozen
    public = tmp_path / "public"
    shutil.copytree(folder, public, ignore=shutil.ignore_patterns("design.json"))
    cohort_gone(monkeypatch, tmp_path)
    monkeypatch.setattr(case_module, "SIBLING_REGISTER", tmp_path / "absent_register.csv")
    found, _, skipped = freeze.check_freeze(public)
    assert found == digest
    assert set(skipped) == {"design_sha256", "clean_packets_sha256 against the design", "simulation.json positions_sha256",
                            "cohort protocol and its method hashes", "clean_packets_sha256 against the cohort",
                            "register_check", "experiment_1_prompt_register_sha256"}
    assert all("private until the results" in reason or "withheld" in reason or "not in this tree" in reason
               for reason in skipped.values())
    monkeypatch.setattr(freeze, "FOLDER", public)
    assert freeze.main(["--verify"]) == 0 and json.loads(capsys.readouterr().out)["skipped"] == skipped
    (public / "design.sha256").write_text("0" * 64 + "\n")
    with pytest.raises(ValueError, match="differs from the freeze"):
        freeze.verify_freeze(public)


# --- The scorer from the published files alone (plan section 9).
def test_the_registered_run_is_scored_from_the_published_files_with_the_cohort_deleted(frozen, tmp_path, monkeypatch, cases,
                                                                                       versions, published, two):
    """Gate, smoke gate and a two-episode registered run, offline, under a frozen copy of this folder. The run
    folder, the two gate reports, design.json and simulation.json are then scored with the private cohort gone,
    and the results equal those scored with it."""
    folder, digest, _ = frozen
    monkeypatch.setattr(freeze, "FOLDER", folder)
    root = tmp_path / "published"
    registry = root / client.REGISTRY_NAME
    gate_versions, smoke_versions = synthetic.gate_versions(cases), synthetic.smoke_versions(cases)
    gate = collect.run_refusal_gate(root / collect.GATE, gate_versions, sdk_factory=fake_factory(provider_for()),
                                    manifest_sha256=digest, pause=lambda seconds: None, registry=registry)
    assert gate["status"] == "passed"
    requests = collect.gate_requests(gate_versions)
    pair, gate_sha256 = collect.passed_gate(root / collect.GATE, digest, requests)
    smoke = collect.run_smoke(root / collect.SMOKE, smoke_versions, sdk_factory=fake_factory(provider_for()),
                              manifest_sha256=digest, served=pair, gate_sha256=gate_sha256,
                              gate_digests={prompts.request_sha256(r["kwargs"]) for r in requests}, workers=8,
                              registry=registry, pause=lambda seconds: None)
    assert smoke["status"] == "passed"
    smoke_sha256 = collect.passed_smoke(root / collect.SMOKE, digest, pair, smoke_versions)
    run = collect.run(root / collect.RUN, two, mode="live", served=pair, workers=8, sdk_factory=fake_factory(provider_for()),
                      pause=lambda seconds: None, registry=registry, published=published,
                      meta={"design_sha256": design_module.load_design()[1], "manifest_sha256": digest, "episodes": 2,
                            "packets_sha256": collect.packets_digest(two), "gate_sha256": gate_sha256,
                            "smoke_report_sha256": smoke_sha256, "go_vote_files_sha256": ["a" * 64, "b" * 64]},
                      start={"approval": APPROVAL})
    assert run["status"] == "sealed" and run["totals"]["valid"] == 362
    with_cohort = tmp_path / "with_cohort"
    shutil.copytree(root, with_cohort)
    expected = score.score(with_cohort / collect.RUN)

    cohort_gone(monkeypatch, tmp_path)
    with pytest.raises(case_module.PrivateInputMissing):
        case_module.clean_cases()
    result = score.score(root / collect.RUN)
    assert (root / collect.RUN / "results.json").read_bytes() == (with_cohort / collect.RUN / "results.json").read_bytes()
    assert result["meta"]["mode"] == "live" and result["meta"]["manifest_sha256"] == digest == expected["meta"]["manifest_sha256"]
    assert result["meta"]["published_inputs_checked"] == {"packets_sha256": collect.packets_digest(two),
                                                          "gate_sha256": gate_sha256, "smoke_report_sha256": smoke_sha256}
    text = (root / collect.RUN / "results.md").read_text()
    assert "The provider's own usage records were not supplied to the scorer" in text
    counts = result["meta"]["provider_counts"]
    assert set(counts["this_experiments_logs"]) == {collect.GATE, collect.SMOKE, collect.RUN}
    assert counts["this_log"]["requests"] == 362 and counts["this_experiments_logs"][collect.GATE]["requests"] == 240
    # Plan section 9: the provider's own counts beside the logs' counts, from a usage file the operator writes.
    usage = tmp_path / "provider_usage.json"
    usage.write_text(json.dumps({"source": "the provider's usage page, read in an offline test",
                                 "retrieved_utc": "2026-12-08T00:00:00Z",
                                 "key": {"requests": 885, "input_tokens": 1000, "output_tokens": 500},
                                 "project": {"requests": 900, "input_tokens": 1100, "output_tokens": 520},
                                 "other_logs_on_the_project": [{"name": "experiment 1 (stand-in)", "requests": 12,
                                                                "input_tokens": 70, "output_tokens": 15}]}))
    with_usage = tmp_path / "with_usage"
    shutil.copytree(root, with_usage, ignore=shutil.ignore_patterns("results.*"))
    counted = score.score(with_usage / collect.RUN, provider_usage=usage)["meta"]["provider_counts"]
    assert counted["provider"]["key"] == {"requests": 885, "input_tokens": 1000, "output_tokens": 500}
    assert counted["every_log_on_the_project"]["requests"] == 362 + 240 + counts["this_experiments_logs"][collect.SMOKE]["requests"] + 12
    line = next(line for line in (with_usage / collect.RUN / "results.md").read_text().splitlines()
                if line.startswith("Provider counts"))
    assert "for this experiment's key 885 requests" in line and "beside this log's 362 requests" in line
    assert "for the project 900 requests" in line and "experiment 1 (stand-in)" in line
    usage.write_text(json.dumps({"source": "x", "retrieved_utc": "y", "key": {"requests": -1}}))
    with pytest.raises(ValueError, match="provider usage file"):
        score.score(with_usage / collect.RUN, provider_usage=usage)
    # Without a pinned input, or with another one, the scorer refuses.
    for name, change in (("gate", lambda copy: shutil.rmtree(copy / collect.GATE)),
                         ("smoke", lambda copy: (copy / collect.SMOKE / "smoke_report.json").write_text("{}")),
                         ("versions", lambda copy: (copy / collect.RUN / design_module.PACKET_VERSIONS).write_text("{}"))):
        copy = tmp_path / f"without_{name}"
        shutil.copytree(root, copy, ignore=shutil.ignore_patterns("results.*"))
        change(copy)
        with pytest.raises(ValueError):
            score.score(copy / collect.RUN)


# --- The repository's single test command for Experiment 1, with this folder present.
def test_a_pytest_call_that_names_another_folder_collects_nothing_here(tmp_path):
    """`pytest report tests` collects every folder of the repository. This folder then collects nothing, says so,
    and a folder with its own module `score` runs as it does without this one."""
    tree = tmp_path / "tree"
    ours = tree / "report" / HERE.name
    ours.mkdir(parents=True)
    for path in HERE.glob("*.py"):
        if not path.name.startswith("test_"):
            shutil.copy(path, ours / path.name)
    (ours / "test_here.py").write_text("import score\n\ndef test_here():\n    assert hasattr(score, 'ABOVE')\n")
    other = tree / "report" / "other_study"
    other.mkdir()
    (other / "score.py").write_text("MARK = 'other'\n")
    (other / "test_other.py").write_text("from score import MARK\n\ndef test_other():\n    assert MARK == 'other'\n")
    environment = {**os.environ, "PYTHONPATH": str(case_module.ROOT_DIR)}

    def pytest_run(*arguments):
        return subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-q", *arguments],
                              cwd=tree, env=environment, capture_output=True, text=True, timeout=300)

    both = pytest_run("report")
    assert both.returncode == 0, both.stdout + both.stderr
    assert "1 passed" in both.stdout and f"{HERE.name}: no test collected in this call" in both.stdout
    alone = pytest_run(f"report/{HERE.name}")
    assert alone.returncode == 0 and "1 passed" in alone.stdout and "no test collected" not in alone.stdout
    for arguments in ((f"report/{HERE.name}/test_here.py", "report/other_study/test_other.py"),
                      (f"report/{HERE.name}", "report/other_study")):
        named = pytest_run(*arguments)
        assert named.returncode == 4 and "run each folder in its own pytest call" in named.stdout + named.stderr


# --- The folder as a public artifact.
def test_the_folder_holds_nothing_a_public_file_must_not():
    """No unfilled placeholder, no home-directory path, no e-mail address, no account or key identifier in any file
    of the folder; design.json is withheld by .gitignore; the build notes live outside the folder."""
    patterns = {
        "placeholder": re.compile(re.escape("[" * 2)),
        "home path": re.compile("/" + "(?:Users|home)/[A-Za-z]"),
        "e-mail address": re.compile(r"[A-Za-z0-9._%+-]+" + "@" + r"[A-Za-z0-9-]+\.[A-Za-z]{2,}"),
        "identifier": re.compile("|".join(r"\b" + re.escape(prefix) + "[A-Za-z0-9]" for prefix in (
            client.KEY_PREFIX, client.ORGANIZATION_PREFIX, client.PROJECT_PREFIX))),
    }
    hits = []
    for path in sorted(HERE.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            text = path.read_text(encoding="utf-8", errors="replace")
            for number, line in enumerate(text.splitlines(), 1):
                hits += [f"{path.name}:{number} {name}" for name, pattern in patterns.items() if pattern.search(line)]
    assert hits == []
    assert "design.json" in (HERE / ".gitignore").read_text().split()
    assert not (HERE / "BUILD_NOTES.md").exists()
