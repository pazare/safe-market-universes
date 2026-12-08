"""Freeze this folder before its first model request: write manifest.json and manifest.sha256.

The manifest holds the SHA-256 of every file of the folder (design.json apart, see below), the design
digest, the registered texts, templates, schemas and request parameters (`prompts.manifest_entry`), the
model alias, the price pair, the output limit and the hold derived from them, the collection rules
(`collect.collection_rules`: caps, refusal limits, gate sizes, the SDK and httpx versions and more),
the cohort's protocol digest, the digests of the `src` method files the cohort protocol froze and of the
two package marker files, the digest of Experiment 1's prompt register, and the state at this moment of
every run folder of Experiment 1's cohort. The three gates of collect.py start only if `verify_freeze`
passes, and the go votes must name the manifest digest.

design.json stays private until the results. It is pinned by `design_sha256` only, is left out of the
file list, and the folder's .gitignore names it. analysis_plan.md, README.md, CHANGELOG.md and
simulation.json must be in the folder, and no file may hold an unfilled placeholder (two opening square
brackets). The freeze is refused once any registered output folder (gate, smoke or run) exists, with or
without an earlier manifest.

`--verify` checks the freeze and writes nothing. It also runs where design.json, the private cohort and
outputs/ are absent: each check that needs one of them is reported as skipped, with the reason. The
installed openai and httpx versions are recorded at the freeze as information: `--verify` prints a
note where a reader's versions differ and keeps every file digest and every rule check strict. A live
start compares them exactly (`collect.check_manifest_rules`).

simulation.json must come from the registered seed and the 120 registered episodes and hold every
registered cell at the registered sizes (`simulate.registered_problem`).

Of Experiment 1's run folders this file reads file names, a count and the bytes of a collection seal
for its hash. It never opens a vote checkpoint, an attempts log or a results file.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.dont_write_bytecode = True      # Never leave a __pycache__ in a study folder.

import cases as case_module
import client
import collect
import design as design_module
import prompts
from cases import HERE, PrivateInputMissing, canonical, sha256_bytes
from src.benchmark import prospective as study
from src.config import ROOT_DIR

FOLDER = HERE
MANIFEST = "manifest.json"
SELF = {MANIFEST, "manifest.sha256"}
WITHHELD = "design.json"                       # Pinned by design_sha256 only; private until the results.
REQUIRED = ("analysis_plan.md", "README.md", "CHANGELOG.md", "simulation.json", ".gitignore")
PLACEHOLDER = "[" * 2                          # The opening of an unfilled placeholder in the plan's drafts.
PACKAGE_MARKERS = ("src/__init__.py", "src/benchmark/__init__.py")
EXPERIMENT_1_ROOT = ROOT_DIR / "outputs/human_audit"
EXPERIMENT_1_PREFIX = case_module.COHORT.name  # Every run folder of the cohort: the primary arm and any later arm.
HOLD_RULE = (f"max_output_tokens x output price + {prompts.HOLD_INPUT_TOKENS} input tokens x input price, "
             "rounded up to the next 0.01 USD")


def folder_files(folder: Path) -> dict:
    """Relative path -> sha256 for every file below the folder except design.json and the manifest itself.
    A cache directory is refused."""
    files = {}
    for path in sorted(Path(folder).rglob("*")):
        relative = path.relative_to(folder).as_posix()
        if relative == ".DS_Store" or relative in SELF or relative == WITHHELD:
            continue
        if "__pycache__" in path.parts or ".pytest_cache" in path.parts:
            raise ValueError(f"Remove {relative} before freezing or running: it is not a study file")
        if path.is_file():
            files[relative] = sha256_bytes(path.read_bytes())
    return files


def placeholders(folder: Path) -> list[str]:
    """Every `file:line` of the folder that holds an unfilled placeholder."""
    found = []
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.name not in SELF and path.name != ".DS_Store":
            for number, line in enumerate(path.read_bytes().split(b"\n"), 1):
                if PLACEHOLDER.encode() in line:
                    found.append(f"{path.relative_to(folder).as_posix()}:{number}")
    return found


def check_folder(folder: Path, files: dict) -> None:
    """The author's three files and simulation.json are present, .gitignore withholds design.json, and no
    file holds a placeholder."""
    missing = [name for name in REQUIRED if name not in files]
    if missing:
        raise ValueError(f"The folder cannot be frozen without {', '.join(missing)}")
    if WITHHELD not in (Path(folder) / ".gitignore").read_text(encoding="utf-8").split():
        raise ValueError(f".gitignore must name {WITHHELD}, which stays private until the results")
    found = placeholders(folder)
    if found:
        raise ValueError(f"Unfilled placeholders: {', '.join(found[:10])}")


def experiment_1_state(run: Path) -> dict:
    """Four facts about one run folder of Experiment 1. File names, a count and one hash only."""
    run = Path(run)
    votes, seal = run / "private" / "votes", run / "private" / "collection_seal.json"
    return {
        "vote_checkpoints": sum(1 for _ in votes.rglob("*.json")) if votes.exists() else 0,
        "collection_seal_exists": seal.is_file(),
        "collection_seal_sha256": sha256_bytes(seal.read_bytes()) if seal.is_file() else None,
        "results_file_exists": any(path.is_file() for path in run.rglob("results*")) if run.exists() else False,
    }


def experiment_1_runs(root: Path | None = None) -> dict:
    """Run folder name -> its state, for every folder of `root` whose name starts with the cohort's name."""
    root = Path(EXPERIMENT_1_ROOT if root is None else root)
    folders = sorted(path for path in root.iterdir() if path.is_dir() and path.name.startswith(EXPERIMENT_1_PREFIX)) \
        if root.is_dir() else []
    return {path.name: experiment_1_state(path) for path in folders}


def check_no_registered_output() -> None:
    """The freeze is made, and remade, only before the first registered step has started."""
    present = [name for name in collect.REGISTERED if (Path(collect.OUTPUTS) / name).exists()]
    if present:
        raise ValueError(f"A registered output folder exists ({', '.join(present)} under {Path(collect.OUTPUTS).name}/). "
                         "The freeze cannot be made or remade after the first registered step has started.")


def simulation_facts(folder: Path) -> dict:
    data = json.loads((Path(folder) / "simulation.json").read_bytes())
    return {"design_sha256": data.get("design_sha256"), "positions_sha256": data.get("positions_sha256")}


def simulation_problem(folder: Path) -> str | None:
    """Why the folder's simulation.json is not the registered result (seed, episodes, cells and sizes), or None."""
    import simulate

    return simulate.registered_problem(json.loads((Path(folder) / "simulation.json").read_bytes()))


SDK_VERSIONS = "sdk_versions"                  # Inside collection_rules: information for a reader, exact for a live start.


def rules_without_versions(rules: dict) -> dict:
    return {name: value for name, value in rules.items() if name != SDK_VERSIONS}


def environment_notes(manifest: dict) -> dict:
    """What differs in the reader's environment from the author's at the freeze. Information only."""
    recorded = (manifest.get("collection_rules") or {}).get(SDK_VERSIONS)
    installed = json.loads(json.dumps(collect.collection_rules()[SDK_VERSIONS]))
    if recorded == installed:
        return {}
    return {SDK_VERSIONS: f"recorded at the freeze {recorded}, installed here {installed}. Information only: every file "
                          "digest and every rule is checked as before. A live start refuses other versions."}


def build_manifest(folder: Path | None = None, *, experiment_1_root: Path | None = None) -> dict:
    import score

    folder = Path(FOLDER if folder is None else folder)
    experiment_1_root = Path(EXPERIMENT_1_ROOT if experiment_1_root is None else experiment_1_root)
    check_no_registered_output()
    files = folder_files(folder)
    check_folder(folder, files)
    runs = experiment_1_runs(experiment_1_root)
    if EXPERIMENT_1_PREFIX not in runs:
        raise ValueError(f"Experiment 1's run folder {EXPERIMENT_1_PREFIX} is not under {experiment_1_root.name}/")
    if any(state["results_file_exists"] for state in runs.values()):
        raise ValueError("A results file of Experiment 1 exists. This experiment must be frozen before Experiment 1 is scored.")
    protocol = case_module.load_protocol()
    if study._method_hashes() != protocol["method_sha256"]:
        raise ValueError("The src method files differ from the ones the cohort protocol froze")
    design, design_sha256 = design_module.load_design(folder / WITHHELD)
    cases = case_module.clean_cases()
    if canonical(design_module.build_design(cases)) != (folder / WITHHELD).read_bytes():
        raise ValueError("design.json does not rebuild from the cohort and the seed")
    if (folder / "design.sha256").read_text().strip() != design_sha256:
        raise ValueError("design.sha256 does not name design.json")
    if simulation_facts(folder) != {"design_sha256": design_sha256, "positions_sha256": score.positions_sha256(design)}:
        raise ValueError("simulation.json was not computed on this design")
    if simulation_problem(folder):
        raise ValueError(f"simulation.json is not at the registered sizes, seed and episode count: "
                         f"{simulation_problem(folder)}")
    return {
        "study": design_module.STUDY, "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files_sha256": files, "withheld_until_results": {WITHHELD: design_sha256},
        "design_sha256": design_sha256, "seed": design_module.SEED,
        "model_alias": prompts.MODEL_ALIAS, "typed_snapshot": prompts.TYPED_SNAPSHOT,
        "price_per_million_usd": list(prompts.PRICE_PER_MILLION_USD),
        "max_output_tokens": prompts.MAX_OUTPUT_TOKENS, "hold_usd": client.HOLD_USD, "hold_rule": HOLD_RULE,
        "requests": prompts.manifest_entry(), "collection_rules": collect.collection_rules(),
        "cohort_protocol_sha256": case_module.COHORT_PROTOCOL_SHA256,
        "clean_packets_sha256": design["clean_packets_sha256"],
        "src_method_sha256": protocol["method_sha256"],
        "src_package_markers_sha256": {name: sha256_bytes((ROOT_DIR / name).read_bytes()) for name in PACKAGE_MARKERS},
        "experiment_1_prompt_register_sha256": sha256_bytes(case_module.SIBLING_REGISTER.read_bytes()),
        "register_check": case_module.check_against_register(cases, prompts.stage1_system),
        "experiment_1_state_at_freeze": runs,
    }


def check_freeze(folder: Path | None = None) -> tuple[str, dict, dict]:
    """(manifest sha256, manifest, skipped checks with their reasons). Raise if anything differs from the freeze.

    Checks that need design.json or the private cohort are skipped, with the reason, where those are absent."""
    import score

    folder = Path(FOLDER if folder is None else folder)
    raw = (folder / MANIFEST).read_bytes()
    digest = sha256_bytes(raw)
    if (folder / "manifest.sha256").read_text().strip() != digest:
        raise ValueError("manifest.json differs from manifest.sha256")
    manifest = json.loads(raw)
    present = folder_files(folder)
    if present != manifest["files_sha256"]:
        changed = sorted(set(present.items()) ^ set(manifest["files_sha256"].items()))
        raise ValueError(f"The folder differs from the freeze: {sorted({name for name, _ in changed})}")
    check_folder(folder, present)
    skipped = {}

    def differs(name: str) -> None:
        raise ValueError(f"A pinned input differs from the freeze: {name}")

    # Public checks: this folder, src and the registered constants.
    for name, value in (("study", design_module.STUDY), ("seed", design_module.SEED),
                        ("model_alias", prompts.MODEL_ALIAS), ("typed_snapshot", prompts.TYPED_SNAPSHOT),
                        ("price_per_million_usd", list(prompts.PRICE_PER_MILLION_USD)),
                        ("max_output_tokens", prompts.MAX_OUTPUT_TOKENS), ("hold_usd", client.HOLD_USD),
                        ("hold_rule", HOLD_RULE), ("requests", prompts.manifest_entry()),
                        ("collection_rules without sdk_versions", rules_without_versions(collect.collection_rules())),
                        ("cohort_protocol_sha256", case_module.COHORT_PROTOCOL_SHA256),
                        ("src_method_sha256", study._method_hashes()),
                        ("src_package_markers_sha256",
                         {name: sha256_bytes((ROOT_DIR / name).read_bytes()) for name in PACKAGE_MARKERS})):
        recorded = rules_without_versions(manifest.get("collection_rules") or {}) if name.startswith("collection_rules") \
            else manifest.get(name)
        if recorded != json.loads(json.dumps(value)):
            differs(name)
    if not isinstance((manifest.get("collection_rules") or {}).get(SDK_VERSIONS), dict):
        differs(f"collection_rules {SDK_VERSIONS}")
    if client.HOLD_USD != prompts.hold_usd():
        differs("hold_usd")
    if manifest.get("withheld_until_results") != {WITHHELD: manifest["design_sha256"]}:
        differs("withheld_until_results")
    if (folder / "design.sha256").read_text().strip() != manifest["design_sha256"]:
        differs("design.sha256")
    if simulation_facts(folder)["design_sha256"] != manifest["design_sha256"]:
        differs("simulation.json design_sha256")
    if simulation_problem(folder):
        differs(f"simulation.json registered sizes, seed and episode count ({simulation_problem(folder)})")
    if any(state["results_file_exists"] for state in manifest["experiment_1_state_at_freeze"].values()) or (
            EXPERIMENT_1_PREFIX not in manifest["experiment_1_state_at_freeze"]):
        differs("experiment_1_state_at_freeze")
    if case_module.SIBLING_REGISTER.is_file():
        if sha256_bytes(case_module.SIBLING_REGISTER.read_bytes()) != manifest["experiment_1_prompt_register_sha256"]:
            differs("experiment_1_prompt_register_sha256")
    else:
        skipped["experiment_1_prompt_register_sha256"] = "Experiment 1's prompt_register.csv is not in this tree"
    # design.json, private until the results.
    if (folder / WITHHELD).is_file():
        design, design_sha256 = design_module.load_design(folder / WITHHELD)
        if design_sha256 != manifest["design_sha256"]:
            differs("design_sha256")
        if (design["study"], design["seed"], design["clean_packets_sha256"]) != (
                manifest["study"], manifest["seed"], manifest["clean_packets_sha256"]):
            differs("design study, seed or clean_packets_sha256")
        if simulation_facts(folder)["positions_sha256"] != score.positions_sha256(design):
            differs("simulation.json positions_sha256")
    else:
        reason = f"{WITHHELD} is withheld until the results; manifest design_sha256 and design.sha256 name it"
        for name in ("design_sha256", "clean_packets_sha256 against the design", "simulation.json positions_sha256"):
            skipped[name] = reason
    # The private cohort.
    try:
        protocol = case_module.load_protocol()          # Also checks the protocol against cohort_protocol_sha256.
        cases = case_module.clean_cases()
    except PrivateInputMissing as missing:
        for name in ("cohort protocol and its method hashes", "clean_packets_sha256 against the cohort", "register_check"):
            skipped[name] = str(missing)
    else:
        if protocol["method_sha256"] != manifest["src_method_sha256"]:
            differs("src_method_sha256 against the cohort protocol")
        if case_module.clean_packets_sha256(cases) != manifest["clean_packets_sha256"]:
            differs("clean_packets_sha256")
        if json.loads(json.dumps(case_module.check_against_register(cases, prompts.stage1_system))) != manifest["register_check"]:
            differs("register_check")
    return digest, manifest, skipped


def verify_freeze(folder: Path | None = None) -> tuple[str, dict]:
    """Return (manifest sha256, manifest). Raise if anything differs from the freeze."""
    digest, manifest, _ = check_freeze(folder)
    return digest, manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--verify", action="store_true", help="Check the existing freeze. Write nothing.")
    parser.add_argument("--replace", action="store_true",
                        help="Replace an existing manifest. Refused, like any freeze, once a registered output folder exists.")
    args = parser.parse_args(argv)
    folder = Path(FOLDER)
    if args.verify:
        digest, manifest, skipped = check_freeze(folder)
        notes = environment_notes(manifest)
        print(json.dumps({"status": "verified", "manifest_sha256": digest, "skipped": skipped,
                          **({"notes": notes} if notes else {})}, indent=2, sort_keys=True))
        return 0
    check_no_registered_output()
    if (folder / MANIFEST).exists() and not args.replace:
        raise SystemExit("A manifest exists. Use --replace, which works only before the first registered step.")
    manifest = build_manifest(folder)
    raw = canonical(manifest)
    (folder / MANIFEST).write_bytes(raw)
    (folder / "manifest.sha256").write_text(sha256_bytes(raw) + "\n")
    print(json.dumps({"status": "frozen", "manifest_sha256": sha256_bytes(raw), "files": len(manifest["files_sha256"]),
                      "withheld_until_results": manifest["withheld_until_results"],
                      "experiment_1_state_at_freeze": manifest["experiment_1_state_at_freeze"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
