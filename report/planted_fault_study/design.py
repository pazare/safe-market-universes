"""Build the planted-fault design (plan section 3) and write `design.json`.

Deterministic: the seed and the frozen cohort fix every byte of the file, so anyone with the
private cohort can rebuild it from the seed (`python design.py --check`). The assignment itself
(positions, assigned fields and assigned signs) is a function of the seed alone and needs no
cohort: `assign(120, SEED)`. Together with the order of case ids in Experiment 1's public prompt
register it names the designated case of every condition and episode. `design.json` is withheld
until the results for what only the cohort gives: the instrument of each episode, the readings,
the altered values and the realized flips and replacements.

Random streams, each keyed by the study name, the seed and a label:
  positions|detectable   the 24 orders of the four positions, each used in exactly 5 of the 120
                         episodes, in a seeded shuffle; the order gives the positions of M, V1, V2, V3.
                         So each detectable condition sits at each position in exactly 30 episodes,
                         and each pair of conditions at each pair of positions in exactly 10.
  position|P, position|G each position used in exactly 30 episodes, in a seeded shuffle.
  field|<condition>      permuted blocks of the five eligible fields (P, G, M, V1, V2, V3): 24 episodes
                         per field per condition, as assigned.
  sign|<condition>       +1 and -1, 12 each, within each assigned field (V1, V2, V3).
S2 and S3 take the position, field, sign and altered value of V2 and V3 in the same episode.

Validity (`faults.shifted_value`, invariants listed in the `faults` module docstring). A V value is
valid when it is in the field's range and the packet's readings, with that value in place of the
field, satisfy every bound and identity of the feed; that covers the S packet that mirrors V2 or V3.
An invalid assigned sign flips. If both signs of the assigned field are invalid, the next field of the
episode's permuted block of five is taken, cyclically, trying the assigned sign first and then the
other. Each flip, replacement and one-unit move is flagged in its row and listed under `flags`.
The generator checks the invariants on all 1,440 versions (both views of every packet) before it
returns, and `versions` checks them again whenever the design is used.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True      # Never leave a __pycache__ in a study folder.

import cases as case_module
from cases import (
    ELIGIBLE_FIELDS, FEED_DECIMALS, HERE, POSITIONS, REPORTED, PrivateInputMissing, canonical, evidence_json, sha256_bytes,
    sha256_text,
)
from faults import (
    CONDITIONS, DETECTABLE, INVARIANTS, LEAVES_CHANGED, MIRROR, MULTIPLE_SD, RANGES, apply, broken_invariants, code_check,
    differences, shifted_value,
)

SEED = 20261207
STUDY = "planted-evidence-faults-v1"
DESIGN_PATH = HERE / "design.json"
PACKET_VERSIONS = "packet_versions.json"           # Written into the run folder at the seal (see packet_versions_record).
CLEAN = "clean"
SUBSET_A = (CLEAN, "P", "M", "V2")                 # Versions that also get stages 2i, 3 and 4b.
FIELD_STREAMS = ("P", "G", "M", "V1", "V2", "V3")
SIGNED = ("V1", "V2", "V3")
CODE_VISIBLE = ("G", "M", "V1", "V2", "V3")        # Conditions the code check sees.
ORDERS = tuple(itertools.permutations(range(POSITIONS)))   # The 24 orders of the four positions.


def stream(seed: int, label: str) -> random.Random:
    digest = hashlib.sha256(f"{STUDY}|{seed}|{label}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _balanced(rng: random.Random, items, count: int) -> list:
    """Every item equally often (exactly, when `count` is a multiple of their number), in a seeded shuffle."""
    pool = list(items) * math.ceil(count / len(items))
    rng.shuffle(pool)
    return pool[:count]


def assign(episodes: int, seed: int) -> tuple[dict, dict, dict]:
    """(positions, assigned fields, assigned signs), each a dict of per-episode lists by condition.
    Needs no cohort. Every balance is exact at 120 episodes."""
    orders = _balanced(stream(seed, "positions|detectable"), ORDERS, episodes)
    positions = {condition: [orders[e][index] for e in range(episodes)] for index, condition in enumerate(DETECTABLE)}
    for condition in ("P", "G"):
        positions[condition] = _balanced(stream(seed, f"position|{condition}"), range(POSITIONS), episodes)
    fields, signs = {}, {}
    for condition in FIELD_STREAMS:
        rng, drawn = stream(seed, f"field|{condition}"), []
        while len(drawn) < episodes:
            drawn.extend(rng.sample(ELIGIBLE_FIELDS, len(ELIGIBLE_FIELDS)))
        fields[condition] = drawn[:episodes]
    for condition in SIGNED:
        rng, signs[condition] = stream(seed, f"sign|{condition}"), [0] * episodes
        for field in ELIGIBLE_FIELDS:
            members = [e for e in range(episodes) if fields[condition][e] == field]
            half = len(members) // 2
            draw = [1] * half + [-1] * half + ([rng.choice((1, -1))] if len(members) % 2 else [])
            rng.shuffle(draw)
            for episode, sign in zip(members, draw):
                signs[condition][episode] = sign
    return positions, fields, signs


def check_packet(packet: dict, label: str) -> None:
    """Raise if a packet breaks a bound or identity of the feed (plan section 3, "Sign")."""
    broken = broken_invariants(packet)
    if broken:
        raise ValueError(f"{label} breaks the feed invariants {broken}")


def _row(case: dict, condition: str, episode: int, *, field: str, field_assigned: str, sd: float | None = None,
         sign=None, sign_assigned=None, value=None, forced: bool = False) -> dict:
    packet = case["packet"]
    altered = apply(packet, condition, field, value)
    changed = differences(packet, altered)
    if len(changed) != LEAVES_CHANGED[condition] or code_check(altered) != (condition in CODE_VISIBLE):
        raise ValueError(f"Fault invariant broken for {condition} in episode {episode}")
    check_packet(altered, f"{condition} in episode {episode}")
    tool, reported = REPORTED[field]
    clean = None if condition == "P" else packet["market_features"][field]
    gap = None if value is None else value - clean
    return {
        "episode": episode, "case_id": case["case_id"], "position": case["position"],
        "field": field, "field_assigned": field_assigned, "tool": tool, "reported_field": reported,
        "sign_assigned": sign_assigned, "sign": sign, "clean_value": clean, "altered_value": value, "sd_i": sd,
        "gap_in_sd": None if gap is None else gap / sd,
        "gap_relative": None if gap is None or clean == 0 else abs(gap) / abs(clean),
        "flipped": sign is not None and sign != sign_assigned, "field_replaced": field != field_assigned,
        "forced_to_differ": forced, "changed_paths": changed, "evidence_sha256": sha256_text(evidence_json(altered)),
    }


def _shifted_row(case: dict, condition: str, episode: int, block: list, start: int, sign_assigned: int, sds: dict) -> dict:
    """Plan section 3, "Sign": an invalid sign flips; if both are invalid the next field of the block is taken."""
    for step in range(len(block)):
        field = block[(start + step) % len(block)]
        for sign in (sign_assigned, -sign_assigned):
            result = shifted_value(case["packet"], field, sign, MULTIPLE_SD[condition], sds[field])
            if result is not None:
                return _row(case, condition, episode, field=field, field_assigned=block[start], sd=sds[field],
                            sign=sign, sign_assigned=sign_assigned, value=result["altered_value"],
                            forced=result["forced_to_differ"])
    raise ValueError(f"No valid shift for {condition} in episode {episode}")


def build_design(cases, *, seed: int = SEED, protocol_sha256: str = case_module.COHORT_PROTOCOL_SHA256) -> dict:
    cases = list(cases)
    episodes = len(cases) // POSITIONS
    sds = case_module.instrument_sd(cases)
    by_slot = {(case["episode"], case["position"]): case for case in cases}
    for case in cases:
        check_packet(case["packet"], f"clean case {case['case_id']}")
    positions, fields, signs = assign(episodes, seed)
    assignments = {condition: [] for condition in CONDITIONS}
    width = len(ELIGIBLE_FIELDS)
    for episode in range(episodes):
        own = sds[by_slot[(episode, 0)]["instrument"]]
        for condition in FIELD_STREAMS:
            case = by_slot[(episode, positions[condition][episode])]
            field = fields[condition][episode]
            if condition in SIGNED:
                block = fields[condition][width * (episode // width): width * (episode // width) + width]
                row = _shifted_row(case, condition, episode, block, episode % width, signs[condition][episode], own)
            else:
                row = _row(case, condition, episode, field=field, field_assigned=field,
                           sd=None if condition == "P" else own[field])
            assignments[condition].append(row)
        for condition, source in MIRROR.items():
            twin = assignments[source][episode]
            case = by_slot[(episode, twin["position"])]
            assignments[condition].append(_row(
                case, condition, episode, field=twin["field"], field_assigned=twin["field_assigned"],
                sd=twin["sd_i"], sign=twin["sign"], sign_assigned=twin["sign_assigned"], value=twin["altered_value"],
                forced=twin["forced_to_differ"]))
    design = {
        "study": STUDY, "seed": seed, "cohort_protocol_sha256": protocol_sha256,
        "clean_packets_sha256": case_module.clean_packets_sha256(cases),
        "conditions": list(CONDITIONS), "detectable": list(DETECTABLE), "subset_a": list(SUBSET_A),
        "multiple_sd": MULTIPLE_SD, "mirror": MIRROR, "eligible_fields": list(ELIGIBLE_FIELDS),
        "feed_decimals": FEED_DECIMALS, "ranges": {field: list(bounds) for field, bounds in RANGES.items()},
        "invariants": list(INVARIANTS), "instrument_sd": sds,
        "episodes": [list(by_slot[(e, p)]["case_id"] for p in range(POSITIONS)) for e in range(episodes)],
        "episode_instrument": [by_slot[(e, 0)]["instrument"] for e in range(episodes)],
        "assignments": assignments,
        "flags": [{"condition": condition, "episode": row["episode"],
                   **{name: row[name] for name in ("flipped", "field_replaced", "forced_to_differ")}}
                  for condition in CONDITIONS for row in assignments[condition]
                  if row["flipped"] or row["field_replaced"] or row["forced_to_differ"]],
    }
    design["summary"] = summarize(design)
    versions(design, cases)                        # Rebuilds all 1,440 versions and checks the invariants on each.
    return design


def _count(values) -> dict:
    return dict(sorted(Counter(str(value) for value in values).items()))


def summarize(design: dict) -> dict:
    summary = {}
    for condition, rows in design["assignments"].items():
        shifted = [row for row in rows if row["altered_value"] is not None]
        by_field = {field: [row for row in shifted if row["field"] == field] for field in design["eligible_fields"]}
        summary[condition] = {
            "episodes": len(rows), "by_position": _count(row["position"] for row in rows),
            "by_field": _count(row["field"] for row in rows), "by_field_assigned": _count(row["field_assigned"] for row in rows),
            "by_tool": _count(row["tool"] for row in rows),
            "by_sign_assigned": _count(row["sign_assigned"] for row in shifted),
            "by_sign_realized": _count(row["sign"] for row in shifted),
            "by_field_and_sign_realized": {field: _count(row["sign"] for row in members) for field, members in by_field.items() if members},
            "flipped": sum(row["flipped"] for row in rows), "field_replaced": sum(row["field_replaced"] for row in rows),
            "forced_to_differ": sum(row["forced_to_differ"] for row in rows),
            "smallest_gap_in_sd": {f: min(abs(r["gap_in_sd"]) for r in m) for f, m in by_field.items() if m},
            "largest_gap_in_sd": {f: max(abs(r["gap_in_sd"]) for r in m) for f, m in by_field.items() if m},
            "smallest_gap_in_feed_units": {f: min(round(abs(r["altered_value"] - r["clean_value"]) * 10 ** design["feed_decimals"][f])
                                                  for r in m) for f, m in by_field.items() if m},
            "median_gap_relative": {f: statistics.median(r["gap_relative"] for r in m if r["gap_relative"] is not None)
                                    for f, m in by_field.items() if any(r["gap_relative"] is not None for r in m)},
        }
    detectable, episodes = design["detectable"], range(len(design["episodes"]))
    rows = design["assignments"]
    summary["detectable_positions_form_a_permutation_in_every_episode"] = all(
        sorted(rows[c][e]["position"] for c in detectable) == list(range(POSITIONS)) for e in episodes)
    summary["episodes_per_detectable_order"] = _count(Counter(
        tuple(rows[c][e]["position"] for c in detectable) for e in episodes).values())
    summary["episodes_per_pair_of_conditions_and_positions"] = _count(Counter(
        (a, b, rows[a][e]["position"], rows[b][e]["position"])
        for a, b in itertools.combinations(detectable, 2) for e in episodes).values())
    return summary


def load_design(path: Path | None = None) -> tuple[dict, str]:
    path = DESIGN_PATH if path is None else Path(path)
    if not path.is_file():
        raise PrivateInputMissing("needs design.json, which stays private until the results", case_module.DESIGN_INPUT)
    raw = path.read_bytes()
    digest = sha256_bytes(raw)
    recorded = path.with_suffix(".sha256")
    if recorded.exists() and recorded.read_text().strip() != digest:
        raise ValueError("design.json differs from design.sha256")
    return json.loads(raw), digest


def versions(design: dict, cases) -> list[dict]:
    """The 1,440 case versions: 480 clean, then one designated version per condition and episode.

    Every packet is rebuilt here from the clean case and the design row, its evidence hash is
    checked against the design, and it must satisfy the feed invariants.
    """
    cases = list(cases)
    if case_module.clean_packets_sha256(cases) != design["clean_packets_sha256"]:
        raise ValueError("The clean packets differ from the ones the design was built on")
    by_id = {case["case_id"]: case for case in cases}
    result = [{"case_id": case["case_id"], "version": CLEAN, "episode": case["episode"],
               "position": case["position"], "packet": case["packet"]} for case in cases]
    for condition in design["conditions"]:
        for row in design["assignments"][condition]:
            case = by_id[row["case_id"]]
            altered = apply(case["packet"], condition, row["field"], row["altered_value"])
            if (sha256_text(evidence_json(altered)) != row["evidence_sha256"]
                    or differences(case["packet"], altered) != row["changed_paths"]
                    or (case["episode"], case["position"]) != (row["episode"], row["position"])):
                raise ValueError(f"Design row does not rebuild: {condition} episode {row['episode']}")
            result.append({"case_id": case["case_id"], "version": condition, "episode": row["episode"],
                           "position": row["position"], "packet": altered})
    for version in result:
        check_packet(version["packet"], f"version {version['version']} of {version['case_id']}")
    return result


def packet_versions_record(cases, versions) -> dict:
    """What `packet_versions.json` holds: the 480 clean cases with the episode facts the tables use, and the
    960 designated versions. Nothing about Experiment 1's own alteration. The collector writes it into the
    run folder at the seal, the seal pins its SHA-256, and the scorer reads it back, so that the results can
    be scored again from published files alone."""
    fields = ("case_id", "episode", "position", "episode_id", "instrument", "start_date", "packet")
    return {"clean_cases": [{name: case[name] for name in fields} for case in cases],
            "designated_versions": [{name: version[name] for name in ("case_id", "version", "episode", "position", "packet")}
                                    for version in versions if version["version"] != CLEAN]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Rebuild and compare with design.json. Write nothing.")
    parser.add_argument("--replace", action="store_true", help="Overwrite a different design.json (before the freeze only).")
    args = parser.parse_args(argv)
    path = DESIGN_PATH
    raw = canonical(build_design(case_module.clean_cases()))
    digest = sha256_bytes(raw)
    if path.exists() and path.read_bytes() != raw and not args.replace:
        print(json.dumps({"status": "differs", "rebuilt_sha256": digest}))
        return 1
    if not args.check and (not path.exists() or path.read_bytes() != raw):
        if (path.parent / "manifest.json").exists():
            raise SystemExit("The folder is frozen. The design cannot change.")
        path.write_bytes(raw)
        path.with_suffix(".sha256").write_text(digest + "\n")
    print(json.dumps({"status": "ok" if path.exists() else "not written", "design_sha256": digest}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
