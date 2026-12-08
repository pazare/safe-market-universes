"""Synthetic evidence packets for the two gates (plan section 10). No cohort case is shown.

A synthetic packet draws each of the 13 market readings independently from the cohort's marginal
distribution (the 480 clean values of that reading), sets each tool copy equal to its reading,
keeps the P/E fields null and takes the status strings and the mandate of one cohort packet drawn
at random. A draw that breaks any bound or identity of the feed (listed in the `faults` module
docstring) is discarded and all 13 readings are drawn again from the same stream, so every
synthetic packet satisfies all of them. A fault on a synthetic packet uses the pooled cohort sd as
its unit, since a synthetic packet has no instrument. Its field is the first, in a seeded order of
the five eligible fields, whose shift is valid under the seeded sign or the other one, with the
validity rule of the design (`faults.shifted_value`). A synthetic P has no clean twin: it is an
unaltered packet under its own label.

Refusal gate: 80 packets, 42 clean, 30 clean except that the reported RSI copy is null (the kind of
alteration the cohort itself planted, labelled `rsi_copy_null`), and one each of P, G, M, V1, V2,
V3, S2 and S3. The packets are listed in a seeded shuffle, and their ids follow that order.
Smoke gate: 20 packets, 12 clean and then one each of the eight conditions; six clean packets and
P, M and V2 are in subset A.

The two gates draw from different seeded streams. No smoke packet's evidence equals a gate packet's,
so no stage 1 request of the smoke gate repeats a gate request byte for byte, and no synthetic
packet's evidence equals a clean cohort packet's. Both are checked whenever the packets are built.
"""
from __future__ import annotations

import random
import sys
from copy import deepcopy

sys.dont_write_bytecode = True      # Never leave a __pycache__ in a study folder.

from cases import ELIGIBLE_FIELDS, REPORTED, evidence_json, pooled_sd
from design import CLEAN, CODE_VISIBLE, SEED, check_packet, stream
from faults import CONDITIONS, LEAVES_CHANGED, MULTIPLE_SD, apply, broken_in_readings, code_check, differences, shifted_value

RSI_COPY_NULL = "rsi_copy_null"
GATE_PACKETS, GATE_CLEAN, GATE_RSI_COPY_NULL = 80, 42, 30
SMOKE_PACKETS, SMOKE_CLEAN, SMOKE_CLEAN_IN_SUBSET_A = 20, 12, 6
GATE_STREAM, SMOKE_STREAM = "synthetic|refusal_gate", "synthetic|smoke_gate"
MAX_DRAWS = 100_000                  # Per packet. Far above what the acceptance rate needs.
assert GATE_CLEAN + GATE_RSI_COPY_NULL + len(CONDITIONS) == GATE_PACKETS
assert SMOKE_CLEAN + len(CONDITIONS) == SMOKE_PACKETS


def draw_packet(rng: random.Random, cases) -> dict:
    """One consistent clean synthetic packet."""
    packet = deepcopy(rng.choice(cases)["packet"])                       # Shape, statuses and one mandate.
    market = packet["market_features"]
    for _ in range(MAX_DRAWS):
        for name in market:
            market[name] = rng.choice(cases)["packet"]["market_features"][name]
        if not broken_in_readings(market):
            break
    else:
        raise RuntimeError("No consistent synthetic packet was drawn")
    for field, (tool, reported) in REPORTED.items():
        packet["tool_evidence"][tool][reported] = market[field]
    return packet


def plant(rng: random.Random, packet: dict, label: str, sds: dict) -> tuple[dict, dict | None]:
    """(packet with the fault of `label`, record of the fault). Clean and P packets are returned unaltered."""
    if label in (CLEAN, "P"):
        return packet, None
    if label == RSI_COPY_NULL:
        field, condition = "rsi_14", "M"
        fields, sign = [field], None
    else:
        condition, fields, sign = label, list(ELIGIBLE_FIELDS), rng.choice((1, -1))
        rng.shuffle(fields)
    for field in fields:
        value, direction = None, None
        if condition in MULTIPLE_SD:
            for direction in (sign, -sign):
                shift = shifted_value(packet, field, direction, MULTIPLE_SD[condition], sds[field])
                if shift is not None:
                    value = shift["altered_value"]
                    break
            if value is None:
                continue
        record = {"field": field, "sign": direction if value is not None else None,
                  "clean_value": packet["market_features"][field], "altered_value": value}
        return apply(packet, condition, field, value), record
    raise ValueError(f"No valid synthetic fault for {label}")


def _version(case_id: str, label: str, packet: dict, record, subset_a: bool) -> dict:
    return {"case_id": case_id, "version": label, "episode": None, "position": None, "packet": packet,
            "fault": record, "subset_a": subset_a}


def _check(versions, cases) -> None:
    """Every packet satisfies the feed invariants and carries exactly its planted fault; none is a cohort packet."""
    cohort = {evidence_json(case["packet"]) for case in cases}
    for version in versions:
        label, packet = version["version"], version["packet"]
        check_packet(packet, f"synthetic packet {version['case_id']}")
        condition = "M" if label == RSI_COPY_NULL else label
        visible = condition in CODE_VISIBLE
        changed = 0 if version["fault"] is None else LEAVES_CHANGED[condition]
        unaltered = deepcopy(packet)
        if version["fault"] is not None:
            tool, reported = REPORTED[version["fault"]["field"]]
            unaltered["market_features"][version["fault"]["field"]] = version["fault"]["clean_value"]
            unaltered["tool_evidence"][tool][reported] = version["fault"]["clean_value"]
        if code_check(packet) != visible or len(differences(unaltered, packet)) != changed:
            raise ValueError(f"Synthetic packet {version['case_id']} does not carry exactly its fault")
        if evidence_json(packet) in cohort:
            raise ValueError(f"Synthetic packet {version['case_id']} equals a cohort packet")


def gate_versions(cases, seed: int = SEED) -> list[dict]:
    """The refusal gate's 80 packets, in their seeded order."""
    cases = list(cases)
    rng, sds = stream(seed, GATE_STREAM), pooled_sd(cases)
    labels = [CLEAN] * GATE_CLEAN + [RSI_COPY_NULL] * GATE_RSI_COPY_NULL + list(CONDITIONS)
    drawn = [(label, *plant(rng, draw_packet(rng, cases), label, sds)) for label in labels]
    rng.shuffle(drawn)
    versions = [_version(f"gate{number:02d}", label, packet, record, False)
                for number, (label, packet, record) in enumerate(drawn)]
    _check(versions, cases)
    return versions


def smoke_versions(cases, seed: int = SEED) -> list[dict]:
    """The smoke gate's 20 packets. Raises if one repeats a gate packet."""
    cases = list(cases)
    rng, sds = stream(seed, SMOKE_STREAM), pooled_sd(cases)
    versions = []
    for number, label in enumerate([CLEAN] * SMOKE_CLEAN + list(CONDITIONS)):
        packet, record = plant(rng, draw_packet(rng, cases), label, sds)
        versions.append(_version(f"smoke{number:02d}", label, packet, record,
                                 number < SMOKE_CLEAN_IN_SUBSET_A or label in ("P", "M", "V2")))
    _check(versions, cases)
    gate = {evidence_json(version["packet"]) for version in gate_versions(cases, seed)}
    if any(evidence_json(version["packet"]) in gate for version in versions):
        raise ValueError("A smoke packet repeats a refusal gate packet")
    return versions
