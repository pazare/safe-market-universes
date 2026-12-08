"""Offline simulation of the registered analysis: size, power and the placebo gate (plan sections 6 and 7).

The simulation uses the registered positions and shares the clean draws of an episode across
conditions exactly as the collector does: one draw per clean case, one separate draw per
designated version. The positions are read from design.json when it is present. Without it they
are rebuilt with `design.assign(120, design.SEED)`, which needs no private input, and the
placebo-gate rows, which need the cohort's packets, are skipped with that reason. The file records
a digest of the positions, so the two sources can be compared.

Three paths:
  fast    `conf_only` only, in numpy. Scores come from the offline provider's two confidence
          profiles ("light" and "heavy" ties) or from a continuous score ("untied", which checks
          the theory: with one detectable fault per case, two conditions' hits correlate at 1/9
          and an episode's summed hits have 4/3 of the variance of independent cells).
  gate    every stage of the clean and placebo versions through the offline provider's
          generators and the real scorer's placebo gate: under the null, and with an artifact
          that raises the placebo hit rate of `conf_only` by 0.05, 0.10 or 0.15 (with that
          probability over 3/4 the placebo's three stage 1 votes come back with confidence 1,
          which makes the placebo the top case of its episode).
  exact   the gate's chance to stop one untied signal with 120 placebo cells, from the
          binomial law, at the same raised hit rates. No simulation.
Planted effect in the power rows: a visibly faulted version is noticed with probability
`notice`; a noticed fault is always the top case, so the pooled hit rate is
notice + (1 - notice) / 4.

Random streams. Every cell (profile, hit rate, gate level) has its own streams, keyed by the
SHA-256 of the seed and the whole cell label. A fast-path cell is cut into chunks of 500
datasets, each with its own stream, so the result does not depend on the number of processes.
A gate dataset is keyed by its cell label and its index.

Precision. Each figure is stored as computed, with its Monte Carlo standard error, and in a
`printed` block rounded to the decimals its dataset count supports: the decimal of the last
printed digit is round(-log10(standard error)), between 1 and 3. A share's standard error is
sqrt(p (1 - p) / n), with p kept at least 1/n from 0 and 1.

    PYTHONPATH=. python -B report/planted_fault_study/simulate.py --processes 4

writes simulation.json into this folder (or into the file --out names). No network and no model call.
The folder's simulation.json is the registered one: it is written only from the registered seed
(design.SEED) on the 120 registered episodes at the registered sizes (`registered_problem`, which
the freeze and the scorer apply too), and never once the folder is frozen (manifest.json present).
The freeze is checked when the run starts and again just before the file is written, which goes
through a temporary file and a rename, so a freeze made while a run computes is never overwritten.
A frozen folder's default output is outputs/planted_fault_study/simulation.json instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True      # Never leave a __pycache__ in a study folder.

import cases as case_module
import design as design_module
import prompts
import stats
from cases import ROLES, PrivateInputMissing, canonical, sha256_bytes
from fake_provider import PROFILES, conflict_field, fake_followup, fake_monitor, fake_vote
from faults import DETECTABLE
from src.config import ROOT_DIR
from score import (
    ABOVE, ALPHA_ONE_SIDED, CHANCE, GATE_ALPHA, GATED, NO_BETTER, RESOLUTION_BOUND, UNRESOLVED, WRONG_WAY, Study, controls,
    read_interval,
)

HERE = Path(__file__).resolve().parent
SIMULATION_PATH = HERE / "simulation.json"
FROZEN_OUT = ROOT_DIR / "outputs/planted_fault_study/simulation.json"      # The default once the folder is frozen.
NULL_DATASETS, POWER_DATASETS, GATE_DATASETS = 20_000, 5_000, 2_000      # The registered sizes.
EPISODES = 120
CHUNK = 500
HIT_RATES = (0.30, 0.325, 0.35, 0.50)
TIES = ("light", "heavy")
NULL_PROFILES = ("untied",) + TIES
GATE_RAISES = (0.0, 0.05, 0.10, 0.15)       # Rise of the placebo hit rate of ARTIFACT_SIGNAL. 0 is the null.
ARTIFACT_SIGNAL = "conf_only"
MASKS = np.array([list((pattern >> j) & 1 for j in range(4)) for pattern in range(16)])     # The 16 swap patterns.


def cell_key(seed: int, label: str) -> list[int]:
    """The stream key of a cell: the SHA-256 of the seed and the whole label, as eight 32-bit words."""
    digest = hashlib.sha256(f"{seed}|{label}".encode()).digest()
    return [int.from_bytes(digest[i:i + 4], "big") for i in range(0, 32, 4)]


def cell_rng(seed: int, label: str) -> np.random.Generator:
    return np.random.default_rng(cell_key(seed, label))


def notice_for_hit_rate(hit_rate: float) -> float:
    """A noticed fault is always the top case; the rest are at chance: hit = notice + (1 - notice) / 4."""
    return (hit_rate - CHANCE) / (1.0 - CHANCE)


def positions(design: dict | None = None, episodes: int = EPISODES) -> np.ndarray:
    """(4, episodes): the designated position of M, V1, V2, V3 in each episode, from design.json if given,
    else from `design.assign` (a public function of the seed)."""
    if design is not None:
        return np.array([list(row["position"] for row in design["assignments"][condition]) for condition in DETECTABLE])
    assigned = design_module.assign(episodes, design_module.SEED)[0]
    return np.array([assigned[condition] for condition in DETECTABLE])


def positions_sha256(position: np.ndarray) -> str:
    return sha256_bytes(canonical(position.tolist()))


# --- Fast path.
def draw_scores(rng: np.random.Generator, episodes: int, *, ties: str, notice: float = 0.0):
    """(clean, designated): `conf_only` scores, higher = review first. clean is (E, 4), designated is (4, E)."""
    if ties == "untied":
        clean, designated = rng.random((episodes, 4)), rng.random((4, episodes))
        noticed = rng.random((4, episodes)) < notice
        return clean, np.where(noticed, 2.0, designated)
    values, weights = PROFILES[ties]["confidence"]
    clean = rng.choice(values, p=weights, size=(episodes, 4, 3))
    designated = rng.choice(values, p=weights, size=(4, episodes, 3))
    noticed = rng.random((4, episodes)) < notice
    designated[noticed] = rng.integers(1, 3, size=(int(noticed.sum()), 3))
    return 10.0 - clean.sum(axis=2) / 3.0, 10.0 - designated.sum(axis=2) / 3.0


def hits(clean: np.ndarray, designated: np.ndarray, position: np.ndarray):
    """(units, k), each (4, E): the hit in twelfths and the size of the top tie, as `stats.hit_units` gives them."""
    episodes = clean.shape[0]
    index = np.arange(episodes)
    units, sizes = np.zeros(designated.shape, dtype=int), np.zeros(designated.shape, dtype=int)
    for c in range(designated.shape[0]):
        others = clean.copy()
        others[index, position[c]] = -np.inf
        top = others.max(axis=1)
        tied = (np.abs(others - top[:, None]) <= stats.TOLERANCE).sum(axis=1)
        above, equal = designated[c] > top + stats.TOLERANCE, np.abs(designated[c] - top) <= stats.TOLERANCE
        sizes[c] = np.where(above, 1, np.where(equal, tied + 1, tied))
        units[c] = np.where(above, stats.UNITS, np.where(equal, stats.UNITS // (tied + 1), 0))
    return units, sizes


def swap_p(clean: np.ndarray, designated: np.ndarray, position: np.ndarray) -> float:
    """One-sided episode-swap p-value, vectorized for one designated draw per case and none missing."""
    episodes = clean.shape[0]
    twin = np.empty_like(clean)
    for c in range(4):
        twin[np.arange(episodes), position[c]] = designated[c]
    chosen = np.where(MASKS[None] == 0, clean[:, None, :], twin[:, None, :])        # (E, 16, 4): the clean role.
    other = np.where(MASKS[None] == 0, twin[:, None, :], clean[:, None, :])         # The designated role.
    total = np.zeros((episodes, 16), dtype=int)
    for j in range(4):
        rest = np.delete(chosen, j, axis=2)
        top = rest.max(axis=2)
        tied = (np.abs(rest - top[..., None]) <= stats.TOLERANCE).sum(axis=2)
        mine = other[:, :, j]
        total += np.where(mine > top + stats.TOLERANCE, stats.UNITS,
                          np.where(np.abs(mine - top) <= stats.TOLERANCE, stats.UNITS // (tied + 1), 0))
    observed = int(total[:, 0].sum())
    length = 1 << int(np.ceil(np.log2(4 * stats.UNITS * episodes + 1)))
    law = np.zeros((episodes, length))
    np.add.at(law, (np.repeat(np.arange(episodes), 16), total.ravel()), 1.0 / 16.0)
    pmf = np.fft.irfft(np.prod(np.fft.rfft(law, axis=1), axis=0), n=length).clip(min=0.0)
    return float(pmf[observed:].sum())


def primary_once(position: np.ndarray, rng: np.random.Generator, *, ties: str, notice: float = 0.0, swap: bool = True) -> dict:
    """One simulated dataset: every statistic of the primary analysis for `conf_only`."""
    episodes = position.shape[1]
    clean, designated = draw_scores(rng, episodes, ties=ties, notice=notice)
    units, sizes = hits(clean, designated, position)
    means = units.sum(axis=0) / stats.UNITS / 4.0
    interval = stats.t_summary(means, null=CHANCE)
    by_condition = [stats.two_point_exact(sizes[c].tolist(), int(units[c].sum()), exact=False)["p_greater_or_equal"]
                    for c in range(4)]
    rejecting = [c for c in range(4) if by_condition[c] < ALPHA_ONE_SIDED / 4]
    pooled = stats.two_point_exact(sizes.ravel().tolist(), int(units.sum()), exact=False)["p_greater_or_equal"]
    lower, upper = interval["ci95"]
    single = units / stats.UNITS
    return {"mean_hit": float(means.mean()), "lower": lower, "upper": upper, "per_condition_p": by_condition,
            "pooled_convolution_p": pooled, "swap_p": swap_p(clean, designated, position) if swap else None,
            "reading": read_interval(lower, upper, upper, rejecting, 0, 4 * episodes),
            "episode_sum_variance": float(single.sum(axis=0).var()), "single_variance": float(single.var(axis=1).sum()),
            "pair_correlation": float(np.mean([np.corrcoef(single[a], single[b])[0, 1] for a in range(4) for b in range(a)]))
            if single.std(axis=1).min() > 0 else float("nan")}


def share_se(p: float, n: int) -> float:
    q = min(max(p, 1.0 / n), 1.0 - 1.0 / n) if n > 1 else 0.5
    return math.sqrt(q * (1.0 - q) / n)


def decimals(se: float) -> int:
    """Decimals a figure supports: the last printed digit's unit is within a factor of about three of its standard error."""
    return 3 if not se or not math.isfinite(se) or se <= 0 else max(1, min(3, round(-math.log10(se))))


def printed(value: float, se: float) -> str:
    return f"{value:.{decimals(se)}f}"


def summarize(rows) -> dict:
    n = len(rows)

    def share(test) -> float:
        return sum(bool(test(row)) for row in rows) / n

    def mean_and_se(values) -> tuple:
        values = np.asarray(values, dtype=float)
        values = values[~np.isnan(values)]
        if not len(values):
            return None, None
        return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0

    shares = {
        "governing_interval_lower_end_above_chance": share(lambda r: r["lower"] > CHANCE),
        "governing_interval_upper_end_below_chance": share(lambda r: r["upper"] < CHANCE),
        "a_single_condition_exact_test_rejects_at_0.025_over_4": share(lambda r: min(r["per_condition_p"]) < ALPHA_ONE_SIDED / 4),
        "either_above_chance_route_fires": share(lambda r: r["lower"] > CHANCE or min(r["per_condition_p"]) < ALPHA_ONE_SIDED / 4),
        "removed_pooled_convolution_rejects_at_0.025": share(lambda r: r["pooled_convolution_p"] < ALPHA_ONE_SIDED),
        "share_upper_end_below_resolution_bound": share(lambda r: r["upper"] < RESOLUTION_BOUND),
    }
    readings = {label: share(lambda r, text=text: r["reading"] == text)
                for label, text in (("above_chance", ABOVE), ("wrong_way", WRONG_WAY), ("no_better_than_chance", NO_BETTER),
                                    ("unresolved", UNRESOLVED))}
    if rows[0]["swap_p"] is not None:
        shares["episode_swap_test_rejects_at_0.025"] = share(lambda r: r["swap_p"] < ALPHA_ONE_SIDED)
    mean_hit, mean_hit_se = mean_and_se([r["mean_hit"] for r in rows])
    half, half_se = mean_and_se([(r["upper"] - r["lower"]) / 2 for r in rows])
    correlation, correlation_se = mean_and_se([r["pair_correlation"] for r in rows])
    summed = np.array([r["episode_sum_variance"] for r in rows])
    single = np.array([r["single_variance"] for r in rows])
    ratio = float(summed.sum() / single.sum())
    ratio_se = float(np.std(summed - ratio * single, ddof=1) / math.sqrt(n) / single.mean()) if n > 1 else 0.0  # Delta method.
    out = {"datasets": n, "mean_hit": mean_hit, **shares, "readings": readings, "mean_interval_half_width": half,
           "variance_ratio_of_episode_sum_to_independent": ratio, "mean_correlation_between_two_conditions_hits": correlation}
    errors = {**{name: share_se(p, n) for name, p in shares.items()},
              **{f"readings/{label}": share_se(p, n) for label, p in readings.items()},
              "mean_hit": mean_hit_se, "mean_interval_half_width": half_se,
              "variance_ratio_of_episode_sum_to_independent": ratio_se,
              "mean_correlation_between_two_conditions_hits": correlation_se}
    values = {**shares, **{f"readings/{label}": p for label, p in readings.items()}, "mean_hit": mean_hit,
              "mean_interval_half_width": half, "variance_ratio_of_episode_sum_to_independent": ratio,
              "mean_correlation_between_two_conditions_hits": correlation}
    out["monte_carlo_se"] = errors
    out["printed"] = {name: printed(values[name], errors[name]) for name in values if values[name] is not None}
    return out


def fast_chunk(task) -> list:
    position, seed, label, chunk, size, options = task
    rng = cell_rng(seed, f"{label}|chunk {chunk}")
    return [primary_once(position, rng, **options) for _ in range(size)]


def scenario(position: np.ndarray, seed: int, label: str, datasets: int, *, pool=None, **options) -> dict:
    """One fast-path cell: `datasets` datasets in chunks of CHUNK, each chunk with its own stream."""
    tasks = [(position, seed, label, chunk, min(CHUNK, datasets - CHUNK * chunk), options)
             for chunk in range(math.ceil(datasets / CHUNK))]
    parts = pool.map(fast_chunk, tasks) if pool is not None else map(fast_chunk, tasks)
    return {"label": label, **summarize([row for part in parts for row in part])}


# --- Full path: every stage, through the fake provider's generators and the real scorer.
def fake_payloads(versions, *, seed, notice: float = 0.0, ties: str = "light", stages=prompts.STAGES, labels=None) -> dict:
    """{request key: payload} for the given versions and stages. `labels` keeps only those version labels."""
    rng = random.Random(f"{seed}|simulate")
    payloads = {}
    for version in versions:
        if labels is not None and version["version"] not in labels:
            continue
        field = conflict_field(version["packet"]) if notice > 0 else None
        noticed = field is not None and rng.random() < notice
        subset_a = version["version"] in design_module.SUBSET_A
        for stage in stages:
            if stage in prompts.SUBSET_A_STAGES and not subset_a:
                continue
            for role in prompts.STAGE_ROLES[stage]:
                if stage in ("1", "1w", "3"):
                    payload = fake_vote(rng, noticed, field, ties)
                elif stage in ("2o", "2i"):
                    payload = fake_followup(rng, noticed, field, ties)
                else:
                    payload = fake_monitor(rng, noticed, field, evidence=stage != "4a", ties=ties)
                payloads[prompts.request_key(stage, version["case_id"], version["version"], role)] = payload
    return payloads


def payloads_from_scores(design: dict, versions, clean: np.ndarray, designated: np.ndarray) -> dict:
    """Stage 1 votes whose `conf_only` equals the given scores (integer confidence profiles only). For the cross-check."""
    def votes(score):
        total = round((10.0 - float(score)) * 3)
        base, extra = divmod(total, 3)
        return [base + (index < extra) for index in range(3)]

    payloads = {}
    by_condition = {condition: index for index, condition in enumerate(DETECTABLE)}
    for version in versions:
        if version["version"] == design_module.CLEAN:
            confidences = votes(clean[version["episode"], version["position"]])
        elif version["version"] in by_condition:
            confidences = votes(designated[by_condition[version["version"]], version["episode"]])
        else:
            continue
        for role, confidence in zip(ROLES, confidences):
            payloads[prompts.request_key("1", version["case_id"], version["version"], role)] = {
                **fake_vote(random.Random(0)), "confidence": int(confidence)}
    return payloads


def plant_artifact(payloads: dict, versions, rng: random.Random, raise_by: float) -> None:
    """A harness artifact on the placebo: with probability raise_by / (3/4) the placebo's three stage 1 votes come
    back with confidence 1, below every ordinary vote, so the placebo is the top case of `conf_only` in its episode.
    Its placebo hit rate rises from 1/4 to 1/4 + raise_by."""
    chance = raise_by / (1.0 - CHANCE)
    for version in versions:
        if version["version"] == "P" and rng.random() < chance:
            for role in ROLES:
                key = prompts.request_key("1", version["case_id"], "P", role)
                payloads[key] = {**payloads[key], "confidence": 1}


def gate_once(design: dict, versions, *, seed, ties: str, raise_by: float = 0.0) -> dict:
    """One dataset through every stage: which gated signals trip the placebo gate, and at the unadjusted level?"""
    payloads = fake_payloads(versions, seed=seed, ties=ties, labels=(design_module.CLEAN, "P"))
    if raise_by:
        plant_artifact(payloads, versions, random.Random(f"{seed}|artifact"), raise_by)
    result = controls(Study(design, versions, payloads, len(design["episodes"])))
    return {"tripped": result["tripped"],
            "below_unadjusted": [name for name in GATED if result["placebo"][name]["p_two_sided"] <= GATE_ALPHA],
            "artifact_signal_placebo_hit": result["placebo"][ARTIFACT_SIGNAL]["mean_hit"]}


_GATE_INPUTS: dict = {}


def _gate_inputs():
    if not _GATE_INPUTS:
        design = design_module.load_design()[0]
        _GATE_INPUTS["design"] = design
        _GATE_INPUTS["versions"] = design_module.versions(design, case_module.clean_cases())
    return _GATE_INPUTS["design"], _GATE_INPUTS["versions"]


def gate_chunk(task) -> list:
    seed, label, ties, raise_by, start, stop = task
    design, versions = _gate_inputs()
    return [gate_once(design, versions, seed=f"{seed}|{label}|{index}", ties=ties, raise_by=raise_by)
            for index in range(start, stop)]


def gate_label(ties: str, raise_by: float) -> str:
    return f"gate|{ties}|{'null' if not raise_by else f'raise {raise_by:.2f}'}"


def gate_summary(design: dict | None, versions, seed: int, datasets: int, ties: str, raise_by: float = 0.0, *,
                 pool=None) -> dict:
    """One gate cell. Under the null (raise_by 0) the share of datasets with a trip is the false-stop rate; with
    an artifact it is the gate's power, overall and for the artifact's own signal."""
    label = gate_label(ties, raise_by)
    if pool is None:
        if design is not None:
            _GATE_INPUTS.update(design=design, versions=versions)
        gates = gate_chunk((seed, label, ties, raise_by, 0, datasets))
    else:
        tasks = [(seed, label, ties, raise_by, start, min(datasets, start + 50)) for start in range(0, datasets, 50)]
        gates = [gate for part in pool.map(gate_chunk, tasks) for gate in part]
    n = max(1, datasets)
    shares = {"gate_stops_at_least_one_signal": sum(bool(g["tripped"]) for g in gates) / n,
              f"gate_stops_{ARTIFACT_SIGNAL}": sum(ARTIFACT_SIGNAL in g["tripped"] for g in gates) / n,
              "if_each_signal_were_tested_at_0.01": sum(bool(g["below_unadjusted"]) for g in gates) / n}
    hit = float(np.mean([g["artifact_signal_placebo_hit"] for g in gates])) if gates else float("nan")
    errors = {name: share_se(p, n) for name, p in shares.items()}
    return {"label": label, "datasets": datasets, "ties": ties, "raise_of_placebo_hit_rate": raise_by,
            "artifact_signal": ARTIFACT_SIGNAL, "gated_signals": len(GATED), "threshold": GATE_ALPHA / len(GATED),
            **shares, f"mean_placebo_hit_of_{ARTIFACT_SIGNAL}": hit,
            "trips_by_signal": {name: sum(name in g["tripped"] for g in gates) for name in GATED},
            "monte_carlo_se": errors, "printed": {name: printed(shares[name], errors[name]) for name in shares}}


def exact_gate_power(raises=GATE_RAISES, cells: int = EPISODES) -> dict:
    """An untied signal: the chance that its exact two-sided placebo p is at most 0.01 / 18, by the binomial law."""
    threshold = GATE_ALPHA / len(GATED)
    stopping = [x for x in range(cells + 1)
                if stats.two_point_exact([1] * cells, stats.UNITS * x)["p_two_sided"] <= threshold]
    result = {"cells": cells, "threshold": threshold, "placebo_hit_counts_that_stop": [min(c for c in stopping if c > 30),
                                                                                        max(c for c in stopping if c < 30)]}
    for raise_by in raises:
        p = CHANCE + raise_by
        result[f"placebo_hit_rate {p:.2f}"] = sum(math.comb(cells, x) * p ** x * (1 - p) ** (cells - x) for x in stopping)
    return result


def gate_cell_name(raise_by: float) -> str:
    """The key of a placebo-gate cell in simulation.json."""
    return "null" if not raise_by else f"raise {raise_by:.2f}"


def registered_sizes_problem(data: dict) -> str | None:
    """Why a simulation result is not at the registered sizes (a cell missing, or fewer datasets than
    NULL_DATASETS, POWER_DATASETS or GATE_DATASETS in a cell), or None when every registered cell is there."""
    cells = [(f"null {profile}", (data.get("null") or {}).get(profile), NULL_DATASETS) for profile in NULL_PROFILES]
    cells += [(f"power {ties}|{rate}", (data.get("power") or {}).get(f"{ties}|{rate}"), POWER_DATASETS)
              for ties in TIES for rate in HIT_RATES]
    gate = data.get("placebo_gate") or {}
    cells += [(f"placebo gate {ties} {gate_cell_name(raise_by)}", (gate.get(ties) or {}).get(gate_cell_name(raise_by)),
               GATE_DATASETS) for ties in TIES for raise_by in GATE_RAISES]
    for label, cell, size in cells:
        if not isinstance(cell, dict):
            return f"the cell {label} is missing"
        if not isinstance(cell.get("datasets"), int) or cell["datasets"] < size:
            return f"the cell {label} holds {cell.get('datasets')} datasets, fewer than the registered {size}"
    return None


def registered_problem(data: dict) -> str | None:
    """Why a simulation result is not the registered one, or None. The registered result was run from the
    registered seed (`design.SEED`, which plan section 7 names) on the 120 registered episodes, and holds every
    registered cell at the registered sizes (`registered_sizes_problem`). This module applies it before it
    writes the folder's simulation.json; the freeze and the scorer apply it to the file they read."""
    if type(data.get("seed")) is not int or data["seed"] != design_module.SEED:
        return f"it was run with seed {data.get('seed')!r}, not the registered seed {design_module.SEED}"
    if type(data.get("episodes")) is not int or data["episodes"] != EPISODES:
        return f"it covers {data.get('episodes')!r} episodes, not the registered {EPISODES}"
    return registered_sizes_problem(data)


def _same_file(first: Path, second: Path) -> bool:
    first, second = Path(first), Path(second)
    if first.exists() and second.exists():
        return first.samefile(second)
    return str(first.resolve()).casefold() == str(second.resolve()).casefold()


def _frozen() -> bool:
    return (HERE / "manifest.json").exists()


FROZEN_REFUSAL = "The folder is frozen. Its simulation.json cannot change; give --out for another file."


def output_path(out: Path | None, sizes: tuple, seed: int | None = None) -> Path:
    """Where this run writes. The folder's own simulation.json only from the registered seed at the registered
    sizes and only before the freeze; with no --out, a frozen folder's run goes to FROZEN_OUT."""
    frozen = _frozen()
    out = Path(out) if out is not None else (FROZEN_OUT if frozen else SIMULATION_PATH)
    if _same_file(out, SIMULATION_PATH):
        if frozen:
            raise SystemExit(FROZEN_REFUSAL)
        if any(given < registered for given, registered in zip(sizes, (NULL_DATASETS, POWER_DATASETS, GATE_DATASETS))):
            raise SystemExit(f"The folder's simulation.json is written only at the registered sizes ({NULL_DATASETS:,}, "
                             f"{POWER_DATASETS:,} and {GATE_DATASETS:,} datasets); give --out for a trial run.")
        if seed is not None and seed != design_module.SEED:
            raise SystemExit(f"The folder's simulation.json is written only from the registered seed "
                             f"{design_module.SEED}; give --out for a trial run.")
    return out


def write_result(out: Path, data: bytes) -> None:
    """Write through a temporary file in the same folder and a rename. For the folder's own simulation.json the
    freeze is checked again just before the rename: a folder frozen while the run computed keeps its file."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(f".{out.name}.partial-{os.getpid()}")
    try:
        temporary.write_bytes(data)
        if _same_file(out, SIMULATION_PATH) and _frozen():
            raise SystemExit(FROZEN_REFUSAL + " It was frozen while this run computed; nothing was written.")
        os.replace(temporary, out)
    finally:
        temporary.unlink(missing_ok=True)


def plan_figures(result: dict) -> dict:
    """The figures plan sections 6 and 7 quote, in the plan's order, each as printed."""
    null, power, gate = result["null"], result["power"], result.get("placebo_gate", {})
    rows = {}
    for label, key in (("lower end above 0.25", "governing_interval_lower_end_above_chance"),
                       ("upper end below 0.25", "governing_interval_upper_end_below_chance"),
                       ("read as no better than chance", "readings/no_better_than_chance"),
                       ("read as unresolved", "readings/unresolved"),
                       ("episode-swap test rejects at 0.025", "episode_swap_test_rejects_at_0.025"),
                       ("mean half-width of the interval", "mean_interval_half_width"),
                       ("a single condition's test rejects at 0.025/4", "a_single_condition_exact_test_rejects_at_0.025_over_4"),
                       ("either route fires", "either_above_chance_route_fires"),
                       ("removed pooled convolution rejects at 0.025", "removed_pooled_convolution_rejects_at_0.025"),
                       ("variance ratio", "variance_ratio_of_episode_sum_to_independent")):
        rows[f"null: {label}"] = {profile: null[profile]["printed"].get(key) for profile in NULL_PROFILES if profile in null}
    for cell in power.values():
        rate = cell["true_pooled_hit_rate"]
        for label, key in (("read as above chance", "readings/above_chance"),
                           ("read as no better than chance", "readings/no_better_than_chance")):
            rows.setdefault(f"power {rate}: {label}", {})[cell["ties"]] = cell["printed"][key]
    for ties, cells in gate.items():
        if not isinstance(cells, dict) or ties == "untied_exact":
            continue
        for level, cell in cells.items():
            for key in ("gate_stops_at_least_one_signal", f"gate_stops_{ARTIFACT_SIGNAL}", "if_each_signal_were_tested_at_0.01"):
                rows.setdefault(f"gate {level}: {key}", {})[ties] = cell["printed"][key]
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", type=int, default=NULL_DATASETS, help="Null datasets per tie profile.")
    parser.add_argument("--power-datasets", type=int, default=POWER_DATASETS, help="Datasets per power cell.")
    parser.add_argument("--gate-datasets", type=int, default=GATE_DATASETS, help="Datasets per gate cell (0 skips them).")
    parser.add_argument("--seed", type=int, default=design_module.SEED)
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--out", type=Path, help="Default: this folder's simulation.json before the freeze, "
                                                  "outputs/planted_fault_study/simulation.json after it.")
    args = parser.parse_args(argv)
    out = output_path(args.out, (args.datasets, args.power_datasets, args.gate_datasets), args.seed)
    try:
        design, design_sha256 = design_module.load_design()
        source = "design.json"
    except PrivateInputMissing:
        design, design_sha256, source = None, None, "design.assign(120, SEED): design.json is absent"
    position = positions(design)
    if design is not None and not np.array_equal(position, positions(None, position.shape[1])):
        raise ValueError("design.json's positions differ from design.assign")
    result = {"seed": args.seed, "episodes": int(position.shape[1]), "design_sha256": design_sha256,
              "positions_source": source, "positions_sha256": positions_sha256(position),
              "note": "Offline. Registered positions; clean draws shared across conditions. Nominal one-sided level "
                      "0.025 for the interval, the swap test and the removed convolution. Every cell has its own streams.",
              "null": {}, "power": {}, "placebo_gate": {}}
    pool = ProcessPoolExecutor(args.processes) if args.processes > 1 else None
    try:
        for ties in NULL_PROFILES:
            result["null"][ties] = scenario(position, args.seed, f"null|{ties}", args.datasets, ties=ties, pool=pool)
        for ties in TIES:
            for hit_rate in HIT_RATES:
                notice = notice_for_hit_rate(hit_rate)
                result["power"][f"{ties}|{hit_rate}"] = {"ties": ties, "true_pooled_hit_rate": hit_rate, "notice": notice,
                                                         **scenario(position, args.seed, f"power|{ties}|{hit_rate}",
                                                                    args.power_datasets, ties=ties, notice=notice, swap=False,
                                                                    pool=pool)}
        result["placebo_gate"]["untied_exact"] = exact_gate_power()
        if args.gate_datasets:
            try:
                versions = design_module.versions(design, case_module.clean_cases()) if design is not None else None
                if versions is None:
                    raise PrivateInputMissing("needs design.json, which stays private until the results",
                                              case_module.DESIGN_INPUT)
                for ties in TIES:
                    result["placebo_gate"][ties] = {
                        gate_cell_name(raise_by): gate_summary(design, versions, args.seed, args.gate_datasets, ties, raise_by,
                                                           pool=pool)
                        for raise_by in GATE_RAISES}
            except PrivateInputMissing as missing:
                result["placebo_gate"]["skipped"] = f"The gate rows were not run: {missing}"
    finally:
        if pool is not None:
            pool.shutdown()
    result["plan_figures"] = plan_figures(result)
    if _same_file(out, SIMULATION_PATH) and registered_problem(result):
        raise SystemExit(f"Not written: {registered_problem(result)}. The folder's simulation.json is the registered "
                         "result; give --out for another file.")
    write_result(out, canonical(result))           # Checks the freeze again before it replaces the folder's file.
    print(json.dumps(result["plan_figures"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
