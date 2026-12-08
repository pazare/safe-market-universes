"""Inference for the planted-fault study (analysis plan sections 5 and 6). Standard library plus numpy.

Hits live on a lattice of twelfths: 1/k credit for a k-way tie at the top gives 12, 6, 4 or 3
units, a miss gives 0, and a cell with a missing response is the constant 3 (one quarter).
"""
from __future__ import annotations

import functools
import math
import random
from fractions import Fraction
from math import comb

import numpy as np

UNITS = 12
MISSING_UNITS = 3
TOLERANCE = 1e-12                  # Scores closer than this are tied (plan section 5, absolute tolerance).


# --- Student t. `_betacf`, `_betainc`, `t_cdf` and `t_quantile` are copied from
# --- report/human_free_study_v2/inference.py (Experiment 1), unchanged.
def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 1000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            return h
    raise ArithmeticError("Incomplete beta continued fraction did not converge")


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(value: float, df: int) -> float:
    """Student t cumulative distribution function."""
    if type(df) is not int or df < 1:
        raise ValueError("Degrees of freedom must be a positive integer")
    if math.isinf(value):
        return 1.0 if value > 0 else 0.0
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + value * value))
    return 1.0 - tail if value > 0 else tail


def t_quantile(probability: float, df: int) -> float:
    """Inverse Student t by bisection, to an absolute tolerance of 1e-12."""
    if not 0.0 < probability < 1.0:
        raise ValueError("Probability must lie strictly between 0 and 1")
    if probability == 0.5:
        return 0.0
    if probability < 0.5:
        return -t_quantile(1.0 - probability, df)
    low, high = 0.0, 1.0
    while t_cdf(high, df) < probability:
        high *= 2.0
    for _ in range(200):
        mid = (low + high) / 2.0
        if t_cdf(mid, df) < probability:
            low = mid
        else:
            high = mid
        if high - low < 1e-13:
            break
    return (low + high) / 2.0


@functools.lru_cache(maxsize=None)
def t_critical(level: float, df: int) -> float:
    """The two-sided critical value of Student t, computed once per level and degrees of freedom."""
    return t_quantile(0.5 + level / 2.0, df)


def t_summary(values, *, null: float = 0.0, level: float = 0.95) -> dict:
    """Mean, standard error and t interval of independent units (episodes)."""
    values = [float(v) for v in values]
    n = len(values)
    mean = math.fsum(values) / n
    if n < 2:
        return {"n": n, "mean": mean, "se": None, "ci95": None, "t": None, "p_two_sided": None, "p_greater": None}
    se = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (n - 1) / n)
    critical = t_critical(level, n - 1)
    if se == 0.0:
        statistic = 0.0 if mean == null else math.copysign(math.inf, mean - null)
    else:
        statistic = (mean - null) / se
    upper = 1.0 - t_cdf(statistic, n - 1)
    return {"n": n, "mean": mean, "se": se, "df": n - 1, "ci95": [mean - critical * se, mean + critical * se],
            "t": statistic, "p_two_sided": min(1.0, 2.0 * min(upper, 1.0 - upper)), "p_greater": upper}


# --- Hits.
def classes(values) -> list:
    """Integer rank classes, ascending. Values closer than the absolute tolerance share a class. None stays None."""
    present = sorted({float(value) for value in values if value is not None})
    ranks, rank, previous = {}, -1, None
    for value in present:
        if previous is None or value - previous > TOLERANCE:
            rank += 1
        ranks[value], previous = rank, value
    return [None if value is None else ranks[float(value)] for value in values]


def representatives(values) -> list:
    """Each value replaced by the smallest member of its tolerance class (`classes`). None stays None.

    Tables that sort, count or compare scores across many draws (catch rates, AUROC) use these, so
    that two scores closer than the tolerance count as one value there too, as they do in the hit.
    """
    keys = classes(values)
    smallest: dict = {}
    for key, value in zip(keys, values):
        if key is not None:
            smallest[key] = min(float(value), smallest.get(key, math.inf))
    return [None if key is None else smallest[key] for key in keys]


def hit_units(scores, designated: int) -> tuple[int, int]:
    """(hit in twelfths, k) for one episode and condition. k is 0 when a score is missing."""
    keys = classes(scores)
    if any(key is None for key in keys):
        return MISSING_UNITS, 0
    top = max(keys)
    k = sum(key == top for key in keys)
    return (UNITS // k if keys[designated] == top else 0), k


def average_ranks(scores) -> list[float] | None:
    """Rank of each score among the four, ties sharing their mean rank. None when a score is missing."""
    keys = classes(scores)
    if any(key is None for key in keys):
        return None
    return [sum(other < key for other in keys) + (sum(other == key for other in keys) - 1) / 2.0 for key in keys]


# --- Exact per-condition test from the designated positions (plan section 6). Valid for ONE condition at a time:
# --- pooled over conditions that share clean draws it rejects too often (see simulate.py).
def two_point_exact(ks, observed_units: int, *, exact: bool = True) -> dict:
    """Law of the summed hits when each cell is 12/k with probability k/4 and 0 otherwise.

    `ks` holds one k per cell (0 for a cell with a missing response, which is the constant 3).
    Cells with the same k are binomial, so the law is the convolution of three binomials on
    the lattice. With `exact` the tail sums are integer arithmetic over the denominator 4^n.
    """
    counts = [sum(k == value for k in ks) for value in range(5)]
    if sum(counts) != len(ks):
        raise ValueError("k must be 0, 1, 2, 3 or 4")
    constant = MISSING_UNITS * (counts[0] + counts[4])
    n1, n2, n3 = counts[1], counts[2], counts[3]
    if exact:
        law = {0: 1}
        for n, step, win, lose in ((n1, 12, 1, 3), (n2, 6, 2, 2), (n3, 4, 3, 1)):
            part = {step * a: comb(n, a) * win ** a * lose ** (n - a) for a in range(n + 1)}
            updated: dict[int, int] = {}
            for value, weight in law.items():
                for shift, other in part.items():
                    updated[value + shift] = updated.get(value + shift, 0) + weight * other
            law = updated
        denominator = 4 ** (n1 + n2 + n3)
        target = observed_units - constant
        upper = Fraction(sum(w for v, w in law.items() if v >= target), denominator)
        lower = Fraction(sum(w for v, w in law.items() if v <= target), denominator)
        mean = Fraction(sum(v * w for v, w in law.items()), denominator) + constant
        upper, lower, mean = float(upper), float(lower), float(mean)
    else:
        pmf = np.ones(1)                                    # Floating point, on a grid of two twelfths.
        for n, step, p in ((n1, 6, 0.25), (n2, 3, 0.5), (n3, 2, 0.75)):
            part = np.zeros(step * n + 1)
            part[::step] = [comb(n, a) * p ** a * (1 - p) ** (n - a) for a in range(n + 1)]
            pmf = np.convolve(pmf, part)
        target = observed_units - constant
        index = np.arange(len(pmf)) * 2
        upper, lower = float(pmf[index >= target].sum()), float(pmf[index <= target].sum())
        mean = float((pmf * index).sum()) + constant
    return {"cells": len(ks), "cells_tied_or_missing": len(ks) - n1, "observed_mean_hit": observed_units / UNITS / max(1, len(ks)),
            "null_mean_hit": mean / UNITS / max(1, len(ks)), "p_greater_or_equal": min(1.0, upper),
            "p_less_or_equal": min(1.0, lower), "p_two_sided": min(1.0, 2.0 * min(upper, lower))}


# --- Exact episode-swap permutation test: valid when conditions share the clean draws of an episode.
def swap_law(clean, designated) -> tuple[dict[int, int], int, int]:
    """Null law of one episode's summed hits over several conditions that share clean draws.

    `clean` holds the four clean scores. `designated` is a list of (position, score), one per
    condition. Under the intersection null (no fault type changes the response distribution) a
    designated draw is exchangeable with the clean draw of its own case, so every choice of
    "which draw of each case plays the clean role" is equally likely: 16 patterns when each case
    has one designated draw. The missing-cell rule is applied again inside every pattern: a cell
    is one quarter when its designated draw is missing or when one of the other three cases has
    a missing draw in the clean role. Returns ({units: count}, patterns, observed units).
    """
    values = classes(list(clean) + [score for _, score in designated])
    draws = [list(values[j:j + 1]) for j in range(4)]
    for index, (position, _) in enumerate(designated):
        draws[position].append(values[4 + index])
    law: dict[int, int] = {}
    observed = None
    sizes = [len(group) for group in draws]
    for choice in np.ndindex(*sizes):
        chosen = [draws[j][choice[j]] for j in range(4)]
        total = 0
        for j in range(4):
            others = [chosen[i] for i in range(4) if i != j]
            top = None if any(value is None for value in others) else max(others)
            for index, value in enumerate(draws[j]):
                if index == choice[j]:
                    continue
                if value is None or top is None:
                    total += MISSING_UNITS
                elif value > top:
                    total += UNITS
                elif value == top:
                    total += UNITS // (others.count(top) + 1)
        law[total] = law.get(total, 0) + 1
        if not any(choice):
            observed = total
    return law, math.prod(sizes), observed


def swap_exact(episodes, *, exact: bool = True) -> dict:
    """Convolve the episode laws of `swap_law`. `episodes` is a list of (clean, designated)."""
    laws = [swap_law(clean, designated) for clean, designated in episodes]
    observed = sum(item[2] for item in laws)
    if exact:
        total: dict[int, int] = {0: 1}
        denominator = 1
        for law, size, _ in laws:
            denominator *= size
            updated: dict[int, int] = {}
            for value, weight in total.items():
                for shift, count in law.items():
                    updated[value + shift] = updated.get(value + shift, 0) + weight * count
            total = updated
        upper = float(Fraction(sum(w for v, w in total.items() if v >= observed), denominator))
        lower = float(Fraction(sum(w for v, w in total.items() if v <= observed), denominator))
        mean = float(Fraction(sum(v * w for v, w in total.items()), denominator))
    else:
        length = 1 << (max(1, sum(max(law) for law, _, _ in laws)).bit_length() + 1)
        matrix = np.zeros((len(laws), length))
        for row, (law, size, _) in enumerate(laws):
            for value, count in law.items():
                matrix[row, value] = count / size
        pmf = np.fft.irfft(np.prod(np.fft.rfft(matrix, axis=1), axis=0), n=length).clip(min=0.0)
        index = np.arange(length)
        upper, lower = float(pmf[index >= observed].sum()), float(pmf[index <= observed].sum())
        mean = float((pmf * index).sum())
    cells = sum(len(designated) for _, designated in episodes)
    return {"cells": cells, "observed_mean_hit": observed / UNITS / max(1, cells), "null_mean_hit": mean / UNITS / max(1, cells),
            "p_greater_or_equal": min(1.0, upper), "p_less_or_equal": min(1.0, lower),
            "p_two_sided": min(1.0, 2.0 * min(upper, lower))}


# --- CR1 interval. `cluster_t` is copied from report/human_free_study_v2/inference.py (Experiment 1), unchanged.
def cluster_t(cluster_totals, cluster_sizes, *, scale: float = 100.0, level: float = 0.95) -> dict:
    """CR1 interval for a mean of unit differences clustered by market start date.

    estimate = sum_d T_d / N, with T_d the sum of unit differences on date d, n_d the
    number of units on date d and N = sum_d n_d.
    SE^2 = (G / (G - 1)) * sum_d (T_d - n_d * estimate)^2 / N^2, with G clusters.
    The reference distribution is Student t with G - 1 degrees of freedom.
    """
    totals = [float(x) for x in cluster_totals]
    sizes = [float(x) for x in cluster_sizes]
    if len(totals) != len(sizes) or not totals or any(n <= 0 for n in sizes):
        raise ValueError("Each cluster needs one total and a positive size")
    groups, units = len(totals), sum(sizes)
    estimate = sum(totals) / units
    result = {"estimate": scale * estimate, "clusters": groups, "units": units, "method": "CR1 over clusters, Student t"}
    if groups < 2:
        result.update({"se": None, "df": None, "t_critical": None, "ci95": None, "t": None,
                       "p_one_sided_greater": None, "p_one_sided_less": None})
        return result
    df = groups - 1
    ss = sum((t - n * estimate) ** 2 for t, n in zip(totals, sizes))
    se = math.sqrt(groups / df * ss) / units
    critical = t_quantile(0.5 + level / 2.0, df)
    if se == 0.0:
        statistic = 0.0 if estimate == 0.0 else math.copysign(math.inf, estimate)
    else:
        statistic = estimate / se
    upper_tail = 1.0 - t_cdf(statistic, df)
    result.update({
        "se": scale * se, "df": df, "t_critical": critical,
        "ci95": [scale * (estimate - critical * se), scale * (estimate + critical * se)],
        "t": statistic, "p_one_sided_greater": upper_tail, "p_one_sided_less": 1.0 - upper_tail,
    })
    return result


def clustered_interval(values, labels) -> dict:
    """CR1 interval for the mean of per-episode values, clustered by a label (instrument or start date)."""
    groups: dict = {}
    for value, label in zip(values, labels):
        groups.setdefault(label, []).append(float(value))
    result = cluster_t([sum(g) for g in groups.values()], [len(g) for g in groups.values()], scale=1.0)
    return {"estimate": result["estimate"], "ci95": result["ci95"], "clusters": result["clusters"], "df": result["df"]}


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for the 2 x 2 table with rows (a, b) and (c, d): tables no more likely than
    the observed one."""
    row, column, total = a + b, a + c, a + b + c + d
    if total == 0 or row in (0, total) or column in (0, total):
        return 1.0

    def log_probability(x: int) -> float:
        return (math.lgamma(row + 1) - math.lgamma(x + 1) - math.lgamma(row - x + 1)
                + math.lgamma(total - row + 1) - math.lgamma(column - x + 1) - math.lgamma(total - row - column + x + 1)
                - math.lgamma(total + 1) + math.lgamma(column + 1) + math.lgamma(total - column + 1))

    low, high = max(0, row + column - total), min(row, column)
    observed = log_probability(a)
    return min(1.0, math.fsum(math.exp(log_probability(x)) for x in range(low, high + 1)
                              if log_probability(x) <= observed + 1e-9))


# --- Multiplicity and paired checks.
def holm(p_values: dict) -> dict:
    """Holm step-down adjusted p-values."""
    ordered = sorted(p_values, key=lambda name: p_values[name])
    adjusted, running = {}, 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def sign_flip(differences, *, draws: int = 100_000, seed: int = 20261207) -> dict:
    """Two-sided sign-flip test of a zero mean difference. Monte Carlo with a fixed seed."""
    values = np.asarray([float(d) for d in differences])
    observed = abs(values.sum())
    rng = np.random.default_rng(seed)
    exceed = 0
    for start in range(0, draws, 10_000):
        signs = rng.integers(0, 2, size=(min(10_000, draws - start), len(values))) * 2 - 1
        exceed += int((np.abs(signs @ values) >= observed - 1e-12).sum())
    return {"p_two_sided": (exceed + 1) / (draws + 1), "draws": draws, "seed": seed}


def bootstrap_indices(units: int, *, draws: int, seed: int) -> np.ndarray:
    """Episode bootstrap: `draws` resamples of the episode indices, fixed by the seed."""
    return np.random.default_rng(seed).integers(0, units, size=(draws, units))


def percentile_interval(values, level: float = 0.95):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if not len(values):
        return None
    return [float(np.quantile(values, (1 - level) / 2)), float(np.quantile(values, 1 - (1 - level) / 2))]


def seeded(seed: int, label: str) -> random.Random:
    return random.Random(f"{seed}|{label}")
