"""Inference for the human-free study, revision 2. Standard library only.

Decision rule: a CR1 cluster-robust interval over the market start dates with a
Student t reference (clusters minus one degrees of freedom). Supporting statistic:
the exact within-stratum randomization p-value, computed by convolution with
integer arithmetic (no Monte Carlo, no seed). Sensitivities: the percentile
moving-block bootstrap that revision 1 used as its decision rule.
"""
from __future__ import annotations

import math
from fractions import Fraction
from math import comb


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


def exact_randomization(cells) -> dict:
    """Exact one-sided randomization p-values for a flag-yield statistic.

    Each cell is (n, m, t, step, k_observed): a set of n exchangeable cases of which m
    are wrong, carrying t tied top-score flags that each add `step` integer grid units
    when they land on a wrong case, with k_observed of them on wrong cases in the data.
    Under an independent uniform permutation of the scores inside every cell, the number
    of flags on wrong cases is hypergeometric. The law of the total is their convolution,
    kept as exact integers over the common denominator prod C(n, t).

    Target: the sharp null for this finite cohort (scores exchangeable inside each cell).
    It says nothing about a population of market periods.
    """
    distribution = {0: 1}
    denominator = 1
    observed = 0
    informative = 0
    for n, m, t, step, k_observed in cells:
        for value in (n, m, t, step, k_observed):
            if type(value) is not int or value < 0:
                raise ValueError("Cells need nonnegative integers")
        if m > n or t > n or k_observed > min(m, t) or k_observed < max(0, t - (n - m)):
            raise ValueError("Impossible cell")
        observed += k_observed * step
        if t == 0:
            continue
        law = {k * step: comb(m, k) * comb(n - m, t - k)
               for k in range(max(0, t - (n - m)), min(m, t) + 1)}
        denominator *= comb(n, t)
        informative += len(law) > 1
        updated: dict[int, int] = {}
        for value, count in distribution.items():
            for shift, weight in law.items():
                key = value + shift
                updated[key] = updated.get(key, 0) + count * weight
        distribution = updated
    upper = sum(count for value, count in distribution.items() if value >= observed)
    lower = sum(count for value, count in distribution.items() if value <= observed)
    mean = Fraction(sum(value * count for value, count in distribution.items()), denominator)
    return {
        "p_one_sided_greater_or_equal": float(Fraction(upper, denominator)),
        "p_one_sided_less_or_equal": float(Fraction(lower, denominator)),
        "observed_grid_units": observed, "null_mean_grid_units": float(mean),
        "informative_cells": informative,
        "method": "Exact convolution of within-cell hypergeometric laws. No Monte Carlo and no seed.",
        "target": "Sharp null for this finite cohort. Supporting statistic. The CR1 t interval governs.",
    }


def block_bootstrap_intervals(differences, date_indices, draws_by_length, *, scale: float = 100.0) -> dict:
    """Percentile circular moving-block intervals, identical in arithmetic to revision 1.

    `draws_by_length` comes from the pinned `_draw_blocks`. These are labelled
    sensitivities. Their measured one-sided null rejection rates at a nominal 2.5%
    are stored in NULL_REJECTION_AT_NOMINAL_2_5_PERCENT.
    """
    totals = [sum(differences[i] for i in group) for group in date_indices]
    sizes = [len(group) for group in date_indices]
    intervals = {}
    for length, draws in draws_by_length.items():
        estimates = sorted(sum(totals[j] for j in draw) / sum(sizes[j] for j in draw) for draw in draws)
        intervals[str(length)] = (
            [scale * estimates[round((len(estimates) - 1) * q)] for q in (0.025, 0.975)] if estimates else None
        )
    return intervals


# Measured before any vote by three independent simulations on this cohort's date structure (the
# statistics review, its refutation, and the researcher session, all on 2026-12-07). One-sided rate
# at which an endpoint excluded zero under a true zero effect, nominal 2.5%.
NULL_REJECTION_AT_NOMINAL_2_5_PERCENT = {
    "1": "3.5% to 4.2%", "2": "4.5% to 5.8%", "4": "6.9% to 8.1%", "cr1_t": "2.0% to 3.2%",
}


def exact_multinomial_uniform_p(counts) -> float:
    """Exact multinomial test of equal cell probabilities.

    p = total probability of all outcomes no more probable than the observed one.
    """
    counts = [int(c) for c in counts]
    cells, total = len(counts), sum(counts)
    if cells < 2 or any(c < 0 for c in counts):
        raise ValueError("Need at least two nonnegative counts")
    if total == 0:
        return 1.0
    log_base = -total * math.log(cells) + math.lgamma(total + 1)

    def log_probability(outcome):
        return log_base - sum(math.lgamma(c + 1) for c in outcome)

    observed = log_probability(counts)
    p_value = 0.0

    def walk(prefix, remaining):
        nonlocal p_value
        if len(prefix) == cells - 1:
            current = log_probability(prefix + [remaining])
            if current <= observed + 1e-9:
                p_value += math.exp(current)
            return
        for value in range(remaining + 1):
            walk(prefix + [value], remaining - value)

    walk([], total)
    return min(1.0, p_value)
