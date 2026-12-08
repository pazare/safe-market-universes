"""Contract tests for the decision interval, the exact randomization p-value and the sensitivities."""
import itertools
import math
import random
from fractions import Fraction

import pytest

from inference import (
    block_bootstrap_intervals, cluster_t, exact_multinomial_uniform_p, exact_randomization, t_cdf, t_quantile,
)
from src.benchmark.prospective_scoring import _draw_blocks, _paired_contrast, _top_weights


@pytest.mark.parametrize("df, expected", [(1, 12.706204736), (2, 4.302652730), (15, 2.131449546), (30, 2.042272456)])
def test_student_t_quantiles_match_published_values(df, expected):
    assert t_quantile(0.975, df) == pytest.approx(expected, abs=1e-8)
    assert t_cdf(t_quantile(0.975, df), df) == pytest.approx(0.975, abs=1e-10)
    assert t_quantile(0.025, df) == pytest.approx(-expected, abs=1e-8)
    assert t_cdf(0.0, df) == 0.5


def test_cluster_interval_reproduces_the_cr1_formula_by_hand():
    totals, sizes = [2.0, 0.0, 1.0, -1.0], [2, 1, 2, 3]
    result = cluster_t(totals, sizes, scale=100.0)
    estimate = sum(totals) / 8
    se = math.sqrt(4 / 3 * sum((t - n * estimate) ** 2 for t, n in zip(totals, sizes))) / 8
    assert result["estimate"] == pytest.approx(25.0)
    assert result["se"] == pytest.approx(100 * se)
    assert result["df"] == 3 and result["t_critical"] == pytest.approx(3.182446305, abs=1e-8)
    assert result["ci95"] == pytest.approx([100 * (estimate - 3.182446305 * se), 100 * (estimate + 3.182446305 * se)])
    assert result["p_one_sided_greater"] == pytest.approx(1 - t_cdf(estimate / se, 3))


def test_cluster_interval_with_equal_sizes_is_a_one_sample_t_test_on_date_means():
    means = [0.10, -0.05, 0.20, 0.00, 0.15, 0.05, -0.10, 0.25]
    result = cluster_t([8 * m for m in means], [8] * 8, scale=1.0)
    average = sum(means) / 8
    sd = math.sqrt(sum((m - average) ** 2 for m in means) / 7)
    assert result["estimate"] == pytest.approx(average)
    assert result["se"] == pytest.approx(sd / math.sqrt(8))


def test_cluster_interval_handles_zero_variance_and_a_single_cluster():
    flat = cluster_t([1.0, 1.0, 1.0], [2, 2, 2], scale=100.0)
    assert flat["se"] == 0 and flat["ci95"] == [50.0, 50.0] and flat["p_one_sided_greater"] == 0.0
    null = cluster_t([0.0, 0.0], [3, 3])
    assert null["t"] == 0.0 and null["p_one_sided_greater"] == pytest.approx(0.5)
    single = cluster_t([1.0], [4])
    assert single["estimate"] == 25.0 and single["ci95"] is None


def brute_force(queues):
    """Enumerate every within-queue permutation of the scores. queues: [(scores, errors)]."""
    laws = []
    for scores, errors in queues:
        law = {}
        for order in itertools.permutations(scores):
            value = Fraction(0)
            for weight, error in zip(_top_weights(list(order)), errors):
                value += Fraction(weight).limit_denominator(12) * error
            law[value] = law.get(value, 0) + 1
        laws.append(law)
    total = {Fraction(0): Fraction(1)}
    for law in laws:
        size = sum(law.values())
        updated = {}
        for a, p in total.items():
            for b, count in law.items():
                updated[a + b] = updated.get(a + b, 0) + p * Fraction(count, size)
        total = updated
    return total


def test_exact_randomization_equals_brute_force_enumeration():
    rng = random.Random(4)
    queues = []
    for _ in range(5):
        scores = [rng.choice([0.4, 0.45, 0.5]) for _ in range(4)]
        errors = [rng.randint(0, 1) for _ in range(4)]
        queues.append((scores, errors))
    cells, observed = [], Fraction(0)
    for scores, errors in queues:
        weights = _top_weights(scores)
        tied = sum(w > 0 for w in weights)
        on_wrong = sum(e for w, e in zip(weights, errors) if w > 0)
        cells.append((4, sum(errors), tied, 12 // tied, on_wrong))
        observed += Fraction(on_wrong, tied)
    law = brute_force(queues)
    result = exact_randomization(cells)
    assert result["observed_grid_units"] == observed * 12
    assert result["p_one_sided_greater_or_equal"] == pytest.approx(float(sum(p for v, p in law.items() if v >= observed)))
    assert result["p_one_sided_less_or_equal"] == pytest.approx(float(sum(p for v, p in law.items() if v <= observed)))
    assert result["null_mean_grid_units"] == pytest.approx(12 * float(sum(v * p for v, p in law.items())))


def test_exact_randomization_edge_cells_and_validation():
    certain = exact_randomization([(4, 0, 1, 12, 0), (4, 4, 2, 6, 2), (3, 1, 0, 12, 0)])
    assert certain["p_one_sided_greater_or_equal"] == 1.0 and certain["informative_cells"] == 0
    one = exact_randomization([(4, 1, 1, 12, 1)])
    assert one["p_one_sided_greater_or_equal"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        exact_randomization([(4, 1, 1, 12, 2)])
    with pytest.raises(ValueError):
        exact_randomization([(4, 5, 1, 12, 0)])


def test_block_bootstrap_matches_the_pinned_revision_one_arithmetic():
    rng = random.Random(9)
    differences = [rng.uniform(-1, 1) for _ in range(120)]
    date_indices = [list(range(i, 120, 16)) for i in range(16)]
    draws = {length: _draw_blocks(16, length, 400, 20261205) for length in (1, 2, 4)}
    rows = [{"a": {"x": d}, "b": {"x": 0.0}} for d in differences]
    pinned = _paired_contrast(rows, "a", "b", "x", date_indices, draws)["intervals_by_block_length"]
    ours = block_bootstrap_intervals(differences, date_indices, draws, scale=1.0)
    assert ours == pinned


def test_exact_multinomial_uniformity():
    assert exact_multinomial_uniform_p([5, 5, 5, 5]) == pytest.approx(1.0)
    assert exact_multinomial_uniform_p([0, 0]) == 1.0
    # Two cells reduce to the two-sided binomial test: P(X in {0, 6}) for n = 6.
    assert exact_multinomial_uniform_p([6, 0]) == pytest.approx(2 / 64)
    assert exact_multinomial_uniform_p([40, 10, 10, 10]) < 1e-6


def test_cr1_t_holds_its_level_under_a_date_heterogeneous_null():
    """Synthetic cohort shaped like the study: 16 dates, 7 or 8 queues each, no real signal.

    Date effects average zero across dates but differ in spread, the case where a
    within-queue randomization test over-rejects. The CR1 t lower endpoint should exceed
    zero in about 2.5% of studies.
    """
    rng = random.Random(20261207)
    sizes = [7, 7, 8, 8, 8, 8, 8, 8, 7, 8, 7, 7, 7, 7, 8, 7]
    studies, rejections = 3000, 0
    for _ in range(studies):
        totals = []
        for n in sizes:
            shift = rng.gauss(0.0, 0.06)
            totals.append(sum(rng.gauss(shift, 0.35) for _ in range(n)))
        interval = cluster_t(totals, sizes)["ci95"]
        rejections += interval[0] > 0
    assert 0.015 <= rejections / studies <= 0.036
