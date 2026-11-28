# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Significance tests used across hypothesis families.

RESEARCH_FINDINGS.md already used z-tests, chi-square, and a runs test by
hand for the direction/digit work this project is extending - reimplemented
here as shared, unit-tested primitives instead of ad hoc per-script math.
"""

from __future__ import annotations

import numpy as np
from scipy import stats as _scipy_stats


def z_test_proportion(successes: int, n: int, p0: float = 0.5) -> tuple[float, float]:
    """Two-sided z-test of an observed proportion against a null p0. Returns (z, p_value)."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < p0 < 1.0:
        raise ValueError("p0 must be in (0, 1)")
    phat = successes / n
    se = np.sqrt(p0 * (1 - p0) / n)
    z = (phat - p0) / se
    p_value = 2 * _scipy_stats.norm.sf(abs(z))
    return float(z), float(p_value)


def chi_square_uniform(counts) -> tuple[float, float, int]:
    """Chi-square goodness-of-fit against a uniform distribution. Returns (chi2, p_value, dof)."""
    counts = np.asarray(counts, dtype=float)
    if counts.sum() <= 0:
        raise ValueError("counts must sum to a positive number")
    chi2, p_value = _scipy_stats.chisquare(counts)
    return float(chi2), float(p_value), len(counts) - 1


def runs_test(binary_sequence) -> tuple[float, float]:
    """Wald-Wolfowitz runs test for independence of a binary sequence. Returns (z, p_value)."""
    seq = np.asarray(binary_sequence).astype(bool)
    n = len(seq)
    n1 = int(seq.sum())
    n2 = n - n1
    if n1 == 0 or n2 == 0:
        raise ValueError("runs test requires both categories present")
    runs = 1 + int(np.sum(seq[1:] != seq[:-1]))
    mean = 2 * n1 * n2 / n + 1
    var = (2 * n1 * n2 * (2 * n1 * n2 - n)) / (n**2 * (n - 1))
    z = (runs - mean) / np.sqrt(var)
    p_value = 2 * _scipy_stats.norm.sf(abs(z))
    return float(z), float(p_value)


def bootstrap_ci_mean(outcomes, *, n_boot: int = 5000, ci: float = 0.95, rng=None) -> tuple[float, float]:
    """Bootstrap confidence interval on the mean of `outcomes` (e.g. a 0/1 win/lose array)."""
    rng = rng or np.random.default_rng()
    outcomes = np.asarray(outcomes, dtype=float)
    n = len(outcomes)
    if n == 0:
        raise ValueError("outcomes must be non-empty")
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = outcomes[idx].mean(axis=1)
    alpha = 1 - ci
    lower, upper = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper)


def bootstrap_ci_edge(outcomes, breakeven: float, *, n_boot: int = 5000, ci: float = 0.95, rng=None) -> tuple[float, float]:
    """Bootstrap CI on (win_rate - breakeven). A positive lower bound is the bar for a real edge."""
    lower, upper = bootstrap_ci_mean(outcomes, n_boot=n_boot, ci=ci, rng=rng)
    return lower - breakeven, upper - breakeven


def permutation_test_correlation(x, y, *, n_perm: int = 2000, rng=None) -> tuple[float, float]:
    """Permutation test for Pearson correlation between x and y. Returns (observed_r, p_value)."""
    rng = rng or np.random.default_rng()
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) != len(y):
        raise ValueError("x and y must be the same length")
    observed = float(np.corrcoef(x, y)[0, 1])
    y_perm = y.copy()
    count = 0
    for _ in range(n_perm):
        rng.shuffle(y_perm)
        r = np.corrcoef(x, y_perm)[0, 1]
        if abs(r) >= abs(observed):
            count += 1
    p_value = (count + 1) / (n_perm + 1)
    return observed, p_value
