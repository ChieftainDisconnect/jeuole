# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
import numpy as np
import pytest

from research.stats.significance import (
    bootstrap_ci_edge,
    bootstrap_ci_mean,
    chi_square_uniform,
    permutation_test_correlation,
    runs_test,
    z_test_proportion,
)


def test_z_test_proportion_hand_computed():
    # phat = 0.55, se = sqrt(0.5*0.5/1000) = sqrt(0.00025) = 0.0158113883
    # z = 0.05 / 0.0158113883 = 3.16227766...
    z, p = z_test_proportion(550, 1000, p0=0.5)
    assert z == pytest.approx(3.16227766, rel=1e-6)
    assert p < 0.01


def test_z_test_proportion_at_null_is_zero():
    z, p = z_test_proportion(500, 1000, p0=0.5)
    assert z == pytest.approx(0.0, abs=1e-9)
    assert p == pytest.approx(1.0, abs=1e-9)


def test_chi_square_uniform_perfectly_uniform():
    chi2, p, dof = chi_square_uniform([25, 25, 25, 25])
    assert chi2 == pytest.approx(0.0, abs=1e-9)
    assert p == pytest.approx(1.0, abs=1e-6)
    assert dof == 3


def test_chi_square_uniform_hand_computed():
    # expected = 25 each; chi2 = (15^2+5^2+5^2+15^2)/25 = 500/25 = 20
    chi2, p, dof = chi_square_uniform([10, 20, 30, 40])
    assert chi2 == pytest.approx(20.0, rel=1e-9)
    assert dof == 3
    assert p < 0.001


def test_runs_test_two_blocks_hand_computed():
    # n1=n2=4, runs=2 (all-1s then all-0s): mean=5, var=1.714285714, z=-3/1.309307341
    seq = [1, 1, 1, 1, 0, 0, 0, 0]
    z, p = runs_test(seq)
    assert z == pytest.approx(-2.29128785, rel=1e-6)
    assert p < 0.05


def test_runs_test_alternating_hand_computed():
    # n1=n2=4, runs=8 (max possible): z = +3/1.309307341
    seq = [1, 0, 1, 0, 1, 0, 1, 0]
    z, p = runs_test(seq)
    assert z == pytest.approx(2.29128785, rel=1e-6)


def test_runs_test_requires_both_categories():
    with pytest.raises(ValueError):
        runs_test([1, 1, 1, 1])


def test_bootstrap_ci_mean_constant_array_is_degenerate():
    outcomes = [1.0] * 200
    lower, upper = bootstrap_ci_mean(outcomes, n_boot=500, rng=np.random.default_rng(0))
    assert lower == pytest.approx(1.0)
    assert upper == pytest.approx(1.0)


def test_bootstrap_ci_mean_covers_true_mean_with_fixed_seed():
    outcomes = [0.0] * 500 + [1.0] * 500  # true mean = 0.5
    lower, upper = bootstrap_ci_mean(outcomes, n_boot=2000, rng=np.random.default_rng(42))
    assert lower < 0.5 < upper
    assert 0.4 < lower
    assert upper < 0.6


def test_bootstrap_ci_edge_shifts_by_breakeven():
    outcomes = [0.0] * 500 + [1.0] * 500
    mean_lower, mean_upper = bootstrap_ci_mean(outcomes, n_boot=1000, rng=np.random.default_rng(7))
    edge_lower, edge_upper = bootstrap_ci_edge(outcomes, breakeven=0.5405405405, n_boot=1000, rng=np.random.default_rng(7))
    assert edge_lower == pytest.approx(mean_lower - 0.5405405405)
    assert edge_upper == pytest.approx(mean_upper - 0.5405405405)


def test_permutation_correlation_perfect_relationship():
    x = np.arange(100, dtype=float)
    y = x.copy()
    observed, p = permutation_test_correlation(x, y, n_perm=200, rng=np.random.default_rng(1))
    assert observed == pytest.approx(1.0)
    assert p < 0.01


def test_permutation_correlation_independent_data_not_significant():
    rng_data = np.random.default_rng(123)
    x = rng_data.normal(size=300)
    y = rng_data.normal(size=300)
    observed, p = permutation_test_correlation(x, y, n_perm=500, rng=np.random.default_rng(456))
    assert abs(observed) < 0.2
    assert p > 0.05


def test_z_test_requires_positive_n():
    with pytest.raises(ValueError):
        z_test_proportion(0, 0)


def test_p0_must_be_open_interval():
    with pytest.raises(ValueError):
        z_test_proportion(5, 10, p0=0.0)
