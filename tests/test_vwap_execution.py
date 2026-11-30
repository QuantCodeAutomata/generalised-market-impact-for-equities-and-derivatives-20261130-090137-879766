"""Unit tests for src/vwap_execution.py (Section 5 of Meister (2026)).

Only small, deterministic/synthetic inputs are used; no market-data API is
called anywhere in this file.
"""

from __future__ import annotations

import numpy as np

from src.vwap_execution import (
    deterministic_benchmark_fraction,
    execution_cost,
    fit_lognormal_log_moments,
    jensen_gap,
    lognormal_late_volume_moments,
    log_opening_premium,
    lp_opening_premium,
    optimal_opening_fraction,
    slippage_variance_per_share,
)


def test_fit_lognormal_log_moments_recovers_known_parameters() -> None:
    rng = np.random.default_rng(0)
    mu_log, sigma_log = 14.0, 0.4
    draws = rng.lognormal(mean=mu_log, sigma=sigma_log, size=200_000)
    mu_hat, sigma_hat = fit_lognormal_log_moments(draws)
    assert abs(mu_hat - mu_log) < 0.01
    assert abs(sigma_hat - sigma_log) < 0.01


def test_jensen_gap_strictly_positive_for_nondegenerate_volume() -> None:
    rng = np.random.default_rng(1)
    mu_log, sigma_log, alpha = 14.5, 0.5, 1.0
    e_inv_alpha, _, e_v = lognormal_late_volume_moments(mu_log, sigma_log, alpha, 500_000, rng)
    gap = jensen_gap(e_inv_alpha, e_v, alpha)
    assert gap > 0.0


def test_jensen_gap_vanishes_as_volatility_shrinks() -> None:
    rng = np.random.default_rng(2)
    alpha = 1.0
    gaps = []
    for sigma_log in (0.8, 0.4, 0.05):
        e_inv_alpha, _, e_v = lognormal_late_volume_moments(14.5, sigma_log, alpha, 500_000, rng)
        gaps.append(jensen_gap(e_inv_alpha, e_v, alpha))
    assert gaps[0] > gaps[1] > gaps[2] >= -1e-12


def test_optimal_opening_fraction_exceeds_deterministic_benchmark() -> None:
    rng = np.random.default_rng(3)
    V_O, Q_i, alpha = 1.0e6, 2.0e5, 1.0
    e_inv_alpha, _, e_v = lognormal_late_volume_moments(14.5, 0.5, alpha, 500_000, rng)
    x_star = optimal_opening_fraction(V_O, e_inv_alpha, alpha, Q_i)
    benchmark = deterministic_benchmark_fraction(V_O, e_v) * Q_i
    # Jensen's inequality (Eq. 15): uncertain late volume front-loads execution.
    assert x_star > benchmark


def test_optimal_opening_fraction_matches_closed_form() -> None:
    V_O, e_inv_alpha, alpha, Q_i = 1.0e6, 2.0e-7, 1.5, 1.0e5
    x_star = optimal_opening_fraction(V_O, e_inv_alpha, alpha, Q_i)
    expected = Q_i * V_O / (V_O + e_inv_alpha ** (-1.0 / alpha))
    assert np.isclose(x_star, expected)


def test_execution_cost_is_convex_and_minimised_inside_bounds() -> None:
    Q_i, c, alpha, V_O, e_inv_alpha = 1.0e5, 1e-9, 1.0, 1.0e6, 2.0e-7
    x_grid = np.linspace(0.0, Q_i, 1000)
    cost = execution_cost(x_grid, Q_i, c, alpha, V_O, e_inv_alpha)
    i_min = np.argmin(cost)
    assert 0 < i_min < len(x_grid) - 1


def test_slippage_variance_nonnegative_and_zero_at_full_execution() -> None:
    Q_i, alpha, c, var_inv_alpha = 1.0e5, 1.0, 1e-9, 1e-14
    assert slippage_variance_per_share(Q_i, Q_i, alpha, c, var_inv_alpha) == 0.0
    assert slippage_variance_per_share(Q_i, 0.5 * Q_i, alpha, c, var_inv_alpha) > 0.0


def test_lp_opening_premium_sign_follows_net_order_flow() -> None:
    Q_O = np.array([-1000.0, 0.0, 1000.0])
    premium = lp_opening_premium(Q_O, A=0.01, q_star=1000.0, delta=0.5)
    assert premium[0] < 0.0
    assert premium[1] == 0.0
    assert premium[2] > 0.0
    # Odd symmetry of the sgn(.)|.|^delta form.
    assert np.isclose(premium[0], -premium[2])


def test_log_opening_premium_positive_for_net_buying() -> None:
    # Section 5: net opening buying (Q_O > 0) raises the opening quote premium,
    # contributing positively to the close-to-open return.
    premium = log_opening_premium(np.array([2000.0]), A_log=0.0015, q_star=1000.0, delta=0.6)
    assert premium[0] > 0.0
