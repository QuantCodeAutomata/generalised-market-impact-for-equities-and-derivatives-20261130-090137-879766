"""Unit tests for src/lp_impact.py (Sections 2-3 of Meister (2026)).

Only small, deterministic/synthetic inputs are used; no market-data API is
called anywhere in this file.
"""

from __future__ import annotations

import numpy as np

from src.lp_impact import (
    apply_horizon_schedule_afterward,
    certainty_equivalent,
    coefficient_a_fixed_T,
    coefficient_a_horizon_dependent,
    exponent_admissible,
    fit_power_law_exponent,
    holding_horizon,
    impact_exponent,
    incremental_variance,
    optimal_inventory_at_fixed_T,
    optimal_inventory_schedule,
)


def test_incremental_variance_matches_scaling_form() -> None:
    v_star, q_star, T_star, beta, H = 1.0e4, 1.0e3, 1.0, 0.4, 0.6
    q, T = 2.0e3, 2.0
    expected = v_star * (q / q_star) ** (2 - beta) * (T / T_star) ** (2 * H)
    assert np.isclose(incremental_variance(q, T, v_star, q_star, T_star, beta, H), expected)


def test_holding_horizon_increasing_in_q_for_positive_gamma() -> None:
    q_star, T_star, gamma = 1.0e3, 1.0, 0.8
    q_grid = np.array([0.5e3, 1.0e3, 2.0e3, 5.0e3])
    T_grid = holding_horizon(q_grid, q_star, T_star, gamma)
    assert np.all(np.diff(T_grid) > 0)


def test_impact_exponent_formula() -> None:
    beta, H, gamma = 0.4, 0.6, 0.8
    expected = 1.0 - beta + gamma * (2.0 * H - 1.0)
    assert np.isclose(impact_exponent(beta, H, gamma), expected)


def test_special_case_beta_half_gamma_one() -> None:
    # Section 3: (beta=1/2, gamma=1) => delta = 2H - 1/2.
    for H in (0.3, 0.5, 0.7):
        assert np.isclose(impact_exponent(0.5, H, 1.0), 2 * H - 0.5)


def test_special_case_square_root_law() -> None:
    # Section 3: (H=1/2, beta=1/2) => delta = 1/2 regardless of gamma.
    for gamma in (0.0, 0.5, 1.0, 2.0, 4.0):
        assert np.isclose(impact_exponent(0.5, 0.5, gamma), 0.5)


def test_admissibility_boundaries() -> None:
    assert exponent_admissible(0.5)
    assert not exponent_admissible(0.0)
    assert not exponent_admissible(1.0)
    assert not exponent_admissible(-0.2)
    assert not exponent_admissible(1.2)


def test_certainty_equivalent_zero_at_zero_inventory() -> None:
    ce = certainty_equivalent(0.0, m=1.0, T=1.0, kappa=0.1, W=1e8, v_star=1e4,
                               q_star=1e3, T_star=1.0, beta=0.4, H=0.6)
    assert abs(ce) < 1e-9


def test_optimal_inventory_schedule_recovers_theoretical_delta() -> None:
    beta, H, gamma = 0.4, 0.6, 0.8
    kappa, W, v_star, q_star, T_star = 0.1, 1.0e8, 1.0e4, 1.0e3, 1.0
    delta_theory = impact_exponent(beta, H, gamma)
    A = coefficient_a_horizon_dependent(v_star, kappa, W, q_star, T_star, beta, H, gamma)
    x_grid = np.geomspace(0.1, 10.0, 25)
    m_grid = A * x_grid ** delta_theory
    q_opt = optimal_inventory_schedule(m_grid, kappa, W, v_star, q_star, T_star, beta, H, gamma,
                                        horizon_dependent=True)
    delta_fit, _ = fit_power_law_exponent(q_opt, m_grid)
    assert abs(delta_fit - delta_theory) < 1e-6


def test_fixed_T_construction_matches_same_exponent() -> None:
    beta, H, gamma = 0.3, 0.7, 0.5
    kappa, W, v_star, q_star, T_star = 0.1, 1.0e8, 1.0e4, 1.0e3, 1.0
    delta_theory = impact_exponent(beta, H, gamma)
    A_fixed_T = coefficient_a_fixed_T(v_star, kappa, W, q_star, T_star, beta)
    x_grid = np.geomspace(0.1, 10.0, 25)
    m_fixed_T_grid = A_fixed_T * x_grid ** (1.0 - beta)
    q_opt = optimal_inventory_at_fixed_T(m_fixed_T_grid, T_star, kappa, W, v_star, q_star, T_star,
                                         beta, H)
    m_final = apply_horizon_schedule_afterward(q_opt, m_fixed_T_grid, T_star, q_star, gamma, H)
    delta_fit, _ = fit_power_law_exponent(q_opt, m_final)
    assert abs(delta_fit - delta_theory) < 1e-5


def test_admissible_region_matches_paper_eq11_boundaries() -> None:
    # Eq. (11): for H=1/2 the horizon exponent cancels, delta = 1 - beta.
    for beta in (0.0, 0.3, 0.6, 0.9):
        for gamma in (0.0, 1.0, 3.0):
            assert np.isclose(impact_exponent(beta, 0.5, gamma), 1.0 - beta)
    # Rough risk (H<1/2): admissible iff gamma < (1-beta)/(1-2H).
    beta, H = 0.5, 0.2
    gamma_boundary = (1 - beta) / (1 - 2 * H)
    assert exponent_admissible(impact_exponent(beta, H, gamma_boundary * 0.9))
    assert not exponent_admissible(impact_exponent(beta, H, gamma_boundary * 1.1))
    # Persistent risk (H>1/2): admissible iff gamma < beta/(2H-1).
    beta, H = 0.5, 0.8
    gamma_boundary = beta / (2 * H - 1)
    assert exponent_admissible(impact_exponent(beta, H, gamma_boundary * 0.9))
    assert not exponent_admissible(impact_exponent(beta, H, gamma_boundary * 1.1))


def test_fit_power_law_exponent_on_known_power_law() -> None:
    q = np.geomspace(1.0, 100.0, 20)
    A, delta = 3.0, 0.7
    m = A * q ** delta
    delta_hat, A_hat = fit_power_law_exponent(q, m)
    assert abs(delta_hat - delta) < 1e-10
    assert abs(A_hat - A) < 1e-8
