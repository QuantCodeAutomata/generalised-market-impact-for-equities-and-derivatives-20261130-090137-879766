"""Liquidity-provider reservation-price schedule and impact exponent.

Implements Section 2-3 of Meister (2026), "Generalised Market Impact for
Equities and Derivatives": the incremental conditional risk V(q,T) (Eq. 3),
the certainty equivalent CE(q; m, T) (Eq. 4), the size-dependent holding
horizon T(q) (Eq. 7), and Proposition 1's closed-form optimal schedule
m(q) = A (q/q_*)^delta with delta = 1 - beta + gamma(2H-1) (Eq. 8-9).

Context7 was checked for a mean-variance/CARA portfolio-optimisation library
(skfolio, pyportfolioopt) that could replace this derivation; neither
implements a size-and-horizon-scaling certainty-equivalent optimisation of
this form, so the optimisation is implemented from scratch per Eq. (3)-(9).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def incremental_variance(q: np.ndarray | float, T: np.ndarray | float,
                          v_star: float, q_star: float, T_star: float,
                          beta: float, H: float) -> np.ndarray:
    """Incremental conditional risk V(q, T), Eq. (3).

    V(q,T) = V_* (q/q_*)^(2-beta) (T/T_*)^(2H)
    """
    q = np.asarray(q, dtype=float)
    T = np.asarray(T, dtype=float)
    assert v_star > 0 and q_star > 0 and T_star > 0, "reference scales must be positive"
    assert 0 <= beta < 1, "beta must lie in [0, 1)"
    assert 0 < H < 1, "H must lie in (0, 1)"
    return v_star * np.abs(q / q_star) ** (2 - beta) * np.abs(T / T_star) ** (2 * H)


def holding_horizon(q: np.ndarray | float, q_star: float, T_star: float,
                     gamma: float) -> np.ndarray:
    """Size-dependent holding horizon T(q), Eq. (7): T(q) = T_* (q/q_*)^gamma."""
    q = np.asarray(q, dtype=float)
    assert gamma >= 0, "gamma must be non-negative"
    return T_star * np.abs(q / q_star) ** gamma


def certainty_equivalent(q: np.ndarray | float, m: float, T: np.ndarray | float,
                          kappa: float, W: float, v_star: float, q_star: float,
                          T_star: float, beta: float, H: float) -> np.ndarray:
    """LP certainty equivalent, Eq. (4): CE(q;m,T) = q*kappa*m*T - V(q,T)/(2W)."""
    q = np.asarray(q, dtype=float)
    T = np.asarray(T, dtype=float)
    assert W > 0 and kappa > 0
    V = incremental_variance(q, T, v_star, q_star, T_star, beta, H)
    return q * kappa * m * T - V / (2 * W)


def impact_exponent(beta: float, H: float, gamma: float) -> float:
    """Generalised impact exponent, Eq. (8): delta = 1 - beta + gamma(2H-1)."""
    return 1.0 - beta + gamma * (2.0 * H - 1.0)


def exponent_admissible(delta: float) -> bool:
    """Admissibility condition for increasing, concave supply, Eq. (11)."""
    return 0.0 < delta < 1.0


def coefficient_a_horizon_dependent(v_star: float, kappa: float, W: float,
                                     q_star: float, T_star: float,
                                     beta: float, H: float, gamma: float) -> float:
    """Coefficient A, Eq. (9), when T(q) is differentiated within the objective.

    A = V_* / (2*kappa*W*q_*T_*) * (2 - beta + 2H*gamma) / (1 + gamma)
    """
    assert kappa > 0 and W > 0 and q_star > 0 and T_star > 0
    return (v_star / (2 * kappa * W * q_star * T_star)
            * (2 - beta + 2 * H * gamma) / (1 + gamma))


def coefficient_a_fixed_T(v_star: float, kappa: float, W: float,
                           q_star: float, T_star: float, beta: float) -> float:
    """Coefficient A when T is held fixed per decision and T(q) applied after
    (Proposition 1, "only the factor ... is then replaced by 2 - beta")."""
    assert kappa > 0 and W > 0 and q_star > 0 and T_star > 0
    return v_star / (2 * kappa * W * q_star * T_star) * (2 - beta)


def optimal_inventory_schedule(m_values: np.ndarray, kappa: float, W: float,
                                v_star: float, q_star: float, T_star: float,
                                beta: float, H: float, gamma: float,
                                horizon_dependent: bool = True) -> np.ndarray:
    """Solve, for each concession m, the optimal inventory q that maximises
    CE(q; m, T(q)) with T(q) given by Eq. (7) (methodology step 4).

    Uses scipy.optimize.minimize_scalar on a bounded interval of q/q_* and
    returns the optimal q for each m. This is the numerical counterpart of
    the closed-form schedule m(q) = A (q/q_*)^delta of Eq. (8).
    """
    m_values = np.asarray(m_values, dtype=float)
    q_opt = np.empty_like(m_values)
    # q/q_* search bracket: wide enough to contain all optima for the grid
    # of m sampled from the closed-form schedule in the calling code.
    lo, hi = 1e-6, 1e6
    for i, m in enumerate(m_values):
        def neg_ce(log_x: float, m=m) -> float:
            x = np.exp(log_x)  # optimise in log(q/q_*) for numerical stability
            q = x * q_star
            if horizon_dependent:
                T = holding_horizon(q, q_star, T_star, gamma)
            else:
                T = T_star
            ce = certainty_equivalent(q, m, T, kappa, W, v_star, q_star, T_star, beta, H)
            return -float(ce)

        result = minimize_scalar(neg_ce, bounds=(np.log(lo), np.log(hi)), method="bounded",
                                  options={"xatol": 1e-10})
        q_opt[i] = np.exp(result.x) * q_star
    return q_opt


def optimal_inventory_at_fixed_T(m_values: np.ndarray, T_fixed: float, kappa: float, W: float,
                                  v_star: float, q_star: float, T_star: float,
                                  beta: float, H: float) -> np.ndarray:
    """Optimise CE(q; m, T) over q at a horizon T held fixed at T_fixed, i.e.
    without differentiating the horizon schedule T(q) of Eq. (7) into the
    objective ("one may optimise at fixed T", Section 3). The resulting
    schedule m(q) depends on q only through the exponent (1-beta); gamma and
    H enter solely via the T_fixed value used here.
    """
    m_values = np.asarray(m_values, dtype=float)
    q_opt = np.empty_like(m_values)
    lo, hi = 1e-6, 1e6
    for i, m in enumerate(m_values):
        def neg_ce(log_x: float, m=m) -> float:
            q = np.exp(log_x) * q_star
            ce = certainty_equivalent(q, m, T_fixed, kappa, W, v_star, q_star, T_star, beta, H)
            return -float(ce)

        result = minimize_scalar(neg_ce, bounds=(np.log(lo), np.log(hi)), method="bounded",
                                  options={"xatol": 1e-10})
        q_opt[i] = np.exp(result.x) * q_star
    return q_opt


def apply_horizon_schedule_afterward(q: np.ndarray, m_fixed_T: np.ndarray, T_star: float,
                                      q_star: float, gamma: float, H: float) -> np.ndarray:
    """Rescale a fixed-horizon schedule m(q; T_star) by the realised horizon
    T(q) of Eq. (7), (T(q)/T_star)^(2H-1), reproducing Proposition 1's
    "horizon schedule applied afterward" construction. Algebraically this
    turns the (1-beta) exponent of the fixed-T schedule into the full
    delta = 1 - beta + gamma(2H-1).
    """
    T_q = holding_horizon(q, q_star, T_star, gamma)
    return m_fixed_T * (T_q / T_star) ** (2 * H - 1)


def fit_power_law_exponent(q: np.ndarray, m: np.ndarray) -> tuple[float, float]:
    """Fit m(q) = A (q/q_*)^delta via log-log linear regression.

    Returns (delta_hat, A_hat). Used to verify Proposition 1's exponent
    numerically against the optimisation (methodology step 5).
    """
    log_q = np.log(q)
    log_m = np.log(m)
    delta_hat, log_A = np.polyfit(log_q, log_m, 1)
    return float(delta_hat), float(np.exp(log_A))
