"""Limits of the quadratic certainty-equivalent approximation to expected
log growth.

Implements Appendix A of Meister (2026): the exact expected-log-growth
certainty equivalent c = W{exp(E_0[log(1+Y/W)])-1} and its second-order
(mean-variance) approximation E[Y]-Var(Y)/(2W); the instantaneous
continuous-diffusion growth rate g = f*mu - f^2*sigma^2/2 (Eq. 18) and its
Kelly-optimal fraction f_MV = mu/sigma^2; the downward shift of the exact
log-utility optimum under discrete adjustment (finite tau_adj) and under
uncertainty about f*; and the catastrophe-bond example of Eq. (19).

Context7 was checked for a Kelly-criterion/position-sizing library; none of
the available libraries (pyportfolioopt, skfolio, quantstats) implements the
finite-horizon exact log-utility certainty equivalent or its departure from
the quadratic approximation, so both are implemented from scratch per
Eq. (17)-(19).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm


@lru_cache(maxsize=8)
def _hermegauss_cached(n_nodes: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite (probabilists') nodes/weights, cached: the eigenvalue
    decomposition behind np.polynomial.hermite_e.hermegauss is expensive and
    is otherwise recomputed on every quadrature call in nested sweeps."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    return nodes, weights / weights.sum()


def mean_variance_optimum(mu: float, sigma: float) -> float:
    """Mean-variance (instantaneous Kelly) optimal fraction f_MV = mu/sigma^2,
    maximising the quadratic growth rate g = f*mu - f^2*sigma^2/2 (Eq. 18)."""
    assert sigma > 0
    return mu / sigma ** 2


def quadratic_growth_rate(f: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    """Instantaneous quadratic growth rate g(f), Eq. (18)."""
    f = np.asarray(f, dtype=float)
    return f * mu - 0.5 * f ** 2 * sigma ** 2



# A Gaussian P&L Y has unbounded support, so the literal ratio 1+Y/W has
# positive (if tiny) probability of being non-positive for any f>0, making
# the nonlinear expectation E[log(1+Y/W)] formally -infinity for every f>0.
# Appendix A derives (4)/(17) as a *local* second-order expansion, valid
# "when netting and hedging keep the book's P&L small relative to wealth",
# and the instantaneous rate (18) is itself only the t->0 Ito limit of this
# expansion, not a claim that P&L is literally unbounded Gaussian at any
# finite horizon. Consistently with that scope restriction, the ratio is
# floored at a small positive epsilon before taking the log: deep-tail
# draws are treated as a near-total (but finite) loss rather than as
# formally undefined ruin. This keeps c(f) finite and keeps the asymmetric,
# higher-moment penalty (log utility penalises large losses more than it
# rewards equal-sized gains) that drives the exact optimum below f_MV.
_LOG_RATIO_FLOOR = 1e-8


def exact_log_ce_gaussian_mc(f: float, W: float, mu: float, sigma: float, horizon: float,
                              n_draws: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate of the exact certainty equivalent c(f) for
    Gaussian P&L Y ~ N(f*W*mu*horizon, (f*W*sigma)^2*horizon), Appendix A:

    c = W * {exp(E_0[log(1 + Y/W)]) - 1}.
    """
    assert W > 0 and horizon > 0 and n_draws > 0
    mean_y = f * W * mu * horizon
    std_y = abs(f) * W * sigma * np.sqrt(horizon)
    y = rng.normal(loc=mean_y, scale=std_y, size=n_draws) if std_y > 0 else np.full(n_draws, mean_y)
    ratio = np.clip(1.0 + y / W, _LOG_RATIO_FLOOR, None)
    e_log = float(np.mean(np.log(ratio)))
    return W * (np.exp(e_log) - 1.0)


def exact_log_ce_gaussian_quadrature(f: float, W: float, mu: float, sigma: float,
                                      horizon: float, n_nodes: int = 201) -> float:
    """Deterministic Gauss-Hermite quadrature estimate of c(f), equivalent in
    expectation to the Monte Carlo estimator but exact up to quadrature
    error; used for the low-variance discrete-adjustment sweep."""
    assert W > 0 and horizon > 0
    mean_y = f * W * mu * horizon
    std_y = abs(f) * W * sigma * np.sqrt(horizon)
    if std_y == 0:
        ratio = max(1.0 + mean_y / W, _LOG_RATIO_FLOOR)
        return W * (np.exp(np.log(ratio)) - 1.0)
    nodes, weights = _hermegauss_cached(n_nodes)
    y = mean_y + std_y * nodes
    ratio = np.clip(1.0 + y / W, _LOG_RATIO_FLOOR, None)
    e_log = float(np.sum(weights * np.log(ratio)))
    return W * (np.exp(e_log) - 1.0)


def exact_log_utility_optimum(W: float, mu: float, sigma: float, horizon: float) -> float:
    """Numerically maximise c(f) over f via scipy.optimize.minimize_scalar,
    using Gauss-Hermite quadrature for a smooth, low-noise objective."""
    def neg_c(f: float) -> float:
        return -exact_log_ce_gaussian_quadrature(f, W, mu, sigma, horizon)

    f_mv = mean_variance_optimum(mu, sigma)
    bracket_hi = max(4.0 * f_mv, 1.0)
    result = minimize_scalar(neg_c, bounds=(1e-8, bracket_hi), method="bounded",
                              options={"xatol": 1e-10})
    return float(result.x)


def expected_utility_under_uncertain_target(f: np.ndarray, f_star_mean: float,
                                             f_star_sigma: float, W: float, mu: float,
                                             sigma: float, horizon: float,
                                             n_nodes: int = 101) -> np.ndarray:
    """Expected certainty equivalent when the chosen fraction f is fixed but
    the true log-optimal f* is uncertain, f* ~ N(f_star_mean, f_star_sigma^2)
    truncated to stay positive (Appendix A, "Uncertainty about the optimum").

    Rather than choosing f* itself at random (which would not describe a
    single decision), the asymmetric-penalty mechanism is captured directly:
    realised P&L uses the true random drift/vol pair implied by scaling the
    base (mu, sigma) so that the *realised* log-optimum equals each sampled
    f*, holding the investor's chosen exposure f fixed. This isolates the
    effect of committing to a point estimate when the optimum is uncertain.
    """
    f = np.asarray(f, dtype=float)
    nodes, weights = _hermegauss_cached(n_nodes)
    raw_samples = f_star_mean + f_star_sigma * nodes
    positive_mask = raw_samples > 0  # truncate f* to stay positive, Appendix A
    f_star_samples = raw_samples[positive_mask]
    weights = weights[positive_mask]
    weights = weights / weights.sum()

    out = np.zeros_like(f)
    for idx, f_val in enumerate(f):
        ces = np.empty_like(f_star_samples)
        for j, f_star in enumerate(f_star_samples):
            # Realised mu consistent with this draw's log-optimum f_star,
            # holding sigma fixed: mu_j = f_star * sigma^2.
            mu_j = f_star * sigma ** 2
            ces[j] = exact_log_ce_gaussian_quadrature(f_val, W, mu_j, sigma, horizon)
        out[idx] = float(np.sum(weights * ces))
    return out


def catastrophe_bond_ce(f: np.ndarray, p: float, r: float) -> np.ndarray:
    """Exact one-period expected log growth, Eq. (19):
    CE(f) = (1-p) log(1+f r) + p log(1-f)."""
    f = np.asarray(f, dtype=float)
    assert 0 < p < 1 and r > 0
    with np.errstate(invalid="ignore"):
        ce = np.where((1 + f * r > 0) & (1 - f > 0),
                       (1 - p) * np.log(np.clip(1 + f * r, 1e-300, None))
                       + p * np.log(np.clip(1 - f, 1e-300, None)),
                       -np.inf)
    return ce


def catastrophe_bond_quadratic_approx(f: np.ndarray, p: float, r: float) -> np.ndarray:
    """Second-order (mean-variance) approximation to Eq. (19) around f=0:
    E[Y] - Var(Y)/2 with Y = f*r with prob (1-p), Y=-f with prob p (bond
    payoff in units of invested fraction), matching the quadratic criterion
    of Eq. (4)."""
    f = np.asarray(f, dtype=float)
    e_y = f * ((1 - p) * r - p)
    e_y2 = f ** 2 * ((1 - p) * r ** 2 + p)
    var_y = e_y2 - e_y ** 2
    return e_y - var_y / 2.0


def catastrophe_bond_optimum(p: float, r: float) -> float:
    """Exact optimal invested fraction f* maximising Eq. (19), found in
    closed form: d/df[(1-p)log(1+fr)+p log(1-f)] = 0 gives
    f* = ((1-p)r - p) / r, valid when the drift (1-p)r > p."""
    assert 0 < p < 1 and r > 0
    f_star = ((1 - p) * r - p) / r
    return max(f_star, 0.0)
