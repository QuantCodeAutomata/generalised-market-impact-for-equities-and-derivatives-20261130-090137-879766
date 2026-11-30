"""VWAP execution timing and the LP opening-premium contribution to the
overnight-intraday return anomaly.

Implements Section 5 of Meister (2026): the broker's expected execution-cost
minimisation C(x) with opening volume V_O and uncertain late volume V_L, the
optimal opening fraction x*/Q_i (Eq. 15) and its Jensen's-inequality excess
over the deterministic benchmark V_O/(V_O+E[V_L]), the realised-slippage
variance of footnote 7, and the LP's opening reservation price p_O = K_O +
A sgn(Q_O)|Q_O/q_*|^delta (Eq. 16) together with the log opening premium.

scipy.stats is used directly below for the lognormal late-volume model; no
library implements this broker timing decision or the LP opening-premium
formula, so both are implemented from scratch per Eq. (15)-(16) and
footnote 7.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def fit_lognormal_log_moments(values: np.ndarray) -> tuple[float, float]:
    """MLE mean/std of log(values) for a LogNormal(mu_log, sigma_log) fit
    (Section 5 implementation note: "e.g., lognormal ... fitted to historical
    intraday volume profiles"). Equivalent to scipy.stats.lognorm.fit with the
    location fixed at zero."""
    values = np.asarray(values, dtype=float)
    assert np.all(values > 0), "volumes must be strictly positive to fit a lognormal"
    log_values = np.log(values)
    return float(np.mean(log_values)), float(np.std(log_values, ddof=1))


def lognormal_late_volume_moments(mu_log: float, sigma_log: float, alpha: float,
                                   n_draws: int, rng: np.random.Generator
                                   ) -> tuple[float, float, float]:
    """Monte Carlo moments of V_L ~ LogNormal(mu_log, sigma_log) needed for
    the timing decision: E[V_L^-alpha], Var(V_L^-alpha), and E[V_L].

    A lognormal late-session volume model is used because the paper leaves
    the distribution of V_L unspecified, requiring only that E[V_L^-alpha]
    and E[V_L^-2alpha] be finite (satisfied for any lognormal and any
    alpha > 0).
    """
    assert sigma_log > 0 and alpha > 0 and n_draws > 0
    draws = stats.lognorm(s=sigma_log, scale=np.exp(mu_log)).rvs(size=n_draws, random_state=rng)
    inv_alpha = draws ** (-alpha)
    e_inv_alpha = float(np.mean(inv_alpha))
    var_inv_alpha = float(np.var(inv_alpha))
    e_v = float(np.mean(draws))
    return e_inv_alpha, var_inv_alpha, e_v


def optimal_opening_fraction(V_O: float, e_v_l_inv_alpha: float, alpha: float,
                              Q_i: float) -> float:
    """Optimal opening-window execution size x*, Eq. (15):

    x*/Q_i = V_O / (V_O + (E[V_L^-alpha])^(-1/alpha))
    """
    assert V_O > 0 and alpha > 0 and Q_i > 0 and e_v_l_inv_alpha > 0
    denom = V_O + e_v_l_inv_alpha ** (-1.0 / alpha)
    return Q_i * V_O / denom


def deterministic_benchmark_fraction(V_O: float, e_v_l: float) -> float:
    """Deterministic benchmark V_O/(V_O+E[V_L]) used in Eq. (15)'s Jensen
    comparison, i.e. the fraction optimal if late volume were certain."""
    assert V_O > 0 and e_v_l > 0
    return V_O / (V_O + e_v_l)


def jensen_gap(e_v_l_inv_alpha: float, e_v_l: float, alpha: float) -> float:
    """Jensen's-inequality gap E[V_L^-alpha] - (E[V_L])^-alpha (Eq. 15); must
    be strictly positive for any non-degenerate V_L."""
    return e_v_l_inv_alpha - e_v_l ** (-alpha)


def execution_cost(x: np.ndarray, Q_i: float, c: float, alpha: float, V_O: float,
                    e_v_l_inv_alpha: float) -> np.ndarray:
    """Expected execution cost C(x), Section 5:
    C(x) = c x^(1+alpha)/V_O^alpha + c (Q_i-x)^(1+alpha) E[V_L^-alpha]."""
    x = np.asarray(x, dtype=float)
    return c * x ** (1 + alpha) / V_O ** alpha + c * (Q_i - x) ** (1 + alpha) * e_v_l_inv_alpha


def slippage_variance_per_share(Q_i: float, x: float, alpha: float, c: float,
                                 var_v_l_inv_alpha: float) -> float:
    """Variance of realised slippage per share, footnote 7:
    c^2 (Q_i-x)^(2+2alpha) Var(V_L^-alpha) / Q_i^2."""
    return c ** 2 * (Q_i - x) ** (2 + 2 * alpha) * var_v_l_inv_alpha / Q_i ** 2


def lp_opening_premium(Q_O: np.ndarray, A: float, q_star: float, delta: float) -> np.ndarray:
    """LP opening reservation-price offset from K_O, Eq. (16):
    p_O - K_O = A sgn(Q_O) |Q_O/q_*|^delta."""
    Q_O = np.asarray(Q_O, dtype=float)
    assert q_star > 0
    return A * np.sign(Q_O) * np.abs(Q_O / q_star) ** delta


def log_opening_premium(Q_O: np.ndarray, A_log: float, q_star: float, delta: float) -> np.ndarray:
    """Log opening premium log(p_O/K_O) under the small-premium approximation
    log(1+x) ~ x, applied to the fractional offset A_log sgn(Q_O)|Q_O/q_*|^delta
    (Section 5, "define the log premium ... log(p_t/K_t)")."""
    Q_O = np.asarray(Q_O, dtype=float)
    assert q_star > 0
    return A_log * np.sign(Q_O) * np.abs(Q_O / q_star) ** delta


def overnight_intraday_log_returns(bars: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Per-ticker close-to-open ("overnight") and open-to-close ("intraday")
    log returns from daily bars with columns ``ticker``, ``date``, ``open``,
    ``close`` (Section 5: the documented sign pattern of the overnight versus
    intraday return split). The overnight return for a given date uses only
    the previous trading day's close and that date's open, so it never looks
    ahead into the trading session it precedes."""
    assert {"ticker", "date", "open", "close"} <= set(bars.columns)
    bars = bars.sort_values(["ticker", "date"])
    overnight, intraday = [], []
    for _ticker, group in bars.groupby("ticker"):
        group = group.sort_values("date")
        prev_close = group["close"].shift(1)
        overnight.append(np.log(group["open"] / prev_close).dropna())
        intraday.append(np.log(group["close"] / group["open"]).dropna())
    return pd.concat(overnight), pd.concat(intraday)
