"""Experiment parameters for the replication of Meister (2026), "Generalised
Market Impact for Equities and Derivatives".

Every module-level variable states its meaning, its unit, and its source
(the paper's equation/section, or "not specified in the paper"). No classes
or dictionaries are used so every value can be read and overridden directly.
"""

# ---------------------------------------------------------------------------
# Experiment 1: LP reservation-price schedule and impact-exponent derivation
# ---------------------------------------------------------------------------

# LP wealth, used only as the risk-charge denominator 2W in Eq. (4); the
# exponent delta does not depend on its value. Not specified numerically in
# the paper; a convenient round number is used so V(q,T)/(2W) stays small
# relative to q*kappa*m*T over the inventory range swept below.
EXP1_W = 1.0e8

# OU mean-reversion speed kappa in Eq. (1); enters only the coefficient A in
# Eq. (9), not the exponent delta. Not specified numerically in the paper.
EXP1_KAPPA = 0.1  # 1/time unit

# Reference variance increment V_* at (q_*, T_*) in Eq. (3). Not specified
# numerically in the paper.
EXP1_V_STAR = 1.0e4

# Reference inventory size q_* in Eq. (3) and (7). Not specified numerically
# in the paper; chosen as the unit of inventory for the numerical sweep.
EXP1_Q_STAR = 1.0e3

# Reference holding horizon T_* in Eq. (3) and (7), in the same time unit as
# kappa. Not specified numerically in the paper.
EXP1_T_STAR = 1.0

# Grid of inventory multiples q/q_* used to fit the numerical m(q) schedule
# to a power law, Section 3 "Proposition 1". Not specified in the paper;
# chosen to span two decades with log-uniform spacing for a clean log-log fit.
EXP1_Q_OVER_QSTAR_GRID_MIN = 0.1
EXP1_Q_OVER_QSTAR_GRID_MAX = 10.0
EXP1_Q_OVER_QSTAR_GRID_POINTS = 25

# Base case (beta, H, gamma) used to illustrate the optimisation and the
# fitted exponent, Section 3. Chosen inside the admissible wedge of Eq. (11).
EXP1_BASE_BETA = 0.4
EXP1_BASE_H = 0.6
EXP1_BASE_GAMMA = 0.8

# Special cases verified in Section 3 ("Two checks are useful."):
# (beta=1/2, gamma=1) => delta = 2H - 1/2, for a grid of H values. The grid is
# restricted to H in (0.25, 0.75) so that delta = 2H - 1/2 stays inside the
# admissible interior 0 < delta < 1 of Eq. (11); a unique finite interior
# optimum (Proposition 1) exists only there, which the numerical optimiser
# needs to recover the schedule.
EXP1_SPECIAL1_BETA = 0.5
EXP1_SPECIAL1_GAMMA = 1.0
EXP1_SPECIAL1_H_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
# (H=1/2, beta=1/2) => delta = 1/2 (square-root law), for a grid of gamma.
EXP1_SPECIAL2_H = 0.5
EXP1_SPECIAL2_BETA = 0.5
EXP1_SPECIAL2_GAMMA_GRID = (0.0, 0.5, 1.0, 2.0, 4.0)

# Grid resolution for the admissible-region sweep over (beta, H, gamma),
# Eq. (11). Not specified in the paper; chosen fine enough to show the wedge.
EXP1_REGION_BETA_POINTS = 60
EXP1_REGION_H_POINTS = 60
EXP1_REGION_GAMMA_FIXED = (0.0, 0.5, 1.0, 2.0)  # gamma slices shown in the plot

# Boundary cases tested in methodology step 7: delta<0 (minimum), delta=0
# (degenerate), delta>=1 (linear/convex), Eq. (10)-(11).
EXP1_BOUNDARY_CASES = (
    # (beta, H, gamma, label)
    (0.9, 0.1, 3.0, "delta<0 (interior point is a minimum)"),
    (1.0, 0.5, 0.0, "delta=0 (degenerate, beta=1 boundary)"),
    (0.0, 0.9, 3.0, "delta>=1 (supply at least linear)"),
)

# ---------------------------------------------------------------------------
# Experiment 2: option volatility-surface quote adjustment via factors
# ---------------------------------------------------------------------------

# Option buckets j: (moneyness label, maturity label) pairs spanning a small
# strike/maturity grid. Not specified in the paper ("the paper does not
# specify the exact set of factors or the dimensionality of the
# decomposition"); chosen as a 5x3 strike-by-tenor grid, a standard
# vol-surface bucketing.
EXP2_MONEYNESS_BUCKETS = ("25d put", "10d put", "ATM", "10d call", "25d call")
EXP2_TENOR_BUCKETS = ("1m", "3m", "6m")

# Factor modes m: level, skew, curvature (butterfly), term-structure slope.
# Section 4: "the factors may include volatility level, skew, curvature, and
# term-structure slope."
EXP2_FACTOR_NAMES = ("level", "skew", "curvature", "term_structure")

# Per-mode scaling exponents (beta_m, H_m, gamma_m) feeding delta_m in
# Eq. (13). Not specified in the paper ("would normally be calibrated from
# historical hedged P&L data per factor"); chosen to differ across modes so
# the cross-strike demonstration is informative, while respecting the
# admissible wedge 0 < delta_m < 1 of Eq. (11).
EXP2_FACTOR_BETA = (0.3, 0.5, 0.6, 0.4)
EXP2_FACTOR_H = (0.55, 0.60, 0.50, 0.65)
EXP2_FACTOR_GAMMA = (0.5, 0.8, 0.3, 1.0)

# Per-mode coefficients c_m in Eq. (13) ("incorporates the exposure-unit
# normalisation"); not given explicitly in the paper, set to 1 implied-vol
# point (in vol-point units) per unit factor exposure at z_m = 1.
EXP2_FACTOR_C = (0.02, 0.015, 0.01, 0.012)

# Vega exposure (in vol-point-equivalent units) injected at one bucket to
# demonstrate cross-strike spillover via Eq. (14). Not specified in the
# paper; an arbitrary round test size.
EXP2_TEST_BUCKET_INDEX = 7  # index into the flattened (moneyness, tenor) grid
EXP2_TEST_VEGA_EXPOSURE = 1.0e6

# ---------------------------------------------------------------------------
# Experiment 3: VWAP execution timing and the overnight-intraday anomaly
# ---------------------------------------------------------------------------

# Broker impact-cost exponent alpha in C(x), Section 5. Not specified
# numerically in the paper; footnote 6 identifies it with the LP exponent
# delta under constant-share aggregation, so the base-case LP delta
# (EXP1_BASE_BETA, EXP1_BASE_H, EXP1_BASE_GAMMA) is reused as one scenario.
EXP3_ALPHA_GRID = (0.5, 1.0, 1.5)

# Opening-window volume V_O (shares) and the lognormal late-session volume
# V_L ~ LogNormal(mu_L, sigma_L); V_L's distributional family is free in the
# paper ("only the requirement that moments E[V_L^-alpha] ... are finite").
# These are fitted from a reduced empirical intraday volume profile sample
# in exp/exp3.py rather than fixed here; this sets only the fallback values
# used when the market-data profile is unavailable.
EXP3_FALLBACK_V_O = 1.0e6
EXP3_FALLBACK_LOGV_L_MU = 14.5  # mean of log(V_L)
EXP3_FALLBACK_LOGV_L_SIGMA = 0.5  # std of log(V_L)

# Client order size Q_i (shares) used in the timing-decision illustration.
EXP3_Q_I = 2.0e5

# Monte Carlo draws for E[V_L^-alpha] and Var(V_L^-alpha); not specified in
# the paper. The run configuration is reduced from the full configuration to
# finish within the replication's time limit; both are selectable below.
EXP3_MC_DRAWS_FULL = 2_000_000
EXP3_MC_DRAWS_RUN = 200_000

# LP opening-premium parameters in Eq. (16): reference inventory scale q_*
# and coefficient A reuse the Experiment-1 base case at q=q_* (m=A).
EXP3_LP_Q_STAR = EXP1_Q_STAR
EXP3_LP_DELTA = 1 - EXP1_BASE_BETA + EXP1_BASE_GAMMA * (2 * EXP1_BASE_H - 1)
EXP3_LP_A_LOG_VOL_POINTS = 0.0015  # log-price units at Q_O = q_*; not given in the paper

# Net opening customer buying Q_O (shares) swept to show the premium's sign
# and magnitude, Eq. (16). Not specified in the paper.
EXP3_Q_O_GRID_MIN = -5.0e3
EXP3_Q_O_GRID_MAX = 5.0e3
EXP3_Q_O_GRID_POINTS = 41

# Universe and sample period for the empirical overnight/intraday check
# (Section 5: "Knuteson's observation of the historical overnight-intraday
# return split"). The paper names no market, tickers or dates for this
# illustration; the universe below is the most liquid large-cap US common
# stocks available from the data provider's reference data, used only to
# show the documented sign pattern, not to reproduce a specific statistic
# from the paper.
EXP3_UNIVERSE_SIZE_PAPER = 500  # a broad-market universe (e.g. S&P 500-sized)
EXP3_UNIVERSE_SIZE_RUN = 30  # reduced to fit the replication's time limit
EXP3_SAMPLE_START = "2018-01-02"  # first US trading day of 2018 (2018-01-01 is a holiday)
EXP3_SAMPLE_END = "2023-12-31"

# Reduced intraday sample used to fit the opening/late-session volume split
# (implementation note: "fitted to historical intraday volume profiles").
EXP3_INTRADAY_TICKERS = ("AAPL", "MSFT", "JPM", "XOM", "PG")
EXP3_INTRADAY_TIMEFRAME = "1h"
EXP3_INTRADAY_START = "2023-09-01"
EXP3_INTRADAY_END = "2023-11-30"
EXP3_OPENING_WINDOW_HOURS = 1  # first exchange hour defines V_O

# ---------------------------------------------------------------------------
# Experiment 4: limits of the quadratic growth approximation
# ---------------------------------------------------------------------------

# LP/investor wealth W_0 in the log-growth certainty equivalent, Appendix A.
# Not specified numerically in the paper.
EXP4_W0 = 1.0

# Gaussian P&L drift mu and volatility sigma per unit time for the
# diffusion dW_t = q(mu dt + sigma dB_t), Eq. (18). Not specified
# numerically; mu/sigma^2 (the instantaneous Kelly fraction) is set to a
# plausible order of magnitude for a risky asset.
EXP4_MU = 0.08  # drift, 1/time unit
EXP4_SIGMA = 0.20  # volatility, 1/sqrt(time unit)

# Discrete adjustment intervals tau_adj swept to show f* -> f_MV as
# tau_adj -> 0 (Appendix A, "Departures from the quadratic criterion").
EXP4_TAU_ADJ_GRID = (2.0, 1.0, 0.5, 0.25, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)

# Monte Carlo draws used to evaluate E[log(1+Y/W)] under discrete adjustment
# and under optimum uncertainty; reduced run configuration vs. the full one.
EXP4_MC_DRAWS_FULL = 2_000_000
EXP4_MC_DRAWS_RUN = 300_000

# Prior for the uncertain optimum f* in case (ii) ("Uncertainty about the
# optimum"): f* ~ Normal(f_MV, sigma_fstar), truncated to stay positive; not
# specified in the paper, chosen as a moderate relative dispersion.
EXP4_FSTAR_REL_SIGMA = 0.25  # sigma_fstar / f_MV

# Catastrophe-bond example, Eq. (19): CE(f) = (1-p) log(1+f r) + p log(1-f).
# Default probability and survival gain grids swept to show where the
# quadratic approximation breaks down; not specified numerically in the
# paper beyond "large r or p".
EXP4_CATBOND_P_GRID = (0.01, 0.02, 0.05, 0.10, 0.20)
EXP4_CATBOND_R_GRID = (0.05, 0.10, 0.25, 0.50, 1.00)
EXP4_CATBOND_F_GRID_POINTS = 200

# ---------------------------------------------------------------------------
# Shared
# ---------------------------------------------------------------------------
RANDOM_SEED = 20261130  # deterministic Monte Carlo draws across experiments
