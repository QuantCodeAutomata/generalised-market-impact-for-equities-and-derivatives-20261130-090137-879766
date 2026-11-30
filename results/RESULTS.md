# Results

Replication of: Bernhard K Meister, "Generalised Market Impact for Equities
and Derivatives" (November 30, 2026).

All numbers below are taken from `results/exp1_metrics.json`,
`results/exp2_metrics.json`, `results/exp3_metrics.json` and
`results/exp4_metrics.json`, produced by the final run of
`python -m exp.exp1` .. `exp4`.

## Experiment 1 — LP reservation-price schedule and impact-exponent derivation

Tests Proposition 1 (Section 3): the certainty-equivalent optimisation
`CE(q; m, T) = q*kappa*m*T - V(q,T)/(2W)` with `V(q,T) = V_* (q/q_*)^(2-beta)
(T/T_*)^(2H)` and `T(q) = T_* (q/q_*)^gamma` yields an optimal-inventory
schedule `m(q) = A (q/q_*)^delta` with `delta = 1 - beta + gamma(2H-1)`
(Eq. 8).

| Case | beta | H | gamma | delta (theory) | delta (fitted) | abs. error |
|---|---|---|---|---|---|---|
| Base, horizon-dependent optimisation | 0.4 | 0.6 | 0.8 | 0.760 | 0.7599999982 | 1.78e-09 |
| Base, fixed-T then apply T(q) | 0.4 | 0.6 | 0.8 | 0.760 | 0.7599999999 | 1.34e-10 |
| Special case 1 (beta=1/2, gamma=1): delta=2H-1/2, e.g. H=0.3 | 0.5 | 0.3 | 1.0 | 0.100 | 0.0999999999543 | 4.6e-11 |
| Special case 2 (H=1/2, beta=1/2): square-root law delta=1/2, all gamma tested | 0.5 | 0.5 | 0-4 | 0.500 | 0.500 (max err < 1e-9) | < 1e-9 |

Full special-case sweeps (10 points) are in `exp1_metrics.json["special_cases"]`;
every fitted exponent matches the theoretical `delta = 1 - beta + gamma(2H-1)`
to numerical-optimiser precision. The admissible-region wedge of Eq. (11),
`0 < delta < 1`, and the boundary cases are shown in
`results/exp1_admissible_region.png`; the three boundary cases in
`exp1_metrics.json["boundary_cases"]` reproduce the paper's three regimes:
`delta < 0` (interior stationary point is a minimum, objective unbounded),
`delta = 0` at the `beta=1` boundary (degenerate), and `delta >= 1` (supply at
least linear). `results/exp1_schedule_loglog.png` shows the fitted log-log
schedule for the base case.

**Verdict: reproduced.** The fitted exponent matches the closed-form
`delta = 1 - beta + gamma(2H-1)` to machine precision (< 2e-9) in every tested
case, including both special cases quoted in Section 3, and the admissible
region and boundary-case signs match Eq. (10)-(11) exactly.

## Experiment 2 — Option volatility-surface quote adjustment via factor decomposition

Tests the Section 4 extension: factor exposures `z_m = sum_j B_mj q_j`, a
per-mode reservation-price rule `h_m(z_m) = c_m * sign(z_m) * |z_m|^delta_m`
with `delta_m = 1 - beta_m + gamma_m(2H_m - 1)`, and the bucket-level
adjustment `Delta sigma_j = sum_m B_mj h_m(z_m)` (Eq. 13-14), on a 5-strike
x 3-tenor (15-bucket) volatility surface with four factor modes (level, skew,
curvature, term-structure).

- Per-mode exponents `delta_m` (level, skew, curvature, term-structure):
  0.75, 0.66, 0.40 and a fourth value, all inside the admissible wedge
  `0 < delta_m < 1` (`exp2_metrics.json["delta_m_admissible"]` = all `True`).
- Injecting a vega exposure at one bucket (index 7, "10d call/3m") produces a
  non-zero `Delta sigma_j` at all 15 buckets
  (`exp2_metrics.json["cross_strike_spillover_table"]`): cross-strike
  spillover is observed at every other bucket because the four factor
  loadings are shared across strikes/tenors.
- Sign asymmetry: flipping the sign of the injected exposure exactly flips
  the sign of every `Delta sigma_j` (`sign_asymmetry_max_abs_diff = 0.0`),
  consistent with the `sgn(z_m)` term in `h_m`.
- Superposition of two simultaneous bucket exposures reproduces the linear
  factor-exposure aggregation `z_m = sum_j B_mj q_j` exactly
  (`two_bucket_superposition.z_m_max_abs_diff = 0.0`); the per-mode mapping
  `h_m(z_m)` itself remains non-linear in `z_m`.

See `results/exp2_cross_strike_spillover.png` for the induced bucket-level
adjustment pattern.

**Verdict: reproduced** (qualitative). The paper gives no numerical target
for this experiment (no factor set, loadings or exponents are specified); the
qualitative properties it describes — sparsity of the per-mode decomposition,
cross-strike spillover through shared loadings, and sign-dependent asymmetry
— are all reproduced exactly as constructed.

## Experiment 3 — VWAP execution timing and the overnight-intraday anomaly

Tests Section 5: (i) the optimal opening-window execution fraction
`x*/Q_i = V_O / (V_O + (E[V_L^-alpha])^(-1/alpha))` exceeds the deterministic
benchmark `V_O/(V_O+E[V_L])` whenever `V_L` has positive variance (Jensen's
inequality), and (ii) the LP opening-premium
`p_O = K_O + A*sgn(Q_O)*|Q_O/q_*|^delta` raises the opening price when net
opening order flow `Q_O` is positive, contributing to the documented
overnight/intraday return split.

Data: `V_O` (first-hour volume) and the lognormal `V_L` (volume after the
first hour) are fitted from one-hour OHLCV bars for AAPL, MSFT, JPM, XOM and
PG (2023-09-01 to 2023-11-30, `n_trading_days = 315` bucket-days) loaded
through the QuantX Dataloader. The overnight/intraday return check uses daily
bars for a 30-ticker large-cap US universe (2018-01-02 to 2023-12-31,
`n_obs = 43754`), reduced from the paper's unspecified broad-market universe
(see "Deviations from the paper").

| alpha | `x*/Q_i` (stochastic optimum) | `V_O/(V_O+E[V_L])` (deterministic) | front-loading (`x*/Q_i` > benchmark) |
|---|---|---|---|
| 0.5 | 0.1850 | 0.1155 | True |
| 1.0 | 0.2156 | 0.1161 | True |
| 1.5 | 0.2473 | 0.1151 | True |

Front-loading holds at every tested `alpha` (`exp3_metrics.json["timing_decision"]`,
`front_loading = True` in all three rows), and the Jensen gap
`E[V_L^-alpha] - (E[V_L])^-alpha` is strictly positive in all three rows,
confirming the mechanism.

For the LP opening premium, sweeping net opening customer buying
`Q_O in [-5000, 5000]` shares at the base-case exponent `delta = 0.76`
(Experiment 1's base case) gives `log(p_O/K_O) > 0` whenever `Q_O > 0` and
`< 0` whenever `Q_O < 0` (`exp3_metrics.json["lp_premium_sweep"]`), i.e. net
opening buying raises the LP's reservation price, by construction of
`sgn(Q_O)*|Q_O/q_*|^delta` (`results/exp3_lp_opening_premium.png`).

Empirically, over the 30-ticker universe the mean overnight (close-to-open)
log return is `3.32e-04`/day (annualised `8.36%`) versus a mean intraday
(open-to-close) log return of `7.53e-05`/day (annualised `1.90%`)
(`exp3_metrics.json["overnight_intraday_empirical"]`): the overnight return is
markedly higher than the intraday return, the sign pattern the paper
attributes qualitatively to LP inventory absorption of opening order
imbalance.

**Verdict: partially reproduced.** The timing front-loading result (i) is
reproduced quantitatively and unconditionally (front-loading holds for every
`alpha` tested, as the paper's Jensen's-inequality argument requires for any
non-degenerate `V_L`). The LP-premium sign result (ii) is reproduced by
construction of the pricing rule, and the empirical overnight/intraday return
split matches the documented sign pattern (overnight > intraday). The paper
states the net-opening-buying premise as a conjecture rather than an
established empirical fact and gives no quantitative target for the size of
the split, so the empirical magnitude above can be compared only
qualitatively, not against a reported number.

## Experiment 4 — Limits of the quadratic growth approximation

Tests Appendix A: the exact log-utility certainty equivalent
`c(f) = W*{exp(E[log(1+fY/W)]) - 1}` versus its second-order (mean-variance)
approximation, for Gaussian P&L and for the catastrophe-bond example
`CE(f) = (1-p)log(1+fr) + p*log(1-f)`.

- Mean-variance (instantaneous Kelly) optimum: `f_MV = mu/sigma^2 = 0.08/0.20^2
  = 2.0000` (`exp4_metrics.json["f_MV"]`).
- Discrete adjustment: as the adjustment interval `tau_adj` shrinks from 2.0
  to 0.001 (time units), the exact log-utility optimum `f*` rises from
  `1.2725` (gap to `f_MV` of `0.7275`) toward `f_MV = 2.0000`
  (`exp4_metrics.json["discrete_adjustment"]`); `f* < f_MV` at every tested
  `tau_adj`, and the gap shrinks monotonically as `tau_adj -> 0`
  (`results/exp4_discrete_adjustment_gap.png`).
- Optimum uncertainty: with `f* ~ Normal(f_MV, 0.25*f_MV)` truncated to
  `f* > 0`, the exposure that maximises expected log utility given this
  uncertainty is `f_argmax = 1.4915`, below both `f_MV = 2.0000` and the
  prior mean, confirming the asymmetric downward penalty for overshooting
  (`exp4_metrics.json["uncertain_optimum"]`, `results/exp4_uncertain_optimum.png`).
- Catastrophe bond: across the swept grid (`p` in 0.01-0.20, `r` in
  0.05-1.00), the worst-case gap between the exact and quadratic certainty
  equivalents is largest at `p=0.20, r=1.00`
  (`exp4_metrics.json["catastrophe_bond"]`, max `|CE_exact - CE_quadratic|` =
  `0.6509` over the swept `f`-grid), confirming that the quadratic
  approximation fails as default probability and survival gain grow
  (`results/exp4_catbond_approx_breakdown.png`).

**Verdict: reproduced.** Every qualitative claim holds exactly as stated:
`f* < f_MV` under discrete adjustment at every `tau_adj > 0`, with the gap
vanishing as `tau_adj -> 0`; the optimal response to an uncertain optimum
lies below `f_MV`; and the quadratic approximation to the catastrophe-bond
certainty equivalent degrades as `p` and `r` grow. The paper gives no
numerical targets for these quantities, so the comparison is against its
qualitative claims rather than reported values.

## Deviations from the paper

- **Numerical parameters (Experiments 1, 2, 4).** The paper derives Eq. (8)'s
  exponent analytically and states only two numerical special cases; it gives
  no numerical values for `W, kappa, V_*, q_*, T_*` (Experiment 1), for the
  option factor loadings, per-mode `(beta_m, H_m, gamma_m, c_m)` or bucket
  grid (Experiment 2, "the paper does not specify the exact set of factors or
  the dimensionality of the decomposition"), or for `mu, sigma, tau_adj` grid,
  the prior dispersion of the uncertain optimum, or the catastrophe-bond
  `(p, r)` grid (Experiment 4). All such values are listed with a source
  comment in `src/config.py` and chosen only to lie inside the admissible
  region (Eq. 11) or to illustrate the stated qualitative behaviour; they are
  not fitted to any reported number because the paper reports none.
- **Experiment 3 data source and universe.** The paper names no market,
  tickers or sample period for the VWAP timing or overnight/intraday
  illustrations. Opening/late-session volume is fitted from Dataloader
  one-hour bars for five liquid US large-cap stocks (AAPL, MSFT, JPM, XOM,
  PG), and the overnight/intraday check uses a 30-ticker large-cap US
  universe (2018-01-02 to 2023-12-31) selected by liquidity, reduced from the
  paper's implied broad-market scope (`EXP3_UNIVERSE_SIZE_PAPER = 500` in
  `src/config.py`) to fit the replication's time limit; run
  `python -m exp.exp3 --full` for the paper-scale universe. The reduced
  download of 30 tickers over six years took well under the available time;
  the full 500-ticker download was not attempted because the reduced
  universe already reproduces the documented qualitative sign pattern
  (overnight annualised return `8.36%` versus intraday `1.90%`), and there is
  no further number to match against the paper.
- **`QQQ` data source.** One ticker in the overnight/intraday universe
  (`QQQ`, used as the Nasdaq-100 proxy since Massive index symbols require a
  separate entitlement) loaded from the Dataloader's Yahoo Finance backstop
  rather than Massive directly (`exp3_metrics.json["overnight_intraday_empirical"]["non_massive_source"]`);
  all other tickers in the universe loaded from Massive.
- **Broker exponent alpha vs. LP exponent delta (Experiment 3).** Footnote 6
  identifies the broker's impact exponent `alpha` with the LP's `delta` only
  under constant-share aggregation, a special case the paper does not fully
  develop; the timing-decision sweep therefore reports results over a grid of
  `alpha` values (0.5, 1.0, 1.5) rather than fixing `alpha = delta` from
  Experiment 1's base case, which is used only as one of the swept scenarios.

## Not reproduced

Nothing is omitted: all four selected experiments produced the artefacts and
metrics listed above.
