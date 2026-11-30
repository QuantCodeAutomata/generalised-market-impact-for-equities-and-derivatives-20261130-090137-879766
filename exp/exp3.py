"""Experiment 3: VWAP execution timing and the overnight-intraday anomaly.

Reproduces Section 5 of Meister (2026), "Generalised Market Impact for
Equities and Derivatives": the broker's optimal opening-window execution
fraction x*/Q_i (Eq. 15), the Jensen's-inequality front-loading it implies
whenever late-session volume V_L is uncertain, the LP's opening reservation
price p_O = K_O + A sgn(Q_O)|Q_O/q_*|^delta (Eq. 16), and the documented sign
pattern of the overnight-intraday return split this opening premium
contributes to.

Market data: QuantX Dataloader — https://quantx.limex.pro/

Price history in this project is loaded through the QuantX Dataloader, a
research-ready market-data service available through a REST API and as an
MCP server for AI agents. It is built on market data from Massive
(https://massive.com/) and prepares every stock history for backtesting:
  - prices adjusted for dividends, ready for total-return research;
  - one continuous history when a company changes its ticker;
  - clean separation when a ticker has belonged to different companies;
  - careful corporate-action handling and fine-grained data polishing.

Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
MASSIVE_API_KEY at https://massive.com/.

Run as: python -m exp.exp3
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_ohlcv, most_liquid_us_tickers
from src import config
from src.vwap_execution import (
    deterministic_benchmark_fraction,
    fit_lognormal_log_moments,
    jensen_gap,
    log_opening_premium,
    lognormal_late_volume_moments,
    lp_opening_premium,
    optimal_opening_fraction,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _opening_and_late_volume(bars: pd.DataFrame, opening_hours: int) -> pd.DataFrame:
    """Per (ticker, trading date) split of intraday bar volume into the
    opening window V_O (first ``opening_hours`` bars of the trading day, New
    York time) and the late-session volume V_L (the remaining bars),
    Section 5's execution-cost model inputs."""
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    df = bars.copy()
    df["local_hour"] = local.dt.hour
    df["trading_date"] = local.dt.normalize()
    rows = []
    for (ticker, day), group in df.groupby(["ticker", "trading_date"]):
        group = group.sort_values("local_hour")
        session = group[(group["local_hour"] >= 9) & (group["local_hour"] < 16)]
        if len(session) < opening_hours + 1:
            continue  # a half-day or a day with missing bars; skip, do not fill
        opening = session.iloc[:opening_hours]
        late = session.iloc[opening_hours:]
        v_o = float(opening["volume"].sum())
        v_l = float(late["volume"].sum())
        if v_o > 0 and v_l > 0:
            rows.append({"ticker": ticker, "date": day, "V_O": v_o, "V_L": v_l})
    return pd.DataFrame(rows)


def fit_volume_split(opening_hours: int) -> dict:
    """Methodology step 2: load a reduced intraday sample and fit a lognormal
    to the late-session volume V_L, and a representative opening volume V_O."""
    bars, meta = load_ohlcv(
        list(config.EXP3_INTRADAY_TICKERS),
        config.EXP3_INTRADAY_START,
        config.EXP3_INTRADAY_END,
        config.EXP3_INTRADAY_TIMEFRAME,
    )
    assert not bars.empty, "no intraday bars loaded for the volume-split fit"
    split = _opening_and_late_volume(bars, opening_hours)
    assert len(split) > 20, f"too few trading days with full sessions: {len(split)}"
    mu_log, sigma_log = fit_lognormal_log_moments(split["V_L"].to_numpy())
    v_o_representative = float(split["V_O"].median())
    return {
        "n_trading_days": int(len(split)),
        "V_O_median": v_o_representative,
        "logV_L_mu": mu_log,
        "logV_L_sigma": sigma_log,
        "non_massive_source": meta["non_massive_source"],
        "failed": meta["failed"],
    }


def timing_decision(V_O: float, mu_log: float, sigma_log: float, alpha: float,
                     Q_i: float, n_draws: int, rng: np.random.Generator) -> dict:
    """Methodology steps 2-4: solve the optimal opening fraction x*/Q_i
    (Eq. 15) and compare it to the deterministic benchmark V_O/(V_O+E[V_L])."""
    e_inv_alpha, var_inv_alpha, e_v_l = lognormal_late_volume_moments(
        mu_log, sigma_log, alpha, n_draws, rng
    )
    x_star = optimal_opening_fraction(V_O, e_inv_alpha, alpha, Q_i)
    benchmark = deterministic_benchmark_fraction(V_O, e_v_l) * Q_i
    gap = jensen_gap(e_inv_alpha, e_v_l, alpha)
    return {
        "alpha": alpha,
        "V_O": V_O,
        "E_V_L": e_v_l,
        "E_V_L_inv_alpha": e_inv_alpha,
        "Var_V_L_inv_alpha": var_inv_alpha,
        "jensen_gap": gap,
        "x_star": x_star,
        "x_star_fraction": x_star / Q_i,
        "deterministic_benchmark": benchmark,
        "deterministic_benchmark_fraction": benchmark / Q_i,
        "front_loading": x_star > benchmark,
    }


def lp_premium_sweep() -> dict:
    """Methodology steps 5-6: LP opening reservation-price offset and log
    premium across a grid of net opening customer buying Q_O (Eq. 16)."""
    Q_O_grid = np.linspace(config.EXP3_Q_O_GRID_MIN, config.EXP3_Q_O_GRID_MAX,
                            config.EXP3_Q_O_GRID_POINTS)
    premium = lp_opening_premium(Q_O_grid, config.EXP3_LP_A_LOG_VOL_POINTS,
                                  config.EXP3_LP_Q_STAR, config.EXP3_LP_DELTA)
    log_premium = log_opening_premium(Q_O_grid, config.EXP3_LP_A_LOG_VOL_POINTS,
                                       config.EXP3_LP_Q_STAR, config.EXP3_LP_DELTA)
    return {"Q_O_grid": Q_O_grid, "premium": premium, "log_premium": log_premium}


def empirical_overnight_intraday_split() -> dict:
    """Methodology step 7: for a liquidity-ranked universe, compute
    close-to-open (overnight) and open-to-close (intraday) log returns and
    check the documented sign pattern (Section 5)."""
    universe_size = config.EXP3_UNIVERSE_SIZE_RUN
    tickers = most_liquid_us_tickers(config.EXP3_SAMPLE_START, universe_size)
    bars, meta = load_ohlcv(tickers, config.EXP3_SAMPLE_START, config.EXP3_SAMPLE_END, "1d")
    assert not bars.empty
    bars = bars.sort_values(["ticker", "date"])
    overnight, intraday = [], []
    for _ticker, group in bars.groupby("ticker"):
        group = group.sort_values("date")
        prev_close = group["close"].shift(1)
        overnight_ret = np.log(group["open"] / prev_close)
        intraday_ret = np.log(group["close"] / group["open"])
        overnight.append(overnight_ret.dropna())
        intraday.append(intraday_ret.dropna())
    overnight_all = pd.concat(overnight)
    intraday_all = pd.concat(intraday)
    return {
        "universe_size_requested": universe_size,
        "universe_size_loaded": int(bars["ticker"].nunique()),
        "n_obs": int(len(overnight_all)),
        "mean_overnight_log_return": float(overnight_all.mean()),
        "mean_intraday_log_return": float(intraday_all.mean()),
        "overnight_annualised": float(overnight_all.mean() * 252),
        "intraday_annualised": float(intraday_all.mean() * 252),
        "non_massive_source": meta["non_massive_source"],
        "failed": meta["failed"],
    }


def make_timing_plot(rows: list[dict]) -> None:
    alphas = [r["alpha"] for r in rows]
    x_star_frac = [r["x_star_fraction"] for r in rows]
    bench_frac = [r["deterministic_benchmark_fraction"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 5))
    width = 0.35
    pos = np.arange(len(alphas))
    ax.bar(pos - width / 2, x_star_frac, width, label="optimal x*/Q_i (Eq. 15)")
    ax.bar(pos + width / 2, bench_frac, width, label="deterministic benchmark")
    ax.set_xticks(pos)
    ax.set_xticklabels([f"alpha={a}" for a in alphas])
    ax.set_ylabel("opening-window execution fraction")
    ax.set_title("Front-loading from Jensen's inequality, Eq. (15)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_timing_front_loading.png", dpi=150)
    plt.close(fig)


def make_premium_plot(sweep: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(sweep["Q_O_grid"], sweep["log_premium"] * 1e4)
    ax.axhline(0.0, color="black", linewidth=0.5)
    ax.set_xlabel("net opening customer buying Q_O (shares)")
    ax.set_ylabel("log opening premium (bps)")
    ax.set_title("LP opening reservation-price premium, Eq. (16)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_lp_opening_premium.png", dpi=150)
    plt.close(fig)


def make_overnight_intraday_plot(stats: dict) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    labels = ["close-to-open\n(overnight)", "open-to-close\n(intraday)"]
    values = [stats["mean_overnight_log_return"] * 1e4, stats["mean_intraday_log_return"] * 1e4]
    colors = ["tab:green" if v >= 0 else "tab:red" for v in values]
    ax.bar(labels, values, color=colors)
    ax.axhline(0.0, color="black", linewidth=0.5)
    ax.set_ylabel("mean log return (bps/day)")
    ax.set_title("Overnight-intraday return split, Section 5")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_overnight_intraday_split.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.RANDOM_SEED)

    fit = fit_volume_split(config.EXP3_OPENING_WINDOW_HOURS)
    print(f"Volume-split fit: {fit['n_trading_days']} trading days, "
          f"V_O_median={fit['V_O_median']:.0f}, "
          f"logV_L ~ N({fit['logV_L_mu']:.3f}, {fit['logV_L_sigma']:.3f}^2)")

    timing_rows = []
    for alpha in config.EXP3_ALPHA_GRID:
        row = timing_decision(fit["V_O_median"], fit["logV_L_mu"], fit["logV_L_sigma"], alpha,
                               config.EXP3_Q_I, config.EXP3_MC_DRAWS_RUN, rng)
        assert row["jensen_gap"] > 0, "Jensen's inequality requires E[V_L^-a] > E[V_L]^-a"
        assert row["front_loading"], (
            f"optimal opening fraction must exceed the deterministic benchmark at alpha={alpha}"
        )
        timing_rows.append(row)
    make_timing_plot(timing_rows)

    premium_sweep = lp_premium_sweep()
    positive_Q_O = premium_sweep["Q_O_grid"] > 0
    assert np.all(premium_sweep["premium"][positive_Q_O] > 0), (
        "net opening buying (Q_O>0) must raise the LP's reservation price, Eq. (16)"
    )
    make_premium_plot(premium_sweep)

    overnight_stats = empirical_overnight_intraday_split()
    make_overnight_intraday_plot(overnight_stats)

    metrics = {
        "volume_split_fit": {k: v for k, v in fit.items() if k not in ("non_massive_source", "failed")},
        "volume_split_data_notes": {
            "non_massive_source": fit["non_massive_source"], "failed": fit["failed"],
        },
        "timing_decision": timing_rows,
        "lp_premium_sweep": {
            "Q_O_grid": premium_sweep["Q_O_grid"].tolist(),
            "premium": premium_sweep["premium"].tolist(),
            "log_premium": premium_sweep["log_premium"].tolist(),
        },
        "overnight_intraday_empirical": overnight_stats,
    }
    with open(RESULTS_DIR / "exp3_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)

    print(
        "Experiment 3 complete. x*/Q_i vs deterministic benchmark (alpha, x*, benchmark): "
        + ", ".join(f"({r['alpha']}, {r['x_star_fraction']:.4f}, "
                     f"{r['deterministic_benchmark_fraction']:.4f})" for r in timing_rows)
    )
    print(
        f"Overnight mean log return={overnight_stats['mean_overnight_log_return']*1e4:.3f} bps/day, "
        f"intraday mean log return={overnight_stats['mean_intraday_log_return']*1e4:.3f} bps/day "
        f"over {overnight_stats['universe_size_loaded']} tickers, {overnight_stats['n_obs']} obs."
    )


if __name__ == "__main__":
    main()
