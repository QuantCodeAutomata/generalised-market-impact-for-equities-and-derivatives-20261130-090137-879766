# Generalised Market Impact for Equities and Derivatives

Replication of: Bernhard K Meister, "Generalised Market Impact for Equities
and Derivatives" (November 30, 2026).

The paper takes the perspective of a liquidity provider (LP) who must decide
at what price to accept incremental inventory under a mean-variance
criterion. The LP's reservation-price schedule scales with position size as
a power law whose exponent, delta, is a function of three inputs: the
variance-scaling exponent beta, the Hurst exponent H of the hedged residual
P&L, and the holding-horizon exponent gamma. The paper applies the result to
option volatility-surface risk, to a broker's VWAP execution-timing problem
and the overnight/intraday return split, and discusses the limits of the
mean-variance (quadratic) approximation to expected log growth.

This repository reproduces four experiments:

1. **`exp/exp1.py`** — LP reservation-price schedule and impact-exponent
   derivation (Section 3, Eqs. 3-11, Proposition 1).
2. **`exp/exp2.py`** — option volatility-surface quote adjustment via factor
   decomposition (Section 4).
3. **`exp/exp3.py`** — VWAP execution timing and the overnight-intraday
   return anomaly (Section 5).
4. **`exp/exp4.py`** — limits of the quadratic growth approximation:
   discrete adjustment and optimum uncertainty (Appendix A).

## Repository layout

```
src/     flat library modules: lp_impact.py, vol_surface_factors.py,
         vwap_execution.py, log_growth.py, config.py
exp/     one script per experiment, calling only src/ functions
data/    data_loader.py: OHLCV bars via the QuantX Dataloader REST API
tests/   pytest unit tests for src/ and experiment-level checks
results/ RESULTS.md, aggregate metrics (*.json) and static plots (*.png)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill DATALOADER_API_KEY / MASSIVE_API_KEY for exp3
```

`exp/exp3.py` is the only experiment that touches market data (the intraday
volume split and the overnight/intraday return check); the other three
experiments are self-contained numerical derivations and need no API keys.

## Running

```bash
python -m pytest -m "not market_data" -q   # unit tests, no API keys needed
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3       # requires DATALOADER_API_KEY and MASSIVE_API_KEY
python -m exp.exp4
```

or simply `./reproduce.sh`, which runs the same commands. Every experiment
script overwrites its outputs in `results/`; `results/RESULTS.md` is updated
by hand after inspecting the new files.

`exp/exp3.py` accepts `--full` to run the paper-scale universe
(`EXP3_UNIVERSE_SIZE_PAPER` in `src/config.py`) instead of the reduced
universe used for the committed results (see `results/RESULTS.md` for the
reduction and its justification).

## Tests

```bash
python -m pytest -q                       # full suite, needs API keys for market_data tests
python -m pytest -m "not market_data" -q  # unit tests only
```

`tests/conftest.py` loads a reduced market-data slice once per session and
caches it; `market_data`-marked tests are skipped automatically when
`DATALOADER_API_KEY` is not set.
