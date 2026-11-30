# Repository guide for coding agents

This repository reproduces four experiments from Bernhard K Meister,
"Generalised Market Impact for Equities and Derivatives" (2026): the
liquidity-provider reservation-price schedule and impact exponent (Section
3), the option volatility-surface factor decomposition (Section 4), the VWAP
execution-timing and overnight-intraday anomaly (Section 5), and the limits
of the quadratic growth approximation (Appendix A).

## Layout

- `src/` — flat library modules, no subpackages: `lp_impact.py` (Eqs. 1-11),
  `vol_surface_factors.py` (Section 4), `vwap_execution.py` (Section 5),
  `log_growth.py` (Appendix A), `config.py` (every experiment parameter as a
  module-level variable with a source comment).
- `exp/` — `exp1.py`..`exp4.py`, each calling only `src/` functions and
  writing its outputs to `results/`. Run as `python -m exp.exp1`, etc.
- `data/` — `data_loader.py` loads OHLCV bars through the QuantX Dataloader
  REST API (`POST https://quantx-api.limex.pro/apis/dataloader/fetch-ohlcvs`)
  for `exp/exp3.py`'s intraday volume split and overnight/intraday check.
  Downloaded data is never committed; `data/cache/` is gitignored.
- `tests/` — pytest unit tests for `src/`. Market-data tests are marked
  `@pytest.mark.market_data` and use a session-scoped fixture in
  `tests/conftest.py` that loads a small slice once and caches it; they are
  skipped automatically when `DATALOADER_API_KEY` is not set.
- `results/` — `RESULTS.md` plus the `*.json` aggregate metrics and `*.png`
  static plots produced by the four experiments. No per-experiment
  subdirectories, no time series, no `.html` files.

## Conventions

- All experiment parameters live in `src/config.py` as `UPPER_CASE`
  module-level variables, grouped by experiment, each with a comment stating
  its meaning, unit and source (a paper equation/section, or "not specified
  in the paper"). No classes or parameter dictionaries.
- Market data is loaded only through `data/data_loader.py`; no module in
  `src/` or `exp/` fetches data itself.
- API keys (`DATALOADER_API_KEY`, `MASSIVE_API_KEY`) are read from an
  uncommitted `.env` file via `load_dotenv()`; `.env.example` holds only
  empty placeholders.
- Experiments run from the repository root as `python -m exp.<name>`; tests
  as `python -m pytest`. No `sys.path` edits.

## Commands

```bash
pip install -r requirements.txt
python -m pytest -m "not market_data" -q   # unit tests, no API keys needed
python -m pytest -q                        # full suite, needs API keys
python -m exp.exp1
python -m exp.exp2
python -m exp.exp3            # needs DATALOADER_API_KEY / MASSIVE_API_KEY
python -m exp.exp3 --full     # paper-scale universe (see results/RESULTS.md)
python -m exp.exp4
./reproduce.sh                # runs the tests and all four experiments
```

## Notes for future changes

- Rerunning an experiment command overwrites its files in `results/`; the
  numbers and verdicts in `results/RESULTS.md` are not regenerated
  automatically and must be checked against the new files and updated by
  hand.
- Never commit raw or market-derived time series (prices, returns, volumes,
  equity curves, signals) or `.html` plots; `results/` holds only aggregate
  metrics and static images.
