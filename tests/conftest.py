"""Shared pytest fixtures and marker registration.

Market-data tests are marked ``market_data`` and skipped automatically when
``DATALOADER_API_KEY`` is not set, so the default test run (``python -m
pytest``) never depends on a live API call.
"""

from __future__ import annotations

import os

import pytest


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers", "market_data: test loads a reduced slice of real market data"
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"):
        return
    skip_marker = pytest.mark.skip(reason="DATALOADER_API_KEY/MASSIVE_API_KEY not set")
    for item in items:
        if "market_data" in item.keywords:
            item.add_marker(skip_marker)


@pytest.fixture(scope="session")
def reduced_ohlcv_slice(request: pytest.FixtureRequest):
    """A few instruments, a short window, loaded once and cached between runs."""
    from data.data_loader import load_ohlcv

    cache_key = "reduced_ohlcv_slice_v1"
    numeric_cols = ["open", "high", "low", "close", "volume"]
    cached = request.config.cache.get(cache_key, None)
    if cached is not None:
        import pandas as pd

        bars = pd.DataFrame(cached["bars"])
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        bars["date"] = pd.to_datetime(bars["date"])
        bars[numeric_cols] = bars[numeric_cols].apply(pd.to_numeric)
        return bars, cached["meta"]

    bars, meta = load_ohlcv(
        tickers=["AAPL", "MSFT"],
        start_date="2022-01-03",
        end_date="2022-06-30",
        timeframe="1d",
    )
    cache_bars = bars.copy()
    cache_bars["timestamp"] = cache_bars["timestamp"].astype(str)
    cache_bars["date"] = cache_bars["date"].astype(str)
    request.config.cache.set(cache_key, {
        "bars": cache_bars.to_dict(orient="list"),
        "meta": {"failed": meta.get("failed", {})},
    })
    return bars, meta
