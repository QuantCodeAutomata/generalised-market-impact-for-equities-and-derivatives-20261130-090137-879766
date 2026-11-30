"""Unit tests for src/vol_surface_factors.py (Section 4 of Meister (2026)).

Only small, deterministic/synthetic inputs are used; no market-data API is
called anywhere in this file.
"""

from __future__ import annotations

import numpy as np

from src import config
from src.lp_impact import impact_exponent
from src.vol_surface_factors import (
    bucket_quote_adjustment,
    build_factor_loadings,
    factor_exposures,
    mode_delta,
    mode_quote_adjustment,
    quote_adjustment_from_exposures,
)


def test_loadings_shape_and_orthonormality() -> None:
    moneyness_buckets = ("put", "ATM", "call")
    tenor_buckets = ("1m", "3m")
    loadings, bucket_labels = build_factor_loadings(moneyness_buckets, tenor_buckets)
    assert loadings.shape == (4, 6)
    assert len(bucket_labels) == 6
    np.testing.assert_allclose(np.linalg.norm(loadings, axis=1), 1.0)


def test_factor_exposures_linear() -> None:
    loadings = np.array([
        [1.0, 0.0, 2.0, -1.0],
        [0.0, 1.0, -1.0, 0.5],
        [0.5, 0.5, 0.0, 1.0],
        [-1.0, 2.0, 1.0, 0.0],
    ])
    rng = np.random.default_rng(0)
    q1 = rng.normal(size=4)
    q2 = rng.normal(size=4)
    combined = factor_exposures(loadings, q1 + q2)
    separate_sum = factor_exposures(loadings, q1) + factor_exposures(loadings, q2)
    # Linearity of z_m = B q_j holds exactly in exact arithmetic; matmul
    # summation order can differ in floating point, so compare to machine
    # precision rather than bit-for-bit.
    assert np.allclose(combined, separate_sum, atol=1e-12, rtol=0.0)


def test_mode_delta_matches_impact_exponent() -> None:
    triples = [(0.3, 0.55, 0.5), (0.5, 0.6, 0.8), (0.6, 0.5, 0.3), (0.4, 0.65, 1.0)]
    beta_m = np.array([t[0] for t in triples])
    H_m = np.array([t[1] for t in triples])
    gamma_m = np.array([t[2] for t in triples])
    delta_m = mode_delta(beta_m, H_m, gamma_m)
    expected = np.array([impact_exponent(b, h, g) for b, h, g in triples])
    np.testing.assert_allclose(delta_m, expected)


def test_quote_adjustment_sign_asymmetry() -> None:
    rng = np.random.default_rng(1)
    c_m = np.array([0.02, 0.015, 0.01, 0.012])
    delta_m = np.array([0.7, 0.4, 0.85, 0.55])
    z_m = rng.normal(size=4)
    h_pos = mode_quote_adjustment(z_m, c_m, delta_m)
    h_neg = mode_quote_adjustment(-z_m, c_m, delta_m)
    assert np.array_equal(h_neg, -h_pos)


def test_bucket_adjustment_zero_exposure_is_zero() -> None:
    loadings, _ = build_factor_loadings(config.EXP2_MONEYNESS_BUCKETS, config.EXP2_TENOR_BUCKETS)
    n_buckets = loadings.shape[1]
    vega_exposures = np.zeros(n_buckets)
    beta_m = np.array(config.EXP2_FACTOR_BETA)
    H_m = np.array(config.EXP2_FACTOR_H)
    gamma_m = np.array(config.EXP2_FACTOR_GAMMA)
    c_m = np.array(config.EXP2_FACTOR_C)
    z_m, h_m, delta_sigma_j = quote_adjustment_from_exposures(loadings, vega_exposures,
                                                               beta_m, H_m, gamma_m, c_m)
    assert np.all(np.isfinite(h_m))
    assert np.all(np.isfinite(delta_sigma_j))
    assert np.allclose(delta_sigma_j, 0.0)


def test_quote_adjustment_from_exposures_pipeline() -> None:
    loadings, _ = build_factor_loadings(config.EXP2_MONEYNESS_BUCKETS, config.EXP2_TENOR_BUCKETS)
    n_buckets = loadings.shape[1]
    vega_exposures = np.zeros(n_buckets)
    vega_exposures[config.EXP2_TEST_BUCKET_INDEX] = config.EXP2_TEST_VEGA_EXPOSURE
    beta_m = np.array(config.EXP2_FACTOR_BETA)
    H_m = np.array(config.EXP2_FACTOR_H)
    gamma_m = np.array(config.EXP2_FACTOR_GAMMA)
    c_m = np.array(config.EXP2_FACTOR_C)
    z_m, h_m, delta_sigma_j = quote_adjustment_from_exposures(loadings, vega_exposures,
                                                               beta_m, H_m, gamma_m, c_m)
    assert np.all(np.isfinite(delta_sigma_j))
    n_significant = int(np.sum(np.abs(delta_sigma_j) > 1e-8))
    assert n_significant > 1
