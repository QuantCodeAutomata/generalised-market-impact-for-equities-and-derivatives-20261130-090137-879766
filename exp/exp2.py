"""Experiment 2: option volatility-surface quote adjustment via factors.

Reproduces Section 4 of Meister (2026), "Generalised Market Impact for
Equities and Derivatives": the fixed factor loading matrix B_{mj} mapping
option-bucket vega exposures q_j to factor exposures z_m = B q_j (Section 4),
the per-mode pricing rule h_m(z_m) = c_m sgn(z_m) |z_m|^delta_m with
delta_m = 1 - beta_m + gamma_m(2H_m-1) (Eq. 13), and the bucket-level quote
adjustment Delta sigma_j = B^T h_m (Eq. 14). Demonstrates the cross-strike
spillover a single-bucket vega shock induces through the shared factor
loadings, the sign asymmetry of the quote adjustment, and the linearity of
the factor exposures (but not of the bucket-level adjustment) under
superposition of shocks.

Run as: python -m exp.exp2
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.lp_impact import exponent_admissible
from src.vol_surface_factors import (
    bucket_quote_adjustment,
    build_factor_loadings,
    factor_exposures,
    mode_delta,
    mode_quote_adjustment,
    quote_adjustment_from_exposures,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_loadings() -> tuple[np.ndarray, list[str]]:
    """Step 1: build B_{mj} and check shape and row-wise unit L2 norm (the
    "conjugate to factor quote changes" normalisation of Section 4)."""
    loadings, bucket_labels = build_factor_loadings(config.EXP2_MONEYNESS_BUCKETS,
                                                      config.EXP2_TENOR_BUCKETS)
    n_buckets = len(config.EXP2_MONEYNESS_BUCKETS) * len(config.EXP2_TENOR_BUCKETS)
    assert loadings.shape == (4, n_buckets), f"expected (4, {n_buckets}), got {loadings.shape}"
    row_norms = np.linalg.norm(loadings, axis=1)
    assert np.allclose(row_norms, 1.0), f"loading rows must be unit-norm, got {row_norms}"
    return loadings, bucket_labels


def mode_deltas_and_admissibility() -> tuple[np.ndarray, list[bool]]:
    """Step 2: per-mode exponent delta_m (Eq. 13) and admissibility check
    against the interior wedge 0 < delta < 1 (Eq. 11)."""
    beta_m = np.array(config.EXP2_FACTOR_BETA)
    H_m = np.array(config.EXP2_FACTOR_H)
    gamma_m = np.array(config.EXP2_FACTOR_GAMMA)
    delta_m = mode_delta(beta_m, H_m, gamma_m)
    admissible = [exponent_admissible(float(d)) for d in delta_m]
    assert all(admissible), f"all mode exponents must be admissible, got {delta_m}"
    return delta_m, admissible


def single_bucket_shock(loadings: np.ndarray, sign: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steps 3/4: vega shock of `sign * EXP2_TEST_VEGA_EXPOSURE` at bucket
    EXP2_TEST_BUCKET_INDEX, returning (z_m, h_m, delta_sigma_j)."""
    n_buckets = loadings.shape[1]
    vega_exposures = np.zeros(n_buckets)
    vega_exposures[config.EXP2_TEST_BUCKET_INDEX] = sign * config.EXP2_TEST_VEGA_EXPOSURE
    beta_m = np.array(config.EXP2_FACTOR_BETA)
    H_m = np.array(config.EXP2_FACTOR_H)
    gamma_m = np.array(config.EXP2_FACTOR_GAMMA)
    c_m = np.array(config.EXP2_FACTOR_C)
    return quote_adjustment_from_exposures(loadings, vega_exposures, beta_m, H_m, gamma_m, c_m)


def cross_strike_spillover_table(delta_sigma_j: np.ndarray, bucket_labels: list[str]) -> list[dict]:
    """Step 3: cross-sectional table of buckets whose |Delta sigma_j| exceeds
    10% of the maximum |Delta sigma_j| -- the cross-strike spillover from a
    single-bucket vega shock through the shared factor loadings (Eq. 14)."""
    max_abs = float(np.max(np.abs(delta_sigma_j)))
    threshold = 0.1 * max_abs
    rows = []
    for idx, (label, value) in enumerate(zip(bucket_labels, delta_sigma_j)):
        if abs(value) > threshold:
            rows.append({"bucket_index": idx, "bucket_label": label, "delta_sigma_j": float(value)})
    return rows


def two_bucket_superposition(loadings: np.ndarray, other_index: int = 2) -> dict:
    """Step 5: shock two buckets simultaneously and verify z_m is linear in
    the vega exposures (z_m = B q_j), while h_m and Delta sigma_j are NOT
    additive because of the nonlinear per-mode exponent delta_m applied to
    the combined z_m -- this nonlinearity is the point of the cross-strike
    analysis, so additivity is checked only for z_m."""
    n_buckets = loadings.shape[1]
    q1 = np.zeros(n_buckets)
    q1[config.EXP2_TEST_BUCKET_INDEX] = config.EXP2_TEST_VEGA_EXPOSURE
    q2 = np.zeros(n_buckets)
    q2[other_index] = config.EXP2_TEST_VEGA_EXPOSURE

    z1 = factor_exposures(loadings, q1)
    z2 = factor_exposures(loadings, q2)
    z_combined = factor_exposures(loadings, q1 + q2)
    linear = bool(np.allclose(z_combined, z1 + z2))
    max_abs_diff = float(np.max(np.abs(z_combined - (z1 + z2))))
    assert linear, "z_m must be exactly linear in vega exposures (z_m = B q_j)"
    return {"z_m_linear": linear, "z_m_max_abs_diff": max_abs_diff}


def make_plot(delta_sigma_j: np.ndarray, bucket_labels: list[str]) -> None:
    """Step 6: cross-sectional bar chart of Delta sigma_j across buckets for
    the single-bucket shock (Eq. 14, Section 4)."""
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(bucket_labels))
    ax.bar(x, delta_sigma_j * 1e2)  # implied-vol points
    ax.set_xticks(x)
    ax.set_xticklabels(bucket_labels, rotation=90)
    ax.set_xlabel("option bucket (moneyness/tenor)")
    ax.set_ylabel("Delta sigma_j (implied-vol points)")
    ax.set_title("Cross-strike spillover from a single-bucket vega shock, Eq. (14), Section 4")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_cross_strike_spillover.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    loadings, bucket_labels = build_loadings()
    delta_m, admissible = mode_deltas_and_admissibility()

    z_m_pos, h_m_pos, delta_sigma_j_pos = single_bucket_shock(loadings, sign=1.0)
    n_significant = int(np.sum(np.abs(delta_sigma_j_pos) > 1e-8))
    assert n_significant > 1, "a single-bucket vega shock must spill over to other buckets"
    spillover_table = cross_strike_spillover_table(delta_sigma_j_pos, bucket_labels)

    z_m_neg, h_m_neg, delta_sigma_j_neg = single_bucket_shock(loadings, sign=-1.0)
    sign_asymmetry_max_abs_diff = float(np.max(np.abs(delta_sigma_j_neg - (-delta_sigma_j_pos))))
    assert np.allclose(delta_sigma_j_neg, -delta_sigma_j_pos, atol=1e-9), \
        "delta_sigma_j must be odd in the vega exposure (sign asymmetry via sgn(z_m))"

    superposition = two_bucket_superposition(loadings, other_index=2)

    make_plot(delta_sigma_j_pos, bucket_labels)

    metrics = {
        "loadings_shape": list(loadings.shape),
        "delta_m": delta_m.tolist(),
        "delta_m_admissible": admissible,
        "cross_strike_spillover_table": spillover_table,
        "sign_asymmetry_max_abs_diff": sign_asymmetry_max_abs_diff,
        "two_bucket_superposition": superposition,
    }
    with open(RESULTS_DIR / "exp2_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)

    print(f"Experiment 2 complete. {n_significant}/{len(bucket_labels)} buckets show significant "
          f"spillover; sign-asymmetry max abs diff = {sign_asymmetry_max_abs_diff:.3e}; "
          f"z_m superposition max abs diff = {superposition['z_m_max_abs_diff']:.3e}.")


if __name__ == "__main__":
    main()
