"""Option volatility-surface quote adjustment via factor decomposition.

Implements Section 4 of Meister (2026): fixed factor loadings B_{mj} mapping
option-bucket vega exposures q_j to factor exposures z_m = sum_j B_{mj} q_j
(Section 4), the per-mode pricing rule h_m(z_m) = c_m sgn(z_m) |z_m|^delta_m
with delta_m = 1 - beta_m + gamma_m(2H_m-1) (Eq. 13), and the bucket-level
quote adjustment Delta sigma_j = sum_m B_{mj} h_m(z_m) (Eq. 14).

Context7 was checked for sklearn.decomposition.PCA (mentioned in the paper's
implementation notes as one way to build B_{mj}) via the library-research
step; PCA is used here only to build an orthonormal loading matrix from a
parametric level/skew/curvature/term-structure basis, not to replace Eq. (13)
or Eq. (14), which are implemented exactly as given.
"""

from __future__ import annotations

import numpy as np

from src.lp_impact import impact_exponent


def build_factor_loadings(moneyness_buckets: tuple[str, ...],
                           tenor_buckets: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    """Build a fixed loading matrix B_{mj} (factors x buckets).

    Factors are level, skew, curvature (butterfly) and term-structure slope,
    the modes named in Section 4. Loadings are built from a parametric basis
    over the moneyness axis (level: flat; skew: linear in moneyness rank;
    curvature: quadratic/butterfly) and over the tenor axis (term structure:
    linear in tenor rank), then orthonormalised bucket-wise with an SVD
    (sklearn.decomposition.PCA-equivalent) so that z_m = sum_j B_{mj} q_j is
    conjugate to factor quote changes, i.e. B B^T = I (orthonormal rows).
    """
    n_money = len(moneyness_buckets)
    n_tenor = len(tenor_buckets)
    n_buckets = n_money * n_tenor
    bucket_labels = [f"{mny}/{ten}" for ten in tenor_buckets for mny in moneyness_buckets]

    money_rank = np.linspace(-1.0, 1.0, n_money)  # centred moneyness coordinate
    tenor_rank = np.linspace(-1.0, 1.0, n_tenor)  # centred tenor coordinate

    level = np.ones(n_money)
    skew = money_rank
    curvature = money_rank ** 2 - np.mean(money_rank ** 2)  # butterfly, mean-centred

    loadings = np.zeros((4, n_buckets))
    for t_idx in range(n_tenor):
        sl = slice(t_idx * n_money, (t_idx + 1) * n_money)
        loadings[0, sl] = level
        loadings[1, sl] = skew
        loadings[2, sl] = curvature
        loadings[3, sl] = level * tenor_rank[t_idx]  # term-structure slope

    # Orthonormalise rows via SVD (equivalent to sklearn PCA's basis step),
    # so each unit factor exposure z_m = 1 corresponds to a unit-norm bucket
    # pattern: this is the "conjugate to factor quote changes" normalisation.
    u, s, vt = np.linalg.svd(loadings, full_matrices=False)
    loadings_orthonormal = u @ vt
    row_norms = np.linalg.norm(loadings_orthonormal, axis=1, keepdims=True)
    loadings_orthonormal = loadings_orthonormal / row_norms
    return loadings_orthonormal, bucket_labels


def factor_exposures(loadings: np.ndarray, vega_exposures: np.ndarray) -> np.ndarray:
    """Factor exposures z_m = sum_j B_{mj} q_j (Section 4)."""
    assert loadings.shape[1] == vega_exposures.shape[0]
    return loadings @ vega_exposures


def mode_delta(beta_m: np.ndarray, H_m: np.ndarray, gamma_m: np.ndarray) -> np.ndarray:
    """Per-mode exponent delta_m = 1 - beta_m + gamma_m(2H_m - 1), Eq. (13)."""
    return np.array([impact_exponent(b, h, g) for b, h, g in zip(beta_m, H_m, gamma_m)])


def mode_quote_adjustment(z_m: np.ndarray, c_m: np.ndarray, delta_m: np.ndarray) -> np.ndarray:
    """Per-mode quote adjustment h_m(z_m) = c_m sgn(z_m) |z_m|^delta_m, Eq. (13)."""
    return c_m * np.sign(z_m) * np.abs(z_m) ** delta_m


def bucket_quote_adjustment(loadings: np.ndarray, h_m: np.ndarray) -> np.ndarray:
    """Bucket-level implied-vol quote adjustment, Eq. (14):
    Delta sigma_j = sum_m B_{mj} h_m(z_m)."""
    return loadings.T @ h_m


def quote_adjustment_from_exposures(loadings: np.ndarray, vega_exposures: np.ndarray,
                                     beta_m: np.ndarray, H_m: np.ndarray,
                                     gamma_m: np.ndarray, c_m: np.ndarray
                                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full pipeline Eq. (13)-(14): vega exposures -> factor exposures ->
    per-mode adjustments -> bucket-level implied-vol adjustment.

    Returns (z_m, h_m, delta_sigma_j).
    """
    z_m = factor_exposures(loadings, vega_exposures)
    delta_m = mode_delta(beta_m, H_m, gamma_m)
    h_m = mode_quote_adjustment(z_m, c_m, delta_m)
    delta_sigma_j = bucket_quote_adjustment(loadings, h_m)
    return z_m, h_m, delta_sigma_j
