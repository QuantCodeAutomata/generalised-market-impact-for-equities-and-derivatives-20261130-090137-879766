"""Experiment 4: limits of the quadratic certainty-equivalent approximation
to expected log growth.

Reproduces Appendix A of Meister (2026), "Generalised Market Impact for
Equities and Derivatives": the instantaneous mean-variance (Kelly) optimum
f_MV = mu/sigma^2 (Eq. 18), its downward shift under discrete adjustment
(finite tau_adj) and under uncertainty about the true optimum f*, and the
catastrophe-bond example (Eq. 19) illustrating where the quadratic
approximation to the exact certainty equivalent breaks down.

Run as: python -m exp.exp4
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.log_growth import (
    catastrophe_bond_ce,
    catastrophe_bond_optimum,
    catastrophe_bond_quadratic_approx,
    exact_log_ce_gaussian_mc,
    exact_log_ce_gaussian_quadrature,
    exact_log_utility_optimum,
    expected_utility_under_uncertain_target,
    mean_variance_optimum,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def discrete_adjustment_sweep(f_mv: float) -> list[dict]:
    """Methodology steps 2 and 4: for each discrete-adjustment interval
    tau_adj, find the exact log-utility optimum f* and compare it to f_MV."""
    rows = []
    for tau_adj in config.EXP4_TAU_ADJ_GRID:
        f_star = exact_log_utility_optimum(config.EXP4_W0, config.EXP4_MU, config.EXP4_SIGMA, tau_adj)
        rows.append({
            "tau_adj": tau_adj,
            "f_star": f_star,
            "f_MV": f_mv,
            "gap": f_mv - f_star,
        })
    return rows


def uncertain_optimum_case(f_mv: float) -> dict:
    """Methodology step 5: expected CE when the true optimum f* is uncertain,
    f* ~ Normal(f_MV, sigma_fstar) truncated positive."""
    f_star_sigma = config.EXP4_FSTAR_REL_SIGMA * f_mv
    f_grid = np.linspace(0.0, 2.0 * f_mv, 60)
    expected_ce = expected_utility_under_uncertain_target(
        f_grid, f_star_mean=f_mv, f_star_sigma=f_star_sigma, W=config.EXP4_W0,
        mu=config.EXP4_MU, sigma=config.EXP4_SIGMA, horizon=1.0,
    )
    f_argmax = float(f_grid[int(np.argmax(expected_ce))])
    return {
        "f_star_sigma": f_star_sigma,
        "f_grid": f_grid,
        "expected_ce": expected_ce,
        "f_argmax": f_argmax,
        "f_MV": f_mv,
    }


def catastrophe_bond_sweep() -> list[dict]:
    """Methodology step 6: for each (p, r) pair, compare the exact CE
    (Eq. 19) to its quadratic approximation, both pointwise and at the
    respective optima."""
    f_grid = np.linspace(0.0, 0.99, config.EXP4_CATBOND_F_GRID_POINTS)
    rows = []
    for p, r in itertools.product(config.EXP4_CATBOND_P_GRID, config.EXP4_CATBOND_R_GRID):
        ce_exact = catastrophe_bond_ce(f_grid, p, r)
        ce_quad = catastrophe_bond_quadratic_approx(f_grid, p, r)
        max_abs_ce_gap = float(np.max(np.abs(ce_exact - ce_quad)))
        f_exact_opt = catastrophe_bond_optimum(p, r)
        f_quad_opt = float(f_grid[int(np.argmax(ce_quad))])
        rows.append({
            "p": p, "r": r,
            "max_abs_ce_gap": max_abs_ce_gap,
            "f_exact_optimum": f_exact_opt,
            "f_quadratic_optimum": f_quad_opt,
            "abs_optimum_gap": abs(f_exact_opt - f_quad_opt),
        })
    return rows


def make_discrete_adjustment_plot(rows: list[dict]) -> None:
    tau_adj = [row["tau_adj"] for row in rows]
    gaps = [row["gap"] for row in rows]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(tau_adj, gaps, "o-")
    ax.set_xscale("log")
    ax.set_xlabel("tau_adj (discrete-adjustment interval)")
    ax.set_ylabel("gap = f_MV - f*")
    ax.set_title("Appendix A, discrete adjustment: gap vs tau_adj")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_discrete_adjustment_gap.png", dpi=150)
    plt.close(fig)


def make_uncertain_optimum_plot(case: dict) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(case["f_grid"], case["expected_ce"], "-", label="expected CE")
    ax.axvline(case["f_MV"], color="black", linestyle="--", label="f_MV")
    ax.axvline(case["f_argmax"], color="red", linestyle=":", label="f_argmax")
    ax.set_xlabel("candidate fraction f")
    ax.set_ylabel("expected certainty equivalent")
    ax.set_title("Appendix A, uncertainty about the optimum")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_uncertain_optimum.png", dpi=150)
    plt.close(fig)


def make_catastrophe_bond_plot(rows: list[dict]) -> None:
    idx_largest = int(np.argmax([row["max_abs_ce_gap"] for row in rows]))
    p, r = rows[idx_largest]["p"], rows[idx_largest]["r"]
    f_grid = np.linspace(0.0, 0.99, config.EXP4_CATBOND_F_GRID_POINTS)
    ce_exact = catastrophe_bond_ce(f_grid, p, r)
    ce_quad = catastrophe_bond_quadratic_approx(f_grid, p, r)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(f_grid, ce_exact, "-", label="exact CE, Eq. (19)")
    ax.plot(f_grid, ce_quad, "--", label="quadratic approximation")
    ax.set_xlabel("invested fraction f")
    ax.set_ylabel("certainty equivalent")
    ax.set_title(f"Eq. (19): quadratic approximation breakdown, p={p}, r={r}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_catbond_approx_breakdown.png", dpi=150)
    plt.close(fig)


def cross_check_quadrature_against_mc(f_mv: float, rng: np.random.Generator) -> None:
    """Step 7: cross-check the deterministic quadrature estimate against a
    Monte Carlo estimate at one point, away from the quadrature's
    bankruptcy-node region (a small f relative to f_MV)."""
    f = 0.05 * f_mv
    horizon = 1.0
    ce_quad = exact_log_ce_gaussian_quadrature(f, config.EXP4_W0, config.EXP4_MU, config.EXP4_SIGMA, horizon)
    ce_mc = exact_log_ce_gaussian_mc(f, config.EXP4_W0, config.EXP4_MU, config.EXP4_SIGMA, horizon,
                                      config.EXP4_MC_DRAWS_RUN, rng)
    rel_diff = abs(ce_mc - ce_quad) / max(abs(ce_quad), 1e-12)
    assert rel_diff < 0.05, f"MC vs quadrature mismatch: {ce_mc} vs {ce_quad} (rel diff {rel_diff:.3%})"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.RANDOM_SEED)

    # Step 1: mean-variance optimum.
    f_mv = mean_variance_optimum(config.EXP4_MU, config.EXP4_SIGMA)
    assert f_mv > 0

    cross_check_quadrature_against_mc(f_mv, rng)

    # Steps 2 and 4: discrete-adjustment sweep.
    adjustment_rows = discrete_adjustment_sweep(f_mv)
    for row in adjustment_rows:
        assert row["f_star"] < row["f_MV"] + 1e-6, (
            f"f* must lie below f_MV (tau_adj={row['tau_adj']}): "
            f"f*={row['f_star']}, f_MV={row['f_MV']}"
        )
    gaps_by_decreasing_tau = [row["gap"] for row in adjustment_rows]  # grid is already sorted descending
    assert np.all(np.diff(gaps_by_decreasing_tau) <= 1e-6), (
        f"gap must be non-increasing as tau_adj decreases: {gaps_by_decreasing_tau}"
    )
    make_discrete_adjustment_plot(adjustment_rows)

    # Step 5: uncertain optimum.
    uncertain_case = uncertain_optimum_case(f_mv)
    assert uncertain_case["f_argmax"] < f_mv, (
        f"f_argmax={uncertain_case['f_argmax']} should be below f_MV={f_mv}"
    )
    make_uncertain_optimum_plot(uncertain_case)

    # Step 6: catastrophe-bond example.
    catbond_rows = catastrophe_bond_sweep()
    max_gap_idx = int(np.argmax([row["max_abs_ce_gap"] for row in catbond_rows]))
    min_gap_idx = int(np.argmin([row["max_abs_ce_gap"] for row in catbond_rows]))
    largest_gap = catbond_rows[max_gap_idx]["max_abs_ce_gap"]
    smallest_gap = catbond_rows[min_gap_idx]["max_abs_ce_gap"]
    ordering_holds = largest_gap >= 2.0 * smallest_gap
    max_row = catbond_rows[max_gap_idx]
    p_values, r_values = config.EXP4_CATBOND_P_GRID, config.EXP4_CATBOND_R_GRID
    high_p_or_r = (max_row["p"] >= p_values[len(p_values) // 2]) or (max_row["r"] >= r_values[len(r_values) // 2])
    assert ordering_holds and high_p_or_r, (
        f"quadratic approximation should fail worst at large p/r: largest={max_row}, "
        f"smallest_gap={smallest_gap}"
    )
    make_catastrophe_bond_plot(catbond_rows)

    metrics = {
        "f_MV": f_mv,
        "discrete_adjustment": adjustment_rows,
        "uncertain_optimum": {
            "f_star_sigma": uncertain_case["f_star_sigma"],
            "f_argmax": uncertain_case["f_argmax"],
            "f_MV": uncertain_case["f_MV"],
        },
        "catastrophe_bond": catbond_rows,
    }
    with open(RESULTS_DIR / "exp4_metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2, default=float)

    print(
        f"Experiment 4 complete. f_MV={f_mv:.4f}, "
        f"max discrete-adjustment gap={max(row['gap'] for row in adjustment_rows):.4f}, "
        f"uncertain-optimum f_argmax={uncertain_case['f_argmax']:.4f}, "
        f"catbond worst max_abs_ce_gap={largest_gap:.4f} at p={max_row['p']}, r={max_row['r']}"
    )


if __name__ == "__main__":
    main()
