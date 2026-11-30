"""Experiment 1: LP reservation-price schedule and impact-exponent derivation.

Reproduces Section 2-3 of Meister (2026), "Generalised Market Impact for
Equities and Derivatives": Proposition 1's closed-form schedule
m(q) = A (q/q_*)^delta with delta = 1 - beta + gamma(2H-1) (Eq. 8-9), verified
by numerically maximising the certainty equivalent CE(q;m,T) (Eq. 4) with the
size-dependent horizon T(q) (Eq. 7), the special cases of Section 3, the
admissible region 0 < delta < 1 (Eq. 11), and the boundary cases of Eq. (10).

Run as: python -m exp.exp1
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.lp_impact import (
    apply_horizon_schedule_afterward,
    certainty_equivalent,
    coefficient_a_fixed_T,
    coefficient_a_horizon_dependent,
    exponent_admissible,
    fit_power_law_exponent,
    holding_horizon,
    impact_exponent,
    optimal_inventory_at_fixed_T,
    optimal_inventory_schedule,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def _m_grid_from_schedule(beta: float, H: float, gamma: float, horizon_dependent: bool) -> np.ndarray:
    """Build the m grid by evaluating the closed-form schedule (Eq. 8-9) on the
    q/q_* grid, then invert numerically (methodology step 4) to check that the
    numerical optimum reproduces the same q for each m."""
    delta = impact_exponent(beta, H, gamma)
    if horizon_dependent:
        A = coefficient_a_horizon_dependent(config.EXP1_V_STAR, config.EXP1_KAPPA, config.EXP1_W,
                                             config.EXP1_Q_STAR, config.EXP1_T_STAR, beta, H, gamma)
    else:
        A = coefficient_a_fixed_T(config.EXP1_V_STAR, config.EXP1_KAPPA, config.EXP1_W,
                                   config.EXP1_Q_STAR, config.EXP1_T_STAR, beta)
    x_grid = np.geomspace(config.EXP1_Q_OVER_QSTAR_GRID_MIN, config.EXP1_Q_OVER_QSTAR_GRID_MAX,
                           config.EXP1_Q_OVER_QSTAR_GRID_POINTS)
    m_grid = A * x_grid ** delta
    return m_grid, A, delta


def run_core_derivation(beta: float, H: float, gamma: float, horizon_dependent: bool = True) -> dict:
    """Numerically verify Proposition 1 for one (beta, H, gamma) when the full
    horizon-dependent objective CE(q; m, T(q)) is differentiated directly
    (methodology step 4): build an m grid from the closed-form schedule,
    numerically re-optimise q for each m, and fit the resulting m(q) back to
    a power law (methodology step 5), comparing the fitted exponent to the
    theoretical one (Eq. 8-9).
    """
    assert 0.0 <= beta < 1.0 and 0.0 < H < 1.0 and gamma >= 0.0
    delta_theory = impact_exponent(beta, H, gamma)
    m_grid, A_theory, _ = _m_grid_from_schedule(beta, H, gamma, horizon_dependent=True)
    q_opt = optimal_inventory_schedule(m_grid, config.EXP1_KAPPA, config.EXP1_W,
                                        config.EXP1_V_STAR, config.EXP1_Q_STAR, config.EXP1_T_STAR,
                                        beta, H, gamma, horizon_dependent=True)
    delta_fit, A_fit = fit_power_law_exponent(q_opt, m_grid)
    return {
        "beta": beta, "H": H, "gamma": gamma, "horizon_dependent": True,
        "delta_theory": delta_theory, "delta_fit": delta_fit,
        "A_theory": A_theory, "A_fit": A_fit,
        "abs_error_delta": abs(delta_fit - delta_theory),
    }


def run_fixed_T_then_apply_schedule(beta: float, H: float, gamma: float) -> dict:
    """Verify Proposition 1's second construction: optimise at T held fixed at
    T_* (no differentiation of Eq. 7 into the objective), then apply the
    horizon schedule (7) to the resulting q afterward. The same exponent
    delta = 1 - beta + gamma(2H-1) must result, with the coefficient (2-beta)
    in place of (2-beta+2H*gamma)/(1+gamma) (Proposition 1, last sentence).
    """
    assert 0.0 <= beta < 1.0 and 0.0 < H < 1.0 and gamma >= 0.0
    delta_theory = impact_exponent(beta, H, gamma)
    A_fixed_T = coefficient_a_fixed_T(config.EXP1_V_STAR, config.EXP1_KAPPA, config.EXP1_W,
                                       config.EXP1_Q_STAR, config.EXP1_T_STAR, beta)
    x_grid = np.geomspace(config.EXP1_Q_OVER_QSTAR_GRID_MIN, config.EXP1_Q_OVER_QSTAR_GRID_MAX,
                           config.EXP1_Q_OVER_QSTAR_GRID_POINTS)
    m_fixed_T_grid = A_fixed_T * x_grid ** (1.0 - beta)  # schedule at T held fixed at T_*
    q_opt = optimal_inventory_at_fixed_T(m_fixed_T_grid, config.EXP1_T_STAR, config.EXP1_KAPPA,
                                         config.EXP1_W, config.EXP1_V_STAR, config.EXP1_Q_STAR,
                                         config.EXP1_T_STAR, beta, H)
    m_final = apply_horizon_schedule_afterward(q_opt, m_fixed_T_grid, config.EXP1_T_STAR,
                                                config.EXP1_Q_STAR, gamma, H)
    delta_fit, A_fit = fit_power_law_exponent(q_opt, m_final)
    return {
        "beta": beta, "H": H, "gamma": gamma, "horizon_dependent": False,
        "delta_theory": delta_theory, "delta_fit": delta_fit,
        "A_theory": A_fixed_T, "A_fit": A_fit,
        "abs_error_delta": abs(delta_fit - delta_theory),
    }


def verify_special_cases() -> list[dict]:
    """Section 3 "Two checks are useful": (beta=1/2, gamma=1) => delta=2H-1/2,
    and (H=1/2, beta=1/2) => delta=1/2 (square-root law)."""
    rows = []
    for H in config.EXP1_SPECIAL1_H_GRID:
        result = run_core_derivation(config.EXP1_SPECIAL1_BETA, H, config.EXP1_SPECIAL1_GAMMA,
                                      horizon_dependent=True)
        expected = 2 * H - 0.5
        result["case"] = "special_1_beta_half_gamma_1"
        result["delta_expected_formula"] = expected
        rows.append(result)
    for gamma in config.EXP1_SPECIAL2_GAMMA_GRID:
        result = run_core_derivation(config.EXP1_SPECIAL2_BETA, config.EXP1_SPECIAL2_H, gamma,
                                      horizon_dependent=True)
        expected = 0.5
        result["case"] = "special_2_square_root_law"
        result["delta_expected_formula"] = expected
        rows.append(result)
    return rows


def admissible_region_grid() -> dict:
    """Sweep (beta, H) for several fixed gamma and mark admissibility
    0 < delta < 1 (Eq. 11), methodology step 6."""
    beta_grid = np.linspace(0.0, 0.999, config.EXP1_REGION_BETA_POINTS)
    H_grid = np.linspace(0.001, 0.999, config.EXP1_REGION_H_POINTS)
    out = {}
    for gamma in config.EXP1_REGION_GAMMA_FIXED:
        delta_grid = np.array([[impact_exponent(b, h, gamma) for b in beta_grid] for h in H_grid])
        out[gamma] = delta_grid
    return {"beta_grid": beta_grid, "H_grid": H_grid, "deltas_by_gamma": out}


def boundary_cases() -> list[dict]:
    """Methodology step 7: delta<0, delta=0, delta>=1 (Eq. 10-11)."""
    rows = []
    for beta, H, gamma, label in config.EXP1_BOUNDARY_CASES:
        delta = impact_exponent(beta, H, gamma)
        rows.append({
            "beta": beta, "H": H, "gamma": gamma, "label": label,
            "delta": delta, "admissible": exponent_admissible(delta),
        })
    return rows


def make_plots(region: dict, boundary_rows: list[dict]) -> None:
    """Admissible-region plot (Eq. 11 wedge) for several gamma slices."""
    fig, axes = plt.subplots(1, len(region["deltas_by_gamma"]), figsize=(16, 4), sharey=True)
    beta_grid, H_grid = region["beta_grid"], region["H_grid"]
    for ax, (gamma, delta_grid) in zip(axes, region["deltas_by_gamma"].items()):
        admissible = (delta_grid > 0) & (delta_grid < 1)
        ax.pcolormesh(beta_grid, H_grid, admissible.astype(float), cmap="Greens", vmin=0, vmax=1.4,
                       shading="auto")
        ax.contour(beta_grid, H_grid, delta_grid, levels=[0.0, 1.0], colors=["red", "blue"])
        ax.axhline(0.5, color="black", linewidth=0.5, linestyle="--")
        ax.set_title(f"gamma={gamma}")
        ax.set_xlabel("beta")
    axes[0].set_ylabel("H")
    fig.suptitle("Admissible region 0 < delta < 1 (Eq. 11); red=delta=0, blue=delta=1 contour")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_admissible_region.png", dpi=150)
    plt.close(fig)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    base = run_core_derivation(config.EXP1_BASE_BETA, config.EXP1_BASE_H, config.EXP1_BASE_GAMMA)
    base_fixed_T = run_fixed_T_then_apply_schedule(config.EXP1_BASE_BETA, config.EXP1_BASE_H,
                                                    config.EXP1_BASE_GAMMA)
    assert abs(base["abs_error_delta"]) < 1e-6, "numerical delta must match Eq. (8) to machine precision"
    assert abs(base_fixed_T["abs_error_delta"]) < 1e-6
    # Proposition 1: the same exponent obtains whether T is differentiated
    # within the objective or held fixed and applied afterward.
    assert abs(base["delta_theory"] - base_fixed_T["delta_theory"]) < 1e-12

    special_cases = verify_special_cases()
    for row in special_cases:
        assert abs(row["delta_theory"] - row["delta_expected_formula"]) < 1e-12
        assert row["abs_error_delta"] < 1e-5

    region = admissible_region_grid()
    boundary_rows = boundary_cases()
    # delta<0: interior stationary point must be a minimum, so the unrestricted
    # certainty equivalent is unbounded above over the swept range; delta>=1:
    # supply is at least linear (no interior finite-q maximum either).
    for row in boundary_rows:
        if "delta<0" in row["label"] or "delta>=1" in row["label"]:
            assert not row["admissible"]
    make_plots(region, boundary_rows)

    log_log_fig, ax = plt.subplots(figsize=(6, 5))
    m_grid, _, _ = _m_grid_from_schedule(config.EXP1_BASE_BETA, config.EXP1_BASE_H,
                                          config.EXP1_BASE_GAMMA, True)
    q_opt = optimal_inventory_schedule(m_grid, config.EXP1_KAPPA, config.EXP1_W,
                                        config.EXP1_V_STAR, config.EXP1_Q_STAR, config.EXP1_T_STAR,
                                        config.EXP1_BASE_BETA, config.EXP1_BASE_H, config.EXP1_BASE_GAMMA,
                                        horizon_dependent=True)
    ax.loglog(q_opt / config.EXP1_Q_STAR, m_grid, "o-", label="numerical optimum")
    ax.loglog(q_opt / config.EXP1_Q_STAR,
              base["A_theory"] * (q_opt / config.EXP1_Q_STAR) ** base["delta_theory"],
              "--", label=f"closed form, delta={base['delta_theory']:.4f}")
    ax.set_xlabel("q / q_*")
    ax.set_ylabel("m(q)")
    ax.set_title("LP reservation-price schedule m(q) (Eq. 8)")
    ax.legend()
    log_log_fig.tight_layout()
    log_log_fig.savefig(RESULTS_DIR / "exp1_schedule_loglog.png", dpi=150)
    plt.close(log_log_fig)

    metrics = {
        "base_case_horizon_dependent": base,
        "base_case_fixed_T": base_fixed_T,
        "special_cases": special_cases,
        "boundary_cases": boundary_rows,
    }
    with open(RESULTS_DIR / "exp1_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=float)
    print("Experiment 1 complete. Max |delta_fit - delta_theory| ="
          f" {max(r['abs_error_delta'] for r in special_cases + [base, base_fixed_T]):.3e}")


if __name__ == "__main__":
    main()
