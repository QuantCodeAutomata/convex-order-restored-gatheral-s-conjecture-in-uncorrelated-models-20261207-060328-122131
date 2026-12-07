"""Experiment 3: Corollary 4.3, convex order I_T^LV <=_cx I_T in uncorrelated Heston under the Feller condition.

The local variance lambda(t,k) = E[V_t | X_t = k] is estimated from joint simulation of (V_t, I_t) (Eq. (4) at alpha = 1
on the empirical law of I_t), the projected diffusion dX = -lambda/2 dt + sqrt(lambda) dW is simulated, and
the means (Eq. (12)), call payoffs (i - K)^+ and second moments of I_T^LV and I_T are compared.
Run: python -m exp.exp3 [--full]
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import feller_ratio, iter_cir_states, sample_log_spot, scale_heston_parameters, simulate_cir_at
from src import config
from src.bayes import bayes_slice, binned_even_slice
from src.heston_laplace import mean_i
from src.local_vol import call_payoff_table, compress_law, lambda_slice_bayes, simulate_lv, surface_coefficient
from src.report import peak_memory_mib, save_figure, save_metrics, save_table

K, TH, XI, V0 = config.HESTON_KAPPA, config.HESTON_THETA, config.HESTON_XI, config.HESTON_V0


def k_grid_for(rng: np.random.Generator) -> np.ndarray:
    """Symmetric k grid of half-width EXP3_K_SD_RANGE standard deviations of X_T (pilot run)."""
    _, i_pilot = simulate_cir_at(100_000, K, TH, XI, V0, config.EXP3_T, rng)
    x = sample_log_spot(i_pilot, 1.0, rng)
    k_max = config.EXP3_K_SD_RANGE * float(x.std())
    return np.linspace(-k_max, k_max, config.EXP3_N_K_GRID)


def estimate_surface(n_paths: int, k_grid: np.ndarray, rng: np.random.Generator
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """lambda(t_j, k) on the grid t_j = j T / n_t, the terminal (V_T, I_T) sample and estimator cross-checks."""
    n_t = config.EXP3_N_T_GRID
    times = [config.EXP3_T * (j + 1) / n_t for j in range(n_t)]
    cross_times = {times[n_t // 4 - 1], times[n_t // 2 - 1], times[-1]}
    rows, cross = [], []
    v_end = i_end = None
    for t, v, i in iter_cir_states(n_paths, K, TH, XI, V0, times, rng):
        rows.append(np.maximum(lambda_slice_bayes(i, v, k_grid, config.EXP3_N_I_BINS), config.EXP3_LAMBDA_FLOOR))
        if t in cross_times:
            x = sample_log_spot(i, 1.0, rng)
            centers, means, se = binned_even_slice(x, v, config.EXP3_BINNED_N_K_BINS, 0.995)
            nodes, mass, m_bins = compress_law(i, v, config.EXP3_N_I_BINS)
            ref = bayes_slice(centers, 1.0, nodes, mass, m_bins)
            z = (ref - means) / se
            cross.append({"t": t, "max_abs_z": float(np.abs(z).max()), "rms_z": float(np.sqrt(np.mean(z**2))),
                          "max_abs_diff": float(np.abs(ref - means).max())})
        v_end, i_end = v, i
    return np.asarray(times), np.vstack(rows), v_end, i_end, {"cross": cross}


def regularity_checks(times: np.ndarray, k_grid: np.ndarray, lam: np.ndarray) -> dict:
    """U-shape of every slice, positivity, Lipschitz/growth/continuity properties of Lemma 4.2 on [delta, T] x R."""
    half = k_grid >= 0
    kp = k_grid[half]
    right = lam[:, half]
    left = lam[:, ::-1][:, half]
    dec = -np.diff(right, axis=1)
    max_decrease = float(dec.max())
    even_dev = float(np.abs(lam - lam[:, ::-1]).max())
    lip = np.abs(np.diff(lam, axis=1)) / np.diff(k_grid)[None, :]
    growth = lam / (1.0 + np.abs(k_grid))[None, :]
    time_jump = np.abs(np.diff(lam, axis=0))
    return {"delta": float(times[0]), "lambda_min": float(lam.min()), "lambda_max": float(lam.max()),
            "lambda_positive": bool(lam.min() > 0), "even_max_abs_dev": even_dev,
            "n_slices": int(lam.shape[0]), "n_slices_U_shaped_exact": int((dec.max(axis=1) <= 0).sum()),
            "max_decrease_in_abs_k": max_decrease,
            "max_decrease_relative_to_lambda_range": max_decrease / float(lam.max() - lam.min()),
            "lipschitz_max_abs_slope_in_k": float(lip.max()), "growth_sup_lambda_over_1_plus_abs_k": float(growth.max()),
            "max_jump_between_adjacent_maturities": float(time_jump.max()), "k_max": float(kp[-1]),
            "left_right_identical": bool(np.allclose(left, right))}


def convex_order_table(i_lv: np.ndarray, i_h: np.ndarray, strikes: np.ndarray) -> pd.DataFrame:
    """E[(I^LV-K)^+] - E[(I-K)^+] with standard error (independent samples) and z-score for each strike K."""
    c_lv, se_lv = call_payoff_table(i_lv, strikes)
    c_h, se_h = call_payoff_table(i_h, strikes)
    se = np.sqrt(se_lv**2 + se_h**2)
    return pd.DataFrame({"strike": strikes, "call_LV": c_lv, "call_Heston": c_h, "diff_LV_minus_Heston": c_lv - c_h,
                         "se_diff": se, "z": (c_lv - c_h) / se})


def scaled_family_check(rng: np.random.Generator) -> pd.DataFrame:
    """Variance-scaling identification (Section 4): slice of Heston(alpha v0, kappa, alpha theta, sqrt(alpha) xi) at T
    versus lambda_alpha(T, .) = alpha E[V_T | X_T^(alpha)] of the base model from Eq. (4)."""
    n = config.EXP3_SCALED_N_PATHS
    v_b, i_b = simulate_cir_at(n, K, TH, XI, V0, config.EXP3_T, rng)
    nodes_b, mass_b, m_b = compress_law(i_b, v_b, config.EXP3_N_I_BINS)
    d_base = feller_ratio(K, TH, XI)
    out = []
    for alpha in config.EXP3_ALPHAS:
        v0_a, kap_a, th_a, xi_a = scale_heston_parameters(alpha, K, TH, XI, V0)
        v_a, i_a = simulate_cir_at(n, kap_a, th_a, xi_a, v0_a, config.EXP3_T, rng)
        k_max = config.EXP3_K_SD_RANGE / 2 * float(np.sqrt(alpha * mean_i(config.EXP3_T, K, TH, V0)))
        k = np.linspace(0.0, k_max, config.EXP3_SCALED_N_K)
        lam_scaled_model = lambda_slice_bayes(i_a, v_a, k, config.EXP3_N_I_BINS)
        lam_alpha_base = alpha * bayes_slice(k, alpha, nodes_b, mass_b, m_b)
        out.append({"alpha": alpha, "d_base": d_base, "d_scaled": feller_ratio(kap_a, th_a, xi_a),
                    "max_abs_diff_scaled_model_vs_base_alpha_slice": float(np.abs(lam_scaled_model - lam_alpha_base).max()),
                    "max_rel_diff": float(np.max(np.abs(lam_scaled_model - lam_alpha_base) / lam_alpha_base)),
                    "scaled_model_max_decrease_in_abs_k": float(max(0.0, -np.diff(lam_scaled_model).min())),
                    "base_alpha_slice_max_decrease_in_abs_k": float(max(0.0, -np.diff(lam_alpha_base).min())),
                    "scaled_model_slice_U_shaped": bool(np.all(np.diff(lam_scaled_model) >= -1e-3 * lam_scaled_model.max())),
                    "base_alpha_slice_U_shaped_exact": bool(np.all(np.diff(lam_alpha_base) >= 0))})
    return pd.DataFrame(out)


def run(full: bool = False) -> dict:
    """Run experiment 3 and write its aggregate outputs to results/."""
    n_paths = config.EXP3_N_PATHS_PAPER if full else config.EXP3_N_PATHS_RUN
    n_steps = config.EXP3_N_STEPS_PAPER if full else config.EXP3_N_STEPS_RUN
    rng = np.random.default_rng(config.SEED)
    d = feller_ratio(K, TH, XI)
    assert d >= 2.0 and V0 > 0
    t0 = time.time()
    k_grid = k_grid_for(rng)
    times, lam, v_end, i_end, extra = estimate_surface(n_paths, k_grid, rng)
    t_surface = time.time() - t0
    reg = regularity_checks(times, k_grid, lam)

    t0 = time.time()
    coefficient = surface_coefficient(times, k_grid, lam)
    lv = simulate_lv(coefficient, config.EXP3_T, n_steps, n_paths, rng, config.EXP3_LV_BATCH, time_continuous=True)
    t_lv = time.time() - t0

    i_h = i_end
    x_h = sample_log_spot(i_h, 1.0, rng)
    exact_mean = float(mean_i(config.EXP3_T, K, TH, V0))
    strikes = np.linspace(0.0, float(np.quantile(i_h, 0.999)), config.EXP3_CALL_STRIKES_N)
    tables, summary = {}, {}
    for rule in ("right", "left"):
        tab = convex_order_table(lv[rule], i_h, strikes)
        tables[rule] = tab
        mean_diff = float(lv[rule].mean() - i_h.mean())
        mean_se = float(np.sqrt(lv[rule].var(ddof=1) / n_paths + i_h.var(ddof=1) / n_paths))
        m2_lv, m2_h = float(np.mean(lv[rule] ** 2)), float(np.mean(i_h**2))
        m2_se = float(np.sqrt(np.var(lv[rule] ** 2, ddof=1) / n_paths + np.var(i_h**2, ddof=1) / n_paths))
        summary.update({f"{rule}_mean_I_LV": float(lv[rule].mean()), f"{rule}_mean_I_LV_minus_mean_I": mean_diff,
                        f"{rule}_mean_diff_z": mean_diff / mean_se, f"{rule}_mean_I_LV_minus_exact_E_I": float(lv[rule].mean() - exact_mean),
                        f"{rule}_second_moment_I_LV": m2_lv, f"{rule}_second_moment_diff": m2_lv - m2_h,
                        f"{rule}_second_moment_diff_z": (m2_lv - m2_h) / m2_se,
                        f"{rule}_call_diff_max_z": float(tab["z"].max()),
                        f"{rule}_n_strikes_call_diff_above_3se": int((tab["z"] > 3.0).sum()),
                        f"{rule}_n_strikes_call_diff_below_minus_3se": int((tab["z"] < -3.0).sum()),
                        f"{rule}_call_diff_max": float(tab["diff_LV_minus_Heston"].max()),
                        f"{rule}_call_diff_min": float(tab["diff_LV_minus_Heston"].min()),
                        f"{rule}_var_I_LV": float(lv[rule].var()), f"{rule}_var_I_Heston": float(i_h.var()),
                        f"{rule}_convex_order_holds_within_3se": bool(tab["z"].max() <= config.TOL_Z and abs(mean_diff / mean_se) <= config.TOL_Z
                                                                       and (m2_lv - m2_h) / m2_se <= config.TOL_Z)})
    marginal = {"E_exp_X_T_LV": float(np.exp(lv["x_T"]).mean()), "E_X_T_LV": float(lv["x_T"].mean()),
                "E_X_T_Heston": float(x_h.mean()), "var_X_T_LV": float(lv["x_T"].var()), "var_X_T_Heston": float(x_h.var())}
    scaled = scaled_family_check(rng)

    cross = pd.DataFrame(extra["cross"])
    save_table(tables["right"], "exp3_convex_order_calls")
    save_table(cross, "exp3_estimator_cross_check")
    save_table(scaled, "exp3_scaled_family")
    summary = {"d_feller": d, "n_paths": n_paths, "n_steps": n_steps, "exact_E_I_T": exact_mean, "mean_I_Heston": float(i_h.mean()),
               "second_moment_I_Heston": float(np.mean(i_h**2)), **{f"regularity_{k}": v for k, v in reg.items()}, **summary,
               **marginal, "scaled_all_d_preserved": bool(np.allclose(scaled["d_scaled"], scaled["d_base"])),
               "scaled_max_rel_diff": float(scaled["max_rel_diff"].max()),
               "scaled_all_slices_U_shaped": bool(scaled["scaled_model_slice_U_shaped"].all()),
               "cross_check_max_abs_z": float(cross["max_abs_z"].max()),
               "surface_runtime_s": t_surface, "lv_runtime_s": t_lv, "peak_memory_MiB": peak_memory_mib()}
    save_metrics(summary, "exp3_metrics")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    for j in (len(times) // 20, len(times) // 4, len(times) // 2, len(times) - 1):
        axes[0].plot(k_grid, lam[j], label=f"t={times[j]:.3f}")
    axes[0].set(title="Heston local variance slices", xlabel="k", ylabel="lambda(t,k)", xlim=(-2, 2))
    axes[0].legend()
    tab = tables["right"]
    axes[1].errorbar(tab["strike"], tab["diff_LV_minus_Heston"], 2 * tab["se_diff"], fmt="o-")
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set(title="E[(I_LV-K)+] - E[(I-K)+] (+-2 se)", xlabel="K", ylabel="difference")
    axes[2].hist(i_h, bins=200, density=True, alpha=0.5, label="I_T Heston")
    axes[2].hist(lv["right"], bins=200, density=True, alpha=0.5, label="I_T^LV")
    axes[2].set(title="Law of integrated variance", xlabel="i", ylabel="density")
    axes[2].legend()
    save_figure(fig, "exp3_convex_order")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper-scale configuration")
    args = parser.parse_args()
    res = run(args.full)
    for key, val in res.items():
        print(f"{key}: {val}")
