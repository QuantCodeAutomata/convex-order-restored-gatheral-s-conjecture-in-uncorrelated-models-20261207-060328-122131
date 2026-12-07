"""Experiment 1: Theorem 2.1 in uncorrelated stochastic volatility.

Bayes formula (4), U-shape of the slices lambda_alpha(t,.) for all alpha when m_t is monotone, recovery limit (11) along
alpha_n = 2^n, covariance identity of the proof, and inverted-U slices when m_t decreases (coin model of Section 5).
Run: python -m exp.exp1 [--full]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.generate_synthetic import feller_ratio, iter_cir_states
from src import config
from src.bayes import (bayes_slice, binned_conditional_mean, binned_even_slice, covariance_identity,
                        is_nondecreasing, max_decrease_z, recovery_limit_ratio)
from src.coin import coin_conditional_mean_variance, coin_integrated_variance
from src.heston_laplace import conditional_mean, mean_i
from src.local_vol import compress_law
from src.report import peak_memory_mib, save_figure, save_metrics, save_table

K, TH, XI, V0 = config.HESTON_KAPPA, config.HESTON_THETA, config.HESTON_XI, config.HESTON_V0


def exact_quadrature_law(t: float, d: float, theta: float, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(nodes, mass, m_t) of the semi-analytic law of I_t on [lo, hi]: p_t by Fourier inversion of (14), m_t = g_t/p_t of (17)."""
    nodes = np.linspace(lo, hi, config.EXP1_N_EXACT_GRID)
    p, _, m = conditional_mean(t, nodes, K, XI, V0, d, config.EXP2_FOURIER_DU)
    mass = np.maximum(p, 0.0) * (nodes[1] - nodes[0])
    return nodes, mass / mass.sum(), m


def slice_rows(t: float, i: np.ndarray, v: np.ndarray, rng: np.random.Generator) -> tuple[list[dict], dict]:
    """Monte Carlo slices at every alpha vs Eq. (4) (empirical-law quadrature); U-shape tests; returns rows and plot data."""
    n = len(i)
    nodes, mass, means = compress_law(i, v, config.EXP1_N_QUAD_NODES)
    sub = rng.choice(n, config.EXP1_BAYES_SUBSAMPLE, replace=False)
    rows, plot = [], {}
    z_all = rng.standard_normal(n)
    for alpha in config.EXP1_ALPHAS:
        x = -0.5 * alpha * i + np.sqrt(alpha * i) * z_all
        centers, mc_mean, mc_se = binned_even_slice(x, v, config.EXP1_N_BINS_K, config.EXP1_K_QUANTILE_MAX)
        max_dec_z, n_dec = max_decrease_z(mc_mean, mc_se)
        xs, vs = np.abs(x[sub]), v[sub]
        keep = xs <= np.quantile(xs, config.EXP1_K_QUANTILE_MAX)
        xs, vs = xs[keep], vs[keep]
        order = np.argsort(xs)
        edges = np.linspace(0, len(xs), config.EXP1_N_BINS_K + 1).astype(int)
        bay = bayes_slice(xs[order], alpha, nodes, mass, means)
        zs = []
        for b in range(config.EXP1_N_BINS_K):
            sel = order[edges[b]:edges[b + 1]]
            sl = slice(edges[b], edges[b + 1])
            diff = vs[sel] - bay[sl]
            zs.append((diff.mean()) / (vs[sel].std(ddof=1) / np.sqrt(len(sel))))
        k_exact = np.linspace(1e-3, np.quantile(np.abs(x), config.EXP1_K_QUANTILE_MAX), config.EXP1_N_K_EXACT)
        exact = bayes_slice(k_exact, alpha, nodes, mass, means)
        rows.append({"t": t, "alpha": alpha, "mc_slice_max_decrease_z": max_dec_z, "mc_slice_n_decreases_z>3": n_dec,
                     "bayes_slice_nondecreasing_in_|k|": is_nondecreasing(exact, 1e-12),
                     "bayes_vs_mc_max_abs_z": float(np.max(np.abs(zs))), "bayes_vs_mc_rms_z": float(np.sqrt(np.mean(np.square(zs)))),
                     "slice_at_k_min": float(exact[0]), "slice_at_k_max": float(exact[-1]), "mc_slice_first_bin": float(mc_mean[0]),
                     "mc_slice_last_bin": float(mc_mean[-1])})
        plot[alpha] = (k_exact / alpha, exact)
    return rows, plot


def limit_rows(t: float, nodes_e: np.ndarray, mass_e: np.ndarray, m_e: np.ndarray, i: np.ndarray, v: np.ndarray) -> list[dict]:
    """Eq. (11): lambda_alpha(t, alpha y/2)/alpha -> m_t(y) along alpha_n = 2^n, via Eq. (5) on the exact and empirical laws."""
    nodes, mass, means = compress_law(i, v, config.EXP1_N_QUAD_NODES)
    rows = []
    for q in config.EXP1_LIMIT_Y_QUANTILES:
        y = float(np.quantile(i, q))
        m_y = float(np.interp(y, nodes_e, m_e))
        for n in config.EXP1_ALPHA_LIMIT_POWERS:
            alpha = 2.0**n
            ex = recovery_limit_ratio(y, alpha, nodes_e, mass_e, m_e)
            em = recovery_limit_ratio(y, alpha, nodes, mass, means)
            rows.append({"t": t, "y_quantile": q, "y": y, "n": n, "alpha": alpha, "m_t(y)": m_y, "ratio_exact_law": ex,
                         "abs_err_exact_law": abs(ex - m_y), "ratio_empirical_law": em, "abs_err_empirical_law": abs(em - m_y)})
    return rows


def covariance_rows(t: float, nodes_e: np.ndarray, mass_e: np.ndarray, m_e: np.ndarray) -> list[dict]:
    """Covariance identity of the proof of Theorem 2.1 on the exact law; Cov_pi(m, l) >= 0 for increasing m."""
    rows = []
    for alpha in config.EXP1_ALPHAS:
        for k1, k2 in config.EXP1_COV_K_PAIRS:
            lhs, rhs = covariance_identity(k1 * alpha, k2 * alpha, alpha, nodes_e, mass_e, m_e)
            rows.append({"t": t, "alpha": alpha, "k1": k1 * alpha, "k2": k2 * alpha, "lhs": lhs, "rhs": rhs, "abs_diff": abs(lhs - rhs),
                         "covariance_nonnegative": bool(rhs >= -1e-14)})
    return rows


def regime_rows(label: str, t: float, nodes: np.ndarray, mass: np.ndarray, m: np.ndarray) -> list[dict]:
    """Shape of the exact alpha-slices from Eq. (4) for a given law and conditional mean m."""
    rows = []
    order = np.argsort(nodes)
    increasing = bool(np.all(np.diff(m[order][mass[order] > 1e-8]) >= -1e-9))
    for alpha in config.EXP1_ALPHAS:
        k = np.linspace(1e-3, 6.0 * alpha, config.EXP1_N_K_EXACT)
        s = bayes_slice(k, alpha, nodes, mass, m)
        rows.append({"model": label, "t": t, "alpha": alpha, "m_nondecreasing": increasing, "slice_nondecreasing": is_nondecreasing(s, 1e-12),
                     "slice_nonincreasing": is_nondecreasing(-s, 1e-12), "slice_first": float(s[0]), "slice_last": float(s[-1])})
    return rows


def run(full: bool = False) -> dict:
    """Run experiment 1; write tables, metrics and a figure to results/."""
    n_mc = config.EXP1_N_PATHS_PAPER if full else config.EXP1_N_PATHS_RUN
    d, d_ctl = feller_ratio(K, TH, XI), feller_ratio(K, config.HESTON_THETA_CONTROL, XI)
    rng = np.random.default_rng(config.SEED)
    slices, limits, covs, regimes, mono = [], [], [], [], []
    fig, axes = plt.subplots(1, len(config.EXP1_MATURITIES), figsize=(6 * len(config.EXP1_MATURITIES), 4.5), squeeze=False)
    for col, (t, v, i) in enumerate(iter_cir_states(n_mc, K, TH, XI, V0, list(config.EXP1_MATURITIES), rng)):
        _, m_mc, m_se = binned_conditional_mean(i, v, config.EXP1_N_BINS_I)
        dec_z, n_dec = max_decrease_z(m_mc, m_se)
        mono.append({"t": t, "m_binned_max_decrease_z": dec_z, "m_binned_n_decreases_z>3": n_dec, "m_binned_first": float(m_mc[0]),
                     "m_binned_last": float(m_mc[-1])})
        rows, plot = slice_rows(t, i, v, rng)
        slices += rows
        nodes_e, mass_e, m_e = exact_quadrature_law(t, d, TH, float(np.quantile(i, 5e-4)), float(np.quantile(i, 1 - 5e-4)))
        limits += limit_rows(t, nodes_e, mass_e, m_e, i, v)
        covs += covariance_rows(t, nodes_e, mass_e, m_e)
        regimes += regime_rows("heston_feller", t, nodes_e, mass_e, m_e)
        mean_ctl = mean_i(t, K, config.HESTON_THETA_CONTROL, V0)
        nodes_c, mass_c, m_c = exact_quadrature_law(t, d_ctl, config.HESTON_THETA_CONTROL, 0.02 * mean_ctl, 5.0 * mean_ctl)
        regimes += regime_rows("heston_feller_violated_control", t, nodes_c, mass_c, m_c)
        for alpha, (k_scaled, s) in plot.items():
            axes[0, col].plot(k_scaled, s, label=f"alpha={alpha}")
        axes[0, col].set(title=f"Uncorrelated Heston, t={t}", xlabel="|k|/alpha", ylabel="lambda_alpha(t,k)/alpha")
        axes[0, col].legend(fontsize=7)
    save_figure(fig, "exp1_heston_slices")
    del v, i
    t_coin = config.EXP1_COIN_T
    coin_nodes = np.array([coin_integrated_variance(t_coin, "A"), coin_integrated_variance(t_coin, "B")])
    # On (2,3): A has I=5+(t-2), V=1 and B has I=3+3(t-2), V=3, so the larger I carries the smaller V.
    coin_m = np.where(coin_nodes == coin_integrated_variance(t_coin, "A"), 1.0, 3.0)
    coin_mass = np.array([0.5, 0.5])
    regimes += regime_rows("coin_counterexample", t_coin, coin_nodes, coin_mass, coin_m)
    k_c = np.linspace(0.0, 6.0, 61)
    coin_check = max(float(np.max(np.abs(bayes_slice(k_c[1:], a, coin_nodes, coin_mass, coin_m)
                                         - coin_conditional_mean_variance(t_coin, k_c[1:], a)))) for a in config.EXP1_ALPHAS)

    slices_df, limits_df, covs_df, regimes_df, mono_df = map(pd.DataFrame, (slices, limits, covs, regimes, mono))
    ending = limits_df[limits_df.n == max(config.EXP1_ALPHA_LIMIT_POWERS)]
    best = limits_df.groupby(["t", "y_quantile"])["abs_err_exact_law"].min()
    heston = regimes_df[regimes_df.model == "heston_feller"]
    ctl = regimes_df[regimes_df.model == "heston_feller_violated_control"]
    coin = regimes_df[regimes_df.model == "coin_counterexample"]
    metrics = {
        "d_feller": d, "d_control": d_ctl, "n_mc_paths": n_mc,
        "m_binned_max_decrease_z": float(mono_df["m_binned_max_decrease_z"].max()),
        "heston_all_alpha_slices_nondecreasing_exact": bool(slices_df["bayes_slice_nondecreasing_in_|k|"].all()),
        "heston_mc_slice_max_decrease_z": float(slices_df["mc_slice_max_decrease_z"].max()),
        "heston_mc_slice_n_decreases_z>3": int(slices_df["mc_slice_n_decreases_z>3"].sum()),
        "bayes_vs_mc_max_abs_z": float(slices_df["bayes_vs_mc_max_abs_z"].max()),
        "bayes_vs_mc_rms_z_mean": float(slices_df["bayes_vs_mc_rms_z"].mean()),
        "limit11_max_abs_err_at_largest_alpha_exact_law": float(ending["abs_err_exact_law"].max()),
        "limit11_max_over_y_of_min_err_exact_law": float(best.max()),
        "limit11_first_alpha_abs_err_exact_law_mean": float(limits_df[limits_df.n == 0]["abs_err_exact_law"].mean()),
        "covariance_identity_max_abs_diff": float(covs_df["abs_diff"].max()),
        "covariance_nonnegative_all": bool(covs_df["covariance_nonnegative"].all()),
        "exact_law_heston_m_nondecreasing_all": bool(heston["m_nondecreasing"].all()),
        "exact_law_heston_slices_nondecreasing_all": bool(heston["slice_nondecreasing"].all()),
        "control_m_nondecreasing_all": bool(ctl["m_nondecreasing"].all()),
        "control_slices_nondecreasing_all": bool(ctl["slice_nondecreasing"].all()),
        "coin_m_nondecreasing": bool(coin["m_nondecreasing"].any()),
        "coin_slices_nonincreasing_all_alpha": bool(coin["slice_nonincreasing"].all()),
        "coin_slices_nondecreasing_any_alpha": bool(coin["slice_nondecreasing"].any()),
        "coin_bayes_vs_closed_form_max_abs_diff": coin_check,
        "peak_memory_MiB": peak_memory_mib(),
    }
    save_table(slices_df, "exp1_slices_vs_bayes")
    save_table(mono_df, "exp1_conditional_mean_monotonicity")
    save_table(limits_df, "exp1_limit_11")
    save_table(covs_df, "exp1_covariance_identity")
    save_table(regimes_df, "exp1_regime_shapes")
    save_metrics(metrics, "exp1_metrics")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper-scale configuration")
    res = run(parser.parse_args().full)
    for key, val in res.items():
        print(f"{key}: {val}")
