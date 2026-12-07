"""Experiment 2: Theorem 4.1 for the uncorrelated Heston (CIR) variance under the Feller condition.

Log-concave density of I_t and strictly increasing m_t(i) = E[V_t | I_t = i] via Fourier inversion of the affine
transform (14) and identity (16), series (15), and exact Monte Carlo. Run: python -m exp.exp2 [--full]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid, quad
from scipy.stats import ncx2

from data.generate_synthetic import feller_ratio, iter_cir_states
from src import config
from src.heston_laplace import (bracket_16, conditional_mean, expected_v_laplace, kl_eigen, laplace_i,
                                log_density_curvature, mean_i, mean_v, riccati_b_closed, riccati_ode,
                                series_log_laplace, series_tail_mean, simulate_series)
from src.report import peak_memory_mib, save_figure, save_metrics, save_table

K, TH, XI, V0 = config.HESTON_KAPPA, config.HESTON_THETA, config.HESTON_XI, config.HESTON_V0


def ode_checks(d: float) -> dict:
    """Closed-form Riccati solution vs ODE solver, and bracket of (16) vs numerical integral of D(s)."""
    err_b = max(abs(riccati_b_closed(1.0, q, K, XI).real - riccati_ode(1.0, q, K, XI)[0]) for q in config.EXP2_ODE_Q)
    err_int = max(abs(-np.log(laplace_i(1.0, q, K, XI, 0.0, d).real) / (0.25 * XI**2 * d) - riccati_ode(1.0, q, K, XI)[1])
                  for q in config.EXP2_ODE_Q)
    t = 1.0
    err_bracket = 0.0
    for q in config.EXP2_ODE_Q:
        integral = quad(lambda s: np.exp(-K * s) * laplace_i(s, q, K, XI, 0.0, 4.0).real, 0.0, t, epsabs=1e-13)[0]
        d_t = np.exp(-K * t) * laplace_i(t, q, K, XI, 0.0, 4.0).real
        numeric = V0 * d_t + 0.25 * XI**2 * d * integral
        err_bracket = max(err_bracket, abs(numeric - bracket_16(t, q, K, XI, V0, d).real))
    return {"riccati_b_max_abs_err": float(err_b), "riccati_integral_max_abs_err": float(err_int),
            "bracket16_max_abs_err": float(err_bracket)}


def exact_law(t: float, i_grid: np.ndarray, d: float) -> dict:
    """p_t, g_t, m_t on the grid and the cumulative integrals of p_t and g_t (trapezoid rule)."""
    p, g, m = conditional_mean(t, i_grid, K, XI, V0, d, config.EXP2_FOURIER_DU)
    return {"p": p, "g": g, "m": m,
            "cdf": cumulative_trapezoid(p, i_grid, initial=0.0), "cdf_g": cumulative_trapezoid(g, i_grid, initial=0.0)}


def shape_checks(t: float, i_grid: np.ndarray, d: float, theta: float) -> dict:
    """Positivity, log-concavity and strict monotonicity of m_t on the part of the grid with p_t > floor * max p_t."""
    law = exact_law(t, i_grid, d)
    p, m = law["p"], law["m"]
    _, curvature = log_density_curvature(t, i_grid, K, XI, V0, d, config.EXP2_FOURIER_DU)
    ok = p > config.EXP2_DENSITY_FLOOR * p.max()
    return {"t": t, "d": d, "grid_points_used": int(ok.sum()), "grid_lo": float(i_grid[ok][0]), "grid_hi": float(i_grid[ok][-1]),
            "p_min_on_grid": float(p[ok].min()), "p_positive": bool(np.all(p[ok] > 0)),
            "max_log_p_curvature": float(curvature[ok].max()), "log_concave": bool(curvature[ok].max() <= config.EXP2_LOGCONC_TOL),
            "min_m_increment": float(np.diff(m[ok]).min()), "m_strictly_increasing": bool(np.all(np.diff(m[ok]) > 0)),
            "m_at_lo": float(m[ok][0]), "m_at_hi": float(m[ok][-1]), "mass_on_grid": float(law["cdf"][-1]),
            "E_I_exact": float(mean_i(t, K, theta, V0))}


def mc_cross_check(v: np.ndarray, i: np.ndarray, i_grid: np.ndarray, law: dict, n_bins: int) -> dict:
    """Compare MC bin probabilities and E[V_t | I_t in bin] with the semi-analytic ones (equal-mass bins of I_t)."""
    n = len(i)
    edges = np.quantile(i, np.linspace(0.002, 0.998, n_bins + 1))
    edges = np.clip(edges, i_grid[0], i_grid[-1])
    cdf = np.interp(edges, i_grid, law["cdf"])
    cdf_g = np.interp(edges, i_grid, law["cdf_g"])
    p_exact, ev_exact = np.diff(cdf), np.diff(cdf_g)
    idx = np.searchsorted(edges, i, side="right") - 1
    z_p, z_m, mc_m, ex_m = [], [], [], []
    for b in range(n_bins):
        sel = idx == b
        cnt = int(sel.sum())
        z_p.append((cnt / n - p_exact[b]) / np.sqrt(p_exact[b] * (1.0 - p_exact[b]) / n))
        vb = v[sel]
        mc_m.append(vb.mean())
        ex_m.append(ev_exact[b] / p_exact[b])
        z_m.append((vb.mean() - ex_m[-1]) / (vb.std(ddof=1) / np.sqrt(cnt)))
    ks_i = float(np.max(np.abs(np.interp(np.sort(i), i_grid, law["cdf"]) - np.arange(1, n + 1) / n)))
    return {"mc_max_abs_z_bin_prob": float(np.max(np.abs(z_p))), "mc_max_abs_z_cond_mean": float(np.max(np.abs(z_m))),
            "mc_rms_z_cond_mean": float(np.sqrt(np.mean(np.square(z_m)))), "mc_ks_distance_I": ks_i,
            "mc_mean_I": float(i.mean()), "mc_mean_V": float(v.mean()), "mc_m_trend_increasing": bool(np.all(np.diff(mc_m) > 0)),
            "_mc_m": np.array(mc_m), "_ex_m": np.array(ex_m), "_edges": edges}


def identity16_check(t: float, v: np.ndarray, i: np.ndarray, d: float) -> float:
    """Max |z| of the Monte Carlo estimate of E[V_t exp(-q I_t)] against the closed form (16)."""
    zs = []
    for q in (1.0, 5.0, 20.0):
        sample = v * np.exp(-q * i)
        exact = expected_v_laplace(t, q, K, XI, V0, d).real
        zs.append((sample.mean() - exact) / (sample.std(ddof=1) / np.sqrt(len(sample))))
    return float(np.max(np.abs(zs)))


def series_checks(t: float, i_grid: np.ndarray, law: dict, d: float, rng: np.random.Generator, full: bool) -> dict:
    """Series (15): Laplace transform, convergence of sum(d*gamma_j + zeta_j^2), simulated law vs exact CDF."""
    n_grid = config.EXP2_KL_GRID_PAPER if full else config.EXP2_KL_GRID_RUN
    gamma, zeta = kl_eigen(t, K, XI, V0, n_grid)
    j = config.EXP2_KL_TERMS
    g, z = gamma[:j], zeta[:j]
    q = np.array([0.5, 2.0, 10.0, 50.0])
    lap_err = float(np.max(np.abs(series_log_laplace(q, g, z, d) - np.log(laplace_i(t, q, K, XI, V0, d).real))))
    tail = series_tail_mean(t, K, XI, V0, d, g, z)
    partial = {f"sum_first_{n}": float(np.sum(d * gamma[:n] + zeta[:n] ** 2)) for n in (5, 10, 20, j)}
    draws = simulate_series(config.EXP2_SERIES_N_PATHS, g, z, d, rng) + tail
    ks = float(np.max(np.abs(np.interp(np.sort(draws), i_grid, law["cdf"]) - np.arange(1, len(draws) + 1) / len(draws))))
    return {"series_terms": j, "kl_grid": n_grid, "series_log_laplace_max_abs_err": lap_err, "series_tail_mean": tail,
            "series_E_I_exact": float(mean_i(t, K, TH, V0)), "series_mean": float(draws.mean()),
            "series_ks_vs_exact_cdf": ks, "series_ks_5pct_critical": float(1.36 / np.sqrt(len(draws))), "gamma_1": float(gamma[0]),
            "gamma_min_over_retained": float(g.min()), "gamma_all_positive": bool(np.all(gamma[:j] > 0)),
            "gamma_decreasing": bool(np.all(np.diff(gamma[:j]) <= 0)), **partial}


def negative_control_density_at_zero() -> pd.DataFrame:
    """Noncentral chi^2_d density near 0: diverges and is log-convex for d < 2, bounded and log-concave for d >= 2."""
    rows = []
    for label, d in (("feller", feller_ratio(K, TH, XI)), ("control", feller_ratio(K, config.HESTON_THETA_CONTROL, XI)), ("d=2", 2.0)):
        x = np.array([1e-8, 1e-6, 1e-4, 1e-2])
        pdf = ncx2.pdf(x, d, 1.0)
        lp = np.log(ncx2.pdf(np.array([1e-4, 1e-3, 1e-2]), d, 1.0))
        curv = lp[0] - 2.0 * lp[1] + lp[2]
        rows.append({"model": label, "d": d, "pdf_1e-8": pdf[0], "pdf_1e-6": pdf[1], "pdf_1e-4": pdf[2], "pdf_1e-2": pdf[3],
                     "diverges_at_0": bool(pdf[0] > pdf[1] > pdf[2]), "log_pdf_second_diff_near_0": float(curv),
                     "termwise_log_concave_near_0": bool(curv < 0)})
    return pd.DataFrame(rows)


def run(full: bool = False) -> dict:
    """Run experiment 2; write tables, metrics and a figure to results/."""
    d = feller_ratio(K, TH, XI)
    d_ctl = feller_ratio(K, config.HESTON_THETA_CONTROL, XI)
    assert d >= 2.0 > d_ctl > 0.0
    n_mc = config.EXP2_MC_N_PATHS_PAPER if full else config.EXP2_MC_N_PATHS_RUN
    rng = np.random.default_rng(config.SEED)
    rows, series_rows, ctl_rows = [], [], []
    fig, axes = plt.subplots(2, len(config.EXP2_MATURITIES), figsize=(4.5 * len(config.EXP2_MATURITIES), 7))
    ident_z = 0.0
    for col, (t, v, i) in enumerate(iter_cir_states(n_mc, K, TH, XI, V0, list(config.EXP2_MATURITIES), rng)):
        i_grid = np.linspace(np.quantile(i, 5e-4), np.quantile(i, 1 - 5e-4), config.EXP2_N_I_GRID)
        shape = shape_checks(t, i_grid, d, TH)
        law = exact_law(t, i_grid, d)
        mc = mc_cross_check(v, i, i_grid, law, config.EXP2_MC_N_BINS)
        z16 = identity16_check(t, v, i, d)
        ident_z = max(ident_z, z16)
        rows.append({**shape, **{k: val for k, val in mc.items() if not k.startswith("_")}, "identity16_max_abs_z": z16,
                     "E_V_exact": float(mean_v(t, K, TH, V0)), "E_I_mc_minus_exact": float(i.mean() - mean_i(t, K, TH, V0))})
        series_rows.append({"t": t, **series_checks(t, i_grid, law, d, rng, full)})
        centers = 0.5 * (mc["_edges"][1:] + mc["_edges"][:-1])
        axes[0, col].plot(i_grid, law["p"], label="Fourier inversion of (14)")
        axes[0, col].hist(i, bins=80, range=(i_grid[0], i_grid[-1]), density=True, alpha=0.4, label="Monte Carlo")
        axes[0, col].set(title=f"t={t}: density of I_t", xlabel="i")
        axes[1, col].plot(i_grid, law["m"], label="g_t/p_t (17)")
        axes[1, col].plot(centers, mc["_mc_m"], ".", label="MC bin means")
        axes[1, col].set(title=f"t={t}: m_t(i)", xlabel="i")
    axes[0, 0].legend()
    axes[1, 0].legend()
    save_figure(fig, "exp2_density_and_conditional_mean")
    for t in config.EXP2_CONTROL_MATURITIES:
        mean_ctl = mean_i(t, K, config.HESTON_THETA_CONTROL, V0)
        i_grid = np.linspace(0.02 * mean_ctl, 5.0 * mean_ctl, config.EXP2_N_I_GRID)
        ctl_rows.append(shape_checks(t, i_grid, d_ctl, config.HESTON_THETA_CONTROL))
    summary_df, series_df, ctl_df = pd.DataFrame(rows), pd.DataFrame(series_rows), pd.DataFrame(ctl_rows)
    zero_df = negative_control_density_at_zero()
    ctl_zero = zero_df[zero_df.model == "control"]
    metrics = {
        "d_feller": d, "d_control": d_ctl, "n_mc_paths": n_mc, **ode_checks(d),
        "all_maturities_log_concave": bool(summary_df["log_concave"].all()),
        "all_maturities_p_positive": bool(summary_df["p_positive"].all()),
        "all_maturities_m_strictly_increasing": bool(summary_df["m_strictly_increasing"].all()),
        "max_log_p_curvature_over_maturities": float(summary_df["max_log_p_curvature"].max()),
        "min_m_increment_over_maturities": float(summary_df["min_m_increment"].min()),
        "mc_max_abs_z_cond_mean": float(summary_df["mc_max_abs_z_cond_mean"].max()),
        "mc_max_abs_z_bin_prob": float(summary_df["mc_max_abs_z_bin_prob"].max()),
        "identity16_max_abs_z": ident_z,
        "series_max_ks": float(series_df["series_ks_vs_exact_cdf"].max()),
        "control_log_concave_all": bool(ctl_df["log_concave"].all()),
        "control_m_increasing_all": bool(ctl_df["m_strictly_increasing"].all()),
        "control_termwise_argument_fails": bool(ctl_zero["diverges_at_0"].all() and not ctl_zero["termwise_log_concave_near_0"].any()),
        "peak_memory_MiB": peak_memory_mib(),
    }
    save_table(summary_df, "exp2_heston_feller")
    save_table(series_df, "exp2_series_15")
    save_table(ctl_df, "exp2_control_d_lt_2")
    save_table(zero_df, "exp2_ncx2_density_at_zero")
    save_metrics(metrics, "exp2_metrics")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper-scale configuration")
    res = run(parser.parse_args().full)
    for key, val in res.items():
        print(f"{key}: {val}")
