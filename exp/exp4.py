"""Experiment 4: independent-coin counterexample of Section 5.

Slice shapes on (1,2), (2,3) and at t = 3 at several variance scales, logistic posterior, bounds, symmetric implied
volatility smile, Monte Carlo cross-check of lambda and the strict reverse convex order I_3 <_cx I_3^LV.
Run: python -m exp.exp4 [--full]
"""

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from data.generate_synthetic import simulate_coin
from src import config
from src.bayes import binned_even_slice
from src.coin import (coin_conditional_mean_variance, coin_instant_variance, coin_integrated_variance,
                      coin_local_variance, posterior_logistic_coefficients)
from src.implied_vol import implied_vol, mixture_call_price
from src.local_vol import call_payoff_table, simulate_lv
from src.report import peak_memory_mib, save_figure, save_metrics, save_table

FLAT_TOL = 1e-12


def classify_shape(values: np.ndarray) -> str:
    """'flat', 'U' (nondecreasing in |k|) or 'inverted-U' (nonincreasing) or 'other' for an exact slice."""
    d = np.diff(values)
    if np.max(np.abs(d)) < FLAT_TOL:
        return "flat"
    if np.all(d >= -FLAT_TOL):
        return "U"
    if np.all(d <= FLAT_TOL):
        return "inverted-U"
    return "other"


def path_identities() -> dict:
    """Integrated variances and instantaneous variances of the two regimes (Section 5)."""
    t = np.linspace(2.0, 3.0, 101)[1:-1]
    ia = np.array([coin_integrated_variance(x, "A") for x in t])
    ib = np.array([coin_integrated_variance(x, "B") for x in t])
    t12 = np.linspace(1.0, 2.0, 101)[1:-1]
    ia12 = np.array([coin_integrated_variance(x, "A") for x in t12])
    ib12 = np.array([coin_integrated_variance(x, "B") for x in t12])
    return {
        "I_A_formula_err_(2,3)": float(np.max(np.abs(ia - (5.0 + (t - 2.0))))),
        "I_B_formula_err_(2,3)": float(np.max(np.abs(ib - (3.0 + 3.0 * (t - 2.0))))),
        "I_A_gt_I_B_on_(2,3)": bool(np.all(ia > ib)),
        "I_A_gt_I_B_on_(1,2)": bool(np.all(ia12 > ib12)),
        "V_A_lt_V_B_on_(2,3)": bool(coin_instant_variance(2.5, "A") < coin_instant_variance(2.5, "B")),
        "V_A_gt_V_B_on_(1,2)": bool(coin_instant_variance(1.5, "A") > coin_instant_variance(1.5, "B")),
        "I_3_A": coin_integrated_variance(3.0, "A"),
        "I_3_B": coin_integrated_variance(3.0, "B"),
    }


def posterior_from_densities(t: float, k: np.ndarray, alpha: float) -> np.ndarray:
    """P(A | X_t^(alpha) = k) from the two Gaussian densities (independent of the closed-form coefficients)."""
    ia, ib = coin_integrated_variance(t, "A"), coin_integrated_variance(t, "B")
    fa = norm.pdf(k, -0.5 * alpha * ia, np.sqrt(alpha * ia))
    fb = norm.pdf(k, -0.5 * alpha * ib, np.sqrt(alpha * ib))
    return fa / (fa + fb)


def slice_shapes(k: np.ndarray) -> tuple[pd.DataFrame, list[dict]]:
    """Shape of the exact slices k -> E[V_t | X_t^(alpha) = k] (= lambda_alpha/alpha) and logistic fits."""
    rows, logistic = [], []
    for alpha in config.EXP4_ALPHAS:
        for t in config.EXP4_SLICE_TIMES:
            s = coin_conditional_mean_variance(t, k, alpha)
            rows.append({"alpha": alpha, "t": t, "shape": classify_shape(s), "slice_at_0": s[0], "slice_at_kmax": s[-1],
                         "slice_min": s.min(), "slice_max": s.max()})
            if 1.0 < t < 3.0:
                kk = np.linspace(0.0, 3.0, 61)
                p = posterior_from_densities(t, kk, alpha)
                logit = np.log(p / (1.0 - p))
                b_fit, a_fit = np.polyfit(kk**2, logit, 1)
                a_cf, b_cf = posterior_logistic_coefficients(t, alpha)
                logistic.append({"alpha": alpha, "t": t, "A_fit": a_fit, "B_fit": b_fit, "A_closed": a_cf, "B_closed": b_cf,
                                 "max_logit_residual": float(np.max(np.abs(logit - (a_fit + b_fit * kk**2))))})
    return pd.DataFrame(rows), logistic


def bounds_check(k: np.ndarray) -> dict:
    """Bounds used in the argument of Section 5: lambda in [1,3], lambda = 2 on [0,1], limits and values at k = 0."""
    times = np.linspace(0.0, 3.0, 301)
    lam = np.array([coin_local_variance(t, k) for t in times])
    first = times <= 1.0
    mid = (times >= 1.25) & (times <= 1.75)
    last = times > 2.0
    return {
        "lambda_min": float(lam.min()), "lambda_max": float(lam.max()),
        "lambda_on_[0,1]_max_abs_dev_from_2": float(np.max(np.abs(lam[first] - 2.0))),
        "lambda_(1,2)_compact_at_|k|=40_min_over_t": float(np.min([coin_local_variance(t, np.array([40.0]))[0] for t in times[mid]])),
        "lambda_(2,3]_at_k0_min": float(np.min(lam[last][:, 0])),
        "lambda_(2,3]_at_k0_max": float(np.max(lam[last][:, 0])),
    }


def smile_symmetry() -> pd.DataFrame:
    """Implied volatility smile of the coin model: sigma_iv(k) vs sigma_iv(-k) for strikes exp(k) (forward 1)."""
    rows = []
    for t in (1.5, 2.5, 3.0):
        ws = [config_w for config_w in (coin_integrated_variance(t, "A"), coin_integrated_variance(t, "B"))]
        for k in config.EXP4_SMILE_STRIKES_LOG:
            iv = {s: implied_vol(mixture_call_price(np.exp(s * k), ws, [0.5, 0.5]), np.exp(s * k), t) for s in (1, -1)}
            rows.append({"T": t, "k": k, "iv_k": iv[1], "iv_minus_k": iv[-1], "abs_diff": abs(iv[1] - iv[-1])})
    return pd.DataFrame(rows)


def mc_slice_check(n_paths: int, rng: np.random.Generator) -> pd.DataFrame:
    """Monte Carlo regression of V_t on X_t in |k| bins versus the exact slice, at t = 1.5 and 2.5 (alpha = 1)."""
    rows = []
    for t in (1.5, 2.5):
        v, _, x = simulate_coin(n_paths, t, 1.0, rng)
        centers, means, se = binned_even_slice(x, v, config.EXP4_MC_N_BINS, 0.995)
        exact_bin = np.empty_like(means)
        ax = np.abs(x)
        order = np.argsort(ax)
        keep = order[: int(0.995 * n_paths)]
        edges = np.linspace(0, len(keep), config.EXP4_MC_N_BINS + 1).astype(int)
        for b in range(config.EXP4_MC_N_BINS):
            idx = keep[edges[b]:edges[b + 1]]
            exact_bin[b] = coin_local_variance(t, x[idx]).mean()
        z = (means - exact_bin) / se
        rows.append({"t": t, "n_paths": n_paths, "max_abs_z": float(np.max(np.abs(z))), "rms_z": float(np.sqrt(np.mean(z**2))),
                     "mc_slice_at_k0": float(means[0]), "mc_slice_at_kmax": float(means[-1]),
                     "exact_slice_at_k0": float(coin_local_variance(t, np.array([0.0]))[0]),
                     "mc_trend_sign_(last-first)": float(np.sign(means[-1] - means[0]))})
    return pd.DataFrame(rows)


def lv_check(n_paths: int, n_steps: int, rng: np.random.Generator) -> tuple[dict, pd.DataFrame]:
    """Local-volatility diffusion on [0,3]: E[I^LV], E[(I^LV-6)^+] with bootstrap CI and marginal call prices."""
    t0 = time.time()
    out = simulate_lv(coin_local_variance, config.COIN_T, n_steps, n_paths, rng, config.EXP4_LV_BATCH, time_continuous=False)
    runtime = time.time() - t0
    metrics: dict = {"n_paths": n_paths, "n_steps": n_steps, "lv_runtime_s": runtime}
    boot_rng = np.random.default_rng(config.SEED + 1)
    for rule in ("right", "left", "trapezoid"):
        i_lv = out[rule]
        pay = np.maximum(i_lv - 6.0, 0.0)
        mean_i = float(i_lv.mean())
        boots_mean, boots_pay = np.empty(config.EXP4_BOOTSTRAP_REPS), np.empty(config.EXP4_BOOTSTRAP_REPS)
        for r in range(config.EXP4_BOOTSTRAP_REPS):
            idx = boot_rng.integers(0, n_paths, n_paths)
            boots_mean[r], boots_pay[r] = i_lv[idx].mean(), pay[idx].mean()
        metrics[f"{rule}_mean_I_LV"] = mean_i
        metrics[f"{rule}_mean_I_LV_minus_6_ci95"] = [float(np.percentile(boots_mean, 2.5) - 6.0), float(np.percentile(boots_mean, 97.5) - 6.0)]
        metrics[f"{rule}_E_(I_LV-6)^+"] = float(pay.mean())
        metrics[f"{rule}_E_(I_LV-6)^+_ci95"] = [float(np.percentile(boots_pay, 2.5)), float(np.percentile(boots_pay, 97.5))]
        metrics[f"{rule}_E_(I_3-6)^+_exact"] = 0.0
        metrics[f"{rule}_std_I_LV"] = float(i_lv.std())
        metrics[f"{rule}_min_I_LV"] = float(i_lv.min())
        metrics[f"{rule}_max_I_LV"] = float(i_lv.max())
    x_t = out["x_T"]
    strikes = np.exp(np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
    calls, ses = call_payoff_table(np.exp(x_t), strikes)
    exact = np.array([mixture_call_price(k, [6.0, 6.0], [0.5, 0.5]) for k in strikes])
    table = pd.DataFrame({"strike": strikes, "lv_call_mc": calls, "se": ses, "coin_call_exact": exact, "z": (calls - exact) / ses})
    metrics["E_exp_X_T_lv"] = float(np.exp(x_t).mean())
    return metrics, table


def run(full: bool = False) -> dict:
    """Run experiment 4 and write its aggregate outputs to results/."""
    n_lv = config.EXP4_LV_N_PATHS_PAPER if full else config.EXP4_LV_N_PATHS_RUN
    n_steps = config.EXP4_LV_N_STEPS_PAPER if full else config.EXP4_LV_N_STEPS_RUN
    rng = np.random.default_rng(config.SEED)
    k = np.linspace(0.0, config.EXP4_K_MAX, config.EXP4_N_K)

    ident = path_identities()
    shapes, logistic = slice_shapes(k)
    logistic_df = pd.DataFrame(logistic)
    bounds = bounds_check(k)
    smile = smile_symmetry()
    mc = mc_slice_check(config.EXP4_MC_N_PATHS, rng)
    lv, lv_calls = lv_check(n_lv, n_steps, rng)

    in12 = shapes[(shapes.t > 1.0) & (shapes.t < 2.0)]
    in23 = shapes[(shapes.t > 2.0) & (shapes.t < 3.0)]
    summary = {
        **ident, **bounds,
        "shapes_(1,2)_all_U": bool((in12["shape"] == "U").all()),
        "shapes_(2,3)_all_inverted_U": bool((in23["shape"] == "inverted-U").all()),
        "shapes_t3_all_flat": bool((shapes[shapes.t == 3.0]["shape"] == "flat").all()),
        "shapes_t<=1_all_flat": bool((shapes[shapes.t <= 1.0]["shape"] == "flat").all()),
        "logistic_B_min": float(logistic_df["B_closed"].min()),
        "logistic_max_residual": float(logistic_df["max_logit_residual"].max()),
        "logistic_max_abs_err_A": float((logistic_df["A_fit"] - logistic_df["A_closed"]).abs().max()),
        "logistic_max_abs_err_B": float((logistic_df["B_fit"] - logistic_df["B_closed"]).abs().max()),
        "logistic_|A|_max": float(logistic_df["A_closed"].abs().max()),
        "smile_max_abs_asymmetry": float(smile["abs_diff"].max()),
        "mc_slice_max_abs_z": float(mc["max_abs_z"].max()),
        **{f"lv_{key}": val for key, val in lv.items()},
        "peak_memory_MiB": peak_memory_mib(),
    }
    save_table(shapes, "exp4_slice_shapes")
    save_table(logistic_df, "exp4_logistic_fit")
    save_table(smile, "exp4_smile_symmetry")
    save_table(mc, "exp4_mc_slice_check")
    save_table(lv_calls, "exp4_lv_marginal_calls")
    save_metrics(summary, "exp4_metrics")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, t in zip(axes, (1.5, 2.5, 3.0)):
        for alpha in (0.25, 1.0, 4.0):
            ax.plot(k, alpha * coin_conditional_mean_variance(t, k, alpha), label=f"alpha={alpha}")
        ax.set(title=f"Coin model, t={t}", xlabel="|k|", ylabel="local variance lambda_alpha(t,k)")
        ax.legend()
    save_figure(fig, "exp4_slices")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="use the paper-scale configuration")
    args = parser.parse_args()
    res = run(args.full)
    for key, val in res.items():
        print(f"{key}: {val}")
