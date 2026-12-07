"""Experiment 5: three-point example of the Remark after Theorem 2.1.

A single U-shaped slice (alpha = 1) coexists with a nonmonotone conditional mean; at other variance scales the
slice need not be U-shaped. Run: python -m exp.exp5
"""

import numpy as np
import pandas as pd

from data.generate_synthetic import simulate_three_point
from src import config
from src.bayes import binned_even_slice
from src.report import save_figure, save_metrics, save_table
from src.three_point import (closed_form_slice_alpha1, path_values, three_point_probabilities,
                             three_point_slice, three_point_weights)
import matplotlib.pyplot as plt


def alternative_form(k: np.ndarray, alpha: float) -> np.ndarray:
    """Slice from the weights proportional to exp(-(alpha-1) i/8 - k^2/(2 alpha i)) over the three atoms."""
    i = np.asarray(config.THREEPT_I)
    logw = -(alpha - 1.0) * i / 8.0 - k[:, None] ** 2 / (2.0 * alpha * i)
    w = np.exp(logw - logw.max(axis=1, keepdims=True))
    return (w / w.sum(axis=1, keepdims=True)) @ np.asarray(config.THREEPT_V)


def run() -> dict:
    """Execute all checks of experiment 5, write tables/figure to results/, return the summary metrics."""
    k = np.linspace(0.0, config.EXP5_K_MAX, config.EXP5_N_K)
    paths = []
    for (a1, a2), i_target, v_target in zip(config.THREEPT_A, config.THREEPT_I, config.THREEPT_V):
        i1, v1 = path_values(a1, a2)
        paths.append({"A1": a1, "A2": a2, "I_1": i1, "V_1": v1, "I_1_paper": i_target, "V_1_paper": v_target,
                      "abs_err": max(abs(i1 - i_target), abs(v1 - v_target))})
    paths_df = pd.DataFrame(paths)
    prob = three_point_probabilities()

    slice1 = three_point_slice(k, 1.0)
    err_closed = float(np.max(np.abs(slice1 - closed_form_slice_alpha1(k))))
    err_alt = max(float(np.max(np.abs(three_point_slice(k, a) - alternative_form(k, a)))) for a in config.EXP5_ALPHAS)
    w = three_point_weights(k, 1.0)
    x = k**2 / 12.0
    rel = w / w[:, [1]]
    err_weights = float(np.max(np.abs(rel - np.stack([np.exp(-x), np.ones_like(x), np.exp(x)], axis=1)) / rel.max(axis=1, keepdims=True)))

    rows = []
    for alpha in config.EXP5_ALPHAS:
        s = three_point_slice(k, alpha)
        d = np.diff(s)
        rows.append({"alpha": alpha, "u_shaped": bool(np.all(d >= -1e-12)), "min_increment": float(d.min()),
                     "max_decrease": float(max(0.0, -d.min())), "k_at_min_increment": float(k[np.argmin(d)]),
                     "slice_at_0": float(s[0]), "slice_at_kmax": float(s[-1]), "slice_min": float(s.min()),
                     "lambda_alpha_at_0": float(alpha * s[0])})
    scan = pd.DataFrame(rows)

    rng = np.random.default_rng(config.SEED)
    v, i, xs = simulate_three_point(config.EXP5_MC_N_PATHS, 1.0, rng)
    centers, means, se = binned_even_slice(xs, v, 30, 0.99)
    mc_z = float(np.max(np.abs(means - three_point_slice(centers, 1.0)) / se))

    m = np.asarray(config.THREEPT_V)
    metrics = {
        "path_max_abs_error": float(paths_df["abs_err"].max()),
        "probabilities": prob.tolist(),
        "closed_form_alpha1_max_abs_error": err_closed,
        "weight_ratio_max_error": err_weights,
        "alternative_weight_form_max_abs_error": err_alt,
        "m1_values": m.tolist(),
        "m1_nonmonotone": bool(m[0] > m[1] < m[2]),
        "alpha1_slice_strictly_increasing": bool(np.all(np.diff(slice1) > 0)),
        "alpha1_slice_at_0": float(slice1[0]),
        "mc_alpha1_max_abs_z_vs_exact": mc_z,
        "alphas_not_u_shaped": scan.loc[~scan["u_shaped"], "alpha"].tolist(),
        "alphas_u_shaped": scan.loc[scan["u_shaped"], "alpha"].tolist(),
    }
    save_table(paths_df, "exp5_path_check")
    save_table(scan, "exp5_alpha_scan")
    save_metrics(metrics, "exp5_metrics")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for alpha in (0.25, 0.5, 1.0, 2.0, 4.0, 16.0):
        axes[0].plot(k, alpha * three_point_slice(k, alpha), label=f"alpha={alpha}")
        axes[1].plot(k, three_point_slice(k, alpha), label=f"alpha={alpha}")
    axes[0].set(xlabel="|k|", ylabel="local variance lambda_alpha(1,k)", title="Three-point example: slices")
    axes[1].set(xlabel="|k|", ylabel="E[V_1 | X_1^(alpha)=k] = lambda_alpha/alpha", title="Rescaled slices")
    axes[0].legend()
    save_figure(fig, "exp5_slices")
    return metrics


if __name__ == "__main__":
    print(pd.DataFrame([run()]).T)
