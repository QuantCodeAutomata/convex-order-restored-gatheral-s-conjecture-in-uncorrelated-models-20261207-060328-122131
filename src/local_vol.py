"""Local-volatility projection and convex-order comparison (Section 3, Corollary 4.3, Section 5)."""

from typing import Callable, Iterable

import numpy as np

from src.bayes import bayes_slice, binned_even_slice

Coefficient = Callable[[float, np.ndarray, bool], np.ndarray]  # (t, x, left_limit) -> lambda(t, x)


def compress_law(i: np.ndarray, v: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-mass bins of I_t: (mean I, probability mass, mean V) per bin; quadrature nodes for Eq. (4)."""
    order = np.argsort(i, kind="stable")
    edges = np.linspace(0, len(i), n_bins + 1).astype(int)
    nodes, mass, means = np.empty(n_bins), np.empty(n_bins), np.empty(n_bins)
    for b in range(n_bins):
        sl = order[edges[b]:edges[b + 1]]
        nodes[b], mass[b], means[b] = i[sl].mean(), len(sl) / len(i), v[sl].mean()
    return nodes, mass, means


def lambda_slice_bayes(i: np.ndarray, v: np.ndarray, k_grid: np.ndarray, n_bins: int) -> np.ndarray:
    """lambda(t,k) = E[V_t | X_t = k] from Eq. (4) at alpha = 1 on the empirical law of (I_t, V_t); even in k by construction."""
    nodes, mass, means = compress_law(i, v, n_bins)
    return bayes_slice(k_grid, 1.0, nodes, mass, means)


def lambda_slice_binned(x: np.ndarray, v: np.ndarray, k_grid: np.ndarray, n_bins: int,
                        quantile_max: float = 0.995) -> np.ndarray:
    """lambda(t,k) by symmetric |k|-bin conditional means of V_t on X_t, interpolated linearly in |k| (constant beyond the bins)."""
    centers, means, _ = binned_even_slice(x, v, n_bins, quantile_max)
    return np.interp(np.abs(k_grid), centers, means)


def build_surface(states: Iterable[tuple[float, np.ndarray, np.ndarray]], k_grid: np.ndarray, n_bins: int,
                  estimator: str, floor: float, rng: np.random.Generator
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Estimate lambda(t_j, k) for the (t_j, V, I) states yielded by `states`; returns (t grid, lambda array (n_t, n_k)).

    estimator 'bayes': Eq. (4) quadrature; 'binned': conditional means of V_t on X_t = -I_t/2 + sqrt(I_t) Z.
    A positive floor is imposed on lambda.
    """
    times, rows = [], []
    for t, v, i in states:
        if estimator == "bayes":
            row = lambda_slice_bayes(i, v, k_grid, n_bins)
        elif estimator == "binned":
            x = -0.5 * i + np.sqrt(i) * rng.standard_normal(len(i))
            row = lambda_slice_binned(x, v, k_grid, n_bins)
        else:
            raise ValueError(f"unknown estimator {estimator!r}")
        times.append(t)
        rows.append(np.maximum(row, floor))
    return np.asarray(times), np.vstack(rows)


def surface_coefficient(t_grid: np.ndarray, k_grid: np.ndarray, lam: np.ndarray) -> Coefficient:
    """Coefficient lambda(t,x): linear interpolation in t (flat before t_grid[0]) and in k (flat outside the k grid)."""
    t_ext = np.concatenate([[0.0], t_grid])
    lam_ext = np.vstack([lam[0], lam])

    def coefficient(t: float, x: np.ndarray, left_limit: bool = False) -> np.ndarray:
        j = int(np.clip(np.searchsorted(t_ext, t, side="right") - 1, 0, len(t_ext) - 2))
        w = (t - t_ext[j]) / (t_ext[j + 1] - t_ext[j])
        row = (1.0 - w) * lam_ext[j] + w * lam_ext[j + 1]
        return np.interp(x, k_grid, row)

    return coefficient


def simulate_lv(coefficient: Coefficient, horizon: float, n_steps: int, n_paths: int,
                rng: np.random.Generator, batch: int, time_continuous: bool = True) -> dict[str, np.ndarray]:
    """Euler scheme for dX = -lambda/2 dt + sqrt(lambda) dW, X_0 = 0, with I^LV = int lambda(t, X_t) dt.

    Returns I^LV under the 'left', 'right' and 'trapezoid' rectangle rules and X_T. The coefficient is called as
    coefficient(t, x, left_limit); the right-endpoint value at t_{n+1} uses left_limit=True (coefficients with a jump in t),
    unless time_continuous, in which case the value is reused as the next left-endpoint value.
    """
    dt = horizon / n_steps
    out = {name: np.empty(n_paths) for name in ("left", "right", "trapezoid", "x_T")}
    done = 0
    while done < n_paths:
        m = min(batch, n_paths - done)
        x = np.zeros(m)
        lam_left = coefficient(0.0, x, False)
        acc_left, acc_right = np.zeros(m), np.zeros(m)
        for n in range(n_steps):
            x = x - 0.5 * lam_left * dt + np.sqrt(lam_left * dt) * rng.standard_normal(m)
            t_next = (n + 1) * dt
            lam_right = coefficient(t_next, x, True)
            acc_left += lam_left * dt
            acc_right += lam_right * dt
            lam_left = lam_right if time_continuous else coefficient(t_next, x, False)
        sl = slice(done, done + m)
        out["left"][sl], out["right"][sl] = acc_left, acc_right
        out["trapezoid"][sl] = 0.5 * (acc_left + acc_right)
        out["x_T"][sl] = x
        done += m
    return out


def call_payoff_table(samples: np.ndarray, strikes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo E[(Y - K)^+] and its standard error for each strike K."""
    means, ses = np.empty(len(strikes)), np.empty(len(strikes))
    for j, k in enumerate(strikes):
        pay = np.maximum(samples - k, 0.0)
        means[j], ses[j] = pay.mean(), pay.std(ddof=1) / np.sqrt(len(pay))
    return means, ses
