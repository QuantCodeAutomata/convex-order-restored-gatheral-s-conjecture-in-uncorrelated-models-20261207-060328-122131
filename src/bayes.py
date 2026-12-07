"""Bayes representation (4), recovery limit (11), covariance identity and shape tests (Section 2)."""

import numpy as np
from scipy.special import logsumexp


def phi(y: np.ndarray, i: np.ndarray) -> np.ndarray:
    """phi_y(i) = (i - y)^2 / (8 i)  (Section 2)."""
    return (i - y) ** 2 / (8.0 * i)


def log_weight(k: np.ndarray, alpha: float, i: np.ndarray) -> np.ndarray:
    """log w_{alpha,k}(i) = -(1/2) ln i - |k|/2 - alpha phi_{2|k|/alpha}(i), Eq. (4); shape (len(k), len(i))."""
    k = np.abs(np.atleast_1d(np.asarray(k, dtype=float)))[:, None]
    i = np.asarray(i, dtype=float)[None, :]
    return -0.5 * np.log(i) - 0.5 * k - alpha * phi(2.0 * k / alpha, i)


def bayes_slice(k: np.ndarray, alpha: float, i_nodes: np.ndarray, mass: np.ndarray,
                m_values: np.ndarray, chunk: int = 64) -> np.ndarray:
    """lambda_alpha(t,k)/alpha = int m_t w mu_t / int w mu_t  of Eq. (4), for a discrete (or quadrature) law mu_t.

    `mass` are the weights of mu_t at `i_nodes` (probabilities, or density times quadrature weight).
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    assert i_nodes.shape == mass.shape == m_values.shape and np.all(mass >= 0)
    log_mass = np.log(np.where(mass > 0, mass, 1e-300))
    out = np.empty(len(k))
    for lo in range(0, len(k), chunk):
        lw = log_weight(k[lo:lo + chunk], alpha, i_nodes) + log_mass[None, :]
        w = np.exp(lw - logsumexp(lw, axis=1, keepdims=True))
        out[lo:lo + chunk] = w @ m_values
    return out


def recovery_limit_ratio(y: float, alpha: float, i_nodes: np.ndarray, mass: np.ndarray,
                         m_values: np.ndarray) -> float:
    """Left side of (11) via Eq. (5): int m i^{-1/2} e^{-alpha phi_y} mu / int i^{-1/2} e^{-alpha phi_y} mu."""
    lw = -0.5 * np.log(i_nodes) - alpha * phi(y, i_nodes) + np.log(np.where(mass > 0, mass, 1e-300))
    w = np.exp(lw - logsumexp(lw))
    return float(w @ m_values)


def covariance_identity(k1: float, k2: float, alpha: float, i_nodes: np.ndarray, mass: np.ndarray,
                        m_values: np.ndarray) -> tuple[float, float]:
    """(LHS, RHS) of (lambda_alpha(k2) - lambda_alpha(k1))/alpha = Cov_pi(m, l)/E_pi[l] (proof of Theorem 2.1).

    pi is the normalised w_{alpha,k1} mu_t and l(i) = exp(-(k2^2 - k1^2)/(2 alpha i)).
    """
    assert 0 < k1 < k2
    lhs = float(bayes_slice(np.array([k2]), alpha, i_nodes, mass, m_values)[0]
                - bayes_slice(np.array([k1]), alpha, i_nodes, mass, m_values)[0])
    lw = log_weight(np.array([k1]), alpha, i_nodes)[0] + np.log(np.where(mass > 0, mass, 1e-300))
    pi = np.exp(lw - logsumexp(lw))
    ell = np.exp(-(k2**2 - k1**2) / (2.0 * alpha * i_nodes))
    e_ell = pi @ ell
    cov = pi @ (m_values * ell) - (pi @ m_values) * e_ell
    return lhs, float(cov / e_ell)


def binned_conditional_mean(x: np.ndarray, y: np.ndarray, n_bins: int
                            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-mass binned conditional mean E[y | x]: returns (mean x, mean y, standard error of mean y) per bin."""
    order = np.argsort(x, kind="stable")
    xs, ys = x[order], y[order]
    edges = np.linspace(0, len(x), n_bins + 1).astype(int)
    cx, cy, se = np.empty(n_bins), np.empty(n_bins), np.empty(n_bins)
    for b in range(n_bins):
        sl = slice(edges[b], edges[b + 1])
        cx[b], cy[b] = xs[sl].mean(), ys[sl].mean()
        se[b] = ys[sl].std(ddof=1) / np.sqrt(edges[b + 1] - edges[b])
    return cx, cy, se


def binned_even_slice(x: np.ndarray, v: np.ndarray, n_bins: int, quantile_max: float
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Symmetrised slice E[V | X = k] as a function of |k|: equal-mass bins of |X| below the quantile_max quantile."""
    ax = np.abs(x)
    keep = ax <= np.quantile(ax, quantile_max)
    return binned_conditional_mean(ax[keep], v[keep], n_bins)


def max_decrease_z(values: np.ndarray, se: np.ndarray) -> tuple[float, int]:
    """Largest z-score of a decrease between adjacent bins, and the number of decreases with z > 3.

    z_j = (v_j - v_{j+1}) / sqrt(se_j^2 + se_{j+1}^2); a nondecreasing function gives z_j <= 0 up to noise.
    """
    z = (values[:-1] - values[1:]) / np.sqrt(se[:-1] ** 2 + se[1:] ** 2)
    return float(z.max()), int(np.sum(z > 3.0))


def is_nondecreasing(values: np.ndarray, tol: float = 0.0) -> bool:
    """Exact (noise-free) test v_{j+1} - v_j >= -tol for all j."""
    return bool(np.all(np.diff(values) >= -tol))
