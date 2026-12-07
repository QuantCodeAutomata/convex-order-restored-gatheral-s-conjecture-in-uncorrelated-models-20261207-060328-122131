"""Independent-coin model of Section 5 (Beiglboeck-Friz-Sturm example): closed-form quantities.

A fair coin, independent of W, selects variance path A=(2,3,1) or B=(2,1,3) on the unit
intervals of [0,3]. Conditionally on the coin, X_t^(alpha) ~ N(-alpha*I_t/2, alpha*I_t).
"""

import numpy as np

from src import config

_PATHS = {"A": config.COIN_V_A, "B": config.COIN_V_B}


def coin_instant_variance(t: float, path: str, left_limit: bool = False) -> float:
    """Instantaneous variance V_t of path 'A' or 'B'; right-continuous unless left_limit=True."""
    levels = _PATHS[path]
    assert 0.0 <= t <= config.COIN_T
    n = len(levels)
    idx = int(np.ceil(t - 1e-12)) - 1 if left_limit else int(np.floor(t + 1e-12))
    return float(levels[min(max(idx, 0), n - 1)])


def coin_integrated_variance(t: float, path: str) -> float:
    """I_t = int_0^t V_s ds for path 'A' or 'B' (piecewise linear in t)."""
    levels = _PATHS[path]
    total = 0.0
    for j, level in enumerate(levels):
        total += level * min(max(t - j, 0.0), 1.0)
    return float(total)


def posterior_logistic_coefficients(t: float, alpha: float = 1.0) -> tuple[float, float]:
    """(A(t), B(t)) with P(path A | X_t^(alpha)=k) = 1/(1 + exp(-A - B k^2)) (Section 5).

    Gaussian Bayes: log f_A/f_B (k) = -ln(I_A/I_B)/2 - alpha (I_A - I_B)/8 + (k^2/(2 alpha)) (1/I_B - 1/I_A).
    """
    ia, ib = coin_integrated_variance(t, "A"), coin_integrated_variance(t, "B")
    if abs(ia - ib) < 1e-14:  # identical laws of X_t (t <= 1 or t = 3): the coin is not identified by X_t
        return 0.0, 0.0
    a_coef = -0.5 * np.log(ia / ib) - alpha * (ia - ib) / 8.0
    b_coef = (1.0 / ib - 1.0 / ia) / (2.0 * alpha)
    return float(a_coef), float(b_coef)


def posterior_path_a(t: float, k: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Posterior probability of path A given X_t^(alpha) = k (two-Gaussian Bayes formula)."""
    a_coef, b_coef = posterior_logistic_coefficients(t, alpha)
    z = -(a_coef + b_coef * np.square(np.asarray(k, dtype=float)))
    return 1.0 / (1.0 + np.exp(np.clip(z, -700, 700)))


def coin_conditional_mean_variance(t: float, k: np.ndarray, alpha: float = 1.0,
                                   left_limit: bool = False) -> np.ndarray:
    """E[V_t | X_t^(alpha) = k] = P(A|k) V_t^A + (1-P(A|k)) V_t^B (unscaled V); the slice is alpha times this."""
    p = posterior_path_a(t, k, alpha)
    va = coin_instant_variance(t, "A", left_limit)
    vb = coin_instant_variance(t, "B", left_limit)
    return p * va + (1.0 - p) * vb


def coin_local_variance(t: float, k: np.ndarray, left_limit: bool = False) -> np.ndarray:
    """Local variance lambda(t,k) = E[V_t | X_t = k] of the unscaled coin model (alpha = 1)."""
    return coin_conditional_mean_variance(t, k, 1.0, left_limit)
