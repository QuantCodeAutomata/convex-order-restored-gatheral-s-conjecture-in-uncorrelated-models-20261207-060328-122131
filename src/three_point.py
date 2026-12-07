"""Three-point example of the Remark after Theorem 2.1 (exact computations)."""

import numpy as np
from scipy.integrate import quad

from src import config


def three_point_probabilities() -> np.ndarray:
    """P(I_1 = i) proportional to sqrt(i) exp(i/8) for i in THREEPT_I."""
    i = np.asarray(config.THREEPT_I)
    w = np.sqrt(i) * np.exp(i / 8.0)
    return w / w.sum()


def path_values(a1: float, a2: float) -> tuple[float, float]:
    """(I_1, V_1) of the path V_s = 1 + A1 r + A2 r (1-r), r = (2s-1)^+, by numerical quadrature."""
    def v(s: float) -> float:
        r = max(2.0 * s - 1.0, 0.0)
        return 1.0 + a1 * r + a2 * r * (1.0 - r)
    integral = quad(v, 0.0, 1.0, points=[0.5])[0]
    return integral, v(1.0)


def three_point_weights(k: np.ndarray, alpha: float) -> np.ndarray:
    """Normalised posterior weights of the three atoms given X_1^(alpha)=k, shape (len(k), 3).

    Bayes formula (4): P(i) w_{alpha,k}(i) with w = i^{-1/2} exp(-|k|/2 - alpha phi_{2|k|/alpha}(i)).
    Computed in log form (the |k|/2 terms cancel exactly).
    """
    i = np.asarray(config.THREEPT_I)
    p = three_point_probabilities()
    k = np.abs(np.asarray(k, dtype=float))[:, None]
    phi = (i[None, :] - 2.0 * k / alpha) ** 2 / (8.0 * i[None, :])
    logw = np.log(p)[None, :] - 0.5 * np.log(i)[None, :] - 0.5 * k - alpha * phi
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    return w / w.sum(axis=1, keepdims=True)


def three_point_slice(k: np.ndarray, alpha: float) -> np.ndarray:
    """E[V_1 | X_1^(alpha)=k] from Eq. (4) (the local-variance slice divided by alpha)."""
    return three_point_weights(k, alpha) @ np.asarray(config.THREEPT_V)


def closed_form_slice_alpha1(k: np.ndarray) -> np.ndarray:
    """Paper's closed form at alpha=1: 2 - (1 + e^{-x} + e^{x})^{-1}, x = k^2/12."""
    x = np.asarray(k, dtype=float) ** 2 / 12.0
    return 2.0 - 1.0 / (1.0 + np.exp(-x) + np.exp(x))
