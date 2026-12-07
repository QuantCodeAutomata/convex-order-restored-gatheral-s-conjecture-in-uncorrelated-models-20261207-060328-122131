"""Synthetic data of the experiments: uncorrelated stochastic-volatility models.

All objects are simulated from the models of the paper (no external data):
the CIR variance of uncorrelated Heston (Section 4), the independent-coin
two-regime model (Section 5) and the three-point example (Remark after Thm 2.1).
"""

from typing import Iterator

import numpy as np

from src import config
from src.coin import coin_instant_variance, coin_integrated_variance
from src.three_point import three_point_probabilities


def feller_ratio(kappa: float, theta: float, xi: float) -> float:
    """Feller ratio d = 4*kappa*theta/xi^2 (Section 4); d >= 2 is the Feller condition."""
    return 4.0 * kappa * theta / xi**2


def scale_heston_parameters(alpha: float, kappa: float, theta: float, xi: float,
                            v0: float) -> tuple[float, float, float, float]:
    """Parameters of the variance process alpha*V: (alpha*v0, kappa, alpha*theta, sqrt(alpha)*xi) (Section 4)."""
    return alpha * v0, kappa, alpha * theta, float(np.sqrt(alpha)) * xi


def cir_step(v: np.ndarray, dt: float, kappa: float, theta: float, xi: float,
             rng: np.random.Generator) -> np.ndarray:
    """One exact CIR transition (non-central chi-square law, Glasserman 2004 Eq. 3.4 form).

    V_{t+dt} = c * ncx2(df=d, nonc=V_t*exp(-kappa dt)/c), c = xi^2 (1-exp(-kappa dt))/(4 kappa).
    """
    d = feller_ratio(kappa, theta, xi)
    e = np.exp(-kappa * dt)
    c = xi**2 * (1.0 - e) / (4.0 * kappa)
    return c * rng.noncentral_chisquare(d, v * e / c)


def iter_cir_states(n_paths: int, kappa: float, theta: float, xi: float, v0: float,
                    record_times: list[float], rng: np.random.Generator,
                    steps_per_year: int = config.CIR_STEPS_PER_YEAR
                    ) -> Iterator[tuple[float, np.ndarray, np.ndarray]]:
    """Simulate (V_t, I_t) on a uniform grid and yield them at the requested times.

    V uses exact CIR transitions; I_t = int_0^t V_s ds uses the trapezoid rule on the
    grid of mesh 1/steps_per_year. `record_times` must be increasing multiples of the mesh.
    Yields (t, V_t, I_t) so that the full history is never held in memory.
    """
    assert n_paths > 0 and v0 > 0 and kappa > 0 and theta > 0 and xi > 0
    dt = 1.0 / steps_per_year
    steps = [int(round(t / dt)) for t in record_times]
    assert all(abs(s * dt - t) < 1e-9 for s, t in zip(steps, record_times)), "times must lie on the grid"
    assert all(b > a for a, b in zip(steps, steps[1:])) and steps[0] > 0
    v = np.full(n_paths, v0)
    integral = np.zeros(n_paths)
    done = 0
    for t, target in zip(record_times, steps):
        while done < target:
            v_next = cir_step(v, dt, kappa, theta, xi, rng)
            integral += 0.5 * dt * (v + v_next)
            v = v_next
            done += 1
        yield t, v.copy(), integral.copy()


def simulate_cir_at(n_paths: int, kappa: float, theta: float, xi: float, v0: float, t: float,
                    rng: np.random.Generator,
                    steps_per_year: int = config.CIR_STEPS_PER_YEAR) -> tuple[np.ndarray, np.ndarray]:
    """(V_t, I_t) of n_paths independent CIR paths at a single maturity t."""
    (_, v_t, i_t), = iter_cir_states(n_paths, kappa, theta, xi, v0, [t], rng, steps_per_year)
    return v_t, i_t


def sample_log_spot(integrated_variance: np.ndarray, alpha: float,
                    rng: np.random.Generator) -> np.ndarray:
    """X_t^(alpha) = -alpha*I_t/2 + sqrt(alpha*I_t)*Z with Z ~ N(0,1) independent (Section 2)."""
    z = rng.standard_normal(integrated_variance.shape)
    return -0.5 * alpha * integrated_variance + np.sqrt(alpha * integrated_variance) * z


def simulate_coin(n_paths: int, t: float, alpha: float,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coin model (Section 5) at maturity t: returns (V_t, I_t, X_t^(alpha)) with a fair coin per path.

    Path A is chosen when the coin is 1. Variance of the scaled model is alpha*V, so
    X^(alpha) is N(-alpha*I/2, alpha*I) given the coin; the returned V_t is the unscaled V_t.
    """
    coin = rng.integers(0, 2, n_paths).astype(bool)
    v = np.where(coin, coin_instant_variance(t, "A"), coin_instant_variance(t, "B"))
    i = np.where(coin, coin_integrated_variance(t, "A"), coin_integrated_variance(t, "B"))
    return v, i, sample_log_spot(i, alpha, rng)


def simulate_three_point(n_paths: int, alpha: float,
                         rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Three-point model of the Remark: returns (V_1, I_1, X_1^(alpha))."""
    prob = three_point_probabilities()
    idx = rng.choice(len(prob), size=n_paths, p=prob)
    v = np.asarray(config.THREEPT_V)[idx]
    i = np.asarray(config.THREEPT_I)[idx]
    return v, i, sample_log_spot(i, alpha, rng)
