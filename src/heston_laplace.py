"""Semi-analytic law of the integrated variance I_t of the CIR variance (Section 4, Theorem 4.1).

Implements the affine transform (14), the identity (16), the density p_t of I_t and the
continuous conditional mean m_t(i) = (p_t * nu_t)(i) / p_t(i) of (17), and the Karhunen-Loeve /
non-central chi-square series (15).

Inversion method: Fourier inversion of the characteristic function (q = -i u) with the
trapezoid rule, which is spectrally accurate for analytic transforms (Poisson summation).
"""

import numpy as np
from scipy.integrate import solve_ivp

CHUNK = 25  # i-points per block of the Fourier sum (memory)


def _gamma_h(t: float, q: np.ndarray, kappa: float, xi: float) -> tuple[np.ndarray, np.ndarray]:
    """gamma = sqrt(kappa^2 + 2 xi^2 q) (principal root, Re > 0) and h(t) = gamma + kappa + (gamma - kappa) e^{-gamma t}."""
    gamma = np.sqrt(kappa**2 + 2.0 * xi**2 * np.asarray(q, dtype=complex))
    h = gamma + kappa + (gamma - kappa) * np.exp(-gamma * t)
    return gamma, h


def riccati_b_closed(t: float, q: np.ndarray, kappa: float, xi: float) -> np.ndarray:
    """b_q(t) = 2q(1-e^{-gamma t})/h(t): solution of b' = q - kappa b - (xi^2/2) b^2, b(0)=0 (Eq. (14), u=0)."""
    gamma, h = _gamma_h(t, q, kappa, xi)
    return 2.0 * np.asarray(q, dtype=complex) * (1.0 - np.exp(-gamma * t)) / h


def log_laplace_i(t: float, q: np.ndarray, kappa: float, xi: float, v0: float, d: float) -> np.ndarray:
    """ln L_{d,v0}(t,q) = ln E[exp(-q I_t)] from (14) with u=0, a = xi^2 d/4 (so d = 4a/xi^2).

    ln L = -v0 b_q(t) + (d/2) [ln(2 gamma) - (gamma - kappa) t/2 - ln h(t)]; the logarithm is written
    with e^{-gamma t} so that no branch jump occurs for complex q.
    """
    gamma, h = _gamma_h(t, q, kappa, xi)
    return (-v0 * riccati_b_closed(t, q, kappa, xi)
            + 0.5 * d * (np.log(2.0 * gamma) - 0.5 * (gamma - kappa) * t - np.log(h)))


def laplace_i(t: float, q: np.ndarray, kappa: float, xi: float, v0: float, d: float) -> np.ndarray:
    """L_{d,v0}(t,q) = E[exp(-q I_t)]."""
    return np.exp(log_laplace_i(t, q, kappa, xi, v0, d))


def bracket_16(t: float, q: np.ndarray, kappa: float, xi: float, v0: float, d: float) -> np.ndarray:
    """Bracket of (16): v0 D(t) + a int_0^t D(s) ds with D(s) = e^{-kappa s} L_{4,0}(s,q) = 4 gamma^2 e^{-gamma s}/h(s)^2.

    The integral has the closed form 4 gamma/(gamma-kappa) [1/h(t) - 1/(2 gamma)]; at q=0 it equals (1-e^{-kappa t})/kappa.
    """
    q = np.asarray(q, dtype=complex)
    gamma, h = _gamma_h(t, q, kappa, xi)
    a = 0.25 * xi**2 * d
    d_t = 4.0 * gamma**2 * np.exp(-gamma * t) / h**2
    diff = gamma - kappa
    safe = np.where(np.abs(diff) < 1e-10, 1.0, diff)
    integral = np.where(np.abs(diff) < 1e-10, (1.0 - np.exp(-kappa * t)) / kappa,
                        4.0 * gamma / safe * (1.0 / h - 1.0 / (2.0 * gamma)))
    return v0 * d_t + a * integral


def expected_v_laplace(t: float, q: np.ndarray, kappa: float, xi: float, v0: float, d: float) -> np.ndarray:
    """E[V_t exp(-q I_t)] = L_{d,v0}(t,q) * bracket (Eq. (16))."""
    return laplace_i(t, q, kappa, xi, v0, d) * bracket_16(t, q, kappa, xi, v0, d)


def riccati_ode(t: float, q: float, kappa: float, xi: float) -> tuple[float, float]:
    """Numerical (b_q(t), int_0^t b_q) from the Riccati ODE b' = q - kappa b - c b^2, b(0)=0, c = xi^2/2 (scipy solve_ivp)."""
    c = 0.5 * xi**2
    sol = solve_ivp(lambda s, y: [q - kappa * y[0] - c * y[0] ** 2, y[0]], (0.0, t), [0.0, 0.0],
                    rtol=1e-11, atol=1e-13, method="DOP853")
    return float(sol.y[0, -1]), float(sol.y[1, -1])


def _u_grid(t: float, kappa: float, xi: float, v0: float, d: float, step: float,
            decay_exponent: float = 36.0) -> np.ndarray:
    """Nodes u_j = j*step, j=0..J, with J chosen so that |phi(u)| < exp(-decay_exponent) beyond u_J."""
    rate = v0 / xi + d * xi * t / 4.0  # |phi(u)| ~ exp(-rate sqrt(u)) for large u
    u_max = (decay_exponent / rate) ** 2 + 50.0
    return np.arange(0.0, u_max, step)


def density_and_mass_density(t: float, i_grid: np.ndarray, kappa: float, xi: float, v0: float, d: float,
                             du: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """p_t(i) and g_t(i) = (p_t * nu_t)(i) = d/di E[V_t; I_t <= i] on i_grid by Fourier inversion.

    f(i) = (du/2pi) [F(0) + 2 sum_{j>=1} Re(e^{-i u_j i} F(u_j))] with F = L(t,-iu) for p_t and
    F = E[V_t e^{iuI_t}] (identity (16)) for g_t. The aliasing period 2*pi/du must exceed the support
    of the law (du = 0.1 gives 62.8).
    """
    i_grid = np.asarray(i_grid, dtype=float)
    u = _u_grid(t, kappa, xi, v0, d, du)
    q = -1j * u
    phi = laplace_i(t, q, kappa, xi, v0, d)
    psi = phi * bracket_16(t, q, kappa, xi, v0, d)
    weights = np.full(len(u), 2.0)
    weights[0] = 1.0
    p = np.empty(len(i_grid))
    g = np.empty(len(i_grid))
    for lo in range(0, len(i_grid), CHUNK):
        phase = np.exp(-1j * np.outer(i_grid[lo:lo + CHUNK], u))
        p[lo:lo + CHUNK] = (phase * (weights * phi)).real.sum(axis=1)
        g[lo:lo + CHUNK] = (phase * (weights * psi)).real.sum(axis=1)
    return p * du / (2.0 * np.pi), g * du / (2.0 * np.pi)


def log_density_curvature(t: float, i_grid: np.ndarray, kappa: float, xi: float, v0: float, d: float,
                          du: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """(p_t, (ln p_t)'') with (ln p)'' = (p p'' - p'^2)/p^2; p' and p'' come from differentiating the Fourier integral."""
    i_grid = np.asarray(i_grid, dtype=float)
    u = _u_grid(t, kappa, xi, v0, d, du)
    phi = laplace_i(t, -1j * u, kappa, xi, v0, d)
    weights = np.full(len(u), 2.0)
    weights[0] = 1.0
    p0, p1, p2 = (np.empty(len(i_grid)) for _ in range(3))
    for lo in range(0, len(i_grid), CHUNK):
        phase = np.exp(-1j * np.outer(i_grid[lo:lo + CHUNK], u)) * (weights * phi)
        p0[lo:lo + CHUNK] = phase.real.sum(axis=1)
        p1[lo:lo + CHUNK] = (phase * (-1j * u)).real.sum(axis=1)
        p2[lo:lo + CHUNK] = (phase * (-u**2)).real.sum(axis=1)
    scale = du / (2.0 * np.pi)
    p0, p1, p2 = p0 * scale, p1 * scale, p2 * scale
    return p0, (p0 * p2 - p1**2) / p0**2


def conditional_mean(t: float, i_grid: np.ndarray, kappa: float, xi: float, v0: float, d: float,
                     du: float = 0.1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p_t, g_t, m_t) with m_t(i) = g_t(i)/p_t(i) = E[V_t | I_t = i] (Eq. (17))."""
    p, g = density_and_mass_density(t, i_grid, kappa, xi, v0, d, du)
    with np.errstate(divide="ignore", invalid="ignore"):
        return p, g, g / p


def mean_i(t: float, kappa: float, theta: float, v0: float) -> float:
    """Exact E[I_t] = theta t + (v0 - theta)(1 - e^{-kappa t})/kappa for the CIR variance."""
    return theta * t + (v0 - theta) * (1.0 - np.exp(-kappa * t)) / kappa


def mean_v(t: float, kappa: float, theta: float, v0: float) -> float:
    """Exact E[V_t] = theta + (v0 - theta) e^{-kappa t}."""
    return theta + (v0 - theta) * np.exp(-kappa * t)


# ------------------------------------------------------------------ series (15)
def kl_eigen(t: float, kappa: float, xi: float, v0: float, n_grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalues gamma_j (decreasing) and zeta_j = <EY, e_j> of K(s,r) on L2[0,t] (midpoint discretisation).

    K(s,r) = xi^2/(4 kappa) (e^{-kappa|s-r|/2} - e^{-kappa(s+r)/2}); EY_s = sqrt(v0) e^{-kappa s/2}.
    """
    h = t / n_grid
    s = (np.arange(n_grid) + 0.5) * h
    cov = (xi**2 / (4.0 * kappa)) * (np.exp(-0.5 * kappa * np.abs(s[:, None] - s[None, :]))
                                     - np.exp(-0.5 * kappa * (s[:, None] + s[None, :])))
    vals, vecs = np.linalg.eigh(cov * h)
    order = np.argsort(vals)[::-1]
    gamma = vals[order]
    funcs = vecs[:, order] / np.sqrt(h)  # L2-normalised eigenfunctions e_j(s_i)
    zeta = (np.sqrt(v0) * np.exp(-0.5 * kappa * s)) @ funcs * h
    return gamma, zeta


def series_log_laplace(q: np.ndarray, gamma: np.ndarray, zeta: np.ndarray, d: float) -> np.ndarray:
    """ln E[exp(-q sum_j gamma_j Z_j)] = sum_j [-(d/2) ln(1+2 q gamma_j) - q zeta_j^2/(1+2 q gamma_j)] (series (15))."""
    q = np.atleast_1d(np.asarray(q, dtype=float))[:, None]
    return (-0.5 * d * np.log1p(2.0 * q * gamma[None, :]) - q * zeta[None, :] ** 2 / (1.0 + 2.0 * q * gamma[None, :])).sum(axis=1)


def simulate_series(n_paths: int, gamma: np.ndarray, zeta: np.ndarray, d: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Draws of sum_j gamma_j Z_j, Z_j ~ noncentral chi^2_d(zeta_j^2/gamma_j) independent (Eq. (15))."""
    total = np.zeros(n_paths)
    for g_j, z_j in zip(gamma, zeta):
        total += g_j * rng.noncentral_chisquare(d, z_j**2 / g_j, n_paths)
    return total


def series_tail_mean(t: float, kappa: float, xi: float, v0: float, d: float,
                     gamma: np.ndarray, zeta: np.ndarray) -> float:
    """Mean of the omitted terms: E[I_t] - sum_{j<=J}(d gamma_j + zeta_j^2), with exact E[I_t] = d tr(K) + int EY^2."""
    trace_k = (xi**2 / (4.0 * kappa)) * (t - (1.0 - np.exp(-kappa * t)) / kappa)
    mean_y2 = v0 * (1.0 - np.exp(-kappa * t)) / kappa
    return float(d * trace_k + mean_y2 - np.sum(d * gamma + zeta**2))
