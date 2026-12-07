"""Unit tests of the library modules on small synthetic inputs."""

import numpy as np
import pytest

from data.generate_synthetic import feller_ratio, scale_heston_parameters, simulate_cir_at
from src import config
from src.bayes import bayes_slice, covariance_identity, max_decrease_z, phi, recovery_limit_ratio
from src.coin import coin_integrated_variance, coin_local_variance, posterior_logistic_coefficients, posterior_path_a
from src.heston_laplace import conditional_mean, mean_i, mean_v, riccati_b_closed, riccati_ode
from src.implied_vol import implied_vol, mixture_call_price
from src.local_vol import compress_law, surface_coefficient
from src.three_point import closed_form_slice_alpha1, path_values, three_point_probabilities, three_point_slice

K, TH, XI, V0 = config.HESTON_KAPPA, config.HESTON_THETA, config.HESTON_XI, config.HESTON_V0


def test_phi_vanishes_at_y_and_is_nonnegative() -> None:
    i = np.linspace(0.1, 5, 50)
    assert np.all(phi(2.0, i) >= 0)
    assert phi(2.0, np.array([2.0]))[0] == 0.0


def test_bayes_slice_constant_m_gives_constant_slice() -> None:
    nodes = np.array([0.5, 1.0, 2.0])
    mass = np.array([0.2, 0.5, 0.3])
    out = bayes_slice(np.linspace(-3, 3, 7), 2.0, nodes, mass, np.full(3, 1.7))
    assert np.allclose(out, 1.7)


def test_monotone_m_gives_u_shaped_slices_at_every_alpha() -> None:
    nodes = np.linspace(0.2, 4.0, 80)
    mass = np.exp(-nodes) / np.exp(-nodes).sum()
    m = 0.5 + nodes
    k = np.linspace(0.0, 6.0, 200)
    for alpha in (0.25, 1.0, 4.0, 16.0):
        assert np.all(np.diff(bayes_slice(k, alpha, nodes, mass, m)) >= -1e-12)


def test_covariance_identity_matches_slice_difference() -> None:
    nodes = np.linspace(0.3, 3.0, 40)
    mass = np.full(40, 1 / 40)
    m = np.sin(nodes) + 2
    lhs, rhs = covariance_identity(0.3, 0.9, 2.0, nodes, mass, m)
    assert lhs == pytest.approx(rhs, abs=1e-12)


def test_recovery_limit_converges_to_conditional_mean() -> None:
    nodes = np.linspace(0.05, 6.0, 4000)
    mass = np.full(nodes.shape, 1 / nodes.size)
    m = 1 + nodes**2
    y = 2.0
    errs = [abs(recovery_limit_ratio(y, a, nodes, mass, m) - (1 + y**2)) for a in (4.0, 64.0, 1024.0)]
    assert errs[0] > errs[1] > errs[2] and errs[2] < 0.05


def test_max_decrease_z_flags_a_decrease() -> None:
    z, n = max_decrease_z(np.array([1.0, 2.0, 1.0]), np.full(3, 0.01))
    assert z > 3 and n == 1


def test_cir_simulation_matches_exact_moments() -> None:
    v, i = simulate_cir_at(200_000, K, TH, XI, V0, 1.0, np.random.default_rng(1))
    assert v.mean() == pytest.approx(mean_v(1.0, K, TH, V0), rel=5e-3)
    assert i.mean() == pytest.approx(mean_i(1.0, K, TH, V0), rel=5e-3)
    assert np.all(v >= 0) and np.all(i > 0)


def test_scaled_heston_preserves_feller_ratio() -> None:
    for alpha in (0.25, 4.0):
        v0, k, th, xi = scale_heston_parameters(alpha, K, TH, XI, V0)
        assert feller_ratio(k, th, xi) == pytest.approx(feller_ratio(K, TH, XI))
        assert (v0, th) == (alpha * V0, alpha * TH) and xi == pytest.approx(np.sqrt(alpha) * XI)


def test_riccati_closed_form_matches_ode() -> None:
    for q in (0.5, 5.0):
        assert riccati_b_closed(1.0, q, K, XI).real == pytest.approx(riccati_ode(1.0, q, K, XI)[0], abs=1e-9)


def test_heston_density_positive_and_conditional_mean_increasing() -> None:
    d = feller_ratio(K, TH, XI)
    grid = np.linspace(0.1, 0.6, 60)
    p, g, m = conditional_mean(0.5, grid, K, XI, V0, d, config.EXP2_FOURIER_DU)
    assert np.all(p > 0) and np.all(np.diff(m) > 0)


def test_coin_integrated_variance_properties() -> None:
    assert coin_integrated_variance(3.0, "A") == 6.0 == coin_integrated_variance(3.0, "B")
    assert coin_integrated_variance(2.5, "A") == pytest.approx(5.5)
    assert coin_integrated_variance(2.5, "B") == pytest.approx(4.5)
    assert coin_integrated_variance(1.5, "A") > coin_integrated_variance(1.5, "B")


def test_coin_slice_shapes() -> None:
    k = np.linspace(0, 6, 300)
    assert np.all(np.diff(coin_local_variance(1.5, k)) >= -1e-12)
    inv = coin_local_variance(2.5, k)
    assert np.all(np.diff(inv) <= 1e-12) and inv[0] > inv[-1]
    assert np.allclose(coin_local_variance(3.0, k), coin_local_variance(3.0, k)[0])
    lam = np.concatenate([coin_local_variance(t, k) for t in (1.5, 2.5)])
    assert lam.min() >= 1.0 and lam.max() <= 3.0
    a, b = posterior_logistic_coefficients(2.5)
    assert b >= 0 and np.allclose(posterior_path_a(2.5, k), 1 / (1 + np.exp(-a - b * k**2)))


def test_coin_smile_is_symmetric() -> None:
    strikes = np.exp([-0.5, 0.5])
    prices = [mixture_call_price(s, [4.5, 5.5], [0.5, 0.5]) for s in strikes]
    vols = [implied_vol(p, s, 2.5) for p, s in zip(prices, strikes)]
    assert vols[0] == pytest.approx(vols[1], abs=1e-9)


def test_three_point_remark() -> None:
    assert np.allclose([path_values(*a) for a in config.THREEPT_A], [(1.5, 2.0), (2.0, 1.0), (3.0, 2.0)])
    prob = three_point_probabilities()
    assert prob.sum() == pytest.approx(1.0) and prob[0] < prob[1] < prob[2]
    k = np.linspace(0, 8, 400)
    assert np.allclose(three_point_slice(k, 1.0), closed_form_slice_alpha1(k))
    assert np.all(np.diff(closed_form_slice_alpha1(k)) > 0)
    assert not np.all(np.diff(three_point_slice(k, 4.0)) >= 0)


def test_surface_coefficient_interpolates_and_clamps() -> None:
    t = np.array([0.5, 1.0])
    k = np.array([-1.0, 0.0, 1.0])
    lam = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
    f = surface_coefficient(t, k, lam)
    assert f(1.0, np.array([0.5]))[0] == pytest.approx(3.5)
    assert f(0.25, np.array([5.0]))[0] == pytest.approx(3.0)


def test_compress_law_preserves_mass_and_mean() -> None:
    rng = np.random.default_rng(0)
    i, v = rng.gamma(2, 1, 10_000), rng.normal(1, 1, 10_000)
    nodes, mass, means = compress_law(i, v, 50)
    assert mass.sum() == pytest.approx(1.0) and (mass * means).sum() == pytest.approx(v.mean())
