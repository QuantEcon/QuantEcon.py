"""
Tests for arma.py file.  Most of this testing can be considered
covered by the numpy tests since we rely on much of their code.

"""
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_
from quantecon import ARMA


class TestARMA():
    def setup_method(self):
        # Initial Values
        phi = np.array([.95, -.4, -.4])
        theta = np.zeros(3)
        sigma = .15


        self.lp = ARMA(phi, theta, sigma)

    def teardown_method(self):
        del self.lp

    def test_simulate(self):
        lp = self.lp

        sim = lp.simulation(ts_length=250)

        assert_(sim.size == 250)

    def test_simulate_with_seed(self):
        lp = self.lp
        seed = 5
        sim0 = lp.simulation(ts_length=10, random_state=seed)
        sim1 = lp.simulation(ts_length=10, random_state=seed)

        assert_array_equal(sim0, sim1)

    def test_impulse_response(self):
        lp = self.lp

        imp_resp = lp.impulse_response(impulse_length=75)

        assert_(imp_resp.size == 75)


def _ma_coefficients(phi, theta, n):
    # psi_j = theta_j + sum_i phi_i psi_{j-i}, with psi_0 = 1
    phi, theta = np.atleast_1d(phi), np.atleast_1d(theta)
    psi = np.zeros(n)
    for j in range(n):
        psi[j] = 1.0 if j == 0 else (theta[j - 1] if j <= len(theta) else 0.0)
        for i in range(1, min(j, len(phi)) + 1):
            psi[j] += phi[i - 1] * psi[j - i]
    return psi


ORDERS = [
    (0.9, 0),                          # AR(1)
    ([0.5, -0.2], 0),                  # AR(2), default theta
    ([0.5, 0.1, 0.05], 0),             # AR(3)
    ([0.5, -0.2], [0.3]),              # ARMA(2, 1)
    ([0.5], [0.3, 0.2]),               # ARMA(1, 2)
    ([0.95, -0.4, -0.4], np.zeros(3)),
]


def test_impulse_response_matches_ma_representation():
    for phi, theta in ORDERS:
        imp_resp = ARMA(phi, theta).impulse_response(impulse_length=20)
        assert_allclose(imp_resp, _ma_coefficients(phi, theta, 20))


def test_simulation_matches_recursion():
    for phi, theta in ORDERS:
        sigma, seed, n = 0.5, 1234, 50
        sim = ARMA(phi, theta, sigma).simulation(ts_length=n,
                                                 random_state=seed)
        u = np.random.RandomState(seed).standard_normal(n) * sigma
        # With zero initial conditions, X_t = sum_j psi_j u_{t-j}
        psi = _ma_coefficients(phi, theta, n)
        expected = np.array([psi[:t + 1] @ u[t::-1] for t in range(n)])
        assert_allclose(sim, expected)


def test_simulation_generator_and_sigma_scaling():
    phi, theta, n = [0.5, -0.2], [0.3], 40
    sim_gen0 = ARMA(phi, theta, 0.5).simulation(
        ts_length=n, random_state=np.random.default_rng(7)
    )
    sim_gen1 = ARMA(phi, theta, 0.5).simulation(
        ts_length=n, random_state=np.random.default_rng(7)
    )
    assert_array_equal(sim_gen0, sim_gen1)

    sim_s1 = ARMA(phi, theta, 1.0).simulation(ts_length=n, random_state=42)
    sim_s2 = ARMA(phi, theta, 2.5).simulation(ts_length=n, random_state=42)
    assert_allclose(sim_s2, 2.5 * sim_s1)


def test_phi_and_theta_setters_update_polynomials():
    # Start with scalar AR(1), then update via setters to array ARMA(2, 3)
    lp = ARMA(0.5, 0.2, sigma=1.0)
    assert lp.phi == 0.5
    assert lp.theta == 0.2
    assert_array_equal(lp.ar_poly, np.array([1.0, -0.5]))
    assert_array_equal(lp.ma_poly, np.array([1.0, 0.2]))

    lp.phi = [0.4, -0.1]
    assert lp.phi == [0.4, -0.1]
    assert_array_equal(lp.ar_poly, np.array([1.0, -0.4, 0.1]))
    assert_array_equal(lp.ma_poly, np.array([1.0, 0.2, 0.0]))
    assert_allclose(
        lp.impulse_response(15), _ma_coefficients([0.4, -0.1], 0.2, 15)
    )

    lp.theta = [0.3, 0.2, 0.1]
    assert lp.theta == [0.3, 0.2, 0.1]
    assert_array_equal(lp.ar_poly, np.array([1.0, -0.4, 0.1, 0.0]))
    assert_array_equal(lp.ma_poly, np.array([1.0, 0.3, 0.2, 0.1]))
    assert_allclose(
        lp.impulse_response(15),
        _ma_coefficients([0.4, -0.1], [0.3, 0.2, 0.1], 15),
    )

    # Updating back to scalars shrinks polynomials accordingly
    lp.phi = -0.3
    lp.theta = 0.0
    assert_array_equal(lp.ar_poly, np.array([1.0, 0.3]))
    assert_array_equal(lp.ma_poly, np.array([1.0, 0.0]))


def test_spectral_density_closed_form():
    phi, theta, sigma = 0.6, 0.4, 1.5
    lp = ARMA(phi, theta, sigma)

    def exact_sd(w):
        num = 1.0 + theta**2 + 2.0 * theta * np.cos(w)
        den = 1.0 + phi**2 - 2.0 * phi * np.cos(w)
        return sigma**2 * num / den

    # Default two_pi=True, res=1200
    w_full, s_full = lp.spectral_density()
    assert w_full.shape == (1200,)
    assert s_full.shape == (1200,)
    assert_allclose(w_full[0], 0.0)
    assert w_full[-1] < 2.0 * np.pi
    assert_allclose(s_full.imag, 0.0, atol=1e-12)
    assert_allclose(s_full.real, exact_sd(w_full), rtol=1e-12)

    # Half circle two_pi=False with custom scalar res
    w_half, s_half = lp.spectral_density(two_pi=False, res=256)
    assert w_half.shape == (256,)
    assert_allclose(w_half[0], 0.0)
    assert w_half[-1] < np.pi
    assert_allclose(s_half.real, exact_sd(w_half), rtol=1e-12)

    # Custom frequency grid
    grid = np.array([0.0, np.pi / 4, np.pi / 2, np.pi])
    w_grid, s_grid = lp.spectral_density(res=grid)
    assert_allclose(w_grid, grid)
    assert_allclose(s_grid.real, exact_sd(grid), rtol=1e-12)

    # White noise has flat spectral density equal to sigma**2
    _, s_wn = ARMA(0.0, 0.0, sigma=2.5).spectral_density(res=64)
    assert_allclose(s_wn.real, 6.25, rtol=1e-12)


def test_autocovariance_closed_form_and_ma_representation():
    # AR(1): gamma(k) = sigma**2 / (1 - phi**2) * phi**k
    phi, sigma = 0.7, 1.2
    lags = np.arange(16)
    acov_ar1 = ARMA(phi, 0.0, sigma).autocovariance()
    expected_ar1 = (sigma**2 / (1.0 - phi**2)) * (phi**lags)
    assert acov_ar1.shape == (16,)
    assert_allclose(acov_ar1, expected_ar1, atol=1e-10)

    # MA(1): gamma(0) = sigma**2 * (1 + theta**2), gamma(1) = sigma**2 * theta
    theta, sigma = -0.5, 2.0
    acov_ma1 = ARMA(0.0, theta, sigma).autocovariance(num_autocov=6)
    expected_ma1 = np.array(
        [sigma**2 * (1.0 + theta**2), sigma**2 * theta, 0.0, 0.0, 0.0, 0.0]
    )
    assert_allclose(acov_ma1, expected_ma1, atol=1e-12)

    # ARMA(1, 1) closed-form autocovariance
    phi, theta, sigma = 0.5, 0.4, 1.5
    acov_11 = ARMA(phi, theta, sigma).autocovariance(num_autocov=10)
    g0 = sigma**2 * (1.0 + theta**2 + 2.0 * phi * theta) / (1.0 - phi**2)
    g1 = sigma**2 * (phi + theta) * (1.0 + phi * theta) / (1.0 - phi**2)
    expected_11 = np.empty(10)
    expected_11[0] = g0
    expected_11[1:] = g1 * phi ** np.arange(9)
    assert_allclose(acov_11, expected_11, atol=1e-10)

    # General ARMA(p, q): gamma(k) = sigma**2 * sum_j psi_j * psi_{j+k}
    phi, theta, sigma = [0.5, -0.2], [0.3, 0.1], 0.8
    num_acov = 8
    psi = _ma_coefficients(phi, theta, 400)
    expected_gen = np.array(
        [sigma**2 * np.dot(psi[:400 - k], psi[k:]) for k in range(num_acov)]
    )
    acov_gen = ARMA(phi, theta, sigma).autocovariance(num_autocov=num_acov)
    assert_allclose(acov_gen, expected_gen, atol=1e-10)


def test_string_and_latex_representations():
    lp_pos = ARMA([0.5, -0.2], [0.3, -0.1], sigma=1.5)
    assert str(lp_pos) == "An ARMA(2, 2) process"
    assert repr(lp_pos) == "ARMA(phi=[0.5, -0.2], theta=[0.3, -0.1], sigma=1.5)"
    assert lp_pos._repr_latex_() == (
        r"$X_t = 0.5 X_{t-1}-0.2 X_{t-2} + \epsilon_t"
        r"+0.3 \epsilon_{t-1}-0.1 \epsilon_{t-2}$"
    )

    # Leading negative phi keeps minus sign; near-zero coefficients are omitted
    lp_neg = ARMA([-0.5, 0.0, 0.25], [0.0, 0.4])
    assert str(lp_neg) == "An ARMA(3, 2) process"
    assert lp_neg._repr_latex_() == (
        r"$X_t = -0.5 X_{t-1}+0.25 X_{t-3} + \epsilon_t+0.4 \epsilon_{t-2}$"
    )
