import jax
import numpy as np
import pytest

from fep_kf.model.wald import ShiftedWald


def trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))


@pytest.mark.parametrize(("mu", "lam", "shift"), [(0.5, 2.0, 0.2), (1.0, 5.0, 0.0), (0.3, 0.8, 0.1)])
def test_density_integrates_to_one(mu, lam, shift):
    x = np.linspace(shift + 1e-4, shift + 30.0, 400_000)
    p = np.exp(np.asarray(ShiftedWald(mu, lam, shift).log_prob(x)))
    assert trapezoid(p, x) == pytest.approx(1.0, abs=2e-3)


def test_log_prob_is_minus_inf_below_shift():
    d = ShiftedWald(0.5, 2.0, 0.3)
    logp = np.asarray(d.log_prob(np.array([0.2, 0.3])))  # arrays, as in the model
    assert np.all(np.isneginf(logp))


def test_cdf_matches_density():
    d = ShiftedWald(0.6, 3.0, 0.2)
    x = np.linspace(0.2001, 1.5, 200_000)
    numeric = trapezoid(np.exp(np.asarray(d.log_prob(x))), x)
    assert float(d.cdf(1.5)) == pytest.approx(numeric, abs=1e-3)


def test_sample_moments():
    mu, lam, shift = 0.5, 2.0, 0.25
    x = ShiftedWald(mu, lam, shift).sample(jax.random.PRNGKey(0), (200_000,))
    assert float(x.min()) > shift
    assert float(x.mean()) == pytest.approx(shift + mu, rel=0.01)
    assert float(x.var()) == pytest.approx(mu**3 / lam, rel=0.03)
