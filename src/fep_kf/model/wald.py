"""Shifted Wald (inverse-Gaussian) reaction-time distribution for NumPyro."""

from __future__ import annotations

import jax.numpy as jnp
import jax.random as random
from jax.scipy.stats import norm
from numpyro.distributions import Distribution, constraints


class ShiftedWald(Distribution):
    """Wald / inverse-Gaussian distribution plus an additive non-decision time.

    ``RT = shift + DT`` with ``DT ~ InverseGaussian(mean=mu, shape=lam)``.

    Parameters
    ----------
    mu
        Mean of the decision-time component.
    lam
        Shape parameter (lambda).
    shift
        Non-decision time (positive), broadcastable to ``mu``.
    """

    support = constraints.positive
    reparametrized_params = ["mu", "lam", "shift"]

    def __init__(self, mu, lam, shift, validate_args=None):
        self.mu, self.lam, self.shift = mu, lam, shift
        batch_shape = jnp.broadcast_shapes(jnp.shape(mu), jnp.shape(lam), jnp.shape(shift))
        super().__init__(batch_shape=batch_shape, validate_args=validate_args)

    def sample(self, key, sample_shape=()):
        """Michael, Schucany & Haas (1976) transformation method."""
        mu, lam = self.mu, self.lam
        key_v, key_u = random.split(key)
        shape = sample_shape + jnp.shape(mu)
        y = random.normal(key_v, shape) ** 2

        mu2 = mu**2
        x = mu + (mu2 * y) / (2.0 * lam) - (mu / (2.0 * lam)) * jnp.sqrt(4.0 * mu * lam * y + mu2 * y**2)
        u = random.uniform(key_u, shape)
        decision_time = jnp.where(u <= mu / (mu + x), x, mu2 / x)
        return self.shift + decision_time

    def log_prob(self, value):
        """Log density; ``-inf`` where ``value <= shift``."""
        mu, lam = self.mu, self.lam
        t = value - self.shift
        return jnp.where(
            t <= 0.0,
            -jnp.inf,
            0.5 * (jnp.log(lam) - jnp.log(2.0 * jnp.pi) - 3.0 * jnp.log(t)) - (lam * (t - mu) ** 2) / (2.0 * mu**2 * t),
        )

    def cdf(self, value):
        """Closed-form CDF (for truncated likelihoods)."""
        mu, lam = self.mu, self.lam
        t = value - self.shift
        z = jnp.sqrt(lam / t)
        a = z * (t / mu - 1.0)
        b = -z * (t / mu + 1.0)
        return jnp.where(t <= 0.0, 0.0, norm.cdf(a) + jnp.exp(2.0 * lam / mu) * norm.cdf(b))
