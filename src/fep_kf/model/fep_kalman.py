"""FEP-Kalman learning, choice and reaction-time model for one task (all subjects at once).

Equations (notation of the paper's Supplementary Eqs. S1-S5), applied in this order on each trial::

    start             m_i = phi / 2,   s_i = sigma_w = 0.04 phi
    S1 choice         P(c = i) = softmax_i(beta_v m_i + beta_e e_i),   e_i = log(1 + s_i^2 / sigma_w^2)
    S2 volatility     delta = phi o - m_c,   sigma_w^2 <- (1 - eta) sigma_w^2 + eta delta^2
    S3 chosen option  K = s_c^2 / (s_c^2 + sigma_w^2),   m_c <- m_c + K delta,   s_c^2 <- (1 - K) s_c^2
    S4 unchosen j     w = 1 - exp(-d_v sigma_w^2)   (= sigmoid(softplus^-1(d_v sigma_w^2)))
                      m_j <- (1 - w) m_j + w phi / 2,   s_j^2 <- (1 - w) s_j^2 + d_sigma sigma_w^2
    S5 reaction time  RT = tau RT_min + D,   D ~ Wald(mean = gamma_mu exp(sum_i p_i m_i),
                                                      shape = gamma_lambda (1 + gamma_e sum_i p_i e_i))

K and w use the volatility already updated in S2. p_i are the choice probabilities of S1 and RT_min
is the participant's fastest valid RT. In the code, m = ``values``, s = ``unc`` (an SD),
sigma_w = ``vol`` (an SD), w = ``decay``.

Implementation details:

1. On missed trials no belief changes (values, uncertainties and volatility are carried over).
2. Rewards are divided by the largest outcome in the data, one scale for every participant (see
   ``fep_kf.data.to_arrays``).
3. The non-decision time is bounded by each participant's fastest *valid* RT.
4. All participants of both groups are in one hierarchical fit (``model.hierarchical``).
"""

from __future__ import annotations

from typing import Mapping

import jax
import jax.numpy as jnp
import jax.random as random
import numpyro.distributions as dist

from ..data import TaskData
from .wald import ShiftedWald

INITIAL_VALUE = 0.5  # x phi
INITIAL_SD = 0.04  # x phi, for option uncertainty and volatility


def run_task(params: Mapping[str, jnp.ndarray], data: TaskData, key=None) -> dict[str, jnp.ndarray]:
    """Run the model over all trials of one task.

    Parameters
    ----------
    params
        Transformed subject-level parameters, each of shape ``(S,)``.
    data
        Task data (see :mod:`fep_kf.data`).
    key
        ``None`` to evaluate the observed choices and RTs (fitting); a PRNG key to simulate them.

    Returns
    -------
    dict
        Trial-wise outputs of shape ``(S, T, ...)``: log-likelihoods (``logp_choice``,
        ``logp_rt``), the choice and RT used, and latent quantities (``prediction_error``,
        ``kalman_gain``, ``volatility`` (after the update), ``epistemic_chosen``, ``p_choice``,
        ``values`` and ``uncertainty`` of every option, ``value_chosen``, ``unc_chosen``; the
        last four at choice, before the update). All in model units (outcome x phi).
    """
    p = params
    reinf, valid = data["reinforcements"], data["is_valid"]
    n_subj, n_trials, n_opt = reinf.shape
    s_idx = jnp.arange(n_subj)
    generate = key is not None
    keys = random.split(key, (n_trials, 2)) if generate else None
    shift = p["non_decision_time"] * (data["min_valid_rt"] - 1e-4)

    phi = p["reward_scaling"]
    init = (
        phi[:, None] * INITIAL_VALUE * jnp.ones((n_subj, n_opt)),  # values
        phi[:, None] * INITIAL_SD * jnp.ones((n_subj, n_opt)),  # option uncertainty (sd)
        phi * INITIAL_SD,  # volatility sigma_w
    )

    def step(carry, t):
        values, unc, vol = carry
        v = valid[:, t]

        # Choice
        epistemic = jnp.log(1 + unc**2 / vol[:, None] ** 2)
        logits = p["value_sensitivity"][:, None] * values + p["epistemic_sensitivity"][:, None] * epistemic
        choice = dist.Categorical(logits=logits).sample(keys[t, 0]) if generate else data["choices"][:, t]
        # jnp.where rather than v * logp: an invalid trial can have logp = -inf (e.g. an
        # anticipatory RT below the shift), and 0 * -inf = NaN would poison the likelihood.
        logp_choice = jnp.where(v == 1, dist.Categorical(logits=logits).log_prob(choice), 0.0)

        # Reaction time
        probs = jax.nn.softmax(logits)
        rt_mean = p["response_caution"] * jnp.exp(jnp.sum(probs * values, axis=1))
        rt_shape = p["epistemic_precision"] * (1 + jnp.sum(probs * p["epistemic_drift"][:, None] * epistemic, axis=1))
        wald = ShiftedWald(rt_mean, rt_shape, shift)
        rt = wald.sample(keys[t, 1]) if generate else data["reaction_times"][:, t]
        logp_rt = jnp.where(v == 1, wald.log_prob(rt), 0.0)

        # Learning: chosen option
        reward = phi * reinf[s_idx, t, choice]
        pe = reward - values[s_idx, choice]
        vol_new = jnp.sqrt((1 - p["belief_flexibility"]) * vol**2 + p["belief_flexibility"] * pe**2)
        vol = v * vol_new + (1 - v) * vol  # no volatility update on missed trials
        unc_c = unc[s_idx, choice]
        gain = unc_c**2 / (unc_c**2 + vol**2 + 1e-6)
        values = values.at[s_idx, choice].set(values[s_idx, choice] + v * gain * pe)
        unc = unc.at[s_idx, choice].set(v * jnp.sqrt((1 - gain) * unc_c**2) + (1 - v) * unc_c)

        # Learning: unchosen options (valid trials only). Weight w of Eq. S4:
        # sigmoid(softplus^-1(x)) = sigmoid(log(exp(x) - 1)) == 1 - exp(-x).
        decay = jax.nn.sigmoid(jnp.log(jnp.exp(p["value_decay"] * vol**2 + 1e-6) - 1))
        m = v[:, None] * (jnp.arange(n_opt)[None, :] != choice[:, None])
        values = m * ((1 - decay[:, None]) * values + decay[:, None] * phi[:, None] * INITIAL_VALUE) + (1 - m) * values
        unc = (
            m * jnp.sqrt((1 - decay[:, None]) * unc**2 + p["uncertainty_growth"][:, None] * vol[:, None] ** 2)
            + (1 - m) * unc
        )

        out = {
            "logp_choice": logp_choice,
            "logp_rt": logp_rt,
            "choice": choice,
            "rt": rt,
            "prediction_error": pe,
            "kalman_gain": gain,
            "volatility": vol,
            "epistemic_chosen": epistemic[s_idx, choice],
            "p_choice": probs,
            "values": carry[0],  # all options, at choice (before the update)
            "uncertainty": carry[1],  # all options (sd), at choice (before the update)
            "value_chosen": reward - pe,
            "unc_chosen": unc_c,
        }
        return (values, unc, vol), out

    _, out = jax.lax.scan(step, init, jnp.arange(n_trials))
    return {k: jnp.moveaxis(x, 0, 1) for k, x in out.items()}  # (T, S, ...) -> (S, T, ...)
