import jax
import numpy as np
from numpyro import handlers
from numpyro.infer.util import log_density

from fep_kf.model.fep_kalman import run_task
from fep_kf.model.hierarchical import contrasts, is_group_site, joint_model
from fep_kf.model.parameters import PARAMS


def test_run_task_fit_mode(task_data, params):
    out = run_task(params, task_data)
    S, T, A = task_data["reinforcements"].shape
    assert out["logp_choice"].shape == (S, T)
    assert out["p_choice"].shape == (S, T, A)
    assert np.all(np.isfinite(out["logp_choice"]))
    assert np.all(np.isfinite(out["logp_rt"]))
    # invalid trials contribute nothing
    invalid = np.asarray(task_data["is_valid"]) == 0
    assert np.all(np.asarray(out["logp_choice"])[invalid] == 0)
    # observed choices are passed through
    np.testing.assert_array_equal(out["choice"], task_data["choices"])
    # learning-rate bounds
    gain = np.asarray(out["kalman_gain"])
    assert np.all((gain >= 0) & (gain <= 1))
    np.testing.assert_allclose(np.asarray(out["p_choice"]).sum(-1), 1.0, rtol=1e-5)


def test_value_identity(task_data, params):
    """value_chosen + prediction_error equals the scaled reward of the chosen option."""
    out = run_task(params, task_data)
    phi = np.asarray(params["reward_scaling"])[:, None]
    reinf = np.asarray(task_data["reinforcements"])
    chosen = np.take_along_axis(reinf, np.asarray(task_data["choices"])[..., None], axis=-1)[..., 0]
    np.testing.assert_allclose(np.asarray(out["value_chosen"] + out["prediction_error"]), phi * chosen, rtol=1e-5)


def test_run_task_simulate_mode(task_data, params):
    out = run_task(params, task_data, jax.random.PRNGKey(1))
    choices = np.asarray(out["choice"])
    assert choices.min() >= 0
    assert choices.max() < task_data["reinforcements"].shape[2]
    shift = np.asarray(params["non_decision_time"] * (task_data["min_valid_rt"] - 1e-4))
    assert np.all(np.asarray(out["rt"]) > shift[:, None])


def test_joint_model_sites_and_density(task_data):
    data = {"bandit": task_data, "binary": task_data}
    with handlers.seed(rng_seed=0):
        tr = handlers.trace(joint_model).get_trace(data=data, task_terms=("epistemic_precision",))
    samples = [k for k, v in tr.items() if v["type"] == "sample" and not v.get("is_observed")]
    assert "epistemic_precision_b_task" in samples
    assert "epistemic_sensitivity_b_task" not in samples
    for name in PARAMS:
        assert f"{name}_z_bandit" in samples and f"{name}_z_binary" in samples
    values = {k: tr[k]["value"] for k in samples}
    logp, _ = log_density(joint_model, (data,), {"task_terms": ("epistemic_precision",)}, values)
    assert np.isfinite(float(logp))


def test_single_task_has_no_task_term(task_data):
    with handlers.seed(rng_seed=0):
        tr = handlers.trace(joint_model).get_trace(data={"binary": task_data}, task_terms=("epistemic_precision",))
    assert "epistemic_precision_b_task" not in tr


def test_short_mcmc_runs(task_data):
    from numpyro.infer import MCMC, NUTS

    mcmc = MCMC(NUTS(joint_model), num_warmup=5, num_samples=5, num_chains=1, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(0), data={"bandit": task_data})
    samples = mcmc.get_samples()
    assert samples["epistemic_sensitivity_mu"].shape == (5,)


def test_is_group_site():
    assert is_group_site("epistemic_sensitivity_mu")
    assert is_group_site("epistemic_precision_b_task")
    assert not is_group_site("epistemic_sensitivity_z_bandit")
    assert not is_group_site("epistemic_sensitivity_binary")


def test_contrasts_signs():
    import xarray as xr

    n = 50
    post = xr.Dataset(
        {f"{name}_{kind}": (("chain", "draw"), np.zeros((1, n))) for name in PARAMS for kind in ("mu", "b_patients")}
    )
    post["uncertainty_growth_b_patients"] = (("chain", "draw"), -np.ones((1, n)))
    c = contrasts(post)
    assert np.all(c["d_sigma"] == -1)
    np.testing.assert_allclose(c["value_weight_logratio"], 0.0)
