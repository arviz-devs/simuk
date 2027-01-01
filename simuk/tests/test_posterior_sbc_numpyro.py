from collections import ChainMap
from importlib.metadata import version

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pytest
from arviz_base import from_numpyro
from numpyro.infer import MCMC, NUTS

import simuk
from simuk.tests.conftest import (
    custom_simulator,
    custom_transform,
    keep_only_replicated_data_augment,
    obs_data,
)


def test_posterior_sbc_with_update_data(simple_model_numpyro_trace, numpyro_nuts_kernel):
    with pytest.raises(NotImplementedError):
        simuk.SBC(
            numpyro_nuts_kernel,
            method="posterior",
            trace=simple_model_numpyro_trace,
            num_simulations=2,
            data_dir={"y": obs_data},
            update_data=lambda x: x,
        )


def test_posterior_sbc_with_augment_observed(simple_model_numpyro_trace, numpyro_nuts_kernel):
    """Posterior SBC with a custom augment_observed callback."""
    sbc = simuk.SBC(
        numpyro_nuts_kernel,
        method="posterior",
        trace=simple_model_numpyro_trace,
        num_simulations=2,
        data_dir={"y": obs_data},
        augment_observed=keep_only_replicated_data_augment,
    )
    sbc.run_simulations()
    assert "posterior_sbc" in sbc.simulations
    assert sbc._simulations_complete == 2


def test_posterior_sbc_with_custom_simulator(simple_model_numpyro_trace, numpyro_nuts_kernel):
    """Posterior SBC using a custom simulator function."""
    sbc = simuk.SBC(
        numpyro_nuts_kernel,
        method="posterior",
        trace=simple_model_numpyro_trace,
        num_simulations=2,
        data_dir={"y": obs_data},
        simulator=custom_simulator,
    )
    sbc.run_simulations()
    assert "posterior_sbc" in sbc.simulations
    assert sbc._simulations_complete == 2


def test_posterior_sbc_numpyro(simple_model_numpyro_trace, numpyro_nuts_kernel):
    sbc = simuk.SBC(
        numpyro_nuts_kernel,
        method="posterior",
        trace=simple_model_numpyro_trace,
        data_dir={"y": obs_data},
        num_simulations=2,
    )
    sbc.run_simulations()
    assert sbc.engine == "numpyro"
    assert "posterior_sbc" in sbc.simulations
    assert sbc.simulations.attrs["inference_library"] == "numpyro"
    assert sbc.simulations.attrs["modeling_interface_version"] == version("simuk")

    posterior_sbc = sbc.simulations["posterior_sbc"]
    assert posterior_sbc.creation_library == "ArviZ"
    assert posterior_sbc.dims == ChainMap({"chain": 1, "draw": 2})


@pytest.mark.parametrize("shape", [(), (2, 3)])
def test_posterior_sbc_augments_observations_with_covariates_and_factor(shape):
    def model(x, y=None):
        beta = numpyro.sample("beta", dist.Normal(0, 1))
        numpyro.factor("penalty", -0.5 * beta**2)
        numpyro.sample("y", dist.Normal(beta * x, 1).to_event(x.ndim), obs=y)
        numpyro.deterministic("observation_count", 0 if y is None else y.size)

    x = jnp.ones(shape)
    kernel = NUTS(model)
    sample_kwargs = {"num_warmup": 10, "num_samples": 5, "progress_bar": False}
    fit = MCMC(kernel, **sample_kwargs)
    fit.run(jax.random.PRNGKey(42), x=x, y=x)
    sbc = simuk.SBC(
        kernel,
        method="posterior",
        trace=from_numpyro(fit),
        data_dir={"x": x},
        seed=42,
        num_simulations=1,
        sample_kwargs=sample_kwargs,
        progress_bar=False,
    )

    sbc.run_simulations()

    assert sbc._simulations_complete == 1
    posterior = sbc.posteriors.isel(simulation=0)
    np.testing.assert_array_equal(posterior["observation_count"].values, 2 * x.size)


def test_prior_sbc_preserves_observation_shape_with_factor():
    def model(y=None):
        numpyro.factor("penalty", jnp.array(-1.0))
        with numpyro.plate("obs", 4 if y is None else y.shape[0]):
            theta = numpyro.sample("theta", dist.Normal(0, 1))
            numpyro.sample("y", dist.Normal(theta, 1), obs=y)

    sbc = simuk.SBC(
        NUTS(model),
        data_dir={"y": jnp.ones(4)},
        seed=42,
        num_simulations=1,
        sample_kwargs={"num_warmup": 10, "num_samples": 5},
        progress_bar=False,
    )

    sbc.run_simulations()

    assert sbc._simulations_complete == 1
    assert sbc.posteriors.isel(simulation=0)["theta"].sizes["obs"] == 4


def test_prior_sbc_ignores_posterior_arguments(numpyro_nuts_kernel, caplog):
    sbc = simuk.SBC(
        numpyro_nuts_kernel,
        data_dir={"y": obs_data},
        trace=object(),
        augment_observed=object(),
        update_data=object(),
        seed=42,
        num_simulations=1,
        sample_kwargs={"num_warmup": 10, "num_samples": 5},
        progress_bar=False,
    )

    sbc.run_simulations()

    assert sbc._simulations_complete == 1
    for argument in ("trace", "augment_observed", "update_data"):
        assert f"`{argument}` is only" in caplog.text


def test_posterior_sbc_with_transform(simple_model_numpyro_trace, numpyro_nuts_kernel):
    """Posterior SBC with a transform(name, value) function."""
    sbc_with_transforms = simuk.SBC(
        numpyro_nuts_kernel,
        method="posterior",
        seed=1234,
        trace=simple_model_numpyro_trace,
        num_simulations=2,
        data_dir={"y": obs_data},
        transform=custom_transform,
    )
    sbc_with_transforms.run_simulations()
    sbc_without_transforms = simuk.SBC(
        numpyro_nuts_kernel,
        method="posterior",
        seed=1234,
        trace=simple_model_numpyro_trace,
        num_simulations=2,
        data_dir={"y": obs_data},
    )
    sbc_without_transforms.run_simulations()

    np.testing.assert_allclose(
        sbc_with_transforms.simulations["posterior_sbc"]["mu"],
        sbc_without_transforms.simulations["posterior_sbc"]["mu"],
    )
    assert sbc_without_transforms._simulations_complete == 2
    assert sbc_with_transforms._simulations_complete == 2


def test_posterior_sbc_no_trace(numpyro_nuts_kernel):
    """method='posterior' without trace should raise ValueError."""
    with pytest.raises(ValueError, match="posterior samples from the"):
        simuk.SBC(
            numpyro_nuts_kernel,
            method="posterior",
        )


@pytest.mark.parametrize("missing_group", ["posterior", "observed_data"])
def test_posterior_sbc_trace_missing_group(
    missing_group, simple_model_numpyro_trace, numpyro_nuts_kernel
):
    """trace without 'posterior' group should raise ValueError."""
    trace_missing = simple_model_numpyro_trace.copy()
    del trace_missing[missing_group]
    with pytest.raises(ValueError, match=missing_group):
        simuk.SBC(
            numpyro_nuts_kernel,
            method="posterior",
            trace=trace_missing,
        )


def test_posterior_sbc_too_many_simulations(simple_model_numpyro_trace, numpyro_nuts_kernel):
    """num_simulations > draws should raise ValueError."""
    assert simple_model_numpyro_trace["posterior"].dims == ChainMap({"chain": 1, "draw": 30})
    with pytest.raises(ValueError, match="more draws per"):
        simuk.SBC(
            numpyro_nuts_kernel,
            method="posterior",
            trace=simple_model_numpyro_trace,
            num_simulations=100,
        )
