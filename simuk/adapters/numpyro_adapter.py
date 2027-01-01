import inspect
import logging
from typing import NamedTuple

import jax
import numpy as np
import xarray as xr
from arviz_base import dict_to_dataset, extract, from_numpyro
from numpyro.handlers import seed, trace
from numpyro.infer import MCMC, Predictive

from simuk.adapters.backend_adapter import BackendAdapter, get_simulator_data

log = logging.getLogger(__name__)


def _infer_dims_from_trace(tr):
    """Derive {var_name: [dim_names, ...]} from a numpyro site trace.

    Mirrors what ``arviz_base.io_numpyro.infer_dims`` computes from numpyro
    plates, but works off a trace we already have instead of re-tracing the
    model through ``numpyro.infer.initialization.init_to_sample`` -- an
    attribute-chained lookup that is not reliably populated across
    numpyro/arviz_base version combinations (see AttributeError: module
    'numpyro.infer' has no attribute 'initialization').
    """
    dims = {}
    for name, site in tr.items():
        if site["type"] not in ("sample", "deterministic"):
            continue
        batch_dims = [
            frame.name for frame in sorted(site["cond_indep_stack"], key=lambda frame: frame.dim)
        ]
        event_dims = list(site.get("infer", {}).get("event_dims", []))
        if batch_dims or event_dims:
            dims[name] = batch_dims + event_dims
    return dims


class NumpyroAdapter(BackendAdapter):
    def __init__(
        self,
        data_dir,
        numpyro_model,
        model,
        simulator,
        single_seed,
        augment_observed,
        update_data,
        trace=None,
    ):
        self.data_dir = data_dir
        self.numpyro_model = numpyro_model
        self.model = model
        self.simulator = simulator
        self.augment_observed = augment_observed
        self.model_params = set(inspect.signature(self.model).parameters)
        if trace is not None:
            self.posterior = extract(trace, group="posterior", keep_dataset=True)
            self.observed_data = trace["observed_data"]
            self.data_dir = {
                **{
                    name: data.values
                    for name, data in self.observed_data.data_vars.items()
                    if name in self.model_params
                },
                **data_dir,
            }
        self._extract_model_info(single_seed)

        if update_data is not None:
            raise NotImplementedError("update_data hasn't been implemented for numpyro yet")

    def compute_single_rank(self, transform, name, posterior, simulation_idx, ref_params):
        transformed_posterior = np.array(
            [
                transform(name, posterior[name].isel(sample=i).values)
                for i in range(posterior[name].sizes["sample"])
            ]
        )
        return (
            transformed_posterior
            < transform(name, ref_params[name].isel(sample=simulation_idx).values)
        ).sum(axis=0)

    def get_posterior_predictive_samples(self, num_simulations, seeds, progress_bar):
        num_draws = self.posterior.sizes["sample"]
        draw_indices = np.linspace(0, num_draws - 1, num_simulations, dtype=int)
        posterior = self.posterior.isel(sample=draw_indices)

        if self.simulator is None:
            predictive = Predictive(
                self.numpyro_model.model, posterior_samples=to_numpyro_trace(posterior)
            )

            samples = predictive(
                jax.random.PRNGKey(seeds[0]), **self._model_inputs(self.observed_model_vars)
            )
            posterior_predictive = {
                k: v for k, v in samples.items() if k in self.observed_model_vars
            }

            posterior_predictive = dict_to_dataset(posterior_predictive, sample_dims=["sample"])
            return posterior, posterior_predictive
        else:
            posterior_predictive = get_simulator_data(self.simulator, posterior, seeds)
            return posterior, posterior_predictive

    def get_prior_predictive_samples(self, num_samples, seeds):
        """Generate samples to use for the simulations using numpyro."""
        predictive = Predictive(self.model, num_samples=num_samples)
        samples = predictive(
            jax.random.PRNGKey(seeds[0]), **self._model_inputs(self.observed_model_vars)
        )

        prior = {k: v for k, v in samples.items() if k not in self.observed_vars}

        if self.simulator:
            results = []
            for i, vals in enumerate(zip(*prior.values())):
                params = dict(zip(prior.keys(), vals))
                params["seed"] = seeds[i]
                results.append(self.simulator(**params))
            prior_pred = {
                key: np.asarray([result[key] for result in results]) for key in results[0]
            }
            prior_pred = dict_to_dataset(prior_pred, sample_dims=["sample"])
        else:
            prior_pred = {k: v for k, v in samples.items() if k in self.observed_model_vars}
            prior_pred = dict_to_dataset(prior_pred, sample_dims=["sample"], dims=self.dims)

        prior = dict_to_dataset(prior, sample_dims=["sample"], dims=self.dims)

        return prior, prior_pred

    def _model_inputs(self, observed_vars):
        return {
            name: value
            for name, value in self.data_dir.items()
            if name in self.model_params and name not in observed_vars
        }

    def _extract_model_info(self, single_seed):
        with trace() as tr:
            with seed(rng_seed=int(single_seed)):
                self.numpyro_model.model(**self.data_dir)
        self.dims = _infer_dims_from_trace(tr)
        self.var_names = [
            name
            for name, site in tr.items()
            if site["type"] == "sample" and not site.get("is_observed", True)
        ]

        self.observed_vars = [
            name
            for name, site in tr.items()
            if site["type"] == "sample" and site.get("is_observed", True)
        ]

        # Observed model variables are those that are marked as observed
        # and are also model function parameters in order to be able to condition on them.
        # For instance, this is used to filter out factor variables that are marked as observed
        # but cannot be conditioned on.
        self.observed_model_vars = [
            name for name in self.observed_vars if name in self.model_params
        ]

    def simulation_params_from_simulator(self, ref_params, predictive):
        observed_vars = list(predictive.keys())
        observed_model_vars = [name for name in observed_vars if name in self.model_params]
        if not observed_model_vars:
            raise ValueError("No observed variables to condition on")

        return NumpyroSimulationParams(
            observed_vars=observed_vars,
            observed_model_vars=observed_model_vars,
            var_names=list(
                filter(
                    lambda var_name: var_name not in observed_vars,
                    list(ref_params.keys()),
                )
            ),
            ref_params=ref_params,
        )

    def simulation_params_no_simulator(self, ref_params, predictive):
        return NumpyroSimulationParams(
            observed_vars=self.observed_model_vars,
            observed_model_vars=self.observed_model_vars,
            var_names=self.var_names,
            ref_params=ref_params,
        )

    def get_posterior_samples(
        self, simulation_parameters, replicated_data, sample_kwargs, seed, method, simulation_idx
    ):
        """Generate posterior samples using numpyro conditioned to a predictive sample.

        Predictive sample can be either prior predictive or posterior predictive.
        """
        mcmc = MCMC(self.numpyro_model, **sample_kwargs)
        rng_seed = jax.random.PRNGKey(seed)

        vars_to_observations = replicated_data
        if method == "posterior":
            observed_data = self.observed_data
            replicated_data = {
                name: np.expand_dims(data, axis=0) for name, data in replicated_data.items()
            }

            if self.augment_observed is not None:
                vars_to_observations = self.augment_observed(
                    self.model, observed_data, replicated_data, simulation_idx
                )
            else:
                vars_to_observations = {}
                for name in simulation_parameters.observed_model_vars:
                    original = observed_data[name].values
                    replicate = replicated_data[name]
                    # Preserve an existing batch of observations. If the original and the
                    # new observation have the same rank, add the replication axis to both.
                    if original.ndim == replicate.ndim - 1:
                        original = np.expand_dims(original, axis=0)
                    vars_to_observations[name] = np.concatenate([original, replicate])

        free_vars_data = self._model_inputs(simulation_parameters.observed_model_vars)
        observed_args = {
            k: v
            for k, v in vars_to_observations.items()
            if k in simulation_parameters.observed_model_vars
        }
        mcmc.run(rng_seed, **free_vars_data, **observed_args)

        extracted = extract(
            from_numpyro(mcmc, dims=self.dims, pred_dims=self.dims),
            group="posterior",
            keep_dataset=True,
        )
        return extracted

    def subsample(self, ref_params, predictive, seed, size):
        log.info("Slicing isn't implemented for numpyro, skipping it.")
        return ref_params, predictive

    def replicate(self, predictive, idx, simulation_params):
        return {
            var_name: predictive[var_name].isel(sample=idx).values
            for var_name in simulation_params.observed_vars
        }

    def stop_if_cant_run_without_simulator(self):
        if not self.observed_model_vars:
            raise ValueError(
                "There are no observed variables we can condition on, and NumPyro "
                "will not generate prior predictive samples. Either change the model "
                "or specify a simulator with the `simulator` argument."
            )
        missing = [name for name in self.observed_model_vars if name not in self.data_dir]
        if missing:
            raise ValueError(
                "The following model parameters are missing from data_dir: "
                + ", ".join(sorted(missing))
            )


class NumpyroSimulationParams(NamedTuple):
    observed_vars: list[str]
    observed_model_vars: list[str]
    var_names: list[str]
    ref_params: xr.Dataset


def to_numpyro_trace(posterior):
    reconstructed_trace = {
        var: posterior[var].transpose("sample", ...).values for var in posterior.data_vars
    }
    return reconstructed_trace
