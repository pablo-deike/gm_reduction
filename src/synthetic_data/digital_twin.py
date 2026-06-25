"""Minimal digital-twin update — a single recursive-estimator step.

A digital twin runs a recursive belief update; when the latent regime is uncertain the
belief is multimodal and the number of mixture components *grows* each step (one branch
per regime hypothesis), which is exactly why reduction is needed. This module implements
**one** such step (a Gaussian-sum-filter update with ``H = I``): branch the prior by
regime, Kalman-predict + measurement-update each branch, and likelihood-reweight. The
grown posterior mixture is the data point. It is deliberately *not* a stateful loop — no
full simulation engine.
"""

import math

import torch

from gmtorch._gaussian_mixture import GaussianMixture

from src.synthetic_data.sample import SyntheticMixture


def simulate_twin_step(
    prior_gm: GaussianMixture,
    regimes: list[dict],
    obs_var: float,
    true_regime: str,
    seed: int = 0,
    reducer=None,
) -> SyntheticMixture:
    """Run one Gaussian-sum-filter update and return the grown posterior as a sample.

    Parameters
    ----------
    prior_gm
        The belief at the previous step (the prior mixture).
    regimes
        Discrete latent-regime hypotheses, each ``{"name", "drift", "process_var"}``.
        Every prior component branches once per regime, so the posterior has
        ``prior_gm.n_components * len(regimes)`` components.
    obs_var
        Scalar measurement-noise variance (isotropic, ``H = I``).
    true_regime
        Name of the regime that actually generates the ground-truth state/measurement.
    reducer
        Optional injected reduction hook applied *after* the pre-reduction snapshot is
        taken; the seam for the repo's reducer. ``None`` (default) means no reduction.
    """
    dim = prior_gm.dim
    eye = torch.eye(dim)
    n_regimes = len(regimes)
    regime_prior = 1.0 / n_regimes

    with torch.no_grad():
        prior_w = prior_gm.weights.detach()
        prior_m = prior_gm.means.detach()
        prior_c = prior_gm.covariances.detach()

        # --- Ground truth: advance the true state under the true regime, then observe. ---
        regime_by_name = {r["name"]: r for r in regimes}
        true = regime_by_name[true_regime]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            x0 = prior_gm.expectation().detach()
            x_true = (
                x0 + true["drift"] + math.sqrt(true["process_var"]) * torch.randn(dim)
            )
            measurement = x_true + math.sqrt(obs_var) * torch.randn(dim)

        # --- Branch, predict, update, reweight. ---
        means, covs, log_weights = [], [], []
        for i in range(prior_gm.n_components):
            for regime in regimes:
                mean_pred = prior_m[i] + regime["drift"]
                cov_pred = prior_c[i] + regime["process_var"] * eye
                innovation_cov = cov_pred + obs_var * eye
                gain = cov_pred @ torch.linalg.inv(innovation_cov)
                mean_upd = mean_pred + gain @ (measurement - mean_pred)
                cov_upd = (eye - gain) @ cov_pred
                cov_upd = 0.5 * (cov_upd + cov_upd.transpose(-1, -2))
                log_likelihood = torch.distributions.MultivariateNormal(
                    mean_pred, innovation_cov
                ).log_prob(measurement)
                means.append(mean_upd)
                covs.append(cov_upd)
                log_weights.append(
                    math.log(prior_w[i].item() * regime_prior) + log_likelihood
                )

        weights = torch.softmax(torch.stack(log_weights), dim=0)
        weights = weights / weights.sum()

    grown = GaussianMixture(
        n_components=n_regimes * prior_gm.n_components,
        dim=dim,
        weights=weights,
        means=torch.stack(means),
        covariances=torch.stack(covs),
    )
    metadata = {
        "kind": "twin",
        "timestep": 1,
        "ground_truth_state": x_true.tolist(),
        "true_regime": true_regime,
        "measurement": measurement.tolist(),
        "n_regimes": n_regimes,
        "prior_order": prior_gm.n_components,
        "seed": seed,
    }
    sample = SyntheticMixture.from_gm(grown, metadata)
    if reducer is not None:
        reducer(grown)  # out of scope here: bound growth for a subsequent step
    return sample
