"""Minimal digital-twin update — a single recursive-estimator step.

A digital twin runs a recursive belief update; when the latent regime is uncertain the
belief is multimodal and the number of mixture components *grows* each step (one branch
per regime hypothesis), which is exactly why reduction is needed. This module implements
**one** such step (a Gaussian-sum-filter update with ``H = I``): branch the prior by
regime and Kalman-predict each branch (the time update), then fuse with the measurement.
The measurement update is exactly a Bayesian fusion ``posterior ∝ prior × likelihood``,
so it is delegated to :func:`gmtorch.fusion.bayesian_fusion_gmm` — fusing the predicted
mixture with a single-component "measurement" GM ``N(y, R)`` reproduces the per-component
Kalman update and likelihood reweighting. The grown posterior mixture is the data point.
It is deliberately *not* a stateful loop — no full simulation engine.
"""

import math

import torch

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.fusion import bayesian_fusion_gmm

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

        # --- Time update: branch by regime and Kalman-predict each branch. ---
        # Weights carry the prior component weight times the (uniform) regime prior.
        means, covs, weights = [], [], []
        for i in range(prior_gm.n_components):
            for regime in regimes:
                means.append(prior_m[i] + regime["drift"])
                covs.append(prior_c[i] + regime["process_var"] * eye)
                weights.append(prior_w[i].item() * regime_prior)
        predicted = GaussianMixture(
            n_components=n_regimes * prior_gm.n_components,
            dim=dim,
            weights=torch.tensor(weights),
            means=torch.stack(means),
            covariances=torch.stack(covs),
        )

        # --- Measurement update: Bayesian fusion with the likelihood N(y, R) as a
        # single-component GM. This reproduces the per-component Kalman update and the
        # N(y; mean_pred, cov_pred + R) weight reweighting, then renormalises. ---
        likelihood = GaussianMixture(
            n_components=1,
            dim=dim,
            weights=torch.ones(1),
            means=measurement.reshape(1, dim),
            covariances=(obs_var * eye).reshape(1, dim, dim),
        )
        grown = bayesian_fusion_gmm(predicted, likelihood)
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
