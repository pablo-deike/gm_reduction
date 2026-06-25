"""Tests for the synthetic Gaussian-mixture generators."""

import pickle

import torch

from src.synthetic_data import (
    SyntheticMixture,
    sample_structured_mixture,
    simulate_twin_step,
)


def _pairwise_mean_distance(means: torch.Tensor) -> float:
    dists = torch.pdist(means)
    return dists.mean().item()


def test_order_and_dim_are_honoured():
    sample = sample_structured_mixture(order=5, dim=3, seed=0)
    assert sample.gm.n_components == 5
    assert sample.gm.dim == 3
    assert sample.gm.means.shape == (5, 3)
    assert sample.gm.covariances.shape == (5, 3, 3)


def test_true_moments_match_gm_methods():
    sample = sample_structured_mixture(order=4, dim=2, anisotropy=4.0, seed=1)
    assert torch.allclose(
        torch.tensor(sample.true_mean), sample.gm.expectation().detach(), atol=1e-5
    )
    assert torch.allclose(
        torch.tensor(sample.true_cov), sample.gm.covariance().detach(), atol=1e-5
    )


def test_separation_increases_pairwise_mean_distance():
    close = sample_structured_mixture(order=5, dim=2, separation=1.0, seed=7)
    far = sample_structured_mixture(order=5, dim=2, separation=6.0, seed=7)
    assert _pairwise_mean_distance(far.gm.means.detach()) > _pairwise_mean_distance(
        close.gm.means.detach()
    )


def test_anisotropy_increases_covariance_condition_number():
    spherical = sample_structured_mixture(order=3, dim=3, anisotropy=1.0, seed=2)
    elongated = sample_structured_mixture(order=3, dim=3, anisotropy=20.0, seed=2)
    sph_cond = torch.linalg.cond(spherical.gm.covariances.detach()).max().item()
    elo_cond = torch.linalg.cond(elongated.gm.covariances.detach()).max().item()
    assert sph_cond < 1.5  # ~spherical
    assert elo_cond > 10.0  # condition number ~= anisotropy
    assert elo_cond > sph_cond


def test_lower_concentration_increases_weight_imbalance():
    uniform = sample_structured_mixture(order=8, dim=1, weight_imbalance=50.0, seed=3)
    skewed = sample_structured_mixture(order=8, dim=1, weight_imbalance=0.1, seed=3)
    assert skewed.gm.weights.detach().std() > uniform.gm.weights.detach().std()


def test_twin_step_grows_components_by_n_regimes():
    prior = sample_structured_mixture(order=2, dim=1, seed=0)
    regimes = [
        {"name": "nominal", "drift": 0.0, "process_var": 0.01},
        {"name": "degrading", "drift": 0.5, "process_var": 0.05},
        {"name": "fault", "drift": 2.0, "process_var": 0.2},
    ]
    sample = simulate_twin_step(
        prior_gm=prior.gm, regimes=regimes, obs_var=0.1, true_regime="degrading", seed=0
    )
    assert sample.gm.n_components == prior.gm.n_components * len(regimes)
    assert sample.metadata["true_regime"] == "degrading"
    assert sample.metadata["timestep"] == 1
    # True moments are populated for the grown mixture too.
    assert torch.allclose(
        torch.tensor(sample.true_mean), sample.gm.expectation().detach(), atol=1e-5
    )


def test_sample_round_trips_through_dict_and_pickle():
    sample = sample_structured_mixture(order=3, dim=2, seed=5)
    restored = pickle.loads(pickle.dumps(sample.to_dict()))
    assert restored["gm"]["n_components"] == 3
    assert restored["gm"]["dim"] == 2
    assert restored["metadata"]["kind"] == "structured"
    assert len(restored["true_mean"]) == 2


def test_from_gm_computes_moments():
    sample = sample_structured_mixture(order=2, dim=1, seed=0)
    rebuilt = SyntheticMixture.from_gm(sample.gm, {"note": "x"})
    assert rebuilt.metadata == {"note": "x"}
    assert len(rebuilt.true_mean) == 1
