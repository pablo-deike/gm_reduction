"""Tests for the structured synthetic-mixture generator."""

import math

import torch

from gmtorch import GaussianMixture
from src.synthetic_mixtures import (
    generate_dataset,
    sample_synthetic_mixture,
)


def _weights_entropy(weights: torch.Tensor) -> float:
    """Shannon entropy of the weight vector (lower == more imbalanced)."""
    p = weights.detach().clamp(min=1e-12)
    return float(-(p * p.log()).sum())


def _mean_condition_number(covariances: torch.Tensor) -> float:
    eigs = torch.linalg.eigvalsh(covariances)  # (n, dim)
    return float((eigs[:, -1] / eigs[:, 0]).mean())


def test_valid_by_construction():
    """Covariances SPD + symmetric; weights positive and sum to one."""
    sm = sample_synthetic_mixture(
        order=50, dim=3, weight_imbalance=0.5, separation=3.0, anisotropy=10.0, seed=0
    )
    gm = sm.gm
    assert torch.allclose(gm.weights.sum(), torch.tensor(1.0), atol=1e-5)
    assert (gm.weights > 0).all()
    cov = gm.covariances
    assert torch.allclose(cov, cov.transpose(1, 2), atol=1e-6)
    assert (torch.linalg.eigvalsh(cov) > 0).all()


def test_true_moments_match_gm():
    """Stored true_mean/true_cov equal the GM's own expectation/covariance."""
    sm = sample_synthetic_mixture(
        order=40, dim=2, weight_imbalance=0.5, separation=2.0, anisotropy=5.0, seed=1
    )
    assert torch.allclose(
        torch.tensor(sm.true_mean), sm.gm.expectation().detach(), atol=1e-5
    )
    assert torch.allclose(
        torch.tensor(sm.true_cov), sm.gm.covariance().detach(), atol=1e-5
    )


def test_weight_imbalance_knob():
    """Smaller Dirichlet alpha yields a more imbalanced (lower-entropy) weight vector."""
    imbalanced = sample_synthetic_mixture(
        order=200, dim=2, weight_imbalance=0.05, separation=3.0, anisotropy=5.0, seed=0
    )
    balanced = sample_synthetic_mixture(
        order=200, dim=2, weight_imbalance=5.0, separation=3.0, anisotropy=5.0, seed=0
    )
    assert _weights_entropy(imbalanced.gm.weights) < _weights_entropy(
        balanced.gm.weights
    )


def test_separation_knob():
    """Larger separation spreads the component means farther apart."""
    close = sample_synthetic_mixture(
        order=200, dim=2, weight_imbalance=1.0, separation=1.0, anisotropy=5.0, seed=0
    )
    far = sample_synthetic_mixture(
        order=200, dim=2, weight_imbalance=1.0, separation=6.0, anisotropy=5.0, seed=0
    )
    assert far.gm.means.std() > close.gm.means.std()


def test_anisotropy_knob():
    """Larger condition number yields more elongated covariances on average."""
    iso = sample_synthetic_mixture(
        order=200, dim=3, weight_imbalance=1.0, separation=3.0, anisotropy=1.0, seed=0
    )
    elong = sample_synthetic_mixture(
        order=200, dim=3, weight_imbalance=1.0, separation=3.0, anisotropy=20.0, seed=0
    )
    assert math.isclose(_mean_condition_number(iso.gm.covariances), 1.0, abs_tol=1e-3)
    assert _mean_condition_number(elong.gm.covariances) > 10.0


def test_reproducibility():
    """Same seed -> identical params; different seed -> different params."""
    kw = dict(
        order=30, dim=2, weight_imbalance=0.5, separation=3.0, anisotropy=5.0
    )
    a = sample_synthetic_mixture(seed=7, **kw)
    b = sample_synthetic_mixture(seed=7, **kw)
    c = sample_synthetic_mixture(seed=8, **kw)
    assert torch.allclose(a.gm.means, b.gm.means)
    assert torch.allclose(a.gm.covariances, b.gm.covariances)
    assert not torch.allclose(a.gm.means, c.gm.means)


def test_metadata_snapshot():
    """Metadata records every knob plus the target order."""
    sm = sample_synthetic_mixture(
        order=20,
        dim=2,
        weight_imbalance=0.3,
        separation=3.0,
        anisotropy=5.0,
        target_order=10,
        seed=2,
    )
    md = sm.metadata
    assert md["order"] == 20
    assert md["target_order"] == 10
    assert md["weight_imbalance"] == 0.3
    assert md["anisotropy"] == 5.0


def test_generate_dataset_count_and_roundtrip():
    """Dataset size equals the grid product; entries round-trip to valid GMs."""
    config = {
        "name": "test_grid",
        "order": [20, 30],
        "target_orders": [5],
        "dim": [2],
        "weight_imbalance": [0.5, 1.0],
        "separation": [3.0],
        "anisotropy": [5.0],
        "scale_range": [0.05, 1.0],
        "seeds": [0, 1],
    }
    mixtures, manifest = generate_dataset(config)
    assert len(mixtures) == 2 * 1 * 2 * 1 * 1 * 2  # order*dim*imbalance*sep*aniso*seeds
    assert manifest["n_mixtures"] == len(mixtures)

    d = mixtures[0].to_dict()
    p = d["params"]
    rebuilt = GaussianMixture(
        n_components=p["n_components"],
        dim=p["dim"],
        weights=torch.tensor(p["weights"]),
        means=torch.tensor(p["means"]),
        covariances=torch.tensor(p["covariances"]),
    )
    assert rebuilt.n_components == p["n_components"]
