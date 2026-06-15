"""Test fixtures for building Gaussian mixtures."""

import torch

from gmtorch import GaussianMixture


def make_diagonal_gmm(
    weights: list[float], means: list[list[float]], variances: list[list[float]]
) -> GaussianMixture:
    """Build a GaussianMixture with diagonal covariances."""
    w = torch.tensor(weights, dtype=torch.float32)
    m = torch.tensor(means, dtype=torch.float32)
    cov = torch.stack(
        [torch.diag(torch.tensor(v, dtype=torch.float32)) for v in variances]
    )
    return GaussianMixture(
        n_components=len(weights),
        dim=len(means[0]),
        weights=w,
        means=m,
        covariances=cov,
    )
