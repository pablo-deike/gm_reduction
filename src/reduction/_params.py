"""The raw-tensor / :class:`GaussianMixture` boundary.

The reduction algorithms operate on ``(weights, means, covariances)`` triples — see
the module docstring of :mod:`src.reduction.merge` for why — and construct a real
mixture only when handing a result back to a caller. These two helpers are that
boundary.
"""

import torch
from torch import Tensor

from gmtorch import GaussianMixture


def mixture_params(gm: GaussianMixture) -> tuple[Tensor, Tensor, Tensor]:
    """Detached ``(weights, means, covariances)`` of ``gm``.

    Detached because reduction is a discrete, non-differentiable procedure; keeping
    the mixture's autograd graph alive would only accumulate history.
    """
    return (
        gm.weights.detach().clone(),
        gm.means.detach().clone(),
        gm.covariances.detach().clone(),
    )


def to_mixture(
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    device: torch.device | str = "cpu",
) -> GaussianMixture:
    """Build a validated :class:`GaussianMixture` from raw parameters."""
    return GaussianMixture(
        n_components=means.shape[0],
        dim=means.shape[1],
        weights=weights,
        means=means,
        covariances=covariances,
        device=device,
    )
