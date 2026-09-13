"""Moment-preserving merge of Gaussian-mixture components.

Implements Eq. (18)-(20) of Crouse et al., *A Look At Gaussian Mixture Reduction
Algorithms* (FUSION 2011): collapsing a set of components into a single Gaussian
whose weight, mean and covariance reproduce those of the sub-mixture exactly.

This is the one operation shared by all three greedy/clustering stages — Runnalls
(``greedy.runnalls_reduce``), enhanced West (``greedy.west_step``) and the k-means
update (``kmeans.kmeans_refine``). It is also the *only* part of the pipeline that
preserves global moments: enhanced West with a finite ``gamma`` and the weight QP
of ``weights.py`` deliberately do not.

Merging *every* component (``indices=None``) is by construction the mixture's own
overall mean and covariance, which is why ``src.moments`` reports moment conservation
through this function rather than writing the formula out again.

Parameters are passed as raw ``(weights, means, covariances)`` tensor triples rather
than as ``GaussianMixture`` objects. A merge loop builds many short-lived
intermediates, and the ``GaussianMixture`` constructor re-validates every one of
them (a Python loop of ``torch.linalg.eigvalsh``, plus a sum-to-one check that a
sub-mixture legitimately fails). Mixtures are constructed only at the public API
boundary, in ``gmrc.py`` / ``cowa.py``.
"""

import torch
from torch import Tensor


def merge_components(
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    indices: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    r"""Collapse a set of components into one, preserving its moments.

    Eq. (18)-(20):

    .. math::
        w_m = \sum_{i \in C} w_i, \qquad
        \mu_m = \frac{1}{w_m} \sum_{i \in C} w_i \mu_i, \qquad
        P_m = \sum_{i \in C} \frac{w_i}{w_m}
              \left[ P_i + (\mu_i - \mu_m)(\mu_i - \mu_m)^\top \right].

    ``mu_m`` is computed before ``P_m`` — the covariance formula depends on it.

    Parameters
    ----------
    weights : Tensor
        Component weights, shape ``(K,)``. Need not sum to one; the merged mean and
        covariance use the *renormalised* shares ``w_i / w_m``, so a sub-mixture of
        a larger mixture merges correctly.
    means : Tensor
        Component means, shape ``(K, D)``.
    covariances : Tensor
        Component covariances, shape ``(K, D, D)``.
    indices : Tensor, optional
        Indices of the components to merge. ``None`` merges all of them.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor]
        The merged ``(weight, mean, covariance)`` with shapes ``()``, ``(D,)`` and
        ``(D, D)``.
    """
    if indices is not None:
        weights = weights[indices]
        means = means[indices]
        covariances = covariances[indices]

    weight = weights.sum()
    shares = weights / weight
    mean = shares @ means

    deviation = means - mean
    spread = deviation.unsqueeze(-1) @ deviation.unsqueeze(-2)
    covariance = (shares[:, None, None] * (covariances + spread)).sum(dim=0)
    # The outer-product accumulation leaves a little asymmetry in floating point,
    # and every downstream Cholesky assumes exact symmetry.
    covariance = 0.5 * (covariance + covariance.transpose(-1, -2))

    return weight, mean, covariance


def merge_pair(
    weights: Tensor, means: Tensor, covariances: Tensor, i: int, j: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the mixture with components ``i`` and ``j`` replaced by their merge.

    The merged component is appended last, so the surviving components keep their
    relative order. The result has one component fewer than the input.
    """
    pair = torch.tensor([i, j], device=means.device)
    weight, mean, covariance = merge_components(weights, means, covariances, pair)

    keep = torch.ones(weights.shape[0], dtype=torch.bool, device=means.device)
    keep[pair] = False

    return (
        torch.cat([weights[keep], weight[None]]),
        torch.cat([means[keep], mean[None]]),
        torch.cat([covariances[keep], covariance[None]]),
    )
