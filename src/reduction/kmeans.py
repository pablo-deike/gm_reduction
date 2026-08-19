r"""k-means clustering of components under the KL distance (Algorithm 5, §3.2).

GMRC's second stage. Runnalls (stage 1) is greedy and its early merges are never
revisited; running Lloyd's algorithm over the original components — with the Runnalls
output as the initial centres — lets a component that was merged badly early on be
reassigned to a different centre.

The distance is Eq. (25), a closed form that is **asymmetric**: the original
component sits inside and the reduced component acts as the reference. That is the
form the paper specifies, so it is implemented verbatim rather than symmetrised.
"""

import torch
from torch import Tensor

from src.reduction.merge import merge_components


def kl_distance_matrix(
    means: Tensor, covariances: Tensor, means_r: Tensor, covariances_r: Tensor
) -> Tensor:
    r"""``(N, L)`` matrix of KL distances from originals to reduced centres, Eq. (25).

    .. math::
        d_{KL}(i,j) = \mathrm{tr}\!\left[ \tilde P_j^{-1}
            \left( P_i - \tilde P_j + (\mu_i - \tilde\mu_j)(\mu_i - \tilde\mu_j)^\top
            \right) \right] + \log \frac{\det \tilde P_j}{\det P_i}.

    Every solve against :math:`\tilde P_j` goes through one batched Cholesky; no
    covariance is ever inverted explicitly.
    """
    chol_r = torch.linalg.cholesky(covariances_r)
    dim = means.shape[-1]

    # tr[P_j^-1 P_i], pairwise: solve against each centre for each original.
    expanded = covariances[:, None, :, :].expand(-1, means_r.shape[0], -1, -1)
    chol_pairs = chol_r[None, :, :, :].expand(means.shape[0], -1, -1, -1)
    trace_term = torch.diagonal(
        torch.cholesky_solve(expanded, chol_pairs), dim1=-2, dim2=-1
    ).sum(dim=-1)

    deviation = means[:, None, :] - means_r[None, :, :]
    quadratic = (
        deviation
        * torch.cholesky_solve(deviation.unsqueeze(-1), chol_pairs).squeeze(-1)
    ).sum(dim=-1)

    logdet_r = 2.0 * torch.log(torch.diagonal(chol_r, dim1=-2, dim2=-1)).sum(dim=-1)
    logdet = torch.linalg.slogdet(covariances).logabsdet

    # tr[P_j^-1 (P_i - P_j + dd^T)] = tr[P_j^-1 P_i] - D + d^T P_j^-1 d
    return trace_term - dim + quadratic + logdet_r[None, :] - logdet[:, None]


def kmeans_refine(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    weights_r: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    *,
    max_iter: int = 100,
) -> tuple[Tensor, Tensor, Tensor]:
    """Lloyd's algorithm over the original components, using Eq. (25) (§3.2).

    Alternates assigning each original component to its nearest reduced centre and
    re-deriving each centre as the moment-preserving merge of its cluster. Cluster
    weights are the summed weights of their members, so the reduced mixture keeps
    summing to one.

    Terminates when the assignment vector stops changing, or after ``max_iter``
    sweeps. An empty cluster keeps its previous mean and covariance — there is no
    merge to define it from — and takes weight zero; the distance of Eq. (25) does not
    involve weights, so such a centre can still attract components on a later sweep.
    """
    n_reduced = means_r.shape[0]
    assignment = None

    for _ in range(max_iter):
        new_assignment = torch.argmin(
            kl_distance_matrix(means, covariances, means_r, covariances_r), dim=1
        )
        if assignment is not None and torch.equal(new_assignment, assignment):
            break
        assignment = new_assignment

        merged_weights = []
        merged_means = []
        merged_covariances = []
        for cluster in range(n_reduced):
            members = torch.nonzero(assignment == cluster, as_tuple=False).squeeze(1)
            if members.numel() == 0:
                merged_weights.append(torch.zeros((), dtype=weights.dtype))
                merged_means.append(means_r[cluster])
                merged_covariances.append(covariances_r[cluster])
                continue
            weight, mean, covariance = merge_components(
                weights, means, covariances, members
            )
            merged_weights.append(weight)
            merged_means.append(mean)
            merged_covariances.append(covariance)

        weights_r = torch.stack(merged_weights)
        means_r = torch.stack(merged_means)
        covariances_r = torch.stack(merged_covariances)

    return weights_r, means_r, covariances_r
