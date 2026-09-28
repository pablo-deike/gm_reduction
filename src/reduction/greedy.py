r"""The two greedy merge algorithms the paper builds on.

* **Runnalls' algorithm** (Algorithm 3, Eq. 21) — repeatedly merges the globally
  cheapest pair by a KL-based upper-bound cost, until the target component count is
  reached. It is GMRC's initialisation (spec §3.1).
* **Enhanced West** (Algorithm 4, Eq. 22-23) — merges the component with the smallest
  *modified* weight into its nearest neighbour by pairwise ISE. One call performs
  exactly one merge; it is the reduction step of COWA's outer loop (spec §3.3).

Both merge through :func:`src.reduction.merge.merge_pair`, so the merged component is
moment-preserving. Runnalls, merging every pair unconditionally, therefore preserves
the *global* mixture mean and covariance; enhanced West with a finite ``gamma`` may
stop early and does not.
"""

import math

import torch
from torch import Tensor

from src.reduction.ise import gram
from src.reduction.merge import merge_pair


def runnalls_cost(weights: Tensor, means: Tensor, covariances: Tensor) -> Tensor:
    r"""Pairwise merge cost, Eq. (21), for every pair of components.

    .. math::
        c_{ij} = \tfrac12 \left[ (w_i + w_j)\log|P_{ij}|
                 - w_i \log|P_i| - w_j \log|P_j| \right]

    where :math:`P_{ij}` is the covariance Eq. (20) would produce for merging just
    ``i`` and ``j``. For a pair that specialises to

    .. math::
        P_{ij} = \frac{w_i P_i + w_j P_j}{w_i + w_j}
               + \frac{w_i w_j}{(w_i+w_j)^2}(\mu_i-\mu_j)(\mu_i-\mu_j)^\top,

    which is evaluated for all pairs at once rather than component-by-component —
    Runnalls needs the whole ``O(N^2)`` cost table on every merge, so a Python loop
    over pairs would dominate the runtime.

    Returns
    -------
    Tensor
        ``(N, N)`` costs with ``inf`` on and below the diagonal, so that
        ``argmin`` over the flattened matrix always yields a valid pair ``i < j``.
    """
    weights_i = weights[:, None]
    weights_j = weights[None, :]
    total = weights_i + weights_j
    share_i = (weights_i / total)[..., None, None]
    share_j = (weights_j / total)[..., None, None]

    deviation = means[:, None, :] - means[None, :, :]
    spread = deviation.unsqueeze(-1) @ deviation.unsqueeze(-2)
    merged = (
        share_i * covariances[:, None, :, :]
        + share_j * covariances[None, :, :, :]
        + share_i * share_j * spread
    )

    logdet = torch.linalg.slogdet(covariances).logabsdet
    logdet_merged = torch.linalg.slogdet(merged).logabsdet
    cost = 0.5 * (
        total * logdet_merged
        - weights_i * logdet[:, None]
        - weights_j * logdet[None, :]
    )

    return cost.masked_fill(torch.ones_like(cost, dtype=torch.bool).tril(), math.inf)


def runnalls_reduce(
    weights: Tensor, means: Tensor, covariances: Tensor, n_reduced: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce to ``n_reduced`` components by repeated cheapest-pair merges (§3.1).

    The pair search is global — the full cost table is rebuilt after every merge, as
    Algorithm 3 specifies, rather than incrementally updated.
    """
    if not 1 <= n_reduced <= weights.shape[0]:
        msg = (
            f"n_reduced must be in [1, {weights.shape[0]}] for a mixture with "
            f"{weights.shape[0]} components, got {n_reduced}"
        )
        raise ValueError(msg)

    while weights.shape[0] > n_reduced:
        cost = runnalls_cost(weights, means, covariances)
        flat = int(torch.argmin(cost))
        i, j = divmod(flat, cost.shape[1])
        weights, means, covariances = merge_pair(weights, means, covariances, i, j)

    return weights, means, covariances


def west_step(
    weights: Tensor, means: Tensor, covariances: Tensor, *, gamma: float = math.inf
) -> tuple[Tensor, Tensor, Tensor, bool]:
    r"""Perform exactly one enhanced-West merge, Eq. (22)-(23) (§3.3).

    The component ``i`` to be absorbed is the one with the smallest *modified* weight
    :math:`\tilde w_i^{mod} = \tilde w_i / \mathrm{tr}[P_i]` — a weight discounted by
    how spread out the component is, so that a low-mass but broad component is not
    preferentially destroyed. Its partner is the ``j`` minimising the pairwise ISE

    .. math::
        c_{ij} = -2\,N\{\mu_j; \mu_i, P_j + P_i\}
                 + \sum_{k \in \{i,j\}} N\{\mu_k; \mu_k, 2P_k\},

    which is read straight off the Gaussian-product matrix of Eq. (12): its off-diagonal
    supplies the cross term and its diagonal the two self terms. No L2 divergence from
    GMTorch is computed here, because the self terms are constant for a given pair and
    the cross term is the only one that matters for finding the minimum. Using the full
    L2 divergence would be wasteful and would require a second Gram computation.

    Parameters
    ----------
    gamma : float
        Admissibility threshold: a pair may only merge if ``c_ij < gamma``. No
        numeric value for it comes from the paper — original COWA runs with
        ``gamma = inf`` (always merge), and that is the default here. A finite
        ``gamma`` blocks the merging of components that are too distinct.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, bool]
        The mixture and a flag that is ``False`` when no admissible pair existed, in
        which case the mixture is returned unchanged and reduction is complete.
    """
    if weights.shape[0] < 2:  # noqa: PLR2004
        return weights, means, covariances, False

    modified = weights / torch.diagonal(covariances, dim1=-2, dim2=-1).sum(dim=-1)
    absorbed = int(torch.argmin(modified))

    overlap = gram(means, covariances)
    self_terms = torch.diagonal(overlap)
    cost = -2.0 * overlap[absorbed] + self_terms[absorbed] + self_terms
    cost[absorbed] = math.inf

    partner = int(torch.argmin(cost))
    if not cost[partner] < gamma:
        return weights, means, covariances, False

    weights, means, covariances = merge_pair(
        weights, means, covariances, absorbed, partner
    )
    return weights, means, covariances, True
