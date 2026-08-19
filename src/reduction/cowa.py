r"""COWA — Constraint Optimized Weight Adaptation (Algorithm 2).

Each outer iteration does three things:

1. **Greedy reduction** — one enhanced-West merge (:func:`~src.reduction.greedy.west_step`,
   §3.3), removing exactly one component. If ``gamma`` blocks every candidate, the
   algorithm is finished.
2. **Refinement** — with :math:`\tilde\mu` and :math:`\tilde P` held *exactly* as the
   merge left them, re-solve the globally optimal weights via the convex QP of
   :mod:`src.reduction.weights` (§3.5).
3. **Stop test** — stop at ``n_reduced`` components, or when :math:`J_S < \varepsilon`.

Step 2 is the whole of COWA's refinement, and the one axis on which it differs from
GMRC: GMRC's stage 3 also moves the means and covariances.

Note on the returned history: it **rises**. Every entry is the ISE of a mixture with
one component fewer than the previous entry, and dropping a component can only make
the approximation worse. What is monotone is the effect of step 2 *within* an
iteration — the QP is a global minimum over the weights and the post-merge weights are
feasible for it, so re-solving never increases :math:`J_S`.
"""

import math

from gmtorch import GaussianMixture

from src.reduction._params import mixture_params, to_mixture
from src.reduction.greedy import west_step
from src.reduction.ise import j_nn_term, j_s
from src.reduction.weights import optimal_weights


def cowa(
    target: GaussianMixture,
    n_reduced: int,
    *,
    epsilon: float = 0.0,
    gamma: float = math.inf,
) -> tuple[GaussianMixture, list[float]]:
    """Reduce ``target`` to ``n_reduced`` components with COWA.

    Parameters
    ----------
    target : GaussianMixture
        The mixture to reduce.
    n_reduced : int
        Component count at which to stop.
    epsilon : float
        Error bound for the early stop test of step 3. The default ``0.0`` disables
        it — ``J_S`` is non-negative — leaving the component count as the only
        stopping rule, which is how the paper's COWA is run.
    gamma : float
        Merge-admissibility threshold passed to enhanced West. Original COWA uses
        ``inf``, i.e. always merge; see :func:`~src.reduction.greedy.west_step`.

    Returns
    -------
    tuple[GaussianMixture, list[float]]
        The reduced mixture and ``J_S`` after each outer iteration's weight re-solve.
    """
    weights, means, covariances = mixture_params(target)
    j_nn = j_nn_term(weights, means, covariances)

    weights_r, means_r, covariances_r = weights, means, covariances
    history: list[float] = []

    while means_r.shape[0] > n_reduced:
        weights_r, means_r, covariances_r, merged = west_step(
            weights_r, means_r, covariances_r, gamma=gamma
        )
        if not merged:
            break

        weights_r = optimal_weights(weights, means, covariances, means_r, covariances_r)

        value = float(
            j_s(weights, means, covariances, weights_r, means_r, covariances_r, j_nn)
        )
        history.append(value)
        if value < epsilon:
            break

    return to_mixture(weights_r, means_r, covariances_r, target.device), history
