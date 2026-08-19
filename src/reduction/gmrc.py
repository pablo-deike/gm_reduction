"""GMRC — Gaussian Mixture Reduction via Clustering (Algorithm 1).

Three stages, in order:

1. **Greedy init** — Runnalls' algorithm (:mod:`src.reduction.greedy`, §3.1).
2. **Clustering** — k-means under the KL distance of Eq. (25)
   (:mod:`src.reduction.kmeans`, §3.2).
3. **Refinement** — ISE minimisation over the reduced means, covariances *and*
   weights (:mod:`src.reduction.refine`, §3.4).

Stage 3 is the whole difference from COWA, which refines only the weights and leaves
the means and covariances exactly as its merge produced them.
"""

from gmtorch import GaussianMixture

from src.reduction._params import mixture_params, to_mixture
from src.reduction.greedy import runnalls_reduce
from src.reduction.kmeans import kmeans_refine
from src.reduction.refine import refine_ise


def gmrc(
    target: GaussianMixture,
    n_reduced: int,
    *,
    max_kmeans_iter: int = 100,
    max_outer: int = 20,
    lbfgs_steps: int = 20,
) -> tuple[GaussianMixture, list[float]]:
    """Reduce ``target`` to ``n_reduced`` components with GMRC.

    Parameters
    ----------
    target : GaussianMixture
        The mixture to reduce.
    n_reduced : int
        Number of components in the result.
    max_kmeans_iter : int
        Cap on stage-2 Lloyd sweeps; the loop normally stops earlier, when the
        assignments stop changing.
    max_outer, lbfgs_steps : int
        Stage-3 budget: outer (gradient step + weight re-solve) iterations, and
        quasi-Newton iterations within each of them.

    Returns
    -------
    tuple[GaussianMixture, list[float]]
        The reduced mixture and the stage-3 ``J_S`` history, which starts at the
        value achieved by stages 1-2 and is non-increasing.
    """
    weights, means, covariances = mixture_params(target)

    reduced = runnalls_reduce(weights, means, covariances, n_reduced)
    reduced = kmeans_refine(
        weights, means, covariances, *reduced, max_iter=max_kmeans_iter
    )
    weights_r, means_r, covariances_r, history = refine_ise(
        weights,
        means,
        covariances,
        *reduced,
        max_outer=max_outer,
        lbfgs_steps=lbfgs_steps,
    )

    return to_mixture(weights_r, means_r, covariances_r, target.device), history
