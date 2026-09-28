r"""ISE / NISE evaluation and the Gaussian-product Gram matrices (§1.3 of the spec).

Everything here rests on one identity, Eq. (12):

.. math::
    \int_x N\{x; \mu_i, P_i\}\, N\{x; \mu_j, P_j\}\, dx = N\{\mu_i; \mu_j, P_i + P_j\}.

``gmtorch`` already computes that matrix — blocked, Cholesky-based and
autograd-friendly — in ``_calc_integral_self_gm_lower_blocked`` (symmetric case) and
``_calc_integral_outer_prod_gm_blocked`` (cross case). Those two functions *are*
``H_1``, ``H_2`` and ``H_3`` of Eq. (13)-(14), so nothing is re-derived here;
:func:`gram` only dispatches between them.

Likewise the ISE itself, Eq. (8), is ``gmtorch.divergences.l2_divergence``, and
``_compute_l2_quadratic_terms(original, reduced)`` already returns exactly
``(J_NN, J_NL, J_LL)`` of Eq. (15)-(16). NISE, Eq. (17), is one line over it:
:func:`nise_divergence` keeps the graph so it can be trained on, :func:`nise` is the
detached metric.

The ``*_from_params`` variants exist because the reduction algorithms work on raw
tensor triples rather than :class:`GaussianMixture` objects — see the module
docstring of :mod:`src.reduction.merge` for why.
"""

from dataclasses import dataclass

from torch import Tensor

from gmtorch import GaussianMixture
from gmtorch.divergences import (
    _calc_integral_outer_prod_gm_blocked,
    _calc_integral_self_gm_lower_blocked,
    _compute_l2_quadratic_terms,
    l2_divergence,
)

#: The ISE between two mixtures, Eq. (8). Exposed under the paper's name; the
#: implementation is gmtorch's L2 divergence, which is the same quantity.
ise = l2_divergence


@dataclass(frozen=True)
class _GramView:
    """Minimal stand-in for :class:`GaussianMixture` accepted by the Gram builders.

    The two ``_calc_integral_*`` functions read only ``means``, ``covariances``,
    ``dim`` and ``n_components``. Routing raw tensors through the real constructor
    instead would re-run its per-component ``eigvalsh`` positive-definiteness loop on
    every call, and would reject the legitimately near-singular covariances that
    appear mid-refinement.
    """

    means: Tensor
    covariances: Tensor

    @property
    def dim(self) -> int:
        return self.means.shape[-1]

    @property
    def n_components(self) -> int:
        return self.means.shape[0]


def gram(
    means_a: Tensor,
    covariances_a: Tensor,
    means_b: Tensor | None = None,
    covariances_b: Tensor | None = None,
) -> Tensor:
    r"""Gaussian-product matrix :math:`N\{\mu_i; \mu_j, P_i + P_j\}`, Eq. (12).

    With only the ``a`` set given, returns the symmetric ``(K_a, K_a)`` self-Gram
    (``H_1`` for a reduced mixture, ``H_3`` for the original). With both sets given,
    returns the ``(K_a, K_b)`` cross-Gram (``H_2`` when ``a`` is the original and
    ``b`` the reduced mixture).
    """
    view_a = _GramView(means_a, covariances_a)
    if means_b is None or covariances_b is None:
        return _calc_integral_self_gm_lower_blocked(view_a)
    return _calc_integral_outer_prod_gm_blocked(
        view_a, _GramView(means_b, covariances_b)
    )


def nise_divergence(
    p_gmm: GaussianMixture, q_gmm: GaussianMixture, block_size: int = 128
) -> Tensor:
    """Normalised ISE, Eq. (17), as a differentiable divergence.

    ``(J_p - 2 J_{pq} + J_q) / (J_p + J_q)``, in ``[0, 1]``: ``0`` at ``q = p``, ``1``
    when the mixtures do not overlap. Every ``J`` scales as ``x^{-D}``, so the ratio is
    dimensionless, where the raw ISE shrinks with ``D``.

    Takes gmtorch's divergence signature, so ``experiments.LOSS_FNS`` can register it
    beside ``l2_divergence``. Symmetric in ``(p, q)``, so the loops' ``(reduced,
    target)`` order and :func:`nise`'s ``(original, reduced)`` give the same value.
    """
    j_p, j_pq, j_q = _compute_l2_quadratic_terms(p_gmm, q_gmm, block_size=block_size)
    return ((j_p - 2.0 * j_pq + j_q) / (j_p + j_q)).squeeze()


def nise(original: GaussianMixture, reduced: GaussianMixture) -> Tensor:
    """Normalised ISE, Eq. (17) — the quality metric the paper reports.

    ``(J_NN - 2 J_NL + J_LL) / (J_NN + J_LL)``: the ISE scaled by the mixtures' own
    energy, so it is comparable across targets of different sharpness.

    Not the same quantity as :mod:`src.normalization`'s dimensionless ISE, which
    divides by ``J_NN`` alone. This one is the paper's, kept so the reduction
    comparison stays comparable with Crouse et al.; that one has a denominator
    that does not move during a run. See :func:`src.normalization.dimensionless`.

    Returned detached — this is a reported metric. Use :func:`nise_divergence` when a
    gradient is wanted.
    """
    return nise_divergence(original, reduced).detach()


def j_nn_term(weights: Tensor, means: Tensor, covariances: Tensor) -> Tensor:
    """``J_NN``, Eq. (16) — the original mixture's self-energy.

    It depends only on the original mixture, so it is constant throughout any
    optimisation over the reduced one. Callers compute it once and pass it to
    :func:`j_s` (spec §4, "Caching").
    """
    return weights @ gram(means, covariances) @ weights


def j_s(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    weights_r: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    j_nn: Tensor | None = None,
) -> Tensor:
    """ISE, Eq. (8), from raw parameters: ``J_LL - 2 J_NL + J_NN``.

    Pass ``j_nn`` (from :func:`j_nn_term`) to skip recomputing the constant term.
    """
    if j_nn is None:
        j_nn = j_nn_term(weights, means, covariances)

    h_1 = gram(means_r, covariances_r)
    h_2 = gram(means, covariances, means_r, covariances_r)

    j_ll = weights_r @ h_1 @ weights_r
    j_nl = weights @ h_2 @ weights_r
    return j_ll - 2.0 * j_nl + j_nn
