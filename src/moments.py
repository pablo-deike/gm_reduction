r"""Standardized distances between the overall moments of two mixtures.

A raw moment error carries units. ``\|\mu' - \mu\| = 0.3`` means nothing on its
own: rescale the problem and it rescales, and a broad target tolerates an error
a sharp one does not. The same holds doubly for a covariance error, which also
depends on the matrix norm chosen.

Whitening by the **target** removes both. With ``\Sigma = L L^\top`` for the
target's overall covariance:

.. math::
    \mathrm{mean\ distance} = \sqrt{(\mu' - \mu)^\top \Sigma^{-1} (\mu' - \mu)}
                            = \|L^{-1}(\mu' - \mu)\|,

.. math::
    \mathrm{cov\ distance} = \|\log(\Sigma^{-1/2}\Sigma'\Sigma^{-1/2})\|_F
                           = \sqrt{\textstyle\sum_i \log^2 \lambda_i},

the Mahalanobis distance and the affine-invariant Riemannian (geodesic) distance
on the cone of positive-definite matrices, with ``\lambda_i`` the generalized
eigenvalues of ``(\Sigma', \Sigma)``. Both are invariant under any invertible
affine map applied to *both* mixtures, so — like :mod:`src.normalization` for the
divergences — they are dimensionless and comparable across ``dim``, ``loss_fn``
and target generator. Both are ``0`` exactly when the moments match, and both
grow without bound. The covariance distance is symmetric in the two mixtures and
scores ``\Sigma' = 2\Sigma`` and ``\Sigma' = \Sigma/2`` identically, which a
Frobenius difference does not.

Nothing here is a new moment formula. Merging *every* component of a mixture is
by construction its own first and second central moment, so
:func:`src.reduction.merge.merge_components` — Eq. (18)-(20) of Crouse et al. —
is the single definition and this module is arithmetic on top of it. Parameters
are passed as raw ``(weights, means, covariances)`` triples for the same reason
:mod:`src.reduction` does: a reduced GM under a *soft* sum-to-one constraint
legitimately fails the ``GaussianMixture`` constructor's checks.

The target's ``\mu`` and ``L`` are constant for a whole run, so
:func:`target_reference` is built once and each step costs two ``dim x dim``
triangular solves and one ``dim x dim`` symmetric eigendecomposition — nothing
against the ``O(K^2)`` Gram builds the divergence already does every step.

Values are returned unclamped and unguarded: a reduced GM whose covariance has
collapsed reports ``inf`` rather than being quietly repaired.

The loops record these distances on the mixtures in their own float32, so a recorded
value near ``10^{-7}`` is round-off of the evaluation itself: it differs between
machines, and the covariance distance comes out in multiples of ``\varepsilon``, zero
included. :func:`saved_moment_distances` evaluates the *saved* parameters, exact float32
values, in float64 instead, which leaves only their storage error.
"""

from __future__ import annotations

import torch
from torch import Tensor

from src.reduction.merge import merge_components


def overall_moments(
    weights: Tensor, means: Tensor, covariances: Tensor
) -> tuple[Tensor, Tensor]:
    r"""Overall ``(\mu, \Sigma)`` of the mixture — its first two central moments.

    :func:`src.reduction.merge.merge_components` with no ``indices`` and nothing
    else. The merged weight it also returns is ``\sum_i w_i``; these are the
    moments of the mixture *as a density*, so weights that do not sum to one are
    divided out by Eq. (19)-(20) rather than silently corrected.
    """
    _, mean, covariance = merge_components(weights, means, covariances)
    return mean, covariance


def target_reference(mean: Tensor, covariance: Tensor) -> tuple[Tensor, Tensor]:
    r"""``(\mu, L)`` of the target, with ``\Sigma = L L^\top``.

    Takes the target's *overall* moments, as :func:`overall_moments` returns
    them, so a caller that already has them does not compute them twice.
    Constant for a whole run, so the training loops build it once and pass it to
    :func:`moment_distances` at every step — the arrangement
    :func:`src.normalization.target_energy` already has. Keeping ``L`` rather
    than ``\Sigma^{-1}`` is what makes both distances triangular solves and keeps
    an explicit inverse out of the loop.
    """
    return mean, torch.linalg.cholesky(covariance)


def moment_distances(
    reference: tuple[Tensor, Tensor], mean: Tensor, covariance: Tensor
) -> tuple[float, float]:
    r"""The mean and covariance distances of these moments against ``reference``.

    ``mean`` and ``covariance`` are a mixture's *overall* moments and
    ``reference`` is what :func:`target_reference` returned for the target — so
    this is arithmetic on moments already in hand, never a second aggregation.
    Detached on the way out: these are reported, never optimised.
    """
    target_mean, chol = reference

    deviation = (mean - target_mean).unsqueeze(-1)
    mean_distance = torch.linalg.solve_triangular(chol, deviation, upper=False).norm()

    # \Sigma^{-1/2}\Sigma'\Sigma^{-1/2} and L^{-1}\Sigma'L^{-\top} are congruent, so
    # they share a spectrum and the Frobenius norm of the matrix logarithm is
    # \sqrt{\sum_i \log^2 \lambda_i} -- two triangular solves and one eigvalsh, no
    # matrix logarithm and no matrix square root. \Sigma' is symmetric, so the
    # second solve transposes; ``eigvalsh`` reads only the lower triangle, so the
    # transpose it would need back is a no-op and is left out.
    half_whitened = torch.linalg.solve_triangular(chol, covariance, upper=False)
    whitened = torch.linalg.solve_triangular(chol, half_whitened.mT, upper=False)
    eigenvalues = torch.linalg.eigvalsh(whitened)
    cov_distance = eigenvalues.log().pow(2).sum().sqrt()

    return float(mean_distance.detach()), float(cov_distance.detach())


def saved_moment_distances(reduced: dict, target: dict) -> tuple[float, float]:
    r"""The mean and covariance distances of two saved mixtures, evaluated in float64.

    ``reduced`` and ``target`` are stored parameter sets -- anything with ``weights``,
    ``means`` and ``covariances`` keys, such as a results row or its ``target``. The
    same on every machine, unlike the float32 values the loops record.
    """

    def triple(params: dict) -> tuple[Tensor, Tensor, Tensor]:
        return tuple(
            torch.tensor(params[key], dtype=torch.float64)
            for key in ("weights", "means", "covariances")
        )

    reference = target_reference(*overall_moments(*triple(target)))
    return moment_distances(reference, *overall_moments(*triple(reduced)))
