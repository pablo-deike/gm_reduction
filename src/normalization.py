r"""Dimensionless companions to the gmtorch divergences.

A raw L2 divergence carries units. In ``D`` dimensions a density scales as
``x^{-D}``, so ``J = \int p(x)^2 dx`` does too, and rescaling the problem
rescales the number: an ISE of ``0.01`` means nothing on its own, and two
targets of different sharpness cannot be compared. ``cs`` and ``jr2`` are ratios
of such integrals inside a logarithm, so they are already dimensionless, but
``cs`` is unbounded above.

Writing the quadratic terms as L2 inner products — ``j_{pq} = \langle p, q
\rangle``, ``j_p = \|p\|^2`` — gives each of them a natural scale-free form,
with the **target** ``p`` as the reference:

``l2``
    ``\|p - q\|^2 / \|p\|^2 = \mathrm{ISE} / j_p``, in ``[0, \infty)``: the
    squared error relative to the target's own energy.
``cs``
    ``1 - \cos\theta = 1 - j_{pq} / \sqrt{j_p j_q}``, in ``[0, 1]``, where
    ``\theta`` is the angle between ``p`` and ``q`` in the L2 space.
``nise``
    ``\|p - q\|^2 / (\|p\|^2 + \|q\|^2)``, in ``[0, 1]``. Already dimensionless, so
    the raw value is returned as is.

All three are ``0`` when ``q = p``, and all reach ``1`` at a worst case — though
not the same one. ``l2`` hits ``1`` when the error is as large as the target itself,
the canonical case being ``q = 0``: *no better than returning nothing*. It can
exceed ``1``, which says it is worse than that. ``cs`` hits ``1`` when the two
mixtures are orthogonal, i.e. share no overlap at all, and cannot exceed it —
scaling ``q`` does not change an angle, so ``cs`` never sees ``q = 0``. ``nise``
hits ``1`` at the same no-overlap case and cannot exceed it either, since
``(j_p + j_q) - \mathrm{ISE} = 2 j_{pq} \ge 0``.

``jr2`` has no dimensionless form, and that is not an omission. The raw order-2
Jensen-Renyi divergence is unbounded below — quadratic Renyi entropy is not
concave, so the order-2 Jensen divergence is not non-negative, and an
unconstrained optimiser walks it to ``-\infty`` — which leaves nothing to divide
by and no bound to map onto. :func:`dimensionless` reports ``nan`` for it, and
for any other divergence not listed above.

Nothing here recomputes a divergence. Each form is recovered from the raw
value the training loop already has, plus the target's energy, which is constant
for the whole run:

.. math::
    \mathrm{ISE} / j_p, \qquad 1 - \cos\theta = 1 - \exp(-D_{CS} / 2),

the second because ``D_{CS} = -2 \log \cos\theta`` by definition. So a
dimensionless curve costs one Gaussian-product Gram build per *run*, not per
step. Values are returned unclamped, so a violated bound shows up rather than
being hidden.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from gmtorch import GaussianMixture
from gmtorch.divergences import cs_divergence, l2_divergence

from src.reduction.ise import j_nn_term, nise_divergence


def _l2_dimensionless(raw: float, target_energy: float) -> float:
    r"""``\mathrm{ISE} / \|p\|^2``."""
    return raw / target_energy


def _cs_dimensionless(raw: float, target_energy: float | None) -> float:  # noqa: ARG001
    r"""``1 - \cos\theta``, from ``D_{CS} = -2 \log \cos\theta``.

    Needs no reference energy: the raw Cauchy-Schwarz divergence is already a
    function of the angle alone. ``raw = inf`` (no overlap at all) maps to
    exactly ``1.0``.
    """
    return 1.0 - math.exp(-0.5 * raw)


def _nise_dimensionless(raw: float, target_energy: float | None) -> float:  # noqa: ARG001
    r"""NISE itself: its denominator ``\|p\|^2 + \|q\|^2`` already divides out the units."""
    return raw


#: Divergences with a dimensionless form, and how to get it from the raw value.
#: Keyed by the divergence function itself, which is what ``experiments.yaml``
#: resolves to (``src.experiments.LOSS_FNS``).
DIMENSIONLESS: dict[Callable, Callable[[float, float], float]] = {
    l2_divergence: _l2_dimensionless,
    cs_divergence: _cs_dimensionless,
    nise_divergence: _nise_dimensionless,
}


def target_energy(target_gm: GaussianMixture) -> float:
    r"""``\|p\|^2 = \int p(x)^2 dx`` for the mixture being reduced.

    The reference every dimensionless value is measured against. It depends only
    on the target, so the training loops compute it once and pass it to
    :func:`dimensionless` at every step — it is ``J_NN`` of the reduction
    literature, so :func:`src.reduction.ise.j_nn_term` already builds it.
    """
    return float(
        j_nn_term(target_gm.weights, target_gm.means, target_gm.covariances).detach()
    )


def dimensionless(loss_fn: Callable, raw: float, energy: float) -> float:
    """The dimensionless form of ``raw``, or ``nan`` if ``loss_fn`` has none.

    ``energy`` is :func:`target_energy` for the *target* mixture — never the
    reduced one, which would make the reference move during the run.

    Returning ``nan`` rather than raising keeps the caller branch-free and the
    per-step series aligned with the raw one, which is what the ``jr2`` runs
    need; the column simply reads ``NaN`` for them.
    """
    convert = DIMENSIONLESS.get(loss_fn)
    return convert(raw, energy) if convert is not None else float("nan")
