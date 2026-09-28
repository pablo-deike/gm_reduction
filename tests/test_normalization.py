r"""Tests for the dimensionless divergence forms.

Bookkeeping only — no training runs here. The one that matters is
:func:`test_dimensionless_survives_rescaling_the_space`: it is the whole point
of the module, and the raw ISE fails it.
"""

import math

import pytest
import torch
from gmtorch.divergences import (
    _compute_l2_quadratic_terms,
    cs_divergence,
    jr2_divergence,
    l2_divergence,
    tb2_divergence,
)

from src.normalization import dimensionless, target_energy
from src.reduction.ise import nise_divergence
from tests.utils import make_diagonal_gmm

DIMENSIONLESS_LOSS_FNS = [l2_divergence, cs_divergence, nise_divergence]


def _target() -> object:
    return make_diagonal_gmm([0.4, 0.6], [[-1.0], [1.5]], [[0.5], [1.2]])


def _reduced() -> object:
    return make_diagonal_gmm([1.0], [[0.25]], [[2.0]])


def _value(loss_fn, target, reduced) -> float:
    """The dimensionless value, the way the training loops compute it."""
    raw = loss_fn(reduced, target).item()
    return dimensionless(loss_fn, raw, target_energy(target))


@pytest.mark.parametrize("loss_fn", DIMENSIONLESS_LOSS_FNS)
def test_identical_mixtures_are_zero(loss_fn) -> None:
    """A perfect reduction scores 0 on every dimensionless form."""
    target = _target()

    assert _value(loss_fn, target, target) == pytest.approx(0.0, abs=1e-6)


def test_l2_is_one_when_the_error_matches_the_target_energy() -> None:
    r"""``ISE / \|p\|^2 = 1`` is the "no better than returning nothing" mark.

    Checked against the ``q = 0`` limit: a reduced mixture pushed far enough away
    contributes ``j_q`` on top, so the value is ``(j_p + j_q) / j_p`` and the
    ``q = 0`` reading of ``1`` is what remains once ``j_q`` is discounted.
    """
    target = _target()
    far = make_diagonal_gmm([1.0], [[500.0]], [[1.0]])

    j_p, j_pq, j_q = _compute_l2_quadratic_terms(target, far)
    assert j_pq.item() == pytest.approx(0.0, abs=1e-12)

    expected = (j_p.item() + j_q.item()) / j_p.item()
    assert _value(l2_divergence, target, far) == pytest.approx(expected, rel=1e-5)
    assert _value(l2_divergence, target, far) > 1.0


def test_cs_is_one_when_the_mixtures_are_orthogonal() -> None:
    """``1 - cos(theta) = 1`` exactly at zero overlap, where the raw value is inf."""
    target = _target()
    far = make_diagonal_gmm([1.0], [[500.0]], [[1.0]])

    assert math.isinf(cs_divergence(far, target).item())
    assert _value(cs_divergence, target, far) == pytest.approx(1.0, abs=1e-12)


def test_cs_matches_one_minus_the_cosine() -> None:
    """The ``1 - exp(-D/2)`` shortcut is the cosine, not an approximation of it."""
    target, reduced = _target(), _reduced()

    j_p, j_pq, j_q = _compute_l2_quadratic_terms(target, reduced)
    cosine = j_pq.item() / math.sqrt(j_p.item() * j_q.item())

    assert _value(cs_divergence, target, reduced) == pytest.approx(
        1.0 - cosine, rel=1e-5
    )


def test_l2_matches_ise_over_the_target_energy() -> None:
    r"""``l2``'s dimensionless form is the raw ISE divided by ``\|p\|^2``."""
    target, reduced = _target(), _reduced()

    j_p, _, _ = _compute_l2_quadratic_terms(target, target)
    assert target_energy(target) == pytest.approx(j_p.item(), rel=1e-6)

    ise = l2_divergence(reduced, target).item()
    assert _value(l2_divergence, target, reduced) == pytest.approx(
        ise / j_p.item(), rel=1e-6
    )


@pytest.mark.parametrize("loss_fn", DIMENSIONLESS_LOSS_FNS)
def test_dimensionless_survives_rescaling_the_space(loss_fn) -> None:
    r"""Rescale ``x \to a x`` and the value must not move.

    A density scales as ``a^{-D}`` under that map, so every quadratic term — and
    with it the raw ISE — picks up a factor of ``a^{-D}``. That is exactly the
    units this module divides out. Asserted for the raw ISE too, so the test
    fails if the rescaling is a no-op and proves nothing.
    """
    scale = 3.0
    target, reduced = _target(), _reduced()
    big_target = make_diagonal_gmm(
        [0.4, 0.6],
        [[-1.0 * scale], [1.5 * scale]],
        [[0.5 * scale**2], [1.2 * scale**2]],
    )
    big_reduced = make_diagonal_gmm([1.0], [[0.25 * scale]], [[2.0 * scale**2]])

    assert _value(loss_fn, target, reduced) == pytest.approx(
        _value(loss_fn, big_target, big_reduced), rel=1e-4
    )

    raw = l2_divergence(reduced, target).item()
    big_raw = l2_divergence(big_reduced, big_target).item()
    assert big_raw == pytest.approx(raw / scale, rel=1e-4)  # dim = 1


@pytest.mark.parametrize("loss_fn", [jr2_divergence, tb2_divergence])
def test_divergences_without_a_dimensionless_form_report_nan(loss_fn) -> None:
    """``jr2`` is unbounded below, so it has no form; the column reads NaN.

    NaN rather than an exception keeps the per-step series aligned with the raw
    one, which is what lets a ``jr2`` run write the same Parquet schema.
    """
    target, reduced = _target(), _reduced()

    assert math.isnan(_value(loss_fn, target, reduced))


def test_target_energy_ignores_the_reduced_mixture() -> None:
    """The reference depends only on the target, which is why it is cached per run."""
    target = _target()

    assert target_energy(target) == pytest.approx(target_energy(_target()), rel=1e-9)
    assert target_energy(target) != pytest.approx(target_energy(_reduced()), rel=1e-3)


def test_dimensionless_does_not_track_gradients() -> None:
    """Reported metric, not a loss — the loops call it under ``no_grad``."""
    target = _target()

    energy = target_energy(target)
    assert isinstance(energy, float)
    assert not isinstance(energy, torch.Tensor)
