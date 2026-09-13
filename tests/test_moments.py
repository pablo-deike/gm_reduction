r"""Tests for the standardized moment distances.

Bookkeeping only — no training runs here. The one that matters is
:func:`test_distances_survive_an_affine_map`: affine invariance is the whole
point of the module, and the raw moment residuals fail it.
"""

import math

import pytest
import torch
from gmtorch import GaussianMixture

from src.moments import moment_distances, overall_moments, target_reference
from tests.utils import make_diagonal_gmm


def _target():
    return make_diagonal_gmm(
        [0.4, 0.6], [[-1.0, 0.5], [1.5, 0.0]], [[0.5, 1.0], [1.2, 0.8]]
    )


def _reduced():
    return make_diagonal_gmm([1.0], [[0.25, 0.1]], [[2.0, 1.5]])


def _distances(target, reduced) -> tuple[float, float]:
    """The two distances, the way the training loops compute them."""
    reference = target_reference(
        *overall_moments(target.weights, target.means, target.covariances)
    )
    return moment_distances(
        reference, *overall_moments(reduced.weights, reduced.means, reduced.covariances)
    )


def _affine(gm, matrix: torch.Tensor, shift: torch.Tensor) -> GaussianMixture:
    r"""``x \mapsto A x + b`` applied to every component."""
    return GaussianMixture(
        n_components=gm.n_components,
        dim=gm.dim,
        weights=gm.weights.detach(),
        means=(gm.means @ matrix.T + shift).detach(),
        covariances=(matrix @ gm.covariances @ matrix.T).detach(),
    )


def test_identical_mixtures_are_zero() -> None:
    """A mixture against itself scores 0 on both distances."""
    target = _target()

    mean_distance, cov_distance = _distances(target, target)
    assert mean_distance == pytest.approx(0.0, abs=1e-6)
    assert cov_distance == pytest.approx(0.0, abs=1e-6)


def test_distances_survive_an_affine_map() -> None:
    r"""The point of the module: ``x \mapsto Ax + b`` leaves both distances alone.

    The raw residuals it is replacing do not survive the same map, which is what
    the second half asserts.
    """
    target, reduced = _target(), _reduced()
    matrix = torch.tensor([[3.0, 1.0], [0.0, 0.5]])
    shift = torch.tensor([7.0, -2.0])

    before = _distances(target, reduced)
    after = _distances(_affine(target, matrix, shift), _affine(reduced, matrix, shift))
    assert after == pytest.approx(before, rel=1e-4)

    def residuals(t, r):
        (mean_t, cov_t), (mean_r, cov_r) = (
            overall_moments(t.weights, t.means, t.covariances),
            overall_moments(r.weights, r.means, r.covariances),
        )
        return (
            float((mean_r - mean_t).norm().detach()),
            float((cov_r - cov_t).norm().detach()),
        )

    raw_before = residuals(target, reduced)
    raw_after = residuals(
        _affine(target, matrix, shift), _affine(reduced, matrix, shift)
    )
    assert raw_after[0] != pytest.approx(raw_before[0], rel=1e-2)
    assert raw_after[1] != pytest.approx(raw_before[1], rel=1e-2)


def test_riemannian_scores_a_scaling_and_its_inverse_alike() -> None:
    r"""``2\Sigma`` and ``\Sigma / 2`` are the same geodesic distance away.

    A Frobenius difference is not symmetric like this, which is the reason for
    preferring the geodesic.
    """
    target = _target()
    mean, covariance = overall_moments(target.weights, target.means, target.covariances)
    reference = target_reference(mean, covariance)

    _, wider = moment_distances(reference, mean, 2.0 * covariance)
    _, narrower = moment_distances(reference, mean, covariance / 2.0)

    assert wider == pytest.approx(narrower, rel=1e-5)
    assert wider == pytest.approx(math.sqrt(target.dim) * math.log(2.0), rel=1e-5)


def test_matches_the_closed_forms() -> None:
    """Both distances against a direct, un-whitened evaluation of their definitions."""
    target, reduced = _target(), _reduced()
    mean_t, cov_t = overall_moments(target.weights, target.means, target.covariances)
    mean_r, cov_r = overall_moments(reduced.weights, reduced.means, reduced.covariances)
    mean_t, cov_t = mean_t.detach().double(), cov_t.detach().double()
    mean_r, cov_r = mean_r.detach().double(), cov_r.detach().double()

    deviation = mean_r - mean_t
    expected_mean = math.sqrt(float(deviation @ torch.linalg.solve(cov_t, deviation)))
    # log-eigenvalues of \Sigma^{-1}\Sigma', via the non-symmetric product directly.
    eigenvalues = torch.linalg.eigvals(torch.linalg.solve(cov_t, cov_r)).real
    expected_cov = float(eigenvalues.log().pow(2).sum().sqrt())

    mean_distance, cov_distance = _distances(target, reduced)
    assert mean_distance == pytest.approx(expected_mean, rel=1e-5)
    assert cov_distance == pytest.approx(expected_cov, rel=1e-5)


def test_overall_moments_matches_the_parquet_reader() -> None:
    """``src.inspect_moments.moments`` is the same quantity, read from a param dict."""
    from src.inspect_moments import moments
    from src.training import extract_gm_params

    target = _target()
    mean, covariance = overall_moments(target.weights, target.means, target.covariances)
    stored_mean, stored_cov = moments(extract_gm_params(target))

    assert mean.detach().flatten().tolist() == pytest.approx(
        stored_mean.flatten().tolist(), rel=1e-6
    )
    assert covariance.detach().flatten().tolist() == pytest.approx(
        stored_cov.flatten().tolist(), rel=1e-6
    )


def test_unnormalised_weights_are_divided_out_not_corrected() -> None:
    r"""Weights summing to ``\neq 1`` give the moments of the mixture as a density.

    Passed as raw tensors, not through ``GaussianMixture``, whose constructor
    would renormalise them before the question could be asked — which is the
    reason :mod:`src.moments` takes raw tensors at all.
    """
    target = _target()
    scaled = overall_moments(2.0 * target.weights, target.means, target.covariances)
    plain = overall_moments(target.weights, target.means, target.covariances)

    for actual, expected in zip(scaled, plain):
        assert actual.detach().flatten().tolist() == pytest.approx(
            expected.detach().flatten().tolist(), rel=1e-6
        )
