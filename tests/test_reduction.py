"""Correctness checks for the classical GM-reduction algorithms in ``src.reduction``.

These are the validity requirements and minimal checks the specification of GMRC and
COWA (Crouse et al., FUSION 2011) calls out, plus an independent oracle for each
formula that was transcribed from the paper:

* the moment-preserving merge, Eq. (18)-(20), against a brute-force moment computation;
* the KL distance of Eq. (25) against ``torch.distributions.kl_divergence``;
* the analytic ISE gradients of Eq. (28)-(31) against ``torch.autograd``;
* every produced mixture being valid — ``w >= 0`` and ``sum(w) == 1``, covariances SPD.

The monotonicity checks are deliberately split. GMRC's stage-3 ``J_S`` history is
non-increasing because refinement only ever moves parameters. COWA's is *not*: each of
its outer iterations deletes a component, which can only worsen the fit. What is
monotone there is COWA's refinement step in isolation — re-solving the weights on a
mixture whose means and covariances are fixed cannot increase ``J_S``, because the QP
is a global minimum and the post-merge weights are feasible for it. That is what is
asserted below.
"""

import math

import pytest
import torch
from torch.distributions import MultivariateNormal, kl_divergence

from gmtorch import GaussianMixture
from gmtorch.divergences import l2_divergence

from src.reduction import cowa, gmrc, nise
from src.reduction.params import mixture_params
from src.reduction.greedy import runnalls_reduce, west_step
from src.reduction.ise import gram, j_s
from src.reduction.kmeans import kl_distance_matrix, kmeans_refine
from src.reduction.merge import merge_components
from src.reduction.refine import ise_gradients, refine_ise
from src.reduction.weights import optimal_weights, solve_weights_qp
from tests.utils import make_diagonal_gmm

DIMS = [1, 2, 3]
K_TARGET = 8
K_REDUCED = 3
FEAS_TOL = 1e-6
ATOL = 1e-5
GRAD_ATOL = 1e-9
MAX_KMEANS_ITER = 100


def _random_components(
    n_components: int, dim: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Weights, means and full (non-diagonal) SPD covariances, in float64.

    ``float64`` throughout: these tests compare against analytic oracles, and float32
    Gram matrices of Gaussian overlaps lose too many digits to tell a transcription
    error from round-off.
    """
    generator = torch.Generator().manual_seed(seed)
    weights = torch.rand(n_components, generator=generator, dtype=torch.float64) + 0.1
    weights = weights / weights.sum()
    means = torch.randn(n_components, dim, generator=generator, dtype=torch.float64)
    roots = torch.randn(
        n_components, dim, dim, generator=generator, dtype=torch.float64
    )
    covariances = roots @ roots.transpose(-1, -2) + torch.eye(dim, dtype=torch.float64)
    return weights, means, covariances


def _assert_valid_weights(weights: torch.Tensor, context: str) -> None:
    """Spec §4: every produced mixture must have ``w >= 0`` and ``sum(w) == 1``."""
    assert weights.min().item() >= -FEAS_TOL, (
        f"{context}: negative weight {weights.min().item():.2e}"
    )
    assert abs(weights.sum().item() - 1.0) < FEAS_TOL, (
        f"{context}: weights sum to {weights.sum().item():.12f}, not 1"
    )


# --- §1.2 moment-preserving merge -------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
def test_merge_preserves_mean_and_covariance(dim: int) -> None:
    """Eq. (18)-(20) reproduce the merged set's own mean and covariance."""
    weights, means, covariances = _random_components(5, dim, seed=dim)

    weight, mean, covariance = merge_components(weights, means, covariances)

    shares = weights / weights.sum()
    expected_mean = shares @ means
    deviation = means - expected_mean
    expected_covariance = (
        shares[:, None, None]
        * (covariances + deviation.unsqueeze(-1) @ deviation.unsqueeze(-2))
    ).sum(dim=0)

    assert abs(weight.item() - weights.sum().item()) < ATOL, "merged weight wrong"
    assert torch.allclose(mean, expected_mean, atol=ATOL), (
        f"mean {mean} vs {expected_mean}"
    )
    assert torch.allclose(covariance, expected_covariance, atol=ATOL), (
        f"covariance {covariance} vs {expected_covariance}"
    )
    assert torch.allclose(covariance, covariance.transpose(-1, -2)), "asymmetric result"


def test_merge_of_identical_components_is_that_component() -> None:
    """Merging copies of one Gaussian returns it unchanged — no spurious spread."""
    gmm = make_diagonal_gmm([0.25, 0.75], [[1.0], [1.0]], [[2.0], [2.0]])
    weights, means, covariances = mixture_params(gmm)

    weight, mean, covariance = merge_components(weights, means, covariances)

    assert abs(weight.item() - 1.0) < ATOL, f"weight {weight.item():.6f}"
    assert abs(mean.item() - 1.0) < ATOL, f"mean {mean.item():.6f}"
    assert abs(covariance.item() - 2.0) < ATOL, f"covariance {covariance.item():.6f}"


# --- §1.3 ISE / NISE ---------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
def test_j_s_matches_l2_divergence(dim: int) -> None:
    """``j_s`` on raw parameters equals gmtorch's ISE on the same mixtures."""
    target = GaussianMixture.random(n_components=K_TARGET, dim=dim, seed=0)
    reduced = GaussianMixture.random(n_components=K_REDUCED, dim=dim, seed=1)

    value = j_s(*mixture_params(target), *mixture_params(reduced))
    expected = l2_divergence(target, reduced)

    assert abs(value.item() - expected.item()) < ATOL, (
        f"j_s {value.item():.6e} vs l2_divergence {expected.item():.6e}"
    )


@pytest.mark.parametrize("dim", DIMS)
def test_nise_is_zero_for_identical_mixtures_and_bounded_otherwise(dim: int) -> None:
    """Eq. (17) vanishes on a perfect match and stays in ``[0, 1]`` elsewhere."""
    target = GaussianMixture.random(n_components=K_TARGET, dim=dim, seed=0)
    other = GaussianMixture.random(n_components=K_REDUCED, dim=dim, seed=1)

    assert abs(nise(target, target).item()) < ATOL, "NISE of a mixture with itself"
    value = nise(target, other).item()
    assert 0.0 <= value <= 1.0, f"NISE {value:.6e} outside [0, 1]"


def test_gram_is_symmetric_and_matches_the_cross_form() -> None:
    """The self-Gram of Eq. (12) equals the cross-Gram of a set with itself."""
    _, means, covariances = _random_components(4, 2, seed=7)

    self_gram = gram(means, covariances)
    cross_gram = gram(means, covariances, means, covariances)

    assert torch.allclose(self_gram, self_gram.transpose(0, 1), atol=ATOL), "asymmetric"
    assert torch.allclose(self_gram, cross_gram, atol=ATOL), "self vs cross Gram differ"


# --- §3.2 KL distance --------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
def test_kl_distance_matches_twice_the_kl_divergence(dim: int) -> None:
    """Eq. (25) is ``2 * KL(N_i || N_j)`` — an independent check of the closed form."""
    _, means, covariances = _random_components(4, dim, seed=11)
    _, means_r, covariances_r = _random_components(3, dim, seed=12)

    distances = kl_distance_matrix(means, covariances, means_r, covariances_r)
    expected = 2.0 * kl_divergence(
        MultivariateNormal(means[:, None, :], covariances[:, None, :, :]),
        MultivariateNormal(means_r[None, :, :], covariances_r[None, :, :, :]),
    )

    assert torch.allclose(distances, expected, atol=ATOL), (
        f"max deviation {(distances - expected).abs().max().item():.2e}"
    )


@pytest.mark.parametrize("dim", DIMS)
def test_kmeans_terminates_at_a_stable_assignment(dim: int) -> None:
    """The Lloyd loop stops only once another sweep would change nothing (§3.2)."""
    weights, means, covariances = _random_components(K_TARGET, dim, seed=dim + 20)
    initial = runnalls_reduce(weights, means, covariances, K_REDUCED)

    result = kmeans_refine(
        weights, means, covariances, *initial, max_iter=MAX_KMEANS_ITER
    )
    _, means_r, covariances_r = result

    before = torch.argmin(
        kl_distance_matrix(means, covariances, means_r, covariances_r), dim=1
    )
    after = kmeans_refine(weights, means, covariances, *result, max_iter=1)
    settled = torch.argmin(
        kl_distance_matrix(means, covariances, after[1], after[2]), dim=1
    )

    assert torch.equal(before, settled), (
        f"assignments still moving: {before} -> {settled}"
    )
    _assert_valid_weights(result[0], "k-means output")


# --- §3.5 weight QP ----------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
def test_weight_qp_returns_a_valid_mixture(dim: int) -> None:
    """The QP of Eq. (32)-(34) always lands on the simplex."""
    weights, means, covariances = _random_components(K_TARGET, dim, seed=dim + 30)
    _, means_r, covariances_r = _random_components(K_REDUCED, dim, seed=dim + 31)

    solved = optimal_weights(weights, means, covariances, means_r, covariances_r)

    _assert_valid_weights(solved, "weight QP")


@pytest.mark.parametrize("dim", DIMS)
def test_weight_qp_optimum_does_not_depend_on_its_start(dim: int) -> None:
    """Convexity, as a test -- and the licence for the solver to run from one start.

    Asserted on the objective, not the argmin: ``H_1`` is a Gram matrix of Gaussian
    overlaps and can be near-singular, which makes the minimiser a whole face of the
    simplex. The *value* is what convexity pins down, and it is what a start may not
    move. A simplex vertex is included deliberately -- it is the start with every bound
    active.
    """
    weights, means, covariances = _random_components(K_TARGET, dim, seed=dim + 30)
    _, means_r, covariances_r = _random_components(K_REDUCED, dim, seed=dim + 31)
    h_1 = gram(means_r, covariances_r)
    linear = gram(means, covariances, means_r, covariances_r).transpose(0, 1) @ weights

    def objective(w: torch.Tensor) -> float:
        return float(0.5 * w @ h_1 @ w - linear @ w)

    generator = torch.Generator().manual_seed(dim)
    starts = [
        None,  # uniform, the default
        torch.eye(K_REDUCED, dtype=torch.float64)[0],
        torch.rand(K_REDUCED, generator=generator, dtype=torch.float64) + 1e-3,
    ]
    values = [objective(solve_weights_qp(h_1, linear, start=s)) for s in starts]

    assert max(values) - min(values) < 1e-9, f"start changed the optimum: {values}"


def test_weight_qp_beats_the_sum_only_solution_that_goes_negative() -> None:
    """The ``w >= 0`` constraint is load-bearing, not decorative.

    Two nearly coincident reduced components make ``H_1`` ill-conditioned, and the
    solution constrained only by ``sum(w) = 1`` — the closed form the paper corrects —
    puts a large negative weight on one of them. That is not a mixture. The QP has to
    stay feasible while still improving on the equal-weight starting point.
    """
    weights, means, covariances = _random_components(4, 1, seed=99)
    means_r = torch.tensor([[-0.4], [-0.38], [1.7]], dtype=torch.float64)
    covariances_r = torch.tensor([[[0.5]], [[0.52]], [[0.9]]], dtype=torch.float64)

    h_1 = gram(means_r, covariances_r)
    linear = gram(means, covariances, means_r, covariances_r).transpose(0, 1) @ weights

    # Sum-only stationary point: solve H_1 w - b = nu * 1 together with 1^T w = 1.
    ones = torch.ones(3, dtype=torch.float64)
    inverse_h1 = torch.linalg.inv(h_1)
    multiplier = (ones @ inverse_h1 @ linear - 1.0) / (ones @ inverse_h1 @ ones)
    unconstrained = inverse_h1 @ (linear - multiplier * ones)
    assert unconstrained.min().item() < -FEAS_TOL, (
        f"fixture no longer exercises the negative-weight case: {unconstrained}"
    )

    solved = solve_weights_qp(h_1, linear)
    _assert_valid_weights(solved, "weight QP")

    def objective(w: torch.Tensor) -> float:
        return float(0.5 * w @ h_1 @ w - linear @ w)

    assert objective(solved) <= objective(ones / 3.0), "QP worse than equal weights"


# --- §3.1 / §3.3 greedy stages -----------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
def test_runnalls_reduces_and_preserves_global_moments(dim: int) -> None:
    """Runnalls merges every pair unconditionally, so the mixture moments survive."""
    weights, means, covariances = _random_components(K_TARGET, dim, seed=dim + 40)

    reduced_weights, reduced_means, reduced_covariances = runnalls_reduce(
        weights, means, covariances, K_REDUCED
    )

    assert reduced_means.shape[0] == K_REDUCED, (
        f"got {reduced_means.shape[0]} components"
    )
    _assert_valid_weights(reduced_weights, "Runnalls output")

    _, mean, covariance = merge_components(weights, means, covariances)
    _, reduced_mean, reduced_covariance = merge_components(
        reduced_weights, reduced_means, reduced_covariances
    )
    assert torch.allclose(mean, reduced_mean, atol=ATOL), "global mean drifted"
    assert torch.allclose(covariance, reduced_covariance, atol=ATOL), (
        f"global covariance drifted by "
        f"{(covariance - reduced_covariance).abs().max().item():.2e}"
    )


def test_west_step_removes_exactly_one_component() -> None:
    """Enhanced West is a single merge per call (§3.3)."""
    weights, means, covariances = _random_components(5, 2, seed=50)

    new_weights, _, _, merged = west_step(weights, means, covariances)

    assert merged, "expected a merge with the default gamma = inf"
    assert new_weights.shape[0] == weights.shape[0] - 1, "not exactly one merge"
    _assert_valid_weights(new_weights, "West output")


def test_finite_gamma_can_block_every_merge() -> None:
    """With ``gamma`` below every pairwise cost, West reports that it is done."""
    weights, means, covariances = _random_components(5, 2, seed=51)

    unchanged = west_step(weights, means, covariances, gamma=-math.inf)

    assert unchanged[3] is False, "a merge slipped past an impossible gamma"
    assert torch.equal(unchanged[0], weights), "mixture changed despite no merge"


# --- §3.4 refinement ---------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
def test_analytic_gradients_match_autograd(dim: int) -> None:
    """Eq. (28)-(31) agree with autograd differentiation of Eq. (8).

    The strongest available check that the paper's gradient formulas were transcribed
    correctly: two entirely independent routes to the same derivative.
    """
    weights, means, covariances = _random_components(6, dim, seed=dim + 60)
    weights_r, means_r, covariances_r = _random_components(3, dim, seed=dim + 61)
    factors = torch.linalg.cholesky(covariances_r)

    mean_param = means_r.clone().requires_grad_(True)
    factor_param = factors.clone().requires_grad_(True)
    lower = torch.tril(factor_param)
    value = j_s(
        weights,
        means,
        covariances,
        weights_r,
        mean_param,
        lower @ lower.transpose(-1, -2),
    )
    autograd_means, autograd_factors = torch.autograd.grad(
        value, [mean_param, factor_param]
    )

    analytic_means, analytic_factors = ise_gradients(
        weights, means, covariances, weights_r, means_r, factors
    )

    assert torch.allclose(analytic_means, autograd_means, atol=GRAD_ATOL), (
        f"mean gradient off by {(analytic_means - autograd_means).abs().max().item():.2e}"
    )
    assert torch.allclose(analytic_factors, autograd_factors, atol=GRAD_ATOL), (
        "Cholesky gradient off by "
        f"{(analytic_factors - autograd_factors).abs().max().item():.2e}"
    )


def test_factor_gradient_is_lower_triangular() -> None:
    """Eq. (27): only the ``D(D+1)/2`` lower entries of each factor are free."""
    weights, means, covariances = _random_components(5, 3, seed=70)
    weights_r, means_r, covariances_r = _random_components(2, 3, seed=71)

    _, grad_factors = ise_gradients(
        weights,
        means,
        covariances,
        weights_r,
        means_r,
        torch.linalg.cholesky(covariances_r),
    )

    upper = grad_factors - torch.tril(grad_factors)
    assert torch.all(upper == 0), "strictly upper triangle is not pinned at zero"


@pytest.mark.parametrize("dim", DIMS)
def test_refinement_is_monotone_and_keeps_covariances_valid(dim: int) -> None:
    """GMRC stage 3 never increases ``J_S`` and never leaves the SPD cone (§5)."""
    weights, means, covariances = _random_components(K_TARGET, dim, seed=dim + 80)
    initial = runnalls_reduce(weights, means, covariances, K_REDUCED)

    weights_r, _, covariances_r, history = refine_ise(
        weights, means, covariances, *initial
    )

    assert history == sorted(history, reverse=True), f"J_S not monotone: {history}"
    _assert_valid_weights(weights_r, "refinement output")
    eigenvalues = torch.linalg.eigvalsh(covariances_r)
    assert eigenvalues.min().item() > 0.0, (
        f"refined covariance is not positive definite ({eigenvalues.min().item():.2e})"
    )


# --- Algorithms 1 and 2 ------------------------------------------------------------


@pytest.mark.parametrize("dim", DIMS)
def test_cowa_refinement_never_increases_the_ise(dim: int) -> None:
    """COWA's step 2 is a global weight optimum, so it cannot make the fit worse.

    Checked per outer iteration rather than across them: each iteration first *deletes*
    a component, which raises ``J_S`` on its own. The claim under test is that the
    weight re-solve which follows only ever pulls it back down.
    """
    weights, means, covariances = _random_components(K_TARGET, dim, seed=dim + 90)
    reduced = (weights, means, covariances)

    while reduced[1].shape[0] > K_REDUCED:
        *merged, did_merge = west_step(*reduced)
        assert did_merge, "gamma = inf should never block a merge"
        before = float(j_s(weights, means, covariances, *merged))

        solved = optimal_weights(weights, means, covariances, merged[1], merged[2])
        after = float(j_s(weights, means, covariances, solved, merged[1], merged[2]))

        assert after <= before + ATOL, (
            f"weight re-solve raised J_S from {before:.6e} to {after:.6e}"
        )
        _assert_valid_weights(solved, "COWA refinement")
        reduced = (solved, merged[1], merged[2])


@pytest.mark.parametrize("dim", DIMS)
def test_gmrc_and_cowa_produce_valid_reductions(dim: int) -> None:
    """Both algorithms hit the requested count and return usable mixtures."""
    target = GaussianMixture.random(n_components=K_TARGET, dim=dim, seed=0)

    for name, reduced in (
        ("gmrc", gmrc(target, K_REDUCED)[0]),
        ("cowa", cowa(target, K_REDUCED)[0]),
    ):
        assert reduced.n_components == K_REDUCED, f"{name}: wrong component count"
        _assert_valid_weights(reduced.weights.detach(), name)
        eigenvalues = torch.linalg.eigvalsh(reduced.covariances.detach())
        assert eigenvalues.min().item() > 0.0, (
            f"{name}: covariance not positive definite"
        )
        assert 0.0 <= nise(target, reduced).item() <= 1.0, f"{name}: NISE out of range"


@pytest.mark.parametrize("dim", DIMS)
def test_gmrc_improves_on_its_own_runnalls_initialisation(dim: int) -> None:
    """Stages 2-3 are worth running: GMRC beats the greedy init it starts from.

    Compared on ``J_S``, the quantity GMRC actually minimises — not on NISE. The two
    can disagree, because NISE divides by ``J_NN + J_LL`` and refinement moves ``J_LL``
    as well as the numerator. A refinement step that lowers the ISE can therefore nudge
    the *normalised* ISE up, which is a property of the metric, not a failure of the
    algorithm.
    """
    original = mixture_params(
        target := GaussianMixture.random(n_components=K_TARGET, dim=dim, seed=0)
    )
    baseline = runnalls_reduce(*original, K_REDUCED)

    reduced, history = gmrc(target, K_REDUCED)

    greedy_ise = float(j_s(*original, *baseline))
    gmrc_ise = float(j_s(*original, *mixture_params(reduced)))
    assert gmrc_ise <= greedy_ise + ATOL, (
        f"GMRC J_S {gmrc_ise:.6e} worse than Runnalls {greedy_ise:.6e}"
    )
    assert history == sorted(history, reverse=True), (
        f"GMRC stage-3 history not monotone: {history}"
    )
