r"""The Cauchy-Schwarz weight problem is exactly solvable — checked against an oracle.

With the reduced means and covariances frozen, ``cs_divergence`` as a function of the
reduced weights alone is

    D_CS(w) = -2 log(b^T w) + log(w^T H_1 w) + log c,

which is degree-0 homogeneous, so minimising it over the simplex reduces to the convex
QP ``min w^T H_1 w s.t. b^T w = 1, w >= 0`` followed by a rescale. That derivation lives in
the docstring of :mod:`src.reduction.weights`; this module checks it numerically.

The oracle is a direct multi-start SLSQP minimisation of ``D_CS`` itself over the
simplex — no homogenisation, no QP — so the two paths share nothing but the Gram
matrices. Nothing here trains; the whole module runs in seconds.
"""

import numpy as np
import pytest
from scipy.optimize import minimize

from gmtorch import GaussianMixture
from src.reduction.params import mixture_params
from src.reduction.ise import gram
from src.reduction.weights import FEASIBILITY_TOL, optimal_weights_cs

K_TARGET, K_REDUCED = 5, 3
OBJ_TOL = 1e-8  # slack on the achieved D_CS vs the oracle's
WEIGHT_TOL = 1e-6  # slack on the argmin itself


def cs_terms(dim: int, seed: int) -> tuple[np.ndarray, np.ndarray, float, tuple]:
    """Random target / reduced component sets and the (H_1, b, c) of D_CS."""
    target = GaussianMixture.random(n_components=K_TARGET, dim=dim, seed=seed)
    reduced = GaussianMixture.random(n_components=K_REDUCED, dim=dim, seed=seed + 100)

    weights, means, covariances = mixture_params(target)
    means_r = reduced.means.detach()
    covariances_r = reduced.covariances.detach()

    h_1 = gram(means_r, covariances_r).double().numpy()
    b = gram(means, covariances, means_r, covariances_r).transpose(0, 1) @ weights
    b = b.double().numpy()
    c = float(weights.double() @ gram(means, covariances).double() @ weights.double())
    return h_1, b, c, (weights, means, covariances, means_r, covariances_r)


def d_cs(w: np.ndarray, h_1: np.ndarray, b: np.ndarray, c: float) -> float:
    """``cs_divergence`` restricted to the reduced weights, Eq. of the module docstring."""
    return float(-np.log((b @ w) ** 2 / (c * (w @ h_1 @ w))))


def oracle_min_cs(h_1: np.ndarray, b: np.ndarray, c: float) -> tuple[np.ndarray, float]:
    """Minimise D_CS over the simplex directly, with no homogenisation."""
    n = h_1.shape[0]
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    rng = np.random.default_rng(0)
    starts = [np.full(n, 1.0 / n)] + [rng.dirichlet(np.ones(n)) for _ in range(60)]

    best_w, best_value = None, np.inf
    for start in starts:
        result = minimize(
            lambda w: d_cs(w, h_1, b, c),
            start,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n,
            constraints=constraints,
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        if result.success and result.fun < best_value:
            best_w, best_value = result.x, float(result.fun)
    assert best_w is not None, "oracle failed from every start"
    return best_w, best_value


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cs_qp_matches_direct_minimisation(dim: int, seed: int) -> None:
    """The homogenised QP finds the same optimum as minimising D_CS head-on."""
    h_1, b, c, params = cs_terms(dim, seed)

    qp_w = optimal_weights_cs(*params).double().numpy()
    oracle_w, oracle_value = oracle_min_cs(h_1, b, c)

    assert d_cs(qp_w, h_1, b, c) <= oracle_value + OBJ_TOL, (
        f"QP objective {d_cs(qp_w, h_1, b, c):.12f} above oracle {oracle_value:.12f}"
    )
    assert np.allclose(qp_w, oracle_w, atol=WEIGHT_TOL), f"{qp_w} vs {oracle_w}"


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cs_qp_returns_a_valid_mixture(dim: int) -> None:
    """The rescale lands back on the simplex, within the solver's feasibility slack."""
    _, _, _, params = cs_terms(dim, seed=0)
    w = optimal_weights_cs(*params)

    assert w.min().item() >= -FEASIBILITY_TOL, f"negative weight {w.min().item():.2e}"
    assert abs(w.sum().item() - 1.0) < FEASIBILITY_TOL, f"sum {w.sum().item():.12f}"


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cs_qp_beats_uniform_weights(dim: int) -> None:
    """Sanity floor: the optimum is no worse than the uniform start it was seeded from."""
    h_1, b, c, params = cs_terms(dim, seed=0)
    qp_w = optimal_weights_cs(*params).double().numpy()
    uniform = np.full(K_REDUCED, 1.0 / K_REDUCED)

    assert d_cs(qp_w, h_1, b, c) <= d_cs(uniform, h_1, b, c) + OBJ_TOL


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_cs_qp_optimum_does_not_depend_on_its_start(dim: int) -> None:
    """A start is rescaled onto the slice, not read as an answer -- vertices included.

    The cs path has a step the l2 one does not: it divides the start by ``b^T w`` to
    land on ``b^T w = 1``. A simplex vertex is the start that makes that divisor as
    small as it can be, and the one that activates every ``(0, None)`` bound, so it is
    the case with something to get wrong.
    """
    h_1, b, c, params = cs_terms(dim, seed=0)
    starts = [None, np.eye(K_REDUCED)[0], np.array([0.7, 0.2, 0.1])]

    values = [
        d_cs(optimal_weights_cs(*params, start=start).double().numpy(), h_1, b, c)
        for start in starts
    ]

    assert max(values) - min(values) < OBJ_TOL, f"start changed D_CS: {values}"


@pytest.mark.parametrize("dim", [1, 2])
def test_cs_objective_is_scale_invariant(dim: int) -> None:
    """The property the whole reduction rests on: D_CS is degree-0 homogeneous."""
    h_1, b, c, _ = cs_terms(dim, seed=0)
    w = np.array([0.2, 0.5, 0.3])

    for scale in (0.1, 1.0, 7.5):
        assert d_cs(scale * w, h_1, b, c) == pytest.approx(
            d_cs(w, h_1, b, c), abs=1e-12
        )


def test_cs_qp_agrees_with_gmtorch_cs_divergence() -> None:
    """``d_cs`` really is ``cs_divergence`` — otherwise the oracle checks the wrong thing."""
    from gmtorch.divergences import cs_divergence
    from src.reduction.params import to_mixture

    h_1, b, c, params = cs_terms(dim=2, seed=0)
    weights, means, covariances, means_r, covariances_r = params

    w = optimal_weights_cs(*params)
    reduced = to_mixture(w, means_r, covariances_r)
    target = to_mixture(weights, means, covariances)

    expected = float(cs_divergence(reduced, target).detach())
    assert d_cs(w.double().numpy(), h_1, b, c) == pytest.approx(expected, rel=1e-5)
