r"""ISE refinement over means, covariances and weights — GMRC stage 3 (§3.4).

Quasi-Newton minimisation of :math:`J_S`, Eq. (8), with the analytic gradients of
Eq. (26), (28)-(31). ``J_NN`` is constant, so :math:`\nabla J_S = \nabla J_{LL} - 2\nabla J_{NL}`.

**Covariance parametrisation, Eq. (27).** Each reduced covariance is carried as
:math:`\tilde P_j = L_j L_j^\top` and only the *lower-triangular* entries of
:math:`L_j` are free. This keeps every covariance symmetric positive-definite for
free, and drops the per-component covariance parameters from :math:`D^2` to
:math:`D(D+1)/2`. Each :math:`L_j` is seeded from the Cholesky factor of the current
covariance. ``src/training.py`` uses the same reparametrisation for the gradient-based
experiments.

**Weights.** They are *not* handed to the quasi-Newton step. Given the current means
and covariances the optimal weights are the global solution of the convex QP in
:mod:`src.reduction.weights`, so the outer loop alternates a gradient step on
:math:`(\tilde\mu, L)` with an exact weight re-solve.
"""

import math

import torch
from torch import Tensor

from src.reduction.ise import j_nn_term, j_s
from src.reduction.weights import optimal_weights


def _cross_term_gradients(  # noqa: PLR0913
    weights_a: Tensor,
    means_a: Tensor,
    covariances_a: Tensor,
    weights_r: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    factors_r: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Gradients of :math:`\sum_{i,j} w^a_i \tilde w_j N\{\mu^a_i; \tilde\mu_j, P^a_i + \tilde P_j\}`.

    Both ``J_NL`` and ``J_LL`` have this shape — ``J_NL`` with the *original* mixture
    as set ``a``, ``J_LL`` with the reduced mixture itself. Differentiating the common
    form once gives Eq. (29) and Eq. (31) directly; Eq. (28) and Eq. (30) are the same
    expressions with a factor two, which is exactly the extra factor picked up when
    set ``a`` is the reduced mixture and therefore also depends on
    :math:`(\tilde\mu_j, L_j)`. The callers below apply that factor.

    Returns
    -------
    tuple[Tensor, Tensor]
        Gradients w.r.t. ``means_r`` ``(L, D)`` and ``factors_r`` ``(L, D, D)``.
    """
    dim = means_a.shape[-1]

    summed = covariances_a[:, None, :, :] + covariances_r[None, :, :, :]
    chol = torch.linalg.cholesky(summed)

    # deviation[i, j] = mu^a_i - mu_j; solved[i, j] = (P^a_i + P_j)^-1 deviation[i, j]
    deviation = means_a[:, None, :] - means_r[None, :, :]
    solved = torch.cholesky_solve(deviation.unsqueeze(-1), chol).squeeze(-1)

    quadratic = (deviation * solved).sum(dim=-1)
    logdet = 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(dim=-1)
    overlap = torch.exp(-0.5 * (dim * math.log(2.0 * math.pi) + logdet + quadratic))

    scale = weights_a[:, None] * overlap

    # Eq. (29): -w_j sum_i w^a_i (P^a_i + P_j)^-1 (mu_j - mu^a_i) N{...}; the sign
    # flips because `solved` carries (mu^a_i - mu_j), not (mu_j - mu^a_i).
    grad_means = weights_r[:, None] * torch.einsum("ij,ijd->jd", scale, solved)

    # Eq. (31): the bracket [(mu^a_i - mu_j)(...)^T - S] pre- and post-multiplied by
    # S^-1 is exactly `solved solved^T - S^-1`.
    inverse = torch.cholesky_inverse(chol)
    bracket = solved.unsqueeze(-1) @ solved.unsqueeze(-2) - inverse
    grad_factors = weights_r[:, None, None] * (
        torch.einsum("ij,ijab->jab", scale, bracket) @ factors_r
    )

    return grad_means, grad_factors


def ise_gradients(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    weights_r: Tensor,
    means_r: Tensor,
    factors_r: Tensor,
) -> tuple[Tensor, Tensor]:
    r"""Analytic :math:`\nabla J_S` w.r.t. the reduced means and Cholesky factors.

    Eq. (26): :math:`\nabla J_S = \nabla J_{LL} - 2 \nabla J_{NL}`, with ``J_NN``
    constant. ``factors_r`` is used as given; the returned factor gradient is masked
    to the lower triangle so the strictly upper entries stay pinned at zero (Eq. 27).
    """
    factors_r = torch.tril(factors_r)
    covariances_r = factors_r @ factors_r.transpose(-1, -2)

    # J_LL: set `a` is the reduced mixture, so both indices depend on the parameters
    # and the common-form gradient is doubled (Eq. 28 and Eq. 30).
    grad_means_ll, grad_factors_ll = _cross_term_gradients(
        weights_r, means_r, covariances_r, weights_r, means_r, covariances_r, factors_r
    )
    grad_means_nl, grad_factors_nl = _cross_term_gradients(
        weights, means, covariances, weights_r, means_r, covariances_r, factors_r
    )

    grad_means = 2.0 * grad_means_ll - 2.0 * grad_means_nl
    grad_factors = 2.0 * grad_factors_ll - 2.0 * grad_factors_nl

    return grad_means, torch.tril(grad_factors)


def refine_ise(  # noqa: PLR0913
    weights: Tensor,
    means: Tensor,
    covariances: Tensor,
    weights_r: Tensor,
    means_r: Tensor,
    covariances_r: Tensor,
    *,
    max_outer: int = 20,
    lbfgs_steps: int = 20,
    learning_rate: float = 0.1,
    tol: float = 1e-9,
) -> tuple[Tensor, Tensor, Tensor, list[float]]:
    """Alternate an LBFGS step on ``(means, factors)`` with an exact weight re-solve.

    Each outer iteration (a) takes ``lbfgs_steps`` quasi-Newton iterations on the
    reduced means and Cholesky factors, driven by :func:`ise_gradients`, then (b)
    replaces the weights with the global QP optimum for the new means/covariances.
    An outer iteration whose ``J_S`` is not an improvement is rolled back and the loop
    stops, so the returned history is non-increasing by construction.

    Returns
    -------
    tuple[Tensor, Tensor, Tensor, list[float]]
        The refined ``(weights, means, covariances)`` and the ``J_S`` history,
        starting at the value before any refinement.
    """
    j_nn = j_nn_term(weights, means, covariances)

    mean_param = means_r.detach().clone().requires_grad_(True)
    factor_param = (
        torch.linalg.cholesky(covariances_r).detach().clone().requires_grad_(True)
    )

    def covariances_now() -> Tensor:
        factors = torch.tril(factor_param.detach())
        return factors @ factors.transpose(-1, -2)

    history = [
        float(j_s(weights, means, covariances, weights_r, means_r, covariances_r, j_nn))
    ]

    optimizer = torch.optim.LBFGS(
        [mean_param, factor_param],
        lr=learning_rate,
        max_iter=lbfgs_steps,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        """Evaluate ``J_S`` and install the analytic gradients LBFGS will read."""
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            try:
                current = covariances_now()
                value = j_s(
                    weights, means, covariances, weights_r, mean_param, current, j_nn
                )
                grad_means, grad_factors = ise_gradients(
                    weights, means, covariances, weights_r, mean_param, factor_param
                )
            except torch.linalg.LinAlgError:
                # A trial point drove some L L^T singular, so no Gaussian overlap is
                # defined there. Report it as infinitely bad and let the Wolfe line
                # search shrink the step rather than aborting the whole refinement.
                mean_param.grad = torch.zeros_like(mean_param)
                factor_param.grad = torch.zeros_like(factor_param)
                return torch.tensor(math.inf, dtype=means.dtype)
            mean_param.grad = grad_means.contiguous()
            factor_param.grad = grad_factors.contiguous()
        return value

    for _ in range(max_outer):
        previous = (
            weights_r,
            mean_param.detach().clone(),
            factor_param.detach().clone(),
        )

        # The objective shifts whenever the weights are re-solved, so the curvature
        # pairs from the previous outer step approximate a stale Hessian.
        optimizer.state.clear()
        optimizer.step(closure)

        try:
            candidate_covariances = covariances_now()
            candidate_weights = optimal_weights(
                weights, means, covariances, mean_param.detach(), candidate_covariances
            )
            value = float(
                j_s(
                    weights,
                    means,
                    covariances,
                    candidate_weights,
                    mean_param.detach(),
                    candidate_covariances,
                    j_nn,
                )
            )
        except torch.linalg.LinAlgError:
            value = math.inf

        if not value < history[-1] - tol:
            weights_r, restored_means, restored_factors = previous
            with torch.no_grad():
                mean_param.copy_(restored_means)
                factor_param.copy_(restored_factors)
            break

        weights_r = candidate_weights
        history.append(value)

    return weights_r, mean_param.detach(), covariances_now(), history
