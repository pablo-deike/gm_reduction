"""Training loop for Gaussian Mixture optimization."""

# pyright: reportPrivateImportUsage=false
from dataclasses import dataclass, field
from collections.abc import Callable

import cooper
import torch
from torch.nn import Softmax
from cooper.formulations import AugmentedLagrangian, Lagrangian  # type: ignore[attr-defined]

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.optimizer import GmOptimizer, HardConstraintSpec, SoftConstraintSpec

SIGMA = 1e-4


@dataclass
class TrainingHistory:
    """Per-step metrics collected during a training run.

    Attributes
    ----------
    divergence
        Bare divergence at each step (no constraint penalties).
    augmented_loss
        Total loss including soft-constraint penalties at each step.
    constraint_violations
        Per-step violation magnitude for each named constraint.
        Hard constraints: sum of positive (violated) constraint values.
        Soft constraints: raw penalty value.
    all_final_params
        Final prediction GM parameters from every random initialisation,
        each stored as ``{"n_components", "dim", "weights", "means",
        "covariances"}`` with values as nested Python lists so the
        history pickles cleanly.  One entry per run; concatenated across
        runs by ``average_histories``.
    target_params
        Target GM parameters in the same format, set by ``run_grid``
        after aggregation so it is available alongside
        ``all_final_params`` for moment comparisons.
    snapshots
        Prediction GM parameters captured mid-run, keyed by step index, for
        the steps requested in ``TrainingConfig.snapshot_steps`` (empty when
        none were requested). Each value has the same shape as an
        ``all_final_params`` entry. Used by the interactive demos in
        ``src.toy`` to visualise how the reduced density evolves.
    """

    divergence: list[float]
    augmented_loss: list[float]
    constraint_violations: dict[str, list[float]] = field(default_factory=dict)
    all_final_params: list[dict] = field(default_factory=list)
    target_params: dict | None = None
    snapshots: dict[int, dict] = field(default_factory=dict)


def extract_gm_params(gm: GaussianMixture) -> dict:
    """Return GM parameters as a plain-Python dict that pickles cleanly."""
    return {
        "n_components": gm.n_components,
        "dim": gm.dim,
        "weights": gm.weights.detach().tolist(),
        "means": gm.means.detach().tolist(),
        "covariances": gm.covariances.detach().tolist(),
    }


def _record_violations(
    prediction_gm: GaussianMixture,
    target_gm: GaussianMixture,
    hard_specs: dict[str, HardConstraintSpec],
    soft_specs: dict[str, SoftConstraintSpec],
    violations: dict[str, list[float]],
) -> None:
    for name, spec in hard_specs.items():
        violations[name].append(
            spec.fn(prediction_gm, target_gm).clamp(min=0).sum().item()
        )
    for name, spec in soft_specs.items():
        violations[name].append(spec.fn(prediction_gm, target_gm).item())


@dataclass
class TrainingConfig:
    """
    Hyperparameters for ``run_training``.
        Parameters
    ----------
    hard_constraints
        Dictionary mapping constraint names to specifications for hard constraints enforced via Cooper Lagrange multipliers.
    soft_constraints
        Dictionary mapping constraint names to specifications for soft constraints added as penalty terms to the primal loss.
    snapshot_steps
        Optional list of step indices at which to record the prediction GM's parameters into ``TrainingHistory.snapshots`` (captured at the start of the step, so index 0 is the initial state). ``None`` records nothing. Used only by the interactive demos.
    n_steps
        Number of training steps to run.
    lr_primal
        Learning rate for the primal optimizer (optimizing the Gaussian mixture parameters).
    lr_dual
        Learning rate for the dual optimizer (optimizing the Cooper Lagrange multipliers). Ignored if no hard constraints are specified.
    max_iter
        Maximum number of iterations for the inner optimization loop when using Cooper's method. Used for LFBGS solver
    history_size
        Number of past constraint violation values to store for the LFBGS solver. Ignored if not using the LFBGS solver.
    """

    hard_constraints: dict[str, HardConstraintSpec] = field(default_factory=dict)
    soft_constraints: dict[str, SoftConstraintSpec] = field(default_factory=dict)
    snapshot_steps: list[int] | None = None
    n_steps: int = 100
    lr_primal: float = 1e-3
    lr_dual: float = 1e-2
    max_iter: int = 10
    history_size: int = 10
    use_augmented_lagrangian: bool = False
    penalty_coefficient: float = 1.0


def run_training(
    prediction_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
) -> TrainingHistory:
    """Run gradient-descent training to minimise ``loss_fn(prediction_gm, target_gm)``.

    Optimises the weights, means and covariances of ``prediction_gm`` in-place. The
    covariances are reparametrised by a lower-Cholesky factor ``L`` (so the loss is a
    function of ``L @ Lᵀ``, keeping the matrices positive-definite); ``L`` is the
    quantity Adam actually updates. Hard constraints are enforced via Cooper Lagrange
    multipliers; soft constraints are added as penalty terms to the primal loss.

    Constraint violation magnitudes are recorded automatically at every step:
    hard constraints store the sum of positive (violated) constraint values,
    soft constraints store the raw penalty value.
    """
    formulation_type = (
        AugmentedLagrangian if config.use_augmented_lagrangian else Lagrangian
    )
    cmp = GmOptimizer(
        hard_constraints=config.hard_constraints,
        soft_constraints=config.soft_constraints,
        formulation_type=formulation_type,
        penalty_init=config.penalty_coefficient,
    )
    train_cov = prediction_gm.covariances.requires_grad
    lower_cholesky_raw = (
        (
            torch.linalg.cholesky(prediction_gm.covariances)
            + SIGMA * torch.eye(prediction_gm.dim)
        )
        .detach()
        .requires_grad_(train_cov)
    )  # [n_components, dim, dim]
    primal_optimizer = torch.optim.Adam(
        [
            p
            for p in (prediction_gm.weights, prediction_gm.means, lower_cholesky_raw)
            if p.requires_grad
        ],
        lr=config.lr_primal,
    )
    divergence_history: list[float] = []
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        **{name: [] for name in config.hard_constraints},
        **{name: [] for name in config.soft_constraints},
    }
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}

    if config.hard_constraints:
        dual_optimizer = torch.optim.Adam(
            cmp.dual_parameters(), lr=config.lr_dual, maximize=True
        )
        constrained_optimizer = cooper.optim.SimultaneousOptimizer(
            primal_optimizers=primal_optimizer, dual_optimizers=dual_optimizer, cmp=cmp
        )
        for step in range(config.n_steps):
            if step in snapshot_steps:
                snapshots[step] = extract_gm_params(prediction_gm)
            constrained_optimizer.zero_grad()
            # Reconnect the loss to the trainable Cholesky factor: rebuild the
            # covariances from L each step so grads flow loss -> covariances -> L.
            prediction_gm.covariances = (
                lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2)
            )
            roll_out = constrained_optimizer.roll(
                compute_cmp_state_kwargs={
                    "inputs": prediction_gm,
                    "targets": target_gm,
                    "loss_fn": loss_fn,
                }
            )
            loss = roll_out.cmp_state.loss
            assert loss is not None
            augmented_loss_history.append(loss.item())
            with torch.no_grad():
                divergence_history.append(loss_fn(prediction_gm, target_gm).item())
                _record_violations(
                    prediction_gm,
                    target_gm,
                    config.hard_constraints,
                    config.soft_constraints,
                    constraint_history,
                )
    else:
        for step in range(config.n_steps):
            if step in snapshot_steps:
                snapshots[step] = extract_gm_params(prediction_gm)
            primal_optimizer.zero_grad()
            # Reconnect the loss to the trainable Cholesky factor: rebuild the
            # covariances from L each step so grads flow loss -> covariances -> L.
            prediction_gm.covariances = (
                lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2)
            )
            state = cmp.compute_cmp_state(
                inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn
            )
            loss = state.loss
            assert loss is not None
            loss.backward()  # type: ignore[no-untyped-call]
            primal_optimizer.step()
            augmented_loss_history.append(loss.item())
            with torch.no_grad():
                divergence_history.append(loss_fn(prediction_gm, target_gm).item())
                _record_violations(
                    prediction_gm,
                    target_gm,
                    config.hard_constraints,
                    config.soft_constraints,
                    constraint_history,
                )

    prediction_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    return TrainingHistory(
        divergence=divergence_history,
        augmented_loss=augmented_loss_history,
        constraint_violations=constraint_history,
        all_final_params=[extract_gm_params(prediction_gm)],
        snapshots=snapshots,
    )


def run_training_without_roll(
    prediction_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
) -> TrainingHistory:
    """Run LBFGS training to minimise ``loss_fn(prediction_gm, target_gm)``.

    Optimises the weights, means and covariances of ``prediction_gm`` in-place.
    Hard constraints are enforced via Cooper Lagrange multipliers; soft constraints
    are added as penalty terms to the primal loss.

    LBFGS is a quasi-Newton optimiser: each ``step`` runs an inner loop that
    re-evaluates the objective and its gradient at every trial point, which is why
    ``torch.optim.LBFGS.step`` *requires* a ``closure``. Cooper's
    :py:meth:`ConstrainedOptimizer.roll` is incompatible with this — it computes the
    CMP state once and calls ``primal_optimizer.step()`` with no closure (see
    ``CooperOptimizer.primal_step``). We therefore drive the optimisation manually
    and use Cooper only to assemble the primal/dual Lagrangians.

    The scheme is the alternating primal-then-dual update of Cooper's
    ``AlternatingPrimalDualOptimizer``:

    * **Primal phase** (λ fixed): LBFGS minimises the primal Lagrangian
      ``L_primal(x, λ) = f(x) + λᵀ g̃(x)`` (plus the quadratic term for the augmented
      formulation). Cooper detaches λ inside ``compute_primal_weighted_violation``,
      so the closure's ``backward`` only populates gradients on the primal variables —
      the multipliers are never touched during this phase.
    * **Dual phase** (x fixed): recompute the violations at the new ``x`` and take one
      ascent step on λ via the dual Lagrangian ``L_dual(x, λ) = λᵀ g(x).detach()``,
      followed by ``multiplier.post_step_()`` which projects λ ≥ 0 for inequalities.
    """
    formulation_type = (
        AugmentedLagrangian if config.use_augmented_lagrangian else Lagrangian
    )
    cmp = GmOptimizer(
        hard_constraints=config.hard_constraints,
        soft_constraints=config.soft_constraints,
        formulation_type=formulation_type,
        penalty_init=config.penalty_coefficient,
    )
    train_cov = prediction_gm.covariances.requires_grad
    lower_cholesky_raw = (
        (
            torch.linalg.cholesky(prediction_gm.covariances)
            + SIGMA * torch.eye(prediction_gm.dim)
        )
        .detach()
        .requires_grad_(train_cov)
    )
    primal_optimizer = torch.optim.LBFGS(
        [
            p
            for p in (prediction_gm.weights, prediction_gm.means, lower_cholesky_raw)
            if p.requires_grad
        ],
        lr=config.lr_primal,
        max_iter=config.max_iter,
        history_size=config.history_size,
        line_search_fn="strong_wolfe",
    )
    dual_optimizer = (
        torch.optim.Adam(cmp.dual_parameters(), lr=config.lr_dual, maximize=True)
        if config.hard_constraints
        else None
    )

    divergence_history: list[float] = []
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        **{name: [] for name in config.hard_constraints},
        **{name: [] for name in config.soft_constraints},
    }
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}

    def closure() -> torch.Tensor:
        """Re-evaluate the primal Lagrangian and its gradient at the current ``x``.

        Called repeatedly by LBFGS during its inner iterations / line search. With no
        contributing hard constraints ``compute_primal_lagrangian`` returns just
        ``f(x).clone()``, so this same closure also drives the unconstrained case.
        """
        primal_optimizer.zero_grad(set_to_none=True)
        # Rebuild the covariances from the trial Cholesky factor on every closure
        # evaluation so the primal Lagrangian depends on (and back-props into) L.
        prediction_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
            -1, -2
        )
        cmp_state = cmp.compute_cmp_state(
            inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn
        )
        primal_lagrangian_store = cmp_state.compute_primal_lagrangian()
        primal_lagrangian_store.backward()
        # The covariance path (L @ Lᵀ → divergence) can leave a non-contiguous grad on
        # the Cholesky factor; LBFGS flattens grads with .view(-1), which rejects those.
        for p in (prediction_gm.weights, prediction_gm.means, lower_cholesky_raw):
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        assert primal_lagrangian_store.lagrangian is not None
        return primal_lagrangian_store.lagrangian

    for step in range(config.n_steps):
        if step in snapshot_steps:
            snapshots[step] = extract_gm_params(prediction_gm)
        # --- Primal phase: λ fixed, LBFGS (partially) minimises L_primal over x. ---
        # The primal objective shifts whenever λ is updated, so the (s, y) curvature
        # pairs from the previous outer step approximate a stale Hessian — reset them.
        primal_optimizer.state.clear()
        primal_optimizer.step(closure)

        # --- Dual phase: one ascent step on λ using the violations at the new x. ---
        prediction_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
            -1, -2
        )
        cmp_state = cmp.compute_cmp_state(
            inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn
        )
        if dual_optimizer is not None:
            dual_optimizer.zero_grad(set_to_none=True)
            cmp_state.compute_dual_lagrangian().backward()
            dual_optimizer.step()
            # Project the multipliers (λ ≥ 0 for inequalities); the dual Lagrangian's
            # gradient is g(x).detach(), so x is unaffected by this phase.
            for multiplier in cmp.multipliers():
                multiplier.post_step_()

        assert cmp_state.loss is not None
        augmented_loss_history.append(cmp_state.loss.item())
        with torch.no_grad():
            divergence_history.append(loss_fn(prediction_gm, target_gm).item())
            _record_violations(
                prediction_gm,
                target_gm,
                config.hard_constraints,
                config.soft_constraints,
                constraint_history,
            )

    prediction_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    return TrainingHistory(
        divergence=divergence_history,
        augmented_loss=augmented_loss_history,
        constraint_violations=constraint_history,
        all_final_params=[extract_gm_params(prediction_gm)],
        snapshots=snapshots,
    )

def run_training_softmax_without_roll(
    prediction_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
) -> TrainingHistory:
    """Run LBFGS training to minimise ``loss_fn(prediction_gm, target_gm)``.

    Optimises the weights, means and covariances of ``prediction_gm`` in-place.
    Hard constraints are enforced via Cooper Lagrange multipliers; soft constraints
    are added as penalty terms to the primal loss.

    LBFGS is a quasi-Newton optimiser: each ``step`` runs an inner loop that
    re-evaluates the objective and its gradient at every trial point, which is why
    ``torch.optim.LBFGS.step`` *requires* a ``closure``. Cooper's
    :py:meth:`ConstrainedOptimizer.roll` is incompatible with this — it computes the
    CMP state once and calls ``primal_optimizer.step()`` with no closure (see
    ``CooperOptimizer.primal_step``). We therefore drive the optimisation manually
    and use Cooper only to assemble the primal/dual Lagrangians.

    The scheme is the alternating primal-then-dual update of Cooper's
    ``AlternatingPrimalDualOptimizer``:

    * **Primal phase** (λ fixed): LBFGS minimises the primal Lagrangian
      ``L_primal(x, λ) = f(x) + λᵀ g̃(x)`` (plus the quadratic term for the augmented
      formulation). Cooper detaches λ inside ``compute_primal_weighted_violation``,
      so the closure's ``backward`` only populates gradients on the primal variables —
      the multipliers are never touched during this phase.
    * **Dual phase** (x fixed): recompute the violations at the new ``x`` and take one
      ascent step on λ via the dual Lagrangian ``L_dual(x, λ) = λᵀ g(x).detach()``,
      followed by ``multiplier.post_step_()`` which projects λ ≥ 0 for inequalities.
    """
    formulation_type = (
        AugmentedLagrangian if config.use_augmented_lagrangian else Lagrangian
    )
    cmp = GmOptimizer(
        hard_constraints=config.hard_constraints,
        soft_constraints=config.soft_constraints,
        formulation_type=formulation_type,
        penalty_init=config.penalty_coefficient,
    )
    train_cov = prediction_gm.covariances.requires_grad
    lower_cholesky_raw = (
        (
            torch.linalg.cholesky(prediction_gm.covariances)
            + SIGMA * torch.eye(prediction_gm.dim)
        )
        .detach()
        .requires_grad_(train_cov)
    )
    # Softmax reparametrization: weights are the image of an unconstrained
    # ``weights_raw`` under softmax, so they lie on the simplex by construction and
    # need no sum-to-one / positivity hard constraints (see the experiment's
    # constraints map, which omits both).
    train_weights = prediction_gm.weights.requires_grad
    smax_predict = Softmax(dim=0)
    weights_raw = (
        torch.log(prediction_gm.weights).detach().requires_grad_(train_weights)
    )
    primal_optimizer = torch.optim.LBFGS(
        [
            p
            for p in (weights_raw, prediction_gm.means, lower_cholesky_raw)
            if p.requires_grad
        ],
        lr=config.lr_primal,
        max_iter=config.max_iter,
        history_size=config.history_size,
        line_search_fn="strong_wolfe",
    )
    dual_optimizer = (
        torch.optim.Adam(cmp.dual_parameters(), lr=config.lr_dual, maximize=True)
        if config.hard_constraints
        else None
    )

    divergence_history: list[float] = []
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        **{name: [] for name in config.hard_constraints},
        **{name: [] for name in config.soft_constraints},
    }
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}

    def closure() -> torch.Tensor:
        """Re-evaluate the primal Lagrangian and its gradient at the current ``x``.

        Called repeatedly by LBFGS during its inner iterations / line search. With no
        contributing hard constraints ``compute_primal_lagrangian`` returns just
        ``f(x).clone()``, so this same closure also drives the unconstrained case.
        """
        primal_optimizer.zero_grad(set_to_none=True)
        # Rebuild the covariances from the trial Cholesky factor and the weights from
        # the trial raw logits on every closure evaluation so the primal Lagrangian
        # depends on (and back-props into) L and weights_raw.
        prediction_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
            -1, -2
        )
        prediction_gm.weights = smax_predict(weights_raw)
        cmp_state = cmp.compute_cmp_state(
            inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn
        )
        primal_lagrangian_store = cmp_state.compute_primal_lagrangian()
        primal_lagrangian_store.backward()
        # The covariance/weight paths (L @ Lᵀ / softmax → divergence) can leave a
        # non-contiguous grad; LBFGS flattens grads with .view(-1), which rejects those.
        for p in (weights_raw, prediction_gm.means, lower_cholesky_raw):
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        assert primal_lagrangian_store.lagrangian is not None
        return primal_lagrangian_store.lagrangian

    for step in range(config.n_steps):
        if step in snapshot_steps:
            snapshots[step] = extract_gm_params(prediction_gm)
        # --- Primal phase: λ fixed, LBFGS (partially) minimises L_primal over x. ---
        # The primal objective shifts whenever λ is updated, so the (s, y) curvature
        # pairs from the previous outer step approximate a stale Hessian — reset them.
        primal_optimizer.state.clear()
        primal_optimizer.step(closure)

        # --- Dual phase: one ascent step on λ using the violations at the new x. ---
        prediction_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
            -1, -2
        )
        prediction_gm.weights = smax_predict(weights_raw)
        cmp_state = cmp.compute_cmp_state(
            inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn
        )
        if dual_optimizer is not None:
            dual_optimizer.zero_grad(set_to_none=True)
            cmp_state.compute_dual_lagrangian().backward()
            dual_optimizer.step()
            # Project the multipliers (λ ≥ 0 for inequalities); the dual Lagrangian's
            # gradient is g(x).detach(), so x is unaffected by this phase.
            for multiplier in cmp.multipliers():
                multiplier.post_step_()

        assert cmp_state.loss is not None
        augmented_loss_history.append(cmp_state.loss.item())
        with torch.no_grad():
            divergence_history.append(loss_fn(prediction_gm, target_gm).item())
            _record_violations(
                prediction_gm,
                target_gm,
                config.hard_constraints,
                config.soft_constraints,
                constraint_history,
            )


    prediction_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    prediction_gm.weights = (
        smax_predict(weights_raw).detach().requires_grad_(train_weights)
    )
    return TrainingHistory(
        divergence=divergence_history,
        augmented_loss=augmented_loss_history,
        constraint_violations=constraint_history,
        all_final_params=[extract_gm_params(prediction_gm)],
        snapshots=snapshots,
    )

