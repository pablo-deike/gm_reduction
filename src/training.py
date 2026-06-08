"""Training loop for Gaussian Mixture optimization."""

# pyright: reportPrivateImportUsage=false
from dataclasses import dataclass, field
from collections.abc import Callable

import cooper
import torch
from cooper.formulations import AugmentedLagrangian, Lagrangian  # type: ignore[attr-defined]

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.optimizer import GmOptimizer, HardConstraintSpec, SoftConstraintSpec


@dataclass
class TrainingHistory:
    """Parameter snapshots collected during a training run.

    Attributes
    ----------
    all_param_histories
        Per-step GM parameter snapshots from every random initialisation.
        Shape: ``[n_runs][n_steps]``, each entry a dict with keys
        ``"n_components"``, ``"dim"``, ``"weights"``, ``"means"``,
        ``"covariances"`` as nested Python lists so the history pickles
        cleanly.  Collected (not averaged) across runs by
        ``average_histories``.
    target_params
        Target GM parameters in the same format, set by ``run_grid``
        so it is available alongside ``all_param_histories``.
    """

    all_param_histories: list[list[dict]] = field(default_factory=list)
    target_params: dict | None = None
    hard_constraint_names: list[str] = field(default_factory=list)
    soft_constraint_names: list[str] = field(default_factory=list)


def extract_gm_params(gm: GaussianMixture) -> dict:
    """Return GM parameters as a plain-Python dict that pickles cleanly."""
    return {
        "n_components": gm.n_components,
        "dim": gm.dim,
        "weights": gm.weights.detach().tolist(),
        "means": gm.means.detach().tolist(),
        "covariances": gm.covariances.detach().tolist(),
    }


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

    Optimises the parameters of ``prediction_gm`` in-place and records a
    snapshot of the GM parameters after every step.  Hard constraints are
    enforced via Cooper Lagrange multipliers; soft constraints are added as
    penalty terms to the primal loss.
    """
    formulation_type = AugmentedLagrangian if config.use_augmented_lagrangian else Lagrangian
    cmp = GmOptimizer(
        hard_constraints=config.hard_constraints,
        soft_constraints=config.soft_constraints,
        formulation_type=formulation_type,
        penalty_init=config.penalty_coefficient,
    )
    primal_optimizer = torch.optim.Adam(
        [prediction_gm.weights, prediction_gm.means, prediction_gm.lower_cholesky_raw], lr=config.lr_primal
    )
    step_snapshots: list[dict] = []

    if config.hard_constraints:
        dual_optimizer = torch.optim.Adam(cmp.dual_parameters(), lr=config.lr_dual, maximize=True)
        constrained_optimizer = cooper.optim.SimultaneousOptimizer(
            primal_optimizers=primal_optimizer, dual_optimizers=dual_optimizer, cmp=cmp
        )
        for _ in range(config.n_steps):
            constrained_optimizer.zero_grad()
            constrained_optimizer.roll(
                compute_cmp_state_kwargs={
                    "inputs": prediction_gm,
                    "targets": target_gm,
                    "loss_fn": loss_fn,
                }
            )
            with torch.no_grad():
                step_snapshots.append(extract_gm_params(prediction_gm))
    else:
        for _ in range(config.n_steps):
            primal_optimizer.zero_grad()
            state = cmp.compute_cmp_state(inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn)
            loss = state.loss
            assert loss is not None
            loss.backward()  # type: ignore[no-untyped-call]
            primal_optimizer.step()
            with torch.no_grad():
                step_snapshots.append(extract_gm_params(prediction_gm))

    return TrainingHistory(
        all_param_histories=[step_snapshots],
        hard_constraint_names=list(config.hard_constraints),
        soft_constraint_names=list(config.soft_constraints),
    )


def run_training_without_roll(
    prediction_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
) -> TrainingHistory:
    """Run LBFGS training to minimise ``loss_fn(prediction_gm, target_gm)``.

    Optimises the parameters of ``prediction_gm`` in-place and records a
    snapshot of the GM parameters after every step.  Hard constraints are
    enforced via Cooper Lagrange multipliers; soft constraints are added as
    penalty terms to the primal loss.

    Each outer step performs multiple primal line-search iterations via LBFGS
    (updating weights/means) followed by a single dual step (updating multipliers).
    """
    formulation_type = AugmentedLagrangian if config.use_augmented_lagrangian else Lagrangian
    cmp = GmOptimizer(
        hard_constraints=config.hard_constraints,
        soft_constraints=config.soft_constraints,
        formulation_type=formulation_type,
        penalty_init=config.penalty_coefficient,
    )
    primal_optimizer = torch.optim.LBFGS(
        [prediction_gm.weights, prediction_gm.means, prediction_gm.covariances],
        lr=config.lr_primal,
        max_iter=config.max_iter,
        history_size=config.history_size,
        line_search_fn=None,
    )
    step_snapshots: list[dict] = []

    def closure() -> torch.Tensor:
        primal_optimizer.zero_grad()
        cmp_state = cmp.compute_cmp_state(
            inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn
        )
        primal_lagrangian = cmp_state.compute_primal_lagrangian()
        primal_lagrangian.backward()
        assert primal_lagrangian.lagrangian is not None
        return primal_lagrangian.lagrangian

    if config.hard_constraints:
        dual_optimizer = torch.optim.Adam(cmp.dual_parameters(), lr=config.lr_dual, maximize=True)
        constrained_optimizer = cooper.optim.SimultaneousOptimizer(
            primal_optimizers=primal_optimizer, dual_optimizers=dual_optimizer, cmp=cmp
        )
        for _ in range(config.n_steps):
            # λ just changed, so old (s,y) curvature pairs are stale — reset history.
            primal_optimizer.state.clear()
            primal_optimizer.step(closure)

            dual_optimizer.zero_grad()
            cmp_state = cmp.compute_cmp_state(
                inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn
            )
            dual_lagrangian = cmp_state.compute_dual_lagrangian()
            dual_lagrangian.backward()
            constrained_optimizer.dual_step()

            with torch.no_grad():
                step_snapshots.append(extract_gm_params(prediction_gm))
    else:
        for _ in range(config.n_steps):
            primal_optimizer.zero_grad()
            state = cmp.compute_cmp_state(inputs=prediction_gm, targets=target_gm, loss_fn=loss_fn)
            loss = state.loss
            assert loss is not None
            loss.backward()  # type: ignore[no-untyped-call]
            primal_optimizer.step(closure)
            with torch.no_grad():
                step_snapshots.append(extract_gm_params(prediction_gm))

    return TrainingHistory(
        all_param_histories=[step_snapshots],
        hard_constraint_names=list(config.hard_constraints),
        soft_constraint_names=list(config.soft_constraints),
    )
