"""Training loop for Gaussian Mixture optimization."""

# pyright: reportPrivateImportUsage=false
from dataclasses import dataclass, field
from collections.abc import Callable, Sequence
import copy
import math

import cooper
import numpy as np
import torch
from scipy.optimize import minimize
from torch.nn import Softmax
from cooper.formulations import AugmentedLagrangian, Lagrangian  # type: ignore[attr-defined]
from cooper.penalty_coefficients import (  # type: ignore[attr-defined]
    MultiplicativePenaltyCoefficientUpdater,
)

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.optimizer import GmOptimizer, HardConstraintSpec, SoftConstraintSpec

from src.moments import moment_distances, overall_moments, target_reference
from src.normalization import dimensionless, target_energy
from src.reduction.ise import nise

# Jitter on a *trainable* Cholesky diagonal in the gradient loops. A frozen covariance
# gets none: freezing means the run keeps exactly the components it was given. SLSQP
# adds none either (see `run_training_slsqp`).
SIGMA = 1e-4

#: The reduced-GM tensors a run may optimise. Every loop below takes its parameter
#: list from ``requires_grad``, so this is also the vocabulary of ``set_trainable``.
TRAINABLE_PARAMS: tuple[str, ...] = ("weights", "means", "covariances")

# Name of Cooper's ``ConstraintType.INEQUALITY``; ``run_training_unrolled`` compares
# against it by name so its loop body does not import Cooper.
INEQUALITY = "INEQUALITY"


@dataclass
class TrainingHistory:
    r"""Per-step metrics collected during a training run.

    Attributes
    ----------
    divergence
        Bare divergence at each step (no constraint penalties).
    normalized_divergence
        The same divergence at each step, made dimensionless against the
        target's own energy (:mod:`src.normalization`): ``0`` for a perfect
        match, ``1`` at that divergence's worst case, so the curve is comparable
        across ``dim``, ``loss_fn`` and target generator.
        ``NaN`` throughout for a divergence with no dimensionless form
        (``jr2``). Reported only — the loops still optimise and early-stop on
        ``divergence``.
    nise
        Normalised ISE at each step (:func:`src.reduction.ise.nise`),
        ``\mathrm{ISE} / (J_{NN} + J_{LL})``. Recorded whatever the run trains on,
        which is the point of it: ``normalized_divergence`` is the trained loss made
        dimensionless and so means a different thing in a ``cs`` run than in an
        ``l2`` one, while this is the same number for every run and the same one
        :mod:`src.run_classical` reports for Runnalls, GMRC and COWA — so a gradient
        curve and a classical merge can be read on one axis. Not the dimensionless
        ISE of :mod:`src.normalization` either, which divides by ``J_{NN}`` alone;
        this denominator moves with the reduced mixture. Reported only, like the
        moment distances.
    augmented_loss
        Total loss including soft-constraint penalties at each step.
    mean_mahalanobis
        Mahalanobis distance at each step between the *overall* mean of the
        reduced mixture and that of the target, whitened by the target's own
        overall covariance (:mod:`src.moments`). Dimensionless and invariant
        under any affine map of the state space, so it is comparable across
        ``dim``, ``loss_fn`` and target generator; ``0`` for a perfect match.
        Not the same as the ``first_moment`` constraint violation, which is an
        unwhitened component-wise residual in the units of the space.
    cov_riemannian
        Affine-invariant Riemannian (geodesic) distance at each step between the
        overall covariances of the reduced mixture and the target,
        ``\sqrt{\sum_i \log^2 \lambda_i}`` over the generalized eigenvalues.
        ``0`` for a perfect match, symmetric in the two mixtures, and it scores
        ``2\Sigma`` and ``\Sigma / 2`` identically — which a Frobenius difference
        does not. Reported only, like ``mean_mahalanobis``: the loops still
        optimise and early-stop on ``divergence``.
    steps_run
        Number of states recorded before the early stop -- the untrained start plus
        each update taken -- counted *before* the histories are right-padded back to
        ``config.n_steps``. Equal to ``config.n_steps`` when the run used its whole
        budget, so a smaller value is the signal that the divergence plateaued early.
        Every loop records the same way (:func:`_record_state`): index 0 is the start,
        and the last recorded state is exactly the mixture in ``all_final_params``.
    collapsed_at
        The step whose state could not be evaluated because a covariance collapsed
        (:func:`_roll_back`), or ``None``. The run stopped there on its last good
        state, so ``steps_run == collapsed_at`` -- an early stop that is *not* a
        converged one. Per run only: ``average_histories`` leaves it ``None`` and
        keeps each run's in ``init_histories``.
    constraint_violations
        Per-step violation magnitude for each named constraint.
        Hard constraints: sum of positive (violated) constraint values.
        Soft constraints: raw penalty value.
    penalty_coefficients
        Per-step value of the augmented-Lagrangian penalty \rho for each hard
        constraint, recorded *before* that step's schedule update so the value
        is the one actually in force during the step. Empty unless the run used
        ``use_augmented_lagrangian`` (the plain Lagrangian has no \rho); a flat
        series means ``penalty_growth_factor`` left the schedule switched off.
    all_final_params
        Final reduced GM parameters from every random initialisation,
        each stored as ``{"n_components", "dim", "weights", "means",
        "covariances"}`` with values as nested Python lists so the history
        serialises to Parquet as plain data.  One entry per run; concatenated
        across runs by ``average_histories``.
    all_init_params
        Step-0 reduced GM parameters -- the mixture training actually started
        from -- one entry per initialisation, ordered like ``all_final_params``
        and in the same format. Set by ``run_grid`` after aggregation.
    all_cold_init_params
        Step-0 parameters *before* a warm start replaced them, i.e. the draw
        ``init_gen`` produced. Recorded but never trained, so the run carries both
        starting points and the gap between them is readable without a rerun.
        Empty unless the run used a warm start, in which case it has exactly one
        entry (a warm start is deterministic, so ``n_inits`` does not apply).
    target_params
        Target GM parameters in the same format, set by ``run_grid``
        after aggregation so it is available alongside
        ``all_final_params`` for moment comparisons.
    snapshots
        Reduced GM parameters captured mid-run, keyed by step index, for
        the steps requested in ``TrainingConfig.snapshot_steps`` (empty when
        none were requested). Each value has the same shape as an
        ``all_final_params`` entry. Used by the interactive demos in
        ``src.toy`` to visualise how the reduced density evolves.
    best
        The best iterate the run passed through — ``{step, divergence,
        violation, feasible, params}`` — or empty unless
        ``TrainingConfig.feasible_tolerance`` asked for it (:func:`_keep_best`).
    init_bests, init_histories
        One ``best`` and one whole history per initialisation, set only by
        ``average_histories`` and ordered like ``all_final_params``. Averaging
        discards ``best`` and flattens the runs, yet a mean names no run that
        happened; these keep the originals so a caller can pick the best *across*
        initialisations (:func:`best_key`) and report a real mixture. In memory
        only — nothing serialises them, so the Parquet schema is unaffected.
    solver_result
        How :func:`run_training_slsqp` terminated -- ``{success, status, message,
        nit, nfev, njev, ftol}`` -- or ``None`` for the gradient loops, which stop on
        their own rules. In memory only, like ``init_histories``.
    """

    divergence: list[float]
    normalized_divergence: list[float]
    augmented_loss: list[float]
    mean_mahalanobis: list[float] = field(default_factory=list)
    cov_riemannian: list[float] = field(default_factory=list)
    nise: list[float] = field(default_factory=list)
    steps_run: int = 0
    collapsed_at: int | None = None
    constraint_violations: dict[str, list[float]] = field(default_factory=dict)
    penalty_coefficients: dict[str, list[float]] = field(default_factory=dict)
    all_final_params: list[dict] = field(default_factory=list)
    all_init_params: list[dict] = field(default_factory=list)
    all_cold_init_params: list[dict] = field(default_factory=list)
    target_params: dict | None = None
    snapshots: dict[int, dict] = field(default_factory=dict)
    best: dict = field(default_factory=dict)
    init_bests: list[dict] = field(default_factory=list)
    init_histories: list["TrainingHistory"] = field(default_factory=list)
    solver_result: dict | None = None


def set_trainable(
    gm: GaussianMixture, trainable: Sequence[str] | None
) -> GaussianMixture:
    """Restrict, in place, which of ``gm``'s tensors the training loops may optimise.

    ``GaussianMixture`` marks all three parameter tensors ``requires_grad``, and every
    loop below builds its optimiser's parameter list by filtering on that flag, so
    clearing it here is the whole of freezing. ``trainable=None`` is the historical
    "optimise everything" behaviour and returns ``gm`` untouched.

    Freezing the means and covariances leaves the weights as the only free parameters,
    which is the *convex* reduction problem: unlike the full problem its global optimum
    is computable exactly (``src.reduction.weights``).
    """
    if trainable is None:
        return gm
    for param in TRAINABLE_PARAMS:
        getattr(gm, param).requires_grad_(param in trainable)
    return gm


def extract_gm_params(gm: GaussianMixture) -> dict:
    """Return GM parameters as a plain-Python dict, ready for Parquet via ``results_io``."""
    return {
        "n_components": gm.n_components,
        "dim": gm.dim,
        "weights": gm.weights.detach().tolist(),
        "means": gm.means.detach().tolist(),
        "covariances": gm.covariances.detach().tolist(),
    }


def _loss_stagnated(
    history: list[float], *, window: int = 3, rel_tol: float = 1e-6
) -> bool:
    """True once the divergence has stopped improving.

    Compares the most recent ``window`` divergences against the ``window``
    immediately before them, pairwise; when every pair matches to ``rel_tol``
    the run has plateaued and training can stop early. Returns ``False`` until
    at least ``2 * window`` steps have been recorded, so short runs (the LBFGS
    loops default to ``n_steps = 50``) still get a few real iterations in.
    """
    if len(history) < 2 * window:
        return False
    recent, earlier = history[-window:], history[-2 * window : -window]
    return all(math.isclose(x, y, rel_tol=rel_tol) for x, y in zip(recent, earlier))


def _divergence_settled(
    history: list[float], *, window: int, min_abs_change: float
) -> bool:
    """True once the mean divergence over the last ``window`` steps differs from the
    ``window`` before it by less than ``min_abs_change``.

    Comparing window means rather than pairs of steps (``_loss_stagnated``) keeps the
    oscillation of a primal-dual run from resetting the test. Needs ``2 * window``
    samples; a window of ``0`` never fires ("no early stop").
    """
    if window <= 0 or len(history) < 2 * window:
        return False
    recent = sum(history[-window:]) / window
    earlier = sum(history[-2 * window : -window]) / window
    return abs(earlier - recent) < min_abs_change


def _should_stop(
    history: list[float], config: "TrainingConfig", rel_tol: float
) -> bool:
    """Early-stop test: ``min_abs_change`` opts into ``_divergence_settled``, else the
    pairwise plateau test every experiment and search already uses."""
    if config.min_abs_change is not None:
        return _divergence_settled(
            history,
            window=config.stagnation_window,
            min_abs_change=config.min_abs_change,
        )
    return _loss_stagnated(history, window=config.stagnation_window, rel_tol=rel_tol)


def best_key(best: dict) -> tuple[bool, float]:
    """Sort key for "the better iterate"; smaller is better.

    Feasible first, then lowest ``objective`` among feasible ones, then least-violating
    among those that never were. Shared so the rule is stated once: :func:`_keep_best`
    applies it within a run, and ``src.refine`` applies it *across* the runs of a cell
    to pick which initialisation's iterate the row reports. It is also the search's
    rule across trials (:func:`src.search_core.rank_trials`).
    """
    return (
        not best["feasible"],
        best["objective"] if best["feasible"] else best["violation"],
    )


def _soft_penalty(
    weights: dict[str, float], constraint_history: dict[str, list[float]]
) -> float:
    r"""``\sum_i w_i P_i`` at the latest recorded step, over the soft constraints in ``weights``."""
    return sum(w * constraint_history[name][-1] for name, w in weights.items())


def _keep_best(
    best: dict,
    config: "TrainingConfig",
    gm: GaussianMixture,
    divergence_history: list[float],
    constraint_history: dict[str, list[float]],
) -> None:
    """Keep this step in ``best`` if it beats what is there: feasible (every hard
    violation within ``config.feasible_tolerance``) first, then lowest objective;
    least-violating when nothing is ever feasible, with ``best["feasible"]`` saying so.

    The objective is the divergence plus each soft penalty weighted by
    ``config.objective_weights`` -- the run's own soft weights unless a caller set the
    search's (``src.refine`` does) -- and the bare divergence with no soft constraint.

    The violations oscillate on a plateau, so the step a run stops on is arbitrary and
    is often worse and less feasible than one it already passed. No-op unless
    ``feasible_tolerance`` is set. Called where the histories are recorded, so the
    snapshot is the state they describe.

    The untrained start is never a candidate. It usually sits on the simplex, so under
    "feasible first" it would beat every trained iterate of a run that never regains
    feasibility. Every loop records it at step 0, so step 0 is skipped here.
    """
    if config.feasible_tolerance is None or len(divergence_history) < 2:
        return
    violation = max(
        (constraint_history[n][-1] for n in config.hard_constraints), default=0.0
    )
    divergence = divergence_history[-1]
    feasible = violation <= config.feasible_tolerance
    weights = (
        config.objective_weights
        if config.objective_weights is not None
        else {name: spec.weight for name, spec in config.soft_constraints.items()}
    )
    candidate = {
        "divergence": divergence,
        "objective": divergence + _soft_penalty(weights, constraint_history),
        "violation": violation,
        "feasible": feasible,
    }
    # `>=` keeps the earliest of equally good iterates, as the explicit comparison it
    # replaces did: a tie is not an improvement.
    if best and best_key(candidate) >= best_key(best):
        return
    best.update(
        **candidate,
        step=len(divergence_history) - 1,
        params=extract_gm_params(gm),
    )


def _record_state(  # noqa: PLR0913
    reduced_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: "TrainingConfig",
    *,
    energy: float,
    reference: tuple[torch.Tensor, torch.Tensor],
    cmp: GmOptimizer | None,
    best: dict,
    divergence: list[float],
    normalized: list[float],
    mean_distances: list[float],
    cov_distances: list[float],
    nise_values: list[float],
    augmented: list[float],
    constraints: dict[str, list[float]],
    penalties: dict[str, list[float]],
) -> None:
    r"""Record one state -- the one *entering* a step -- in every per-step series.

    The one recording routine of every loop, so all solvers share one convention:
    index 0 is the untrained start, index ``t`` the state after ``t`` updates, and a
    loop takes no update after its last record, so the mixture it returns is exactly
    the last state recorded. ``\rho`` is recorded as the value in force for the update
    that follows. Called under ``torch.no_grad``.
    """
    raw = loss_fn(reduced_gm, target_gm).item()
    divergence.append(raw)
    normalized.append(dimensionless(loss_fn, raw, energy))
    # Equal to `raw` in a `nise` run. Otherwise not derivable from `raw`, nor from
    # `energy` -- its denominator carries the reduced mixture's own energy, so it moves.
    nise_values.append(float(nise(target_gm, reduced_gm)))
    _record_moment_distances(reduced_gm, reference, mean_distances, cov_distances)
    _record_violations(
        reduced_gm,
        target_gm,
        config.hard_constraints,
        config.soft_constraints,
        constraints,
    )
    _record_augmented(raw, config.soft_constraints, constraints, augmented)
    if cmp is not None:
        _record_penalties(cmp, penalties)
    _keep_best(best, config, reduced_gm, divergence, constraints)


def _last_step(
    step: int, divergence: list[float], config: "TrainingConfig", rel_tol: float
) -> bool:
    """True when the state just recorded is the run's last: the budget is spent or the
    divergence has settled. Checked *before* the update, so none follows the last record."""
    return step == config.n_steps - 1 or _should_stop(divergence, config, rel_tol)


def _right_pad(series: list[float], length: int) -> None:
    """Repeat the last value until ``series`` has ``length`` entries.

    No-op when ``series`` is empty or already at least ``length`` long. Used to
    restore the full ``n_steps`` length after an early stop so every run in a
    grid sweep stays stackable by ``average_histories``.
    """
    if series and len(series) < length:
        series.extend([series[-1]] * (length - len(series)))


def _checkpoint(record: dict, params: Sequence[torch.Tensor]) -> dict:
    """The state just recorded -- how many records exist, and the raw parameters then.

    Taken right after every complete :func:`_record_state`, so :func:`_roll_back` has
    a state to return to that the histories already describe.
    """
    return {
        "length": len(record["divergence"]),
        "params": [p.detach().clone() for p in params],
    }


def _roll_back(
    checkpoint: dict | None,
    record: dict,
    params: Sequence[torch.Tensor],
    snapshots: dict[int, dict],
    error: torch.linalg.LinAlgError,
) -> int:
    r"""Return a run to its last complete record after a Cholesky failure; the step it failed on.

    A component whose covariance collapses leaves ``L L^T`` singular in float32 -- the
    ``SIGMA`` added to ``L`` at the start does not stop the optimiser walking a diagonal
    entry back to 0 -- and the next Gram build raises. It surfaces wherever a Cholesky
    of ``\Sigma_i + \Sigma_j`` is taken next: the loss in :func:`_record_state`, or the
    update itself, where LBFGS may already have moved the parameters to a trial point.

    Either way the run stops as if it had stopped early, on the last state it recorded:
    the parameters are restored to that state, and whatever the failed record appended
    before raising is dropped, so every series has the same length and ``finals`` is
    still the last recorded state. The iterates before the collapse, and the best one
    among them, are kept. A failure before anything was recorded is the starting
    mixture itself, not a collapse, and is re-raised.
    """
    if checkpoint is None:
        raise error
    length = checkpoint["length"]
    with torch.no_grad():
        for param, saved in zip(params, checkpoint["params"], strict=True):
            param.copy_(saved)
    for series in (
        record["divergence"],
        record["normalized"],
        record["mean_distances"],
        record["cov_distances"],
        record["nise_values"],
        record["augmented"],
        *record["constraints"].values(),
        *record["penalties"].values(),
    ):
        del series[length:]
    for step in [s for s in snapshots if s >= length]:
        del snapshots[step]
    print(f"    covariance collapsed at step {length}; stopped on step {length - 1}")
    return length


def _record_moment_distances(
    reduced_gm: GaussianMixture,
    reference: tuple[torch.Tensor, torch.Tensor],
    mean_distances: list[float],
    cov_distances: list[float],
) -> None:
    """Append this step's standardized moment distances (:mod:`src.moments`)."""
    mean_distance, cov_distance = moment_distances(
        reference,
        *overall_moments(reduced_gm.weights, reduced_gm.means, reduced_gm.covariances),
    )
    mean_distances.append(mean_distance)
    cov_distances.append(cov_distance)


def _record_violations(
    reduced_gm: GaussianMixture,
    target_gm: GaussianMixture,
    hard_specs: dict[str, HardConstraintSpec],
    soft_specs: dict[str, SoftConstraintSpec],
    violations: dict[str, list[float]],
) -> None:
    for name, spec in hard_specs.items():
        values = spec.fn(reduced_gm, target_gm)
        # An inequality is g(x) <= 0, so only the positive part is a violation and
        # the clamp is a relu — the two-sided encodings put the other direction in
        # their own entry, so the sum is still the full L1. An equality is
        # h(x) == 0, violated in both directions and with no mirrored entry to
        # restore the negative half, so clamping there would record an undershoot
        # as zero. Same branch as the dual projection in ``run_training_unrolled``.
        violations[name].append(
            values.clamp(min=0).sum().item()
            if spec.constraint_type.name == INEQUALITY
            else values.abs().sum().item()
        )
    for name, spec in soft_specs.items():
        violations[name].append(spec.fn(reduced_gm, target_gm).item())


def _record_augmented(
    raw: float,
    soft_specs: dict[str, SoftConstraintSpec],
    constraint_history: dict[str, list[float]],
    augmented: list[float],
) -> None:
    """Append the divergence plus the weighted soft penalties just recorded.

    Exactly ``GmOptimizer.compute_cmp_state``'s ``loss`` at the recorded state, built from
    values already in hand, so it needs no extra forward pass and every loop records it
    at the same state as the divergence.
    """
    augmented.append(
        raw
        + _soft_penalty(
            {name: spec.weight for name, spec in soft_specs.items()}, constraint_history
        )
    )


def _penalty_history(cmp: GmOptimizer) -> dict[str, list[float]]:
    r"""Empty per-constraint \rho series, for the hard constraints that carry a penalty.

    Only the augmented Lagrangian attaches a ``penalty_coefficient`` to its
    constraints, so this is empty for the plain Lagrangian and there is nothing
    to record or update.
    """
    return {
        name: []
        for name, constraint in cmp.hard_constraints.items()
        if constraint.penalty_coefficient is not None
    }


def _record_penalties(cmp: GmOptimizer, penalties: dict[str, list[float]]) -> None:
    r"""Append the current \rho of every tracked hard constraint."""
    for name in penalties:
        penalties[name].append(
            cmp.hard_constraints[name].penalty_coefficient().item()  # type: ignore[misc]
        )


def _make_penalty_updater(
    config: "TrainingConfig",
) -> MultiplicativePenaltyCoefficientUpdater | None:
    r"""The \rho schedule for this config, or ``None`` when it is switched off.

    Cooper's multiplicative updater (Nocedal & Wright, Algorithm 17.4) multiplies \rho
    by ``penalty_growth_factor`` on every step where a constraint's violation still
    exceeds ``penalty_violation_tolerance``, and leaves it alone once the constraint
    is satisfied to tolerance. ``has_restart=False`` keeps the growth monotone —
    with a restart, \rho would snap back to its initial value the moment an inequality
    became feasible, which for weights hovering on the simplex boundary means it
    never accumulates.

    A ``penalty_growth_factor`` of 1.0 (the default) is the previous behaviour:
    \rho stays at ``penalty_coefficient`` for the whole run.
    """
    if not config.use_augmented_lagrangian or config.penalty_growth_factor == 1.0:
        return None
    return MultiplicativePenaltyCoefficientUpdater(
        growth_factor=config.penalty_growth_factor,
        violation_tolerance=config.penalty_violation_tolerance,
        has_restart=False,
    )


@dataclass
class TrainingConfig:
    r"""
    Hyperparameters for ``run_training``.
        Parameters
    ----------
    hard_constraints
        Dictionary mapping constraint names to specifications for hard constraints enforced via Cooper Lagrange multipliers.
    soft_constraints
        Dictionary mapping constraint names to specifications for soft constraints added as penalty terms to the primal loss.
    snapshot_steps
        Optional list of step indices at which to record the reduced GM's parameters into ``TrainingHistory.snapshots`` (captured at the start of the step, so index 0 is the initial state). ``None`` records nothing. Used only by the interactive demos.
    n_steps
        Number of states to record: the untrained start plus ``n_steps - 1`` updates. No update follows the last record, so the returned mixture is the last state recorded.
    lr_primal
        Learning rate for the primal optimizer (optimizing the Gaussian mixture parameters).
    lr_dual
        Learning rate for the dual optimizer (optimizing the Cooper Lagrange multipliers). Ignored if no hard constraints are specified.
    max_iter
        Maximum number of iterations for the inner optimization loop when using Cooper's method. Used for LFBGS solver
    history_size
        Number of past constraint violation values to store for the LFBGS solver. Ignored if not using the LFBGS solver.
    penalty_coefficient
        Initial value of the augmented-Lagrangian quadratic penalty \rho. Ignored unless ``use_augmented_lagrangian``.
    penalty_growth_factor
        Multiplier applied to \rho on each step where a constraint is still violated by more than ``penalty_violation_tolerance`` (Nocedal & Wright, Algorithm 17.4). ``1.0`` (the default) holds \rho constant, which is the behaviour of a run with no schedule; a value like ``1.05`` grows \rho until the constraint binds. Ignored unless ``use_augmented_lagrangian``.
    penalty_violation_tolerance
        Violation below which a constraint counts as satisfied and its \rho stops growing.
    stagnation_window
        Half-width of the early-stop window: training stops once the last ``stagnation_window`` recorded divergences each match the ``stagnation_window`` before them to ``rel_tol`` (see ``_loss_stagnated``). The check only engages after ``2 * stagnation_window`` steps, so a larger window both smooths the plateau test and guarantees more real iterations before any early stop. Pass it through ``experiments.yaml`` / ``src.run --stagnation-window`` for CLI sweeps or set it directly on the config in a notebook.
    min_abs_change
        Opt in to :func:`_divergence_settled`: stop once the divergence's window mean moves by less than this, absolutely. ``None`` keeps the pairwise plateau test, so existing experiments and searches are unaffected. Used by :mod:`src.refine`.
    feasible_tolerance
        Opt in to :func:`_keep_best`: track the best iterate the run passes through, counting a step feasible when every hard violation is within this. ``None`` records nothing. Used by :mod:`src.refine`.
    objective_weights
        Weight of each soft penalty in the best-iterate objective (:func:`_keep_best`). ``None`` uses the run's own soft weights; :mod:`src.refine` sets the base experiment's ``lambda`` so a run ranks its iterates exactly as the search ranked trials.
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
    penalty_growth_factor: float = 1.0
    penalty_violation_tolerance: float = 1e-4
    stagnation_window: int = 3
    min_abs_change: float | None = None
    feasible_tolerance: float | None = None
    objective_weights: dict[str, float] | None = None


def run_training(
    reduced_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
    rel_tol: float = 1e-6,
) -> TrainingHistory:
    """Run gradient-descent training to minimise ``loss_fn(reduced_gm, target_gm)``.

    Optimises the weights, means and covariances of ``reduced_gm`` in-place. The
    covariances are reparametrised by a lower-Cholesky factor ``L`` (so the loss is a
    function of ``L @ L^T``, keeping the matrices positive-definite); ``L`` is the
    quantity Adam actually updates. Hard constraints are enforced via Cooper Lagrange
    multipliers; soft constraints are added as penalty terms to the primal loss.

    Constraint violation magnitudes are recorded automatically at every step:
    hard constraints store the sum of positive (violated) constraint values,
    soft constraints store the raw penalty value.

    Training stops early once the divergence plateaus: when the last
    ``config.stagnation_window`` recorded divergences each match the
    ``config.stagnation_window`` before them to ``rel_tol`` (see ``_loss_stagnated``).
    Every per-step history is then right-padded with its last value back to
    ``config.n_steps`` so grid runs stay stackable by ``average_histories``.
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
    train_cov = reduced_gm.covariances.requires_grad
    lower_cholesky_raw = (
        (
            torch.linalg.cholesky(reduced_gm.covariances)
            + (SIGMA * torch.eye(reduced_gm.dim) if train_cov else 0.0)
        )
        .detach()
        .requires_grad_(train_cov)
    )  # [n_components, dim, dim]
    primal_optimizer = torch.optim.Adam(
        [
            p
            for p in (reduced_gm.weights, reduced_gm.means, lower_cholesky_raw)
            if p.requires_grad
        ],
        lr=config.lr_primal,
    )
    divergence_history: list[float] = []
    best: dict = {}
    normalized_history: list[float] = []
    mean_distance_history: list[float] = []
    cov_distance_history: list[float] = []
    nise_history: list[float] = []
    # Constant for the whole run, so the dimensionless curve costs one Gram build
    # here and the moment distances one Cholesky, and nothing per step
    # (``src.normalization``, ``src.moments``).
    energy = target_energy(target_gm)
    reference = target_reference(
        *overall_moments(target_gm.weights, target_gm.means, target_gm.covariances)
    )
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        **{name: [] for name in config.hard_constraints},
        **{name: [] for name in config.soft_constraints},
    }
    penalty_history = _penalty_history(cmp)
    penalty_updater = _make_penalty_updater(config)
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}
    # Every series `_record_state` appends to, bundled once for the loop below.
    record = {
        "energy": energy,
        "reference": reference,
        "cmp": cmp,
        "best": best,
        "divergence": divergence_history,
        "normalized": normalized_history,
        "mean_distances": mean_distance_history,
        "cov_distances": cov_distance_history,
        "nise_values": nise_history,
        "augmented": augmented_loss_history,
        "constraints": constraint_history,
        "penalties": penalty_history,
    }

    # What `_roll_back` restores on a collapse; the covariances (and softmax weights)
    # are rebuilt from these after the loop either way.
    params = (reduced_gm.weights, reduced_gm.means, lower_cholesky_raw)
    checkpoint: dict | None = None
    collapsed_at: int | None = None
    try:
        if config.hard_constraints:
            dual_optimizer = torch.optim.Adam(
                cmp.dual_parameters(), lr=config.lr_dual, maximize=True
            )
            constrained_optimizer = cooper.optim.SimultaneousOptimizer(
                primal_optimizers=primal_optimizer,
                dual_optimizers=dual_optimizer,
                cmp=cmp,
            )
            for step in range(config.n_steps):
                if step in snapshot_steps:
                    snapshots[step] = extract_gm_params(reduced_gm)
                constrained_optimizer.zero_grad()
                # Reconnect the loss to the trainable Cholesky factor: rebuild the
                # covariances from L each step so grads flow loss -> covariances -> L.
                reduced_gm.covariances = (
                    lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2)
                )
                with torch.no_grad():
                    _record_state(reduced_gm, target_gm, loss_fn, config, **record)
                checkpoint = _checkpoint(record, params)
                if _last_step(step, divergence_history, config, rel_tol):
                    break
                roll_out = constrained_optimizer.roll(
                    compute_cmp_state_kwargs={
                        "inputs": reduced_gm,
                        "targets": target_gm,
                        "loss_fn": loss_fn,
                    }
                )
                if penalty_updater is not None:
                    penalty_updater.step(roll_out.cmp_state.observed_constraints)
        else:
            for step in range(config.n_steps):
                if step in snapshot_steps:
                    snapshots[step] = extract_gm_params(reduced_gm)
                primal_optimizer.zero_grad()
                # Reconnect the loss to the trainable Cholesky factor: rebuild the
                # covariances from L each step so grads flow loss -> covariances -> L.
                reduced_gm.covariances = (
                    lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2)
                )
                with torch.no_grad():
                    _record_state(reduced_gm, target_gm, loss_fn, config, **record)
                checkpoint = _checkpoint(record, params)
                if _last_step(step, divergence_history, config, rel_tol):
                    break
                state = cmp.compute_cmp_state(
                    inputs=reduced_gm, targets=target_gm, loss_fn=loss_fn
                )
                state.loss.backward()  # type: ignore[no-untyped-call]
                primal_optimizer.step()
    except torch.linalg.LinAlgError as error:
        collapsed_at = _roll_back(checkpoint, record, params, snapshots, error)

    steps_run = len(divergence_history)
    for series in (
        divergence_history,
        normalized_history,
        mean_distance_history,
        cov_distance_history,
        nise_history,
        augmented_loss_history,
        *constraint_history.values(),
        *penalty_history.values(),
    ):
        _right_pad(series, config.n_steps)

    reduced_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    return TrainingHistory(
        divergence=divergence_history,
        normalized_divergence=normalized_history,
        mean_mahalanobis=mean_distance_history,
        cov_riemannian=cov_distance_history,
        nise=nise_history,
        augmented_loss=augmented_loss_history,
        steps_run=steps_run,
        collapsed_at=collapsed_at,
        constraint_violations=constraint_history,
        penalty_coefficients=penalty_history,
        all_final_params=[extract_gm_params(reduced_gm)],
        best=best,
        snapshots=snapshots,
    )


def run_training_unrolled(
    prediction_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
    rel_tol: float = 1e-6,
) -> TrainingHistory:
    r"""``run_training`` with the Cooper machinery written out by hand.

    Step-for-step equivalent of :py:func:`run_training` for the plain **Lagrangian**
    formulation with simultaneous Adam updates (``SimultaneousOptimizer``), but
    without calling Cooper: the multipliers are ordinary tensors held in this
    function and the Lagrangians are assembled inline. Only the constraint *specs*
    still come from ``gmtorch`` (and their ``constraint_type`` is a Cooper enum, of
    which we read the name only) — everything Cooper *does* is unrolled here.

    What each block replaces
    ------------------------
    * ``GmOptimizer.compute_cmp_state`` -> ``loss`` (divergence + weighted soft
      penalties) and the ``violations`` dict ``g(x)``. Every hard-constraint ``fn``
      returns a 1-D tensor of length ``spec.num_constraints``, which is the shape of
      the corresponding multiplier.
    * ``DenseMultiplier`` -> one ``torch.zeros(num_constraints)`` leaf per hard
      constraint (Cooper also initialises multipliers at zero). Cooper's
      ``forward`` returns ``clone(weight)``; cloning only matters for autograd
      bookkeeping inside its module, so we use the leaves directly.
    * ``CMPState.compute_primal_lagrangian`` (``Lagrangian`` formulation) ->
      ``L_primal(x, \lambda) = f(x) + \lambda.detach()^T g(x)``. Detaching \lambda is
      what Cooper's ``compute_primal_weighted_violation`` does, so this ``backward``
      only writes gradients on the primal variables.
    * ``CMPState.compute_dual_lagrangian`` ->
      ``L_dual(x, \lambda) = \lambda^T g(x).detach()``, whose gradient w.r.t. \lambda
      is exactly ``g(x)``. Cooper drops the loss term here because it does not depend
      on \lambda.
    * ``SimultaneousOptimizer.roll`` -> both Lagrangians are built from the *same*
      ``CMPState`` (i.e. at the same ``x_t``, ``\lambda_t``), both backward passes run,
      and only then do the primal and dual steps happen — that simultaneity is the
      whole content of the "simultaneous" scheme.
    * ``ConstrainedOptimizer.dual_step`` -> ``dual_optimizer.step()`` (Adam with
      ``maximize=True``, i.e. gradient *ascent* on \lambda) followed by
      ``ExplicitMultiplier.post_step_``, which projects \lambda \geq 0 for inequality
      constraints and leaves equality multipliers unconstrained.

    Raises
    ------
    NotImplementedError
        If ``config.use_augmented_lagrangian`` is set; only the plain Lagrangian is
        unrolled so far.
    """
    if config.use_augmented_lagrangian:
        raise NotImplementedError(
            "run_training_unrolled only implements the plain Lagrangian; "
            "use run_training for the augmented formulation."
        )

    train_cov = prediction_gm.covariances.requires_grad
    lower_cholesky_raw = (
        (
            torch.linalg.cholesky(prediction_gm.covariances)
            + (SIGMA * torch.eye(prediction_gm.dim) if train_cov else 0.0)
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
    # The dual variables: one \lambda per hard constraint, initialised at zero.
    multipliers = {
        name: torch.zeros(spec.num_constraints, requires_grad=True)
        for name, spec in config.hard_constraints.items()
    }
    # `maximize=True` because the dual problem is a *maximisation* over \lambda.
    dual_optimizer = (
        torch.optim.Adam(list(multipliers.values()), lr=config.lr_dual, maximize=True)
        if multipliers
        else None
    )

    divergence_history: list[float] = []
    best: dict = {}
    normalized_history: list[float] = []
    mean_distance_history: list[float] = []
    cov_distance_history: list[float] = []
    nise_history: list[float] = []
    # Constant for the whole run, so the dimensionless curve costs one Gram build
    # here and the moment distances one Cholesky, and nothing per step
    # (``src.normalization``, ``src.moments``).
    energy = target_energy(target_gm)
    reference = target_reference(
        *overall_moments(target_gm.weights, target_gm.means, target_gm.covariances)
    )
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        **{name: [] for name in config.hard_constraints},
        **{name: [] for name in config.soft_constraints},
    }
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}
    # Every series `_record_state` appends to. No Cooper problem and no \rho here.
    record = {
        "energy": energy,
        "reference": reference,
        "cmp": None,
        "best": best,
        "divergence": divergence_history,
        "normalized": normalized_history,
        "mean_distances": mean_distance_history,
        "cov_distances": cov_distance_history,
        "nise_values": nise_history,
        "augmented": augmented_loss_history,
        "constraints": constraint_history,
        "penalties": {},
    }

    # What `_roll_back` restores on a collapse; the covariances (and softmax weights)
    # are rebuilt from these after the loop either way.
    params = (prediction_gm.weights, prediction_gm.means, lower_cholesky_raw)
    checkpoint: dict | None = None
    collapsed_at: int | None = None
    try:
        for step in range(config.n_steps):
            if step in snapshot_steps:
                snapshots[step] = extract_gm_params(prediction_gm)

            primal_optimizer.zero_grad(set_to_none=True)
            if dual_optimizer is not None:
                dual_optimizer.zero_grad(set_to_none=True)
            # Reconnect the loss to the trainable Cholesky factor: rebuild the
            # covariances from L each step so grads flow loss -> covariances -> L.
            prediction_gm.covariances = (
                lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2)
            )
            with torch.no_grad():
                _record_state(prediction_gm, target_gm, loss_fn, config, **record)
            checkpoint = _checkpoint(record, params)
            if _last_step(step, divergence_history, config, rel_tol):
                break

            # --- CMP state: the reported loss f(x) and the raw violations g(x). ---
            loss = loss_fn(prediction_gm, target_gm)
            for spec in config.soft_constraints.values():
                loss = loss + spec.weight * spec.fn(prediction_gm, target_gm)
            violations = {
                name: spec.fn(prediction_gm, target_gm)
                for name, spec in config.hard_constraints.items()
            }

            # --- Primal Lagrangian: f(x) + \lambda.detach()^T g(x); grads on x only. ---
            primal_lagrangian = loss.clone()
            for name, multiplier in multipliers.items():
                primal_lagrangian = (
                    primal_lagrangian + (multiplier.detach() * violations[name]).sum()
                )
            primal_lagrangian.backward()  # type: ignore[no-untyped-call]

            # --- Dual Lagrangian: \lambda^T g(x).detach(); grads on \lambda only. ---
            if dual_optimizer is not None:
                dual_lagrangian = torch.stack(
                    [
                        (multiplier * violations[name].detach()).sum()
                        for name, multiplier in multipliers.items()
                    ]
                ).sum()
                dual_lagrangian.backward()  # type: ignore[no-untyped-call]

            # --- Simultaneous update: both steps use the gradients at (x_t, \lambda_t). ---
            primal_optimizer.step()
            if dual_optimizer is not None:
                dual_optimizer.step()
                with torch.no_grad():
                    for name, multiplier in multipliers.items():
                        # `constraint_type` is Cooper's enum (it reaches us through the
                        # gmtorch spec); comparing its name keeps this loop Cooper-free.
                        if (
                            config.hard_constraints[name].constraint_type.name
                            == INEQUALITY
                        ):
                            # Inequality multipliers must stay non-negative; equality
                            # multipliers are free.
                            multiplier.clamp_(min=0.0)
    except torch.linalg.LinAlgError as error:
        collapsed_at = _roll_back(checkpoint, record, params, snapshots, error)

    steps_run = len(divergence_history)
    for series in (
        divergence_history,
        normalized_history,
        mean_distance_history,
        cov_distance_history,
        nise_history,
        augmented_loss_history,
        *constraint_history.values(),
    ):
        _right_pad(series, config.n_steps)

    prediction_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    return TrainingHistory(
        divergence=divergence_history,
        normalized_divergence=normalized_history,
        mean_mahalanobis=mean_distance_history,
        cov_riemannian=cov_distance_history,
        nise=nise_history,
        augmented_loss=augmented_loss_history,
        steps_run=steps_run,
        collapsed_at=collapsed_at,
        constraint_violations=constraint_history,
        all_final_params=[extract_gm_params(prediction_gm)],
        best=best,
        snapshots=snapshots,
    )


def run_training_without_roll(
    reduced_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
    rel_tol: float = 1e-6,
) -> TrainingHistory:
    r"""Run LBFGS training to minimise ``loss_fn(reduced_gm, target_gm)``.

    Optimises the weights, means and covariances of ``reduced_gm`` in-place.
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

    * **Primal phase** (\lambda fixed): LBFGS minimises the primal Lagrangian
      ``L_primal(x, \lambda) = f(x) + \lambda^T \tilde{g}(x)`` (plus the quadratic
      term for the augmented formulation). Cooper detaches \lambda inside
      ``compute_primal_weighted_violation``, so the closure's ``backward`` only
      populates gradients on the primal variables — the multipliers are never touched
      during this phase.
    * **Dual phase** (x fixed): recompute the violations at the new ``x`` and take one
      ascent step on \lambda via the dual Lagrangian
      ``L_dual(x, \lambda) = \lambda^T g(x).detach()``, followed by
      ``multiplier.post_step_()`` which projects \lambda \geq 0 for inequalities.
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
    train_cov = reduced_gm.covariances.requires_grad
    lower_cholesky_raw = (
        (
            torch.linalg.cholesky(reduced_gm.covariances)
            + (SIGMA * torch.eye(reduced_gm.dim) if train_cov else 0.0)
        )
        .detach()
        .requires_grad_(train_cov)
    )
    primal_optimizer = torch.optim.LBFGS(
        [
            p
            for p in (reduced_gm.weights, reduced_gm.means, lower_cholesky_raw)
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
    best: dict = {}
    normalized_history: list[float] = []
    mean_distance_history: list[float] = []
    cov_distance_history: list[float] = []
    nise_history: list[float] = []
    # Constant for the whole run, so the dimensionless curve costs one Gram build
    # here and the moment distances one Cholesky, and nothing per step
    # (``src.normalization``, ``src.moments``).
    energy = target_energy(target_gm)
    reference = target_reference(
        *overall_moments(target_gm.weights, target_gm.means, target_gm.covariances)
    )
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        **{name: [] for name in config.hard_constraints},
        **{name: [] for name in config.soft_constraints},
    }
    penalty_history = _penalty_history(cmp)
    penalty_updater = _make_penalty_updater(config)
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}
    # Every series `_record_state` appends to, bundled once for the loop below.
    record = {
        "energy": energy,
        "reference": reference,
        "cmp": cmp,
        "best": best,
        "divergence": divergence_history,
        "normalized": normalized_history,
        "mean_distances": mean_distance_history,
        "cov_distances": cov_distance_history,
        "nise_values": nise_history,
        "augmented": augmented_loss_history,
        "constraints": constraint_history,
        "penalties": penalty_history,
    }

    def closure() -> torch.Tensor:
        """Re-evaluate the primal Lagrangian and its gradient at the current ``x``.

        Called repeatedly by LBFGS during its inner iterations / line search. With no
        contributing hard constraints ``compute_primal_lagrangian`` returns just
        ``f(x).clone()``, so this same closure also drives the unconstrained case.
        """
        primal_optimizer.zero_grad(set_to_none=True)
        # Rebuild the covariances from the trial Cholesky factor on every closure
        # evaluation so the primal Lagrangian depends on (and back-props into) L.
        reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
            -1, -2
        )
        cmp_state = cmp.compute_cmp_state(
            inputs=reduced_gm, targets=target_gm, loss_fn=loss_fn
        )
        primal_lagrangian_store = cmp_state.compute_primal_lagrangian()
        primal_lagrangian_store.backward()
        # The covariance path (L @ L^T \to divergence) can leave a non-contiguous grad on
        # the Cholesky factor; LBFGS flattens grads with .view(-1), which rejects those.
        for p in (reduced_gm.weights, reduced_gm.means, lower_cholesky_raw):
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        assert primal_lagrangian_store.lagrangian is not None
        return primal_lagrangian_store.lagrangian

    # What `_roll_back` restores on a collapse; the covariances (and softmax weights)
    # are rebuilt from these after the loop either way.
    params = (reduced_gm.weights, reduced_gm.means, lower_cholesky_raw)
    checkpoint: dict | None = None
    collapsed_at: int | None = None
    try:
        for step in range(config.n_steps):
            if step in snapshot_steps:
                snapshots[step] = extract_gm_params(reduced_gm)
            reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
                -1, -2
            )
            with torch.no_grad():
                _record_state(reduced_gm, target_gm, loss_fn, config, **record)
            checkpoint = _checkpoint(record, params)
            if _last_step(step, divergence_history, config, rel_tol):
                break
            # --- Primal phase: \lambda fixed, LBFGS (partially) minimises L_primal over x. ---
            # The primal objective shifts whenever \lambda is updated, so the (s, y) curvature
            # pairs from the previous outer step approximate a stale Hessian — reset them.
            primal_optimizer.state.clear()
            primal_optimizer.step(closure)

            # --- Dual phase: one ascent step on \lambda using the violations at the new x. ---
            reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
                -1, -2
            )
            cmp_state = cmp.compute_cmp_state(
                inputs=reduced_gm, targets=target_gm, loss_fn=loss_fn
            )
            if dual_optimizer is not None:
                dual_optimizer.zero_grad(set_to_none=True)
                cmp_state.compute_dual_lagrangian().backward()
                dual_optimizer.step()
                # Project the multipliers (\lambda \geq 0 for inequalities); the dual Lagrangian's
                # gradient is g(x).detach(), so x is unaffected by this phase.
                for multiplier in cmp.multipliers():
                    multiplier.post_step_()

            # \rho is grown last, after the primal and dual steps, so the next outer step
            # minimises a more strongly penalised Lagrangian.
            if penalty_updater is not None:
                penalty_updater.step(cmp_state.observed_constraints)
    except torch.linalg.LinAlgError as error:
        collapsed_at = _roll_back(checkpoint, record, params, snapshots, error)

    steps_run = len(divergence_history)
    for series in (
        divergence_history,
        normalized_history,
        mean_distance_history,
        cov_distance_history,
        nise_history,
        augmented_loss_history,
        *constraint_history.values(),
        *penalty_history.values(),
    ):
        _right_pad(series, config.n_steps)

    reduced_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    return TrainingHistory(
        divergence=divergence_history,
        normalized_divergence=normalized_history,
        mean_mahalanobis=mean_distance_history,
        cov_riemannian=cov_distance_history,
        nise=nise_history,
        augmented_loss=augmented_loss_history,
        steps_run=steps_run,
        collapsed_at=collapsed_at,
        constraint_violations=constraint_history,
        penalty_coefficients=penalty_history,
        all_final_params=[extract_gm_params(reduced_gm)],
        best=best,
        snapshots=snapshots,
    )


def run_training_softmax_without_roll(
    reduced_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
    rel_tol: float = 1e-6,
) -> TrainingHistory:
    r"""Run LBFGS training to minimise ``loss_fn(reduced_gm, target_gm)``.

    Optimises the weights, means and covariances of ``reduced_gm`` in-place.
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

    * **Primal phase** (\lambda fixed): LBFGS minimises the primal Lagrangian
      ``L_primal(x, \lambda) = f(x) + \lambda^T \tilde{g}(x)`` (plus the quadratic
      term for the augmented formulation). Cooper detaches \lambda inside
      ``compute_primal_weighted_violation``, so the closure's ``backward`` only
      populates gradients on the primal variables — the multipliers are never touched
      during this phase.
    * **Dual phase** (x fixed): recompute the violations at the new ``x`` and take one
      ascent step on \lambda via the dual Lagrangian
      ``L_dual(x, \lambda) = \lambda^T g(x).detach()``, followed by
      ``multiplier.post_step_()`` which projects \lambda \geq 0 for inequalities.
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
    train_cov = reduced_gm.covariances.requires_grad
    lower_cholesky_raw = (
        (
            torch.linalg.cholesky(reduced_gm.covariances)
            + (SIGMA * torch.eye(reduced_gm.dim) if train_cov else 0.0)
        )
        .detach()
        .requires_grad_(train_cov)
    )
    # Softmax reparametrization: weights are the image of an unconstrained
    # ``weights_raw`` under softmax, so they lie on the simplex by construction and
    # need no sum-to-one / positivity hard constraints (see the experiment's
    # constraints map, which omits both).
    train_weights = reduced_gm.weights.requires_grad
    smax_reduced = Softmax(dim=0)
    weights_raw = torch.log(reduced_gm.weights).detach().requires_grad_(train_weights)
    primal_optimizer = torch.optim.LBFGS(
        [
            p
            for p in (weights_raw, reduced_gm.means, lower_cholesky_raw)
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
    best: dict = {}
    normalized_history: list[float] = []
    mean_distance_history: list[float] = []
    cov_distance_history: list[float] = []
    nise_history: list[float] = []
    # Constant for the whole run, so the dimensionless curve costs one Gram build
    # here and the moment distances one Cholesky, and nothing per step
    # (``src.normalization``, ``src.moments``).
    energy = target_energy(target_gm)
    reference = target_reference(
        *overall_moments(target_gm.weights, target_gm.means, target_gm.covariances)
    )
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        **{name: [] for name in config.hard_constraints},
        **{name: [] for name in config.soft_constraints},
    }
    penalty_history = _penalty_history(cmp)
    penalty_updater = _make_penalty_updater(config)
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}
    # Every series `_record_state` appends to, bundled once for the loop below.
    record = {
        "energy": energy,
        "reference": reference,
        "cmp": cmp,
        "best": best,
        "divergence": divergence_history,
        "normalized": normalized_history,
        "mean_distances": mean_distance_history,
        "cov_distances": cov_distance_history,
        "nise_values": nise_history,
        "augmented": augmented_loss_history,
        "constraints": constraint_history,
        "penalties": penalty_history,
    }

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
        reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
            -1, -2
        )
        reduced_gm.weights = smax_reduced(weights_raw)
        cmp_state = cmp.compute_cmp_state(
            inputs=reduced_gm, targets=target_gm, loss_fn=loss_fn
        )
        primal_lagrangian_store = cmp_state.compute_primal_lagrangian()
        primal_lagrangian_store.backward()
        # The covariance/weight paths (L @ L^T / softmax \to divergence) can leave a
        # non-contiguous grad; LBFGS flattens grads with .view(-1), which rejects those.
        for p in (weights_raw, reduced_gm.means, lower_cholesky_raw):
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        assert primal_lagrangian_store.lagrangian is not None
        return primal_lagrangian_store.lagrangian

    # What `_roll_back` restores on a collapse; the covariances (and softmax weights)
    # are rebuilt from these after the loop either way.
    params = (weights_raw, reduced_gm.means, lower_cholesky_raw)
    checkpoint: dict | None = None
    collapsed_at: int | None = None
    try:
        for step in range(config.n_steps):
            if step in snapshot_steps:
                snapshots[step] = extract_gm_params(reduced_gm)
            reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
                -1, -2
            )
            reduced_gm.weights = smax_reduced(weights_raw)
            with torch.no_grad():
                _record_state(reduced_gm, target_gm, loss_fn, config, **record)
            checkpoint = _checkpoint(record, params)
            if _last_step(step, divergence_history, config, rel_tol):
                break
            # --- Primal phase: \lambda fixed, LBFGS (partially) minimises L_primal over x. ---
            # The primal objective shifts whenever \lambda is updated, so the (s, y) curvature
            # pairs from the previous outer step approximate a stale Hessian — reset them.
            primal_optimizer.state.clear()
            primal_optimizer.step(closure)

            # --- Dual phase: one ascent step on \lambda using the violations at the new x. ---
            reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
                -1, -2
            )
            reduced_gm.weights = smax_reduced(weights_raw)
            cmp_state = cmp.compute_cmp_state(
                inputs=reduced_gm, targets=target_gm, loss_fn=loss_fn
            )
            if dual_optimizer is not None:
                dual_optimizer.zero_grad(set_to_none=True)
                cmp_state.compute_dual_lagrangian().backward()
                dual_optimizer.step()
                # Project the multipliers (\lambda \geq 0 for inequalities); the dual Lagrangian's
                # gradient is g(x).detach(), so x is unaffected by this phase.
                for multiplier in cmp.multipliers():
                    multiplier.post_step_()

            # \rho is grown last, after the primal and dual steps, so the next outer step
            # minimises a more strongly penalised Lagrangian.
            if penalty_updater is not None:
                penalty_updater.step(cmp_state.observed_constraints)
    except torch.linalg.LinAlgError as error:
        collapsed_at = _roll_back(checkpoint, record, params, snapshots, error)

    steps_run = len(divergence_history)
    for series in (
        divergence_history,
        normalized_history,
        mean_distance_history,
        cov_distance_history,
        nise_history,
        augmented_loss_history,
        *constraint_history.values(),
        *penalty_history.values(),
    ):
        _right_pad(series, config.n_steps)

    reduced_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    reduced_gm.weights = (
        smax_reduced(weights_raw).detach().requires_grad_(train_weights)
    )
    return TrainingHistory(
        divergence=divergence_history,
        normalized_divergence=normalized_history,
        mean_mahalanobis=mean_distance_history,
        cov_riemannian=cov_distance_history,
        nise=nise_history,
        augmented_loss=augmented_loss_history,
        steps_run=steps_run,
        collapsed_at=collapsed_at,
        constraint_violations=constraint_history,
        penalty_coefficients=penalty_history,
        all_final_params=[extract_gm_params(reduced_gm)],
        best=best,
        snapshots=snapshots,
    )


def _as_float64(gm: GaussianMixture) -> GaussianMixture:
    """A shallow copy of ``gm`` holding detached float64 parameters.

    Made by assignment rather than construction: ``GaussianMixture`` validates only in
    its constructor, whose sum-to-one check rejects float64.
    """
    work = copy.copy(gm)
    for name in TRAINABLE_PARAMS:
        setattr(work, name, getattr(gm, name).detach().double())
    return work


def run_training_slsqp(  # noqa: C901, PLR0915
    reduced_gm: GaussianMixture,
    target_gm: GaussianMixture,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
    config: TrainingConfig,
    ftol: float = 1e-12,
) -> TrainingHistory:
    r"""Minimise ``loss_fn(reduced_gm, target_gm)`` under the hard constraints with SLSQP.

    Sequential least-squares quadratic programming: each iteration solves a QP on a
    quasi-Newton model of the Lagrangian, with the constraints linearised at the
    current point, so the iterate moves along the constraint surface instead of being
    pulled back to it by multipliers. It is local, like the gradient loops: it converges
    to an optimum of the start it is given.

    Every hard constraint enters as declared -- an ``INEQUALITY`` spec ``g(x) \le 0`` as
    ``-g(x) \ge 0``, an ``EQUALITY`` spec as ``h(x) = 0`` -- with autograd Jacobians.
    Soft constraints are not posed: a penalty stands in for a constraint a gradient
    method cannot hold, and this one holds it (``src.run_slsqp`` refuses them).

    The variables are the loops' own: the trainable blocks of ``(w, \mu, L)``, with
    ``\Sigma = L L^T``. Unlike the gradient loops, no ``SIGMA`` is added to ``L``: a
    start's covariances are already positive definite (``cholesky`` raises otherwise),
    and the jitter would move a feasible start -- a moment-preserving warm start -- off
    the constraints by ``O(SIGMA)``. They are solved in float64 and
    written back into ``reduced_gm`` in its own dtype. Index 0 records the start and
    each iteration records one state through :func:`_record_state`, so ``n_steps - 1``
    caps the iterations and ``finals`` is the last record. ``ftol`` is SLSQP's
    tolerance on the objective; the learning rates, ``max_iter``, ``history_size`` and
    the penalty fields of ``config`` do not apply.
    """
    train_cov = reduced_gm.covariances.requires_grad
    lower_cholesky_raw = (
        torch.linalg.cholesky(reduced_gm.covariances).detach().requires_grad_(train_cov)
    )
    params = (reduced_gm.weights, reduced_gm.means, lower_cholesky_raw)
    reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2)

    # The solve runs on float64 copies: `work` is re-pointed at every trial point.
    work, target = _as_float64(reduced_gm), _as_float64(target_gm)
    rows, cols = torch.tril_indices(reduced_gm.dim, reduced_gm.dim)
    fixed = [p.detach().double() for p in params]
    free = [p.requires_grad for p in params]

    def unpack(x: torch.Tensor) -> list[torch.Tensor]:
        r"""``(w, \mu, L)`` at ``x``: free blocks read from it in order, frozen ones fixed."""
        blocks, offset = [], 0
        for index, block in enumerate(fixed):
            if not free[index]:
                blocks.append(block)
                continue
            if index == 2:
                size = block.shape[0] * len(rows)
                lower = torch.zeros_like(block)
                lower[:, rows, cols] = x[offset : offset + size].reshape(
                    block.shape[0], -1
                )
                blocks.append(lower)
            else:
                size = block.numel()
                blocks.append(x[offset : offset + size].reshape(block.shape))
            offset += size
        return blocks

    def at(x: torch.Tensor) -> GaussianMixture:
        weights, means, lower = unpack(x)
        work.weights, work.means = weights, means
        work.covariances = lower @ lower.transpose(-1, -2)
        return work

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        point = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        value = loss_fn(at(point), target)
        (grad,) = torch.autograd.grad(value, point)
        return value.item(), grad.numpy()

    def scipy_constraint(spec: HardConstraintSpec) -> dict:
        inequality = spec.constraint_type.name == INEQUALITY
        sign = -1.0 if inequality else 1.0

        def fn(point: torch.Tensor) -> torch.Tensor:
            return sign * spec.fn(at(point), target)

        return {
            "type": "ineq" if inequality else "eq",
            "fun": lambda x: fn(torch.tensor(x, dtype=torch.float64)).detach().numpy(),
            "jac": lambda x: torch.autograd.functional.jacobian(
                fn, torch.tensor(x, dtype=torch.float64)
            ).numpy(),
        }

    x0 = torch.cat(
        [
            (block[:, rows, cols] if index == 2 else block).reshape(-1)
            for index, block in enumerate(fixed)
            if free[index]
        ]
    ).numpy()

    divergence_history: list[float] = []
    best: dict = {}
    normalized_history: list[float] = []
    mean_distance_history: list[float] = []
    cov_distance_history: list[float] = []
    nise_history: list[float] = []
    energy = target_energy(target_gm)
    reference = target_reference(
        *overall_moments(target_gm.weights, target_gm.means, target_gm.covariances)
    )
    augmented_loss_history: list[float] = []
    constraint_history: dict[str, list[float]] = {
        name: [] for name in config.hard_constraints
    }
    snapshot_steps = set(config.snapshot_steps or ())
    snapshots: dict[int, dict] = {}
    record = {
        "energy": energy,
        "reference": reference,
        "cmp": None,
        "best": best,
        "divergence": divergence_history,
        "normalized": normalized_history,
        "mean_distances": mean_distance_history,
        "cov_distances": cov_distance_history,
        "nise_values": nise_history,
        "augmented": augmented_loss_history,
        "constraints": constraint_history,
        "penalties": {},
    }
    checkpoint: dict | None = None
    last: list[np.ndarray] = []

    def record_state(x: np.ndarray) -> None:
        """Write ``x`` into ``reduced_gm`` and record it; also SLSQP's per-iteration callback."""
        nonlocal checkpoint
        with torch.no_grad():
            for param, block in zip(
                params, unpack(torch.tensor(x, dtype=torch.float64))
            ):
                param.copy_(block)
            reduced_gm.covariances = lower_cholesky_raw @ lower_cholesky_raw.transpose(
                -1, -2
            )
            if len(divergence_history) in snapshot_steps:
                snapshots[len(divergence_history)] = extract_gm_params(reduced_gm)
            _record_state(reduced_gm, target_gm, loss_fn, config, **record)
        checkpoint = _checkpoint(record, params)
        last[:] = [np.array(x)]

    result = None
    collapsed_at: int | None = None
    try:
        record_state(x0)
        result = minimize(
            objective,
            x0,
            jac=True,
            method="SLSQP",
            constraints=[scipy_constraint(s) for s in config.hard_constraints.values()],
            callback=record_state,
            options={"maxiter": max(config.n_steps - 1, 0), "ftol": ftol},
        )
        # The last callback is normally the solution already; record it if not.
        if (
            not np.array_equal(result.x, last[0])
            and len(divergence_history) < config.n_steps
        ):
            record_state(result.x)
    except torch.linalg.LinAlgError as error:
        collapsed_at = _roll_back(checkpoint, record, params, snapshots, error)

    steps_run = len(divergence_history)
    for series in (
        divergence_history,
        normalized_history,
        mean_distance_history,
        cov_distance_history,
        nise_history,
        augmented_loss_history,
        *constraint_history.values(),
    ):
        _right_pad(series, config.n_steps)

    reduced_gm.covariances = (
        (lower_cholesky_raw @ lower_cholesky_raw.transpose(-1, -2))
        .detach()
        .requires_grad_(train_cov)
    )
    solver_result = (
        {
            "success": False,
            "status": None,
            "message": f"covariance collapsed at step {collapsed_at}",
            "nit": None,
            "nfev": None,
            "njev": None,
        }
        if result is None
        else {
            "success": bool(result.success),
            "status": int(result.status),
            "message": str(result.message),
            "nit": int(result.nit),
            "nfev": int(result.nfev),
            "njev": int(result.njev),
        }
    )
    return TrainingHistory(
        divergence=divergence_history,
        normalized_divergence=normalized_history,
        mean_mahalanobis=mean_distance_history,
        cov_riemannian=cov_distance_history,
        nise=nise_history,
        augmented_loss=augmented_loss_history,
        steps_run=steps_run,
        collapsed_at=collapsed_at,
        constraint_violations=constraint_history,
        penalty_coefficients={},
        all_final_params=[extract_gm_params(reduced_gm)],
        best=best,
        snapshots=snapshots,
        solver_result={**solver_result, "ftol": ftol},
    )
