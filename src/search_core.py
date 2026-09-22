"""Shared vocabulary for the hyperparameter searches declared in ``search.yaml``.

Both search drivers are built on this module and neither imports the other:

* :py:mod:`src.grid_search` expands the declared axes into a full cartesian product,
* :py:mod:`src.optuna_search` hands the same axes to an Optuna sampler.

What lives here is everything they genuinely share — the manifest (``SearchSpec``,
``load_searches``), the axis vocabulary and its pruning rules (``build_axes``), the
translation of one parameter set into a runnable experiment (``resolve_params``,
``with_lambdas``, ``trial_spec``), and the per-trial body itself (``run_one_trial``,
``rows_for_trial``). A driver only decides *which* parameter sets to try and what,
if anything, to do with the result.

Two problems are searched through the same machinery, differing only by the base
experiment's ``trainable``: the **non-convex** problem optimises weights, means and
covariances, while the **convex** one freezes the components (``trainable:
[weights]``) and leaves a QP on the simplex. Both minimise the *divergence* — that is
the quantity the training loops exist to minimise, and it stays the objective
regardless of what is being optimised. The convex problem's exact optimum
(``src.reduction.weights``, via ``src.run_convex_weights``) is a reference to compare
a finished run against afterwards, not a target to tune toward: it is itself the
output of an SLSQP solve, so training against it would be fitting one numerical
solution to another rather than minimising the divergence.

The heavy lifting is still the existing pipeline: a trial is just an
:py:class:`~src.experiments.ExperimentSpec` derived from the base experiment with
``dataclasses.replace``, handed to ``make_config_factory`` and ``run_grid`` exactly
as ``src.run`` does. Soft-constraint weights are patched at the *manifest* level (a
copy of ``spec.constraints`` with a different ``lambda``), so ``_build_constraint``
still does the actual construction.

Two properties both drivers rely on:

* **Trials are paired.** ``run_grid`` seeds the target with
  ``GaussianMixture.random(..., seed=0)``, which seeds torch globally; the ``n_inits``
  unseeded reduced-GM draws that follow are therefore a deterministic stream. Trials
  sharing ``(dims, loss_fns, n_inits)`` see *identical* initialisations, so differences
  are attributable to the hyperparameters alone. Generated data (``target_gen`` /
  ``init_gen``) keeps that property: ``run_grid`` seeds torch explicitly in that path
  and seeds a generated initialisation per ``(seed, dim, init)``. Searching over the
  generators themselves is therefore the one case where trials are *not* paired —
  they are different problems on purpose.
* **One bad trial never aborts a sweep.** Extreme learning rates drive covariances into
  near-singularity and ``torch.linalg.cholesky`` raises (see KNOWN_ISSUES.md); such a
  trial is recorded with ``failed=True`` and the caller carries on.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import yaml

from src.experiments import ExperimentSpec, load_experiments, make_config_factory
from src.run import DEFAULT_K_REDUCED, DEFAULT_K_TARGET
from src.utils import constraint_kinds_from_config, run_grid

__all__ = [
    "PENALTY_AXES",
    "SPEC_AXES",
    "SearchSpec",
    "build_axes",
    "hard_names",
    "hard_violations",
    "is_range",
    "load_experiments",
    "load_searches",
    "resolve_params",
    "rows_for_trial",
    "run_one_trial",
    "searched_columns",
    "soft_names",
    "trial_spec",
    "with_lambdas",
]

ROOT = Path(__file__).parent.parent
MANIFEST_PATH = ROOT / "search.yaml"

# Hyperparameters that map straight onto an ``ExperimentSpec`` field of the same
# name. ``lambda`` is handled separately because it lives inside the constraints.
SPEC_AXES = (
    "lr_primal",
    "target_gen",
    "init_gen",
    "lr_dual",
    "max_iter",
    "history_size",
    "penalty_coefficient",
    "penalty_growth_factor",
    "penalty_violation_tolerance",
)

# Axes that only the augmented Lagrangian's quadratic penalty consumes: the initial
# \rho and the two knobs of its growth schedule.
PENALTY_AXES = (
    "penalty_coefficient",
    "penalty_growth_factor",
    "penalty_violation_tolerance",
)

# TODO(not started): let the convex and non-convex searches share information, not
# just a search space. The two problems differ only in `trainable`, and the knobs that
# govern constraint handling (lr_dual, the \rho schedule) mean the same thing in both,
# so a finished convex study is a prior for the non-convex one. The mechanism would be
# a `warm_start_from: <search name>` field whose driver reads that search's Parquet,
# takes its best *feasible* trials for the same (dim, loss_fn) cell, and
# `study.enqueue_trial`s them so TPE evaluates them first and models that region.
# Enqueue the parameters only -- never `add_trials` the prior study's objective values:
# a frozen-component divergence and a free-component one are different problems on
# different scales, and importing the numbers would poison the sampler's model. The
# shared *space* is already handled, without any code, by the YAML anchor block in
# search.yaml.


def is_range(value: object) -> bool:
    """True for a ``{low, high, ...}`` range spec, as opposed to a list of values.

    Ranges are sampled, so only :py:mod:`src.optuna_search` can use them; the grid
    driver rejects them because a continuous range has no finite product.

    The ``low`` key is what disambiguates the two dict-valued forms an axis can take:
    ``lambda: {low: 0.1, high: 10}`` is one range covering every soft constraint,
    while ``lambda: {first_moment: [...]}`` is the per-constraint map.
    """
    return isinstance(value, dict) and "low" in value


@dataclass
class SearchSpec:
    """One hyperparameter search, parsed from a ``search.yaml`` entry."""

    name: str
    base: str
    grid: dict[str, list | dict] = field(default_factory=dict)
    stem: str | None = None
    title: str | None = None
    n_steps: int | None = None
    n_inits: int = 3
    dims: list[int] | None = None
    loss_fns: list[str] | None = None
    stagnation_window: int = 0
    k_target: int = DEFAULT_K_TARGET
    k_reduced: int = DEFAULT_K_REDUCED
    # Optuna-only; the grid driver ignores all three.
    sampler: str = "tpe"
    n_trials: int = 40
    feasibility_tolerance: float = 1e-4

    def __post_init__(self) -> None:
        if self.stem is None:
            self.stem = self.name
        unknown = set(self.grid) - set(SPEC_AXES) - {"lambda"}
        if unknown:
            raise ValueError(
                f"{self.name!r}: unknown grid axis/axes {sorted(unknown)} "
                f"(have {sorted((*SPEC_AXES, 'lambda'))})"
            )

    @property
    def has_ranges(self) -> bool:
        """True when any axis is a sampled range, i.e. the search is Optuna-only."""
        return any(
            is_range(v) or (isinstance(v, dict) and any(map(is_range, v.values())))
            for v in self.grid.values()
        )


def load_searches(path: Path = MANIFEST_PATH) -> dict[str, SearchSpec]:
    """Parse the search manifest into ``{name: SearchSpec}``.

    Top-level keys starting with ``_`` are not searches: they are YAML anchor blocks,
    which is how several searches declare *one* shared axis space (``<<: *name``)
    rather than repeating it and drifting apart.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    return {
        name: SearchSpec(name=name, **entry)
        for name, entry in raw.items()
        if not name.startswith("_")
    }


# ---------------------------------------------------------------------------
# Axes
# ---------------------------------------------------------------------------


def soft_names(base: ExperimentSpec) -> list[str]:
    return [n for n, e in base.constraints.items() if e["kind"] == "soft"]


def hard_names(base: ExperimentSpec) -> list[str]:
    return [n for n, e in base.constraints.items() if e["kind"] == "hard"]


def hard_violations(row: dict, tolerance: float) -> list[float]:
    """Final hard-constraint violations of a trial row, shifted so ``<= 0`` means feasible.

    One entry per hard constraint that recorded anything, in row order. The shift is
    Optuna's ``constraints_func`` convention, and the same list answers "is this trial
    feasible" for a grid row, whose Parquet carries no ``feasible`` column at all.

    Soft constraints are excluded on purpose: their penalty is already inside the
    objective, so counting them again would reject trials that were never asked to
    satisfy them exactly.
    """
    return [
        c["values"][-1] - tolerance
        for c in row["constraints"]
        if c["kind"] == "hard" and c["values"]
    ]


def _never_grows(axis: list | dict) -> bool:
    r"""True when a ``penalty_growth_factor`` axis can only ever leave \rho constant."""
    if is_range(axis):
        return axis["high"] <= 1.0
    return all(g == 1.0 for g in axis)


def build_axes(
    search: SearchSpec, base: ExperimentSpec
) -> tuple[dict[str, list | dict], dict[str, str]]:
    """Split ``search.grid`` into the axes that apply to ``base`` and those pruned.

    Returns ``(kept, dropped)``; ``dropped`` maps the axis name to the reason, which
    the CLIs print. Each kept value is either a list of values or a range spec (see
    :py:func:`is_range`). A flat ``lambda`` stays one axis named ``lambda`` (it moves
    every soft constraint together); the ``{name: ...}`` form becomes one
    ``lambda_<name>`` axis per constraint.
    """
    soft = soft_names(base)
    is_lbfgs = base.solver.startswith("lbfgs")
    hard = bool(hard_names(base))

    penalty_reason = (
        None
        if (base.augmented and hard)
        else "only the augmented Lagrangian with a hard constraint uses a penalty"
    )
    reasons = {
        "lr_dual": None if hard else "no hard constraints, so there is no dual problem",
        "max_iter": None if is_lbfgs else f"solver {base.solver!r} is not an LBFGS one",
        "history_size": None
        if is_lbfgs
        else f"solver {base.solver!r} is not an LBFGS one",
        **dict.fromkeys(PENALTY_AXES, penalty_reason),
    }
    # A \rho schedule that never grows has no tolerance to speak of: drop the tolerance
    # axis when the growth factor on the grid (or the base's, if it is not searched)
    # leaves \rho constant.
    growth = search.grid.get("penalty_growth_factor", [base.penalty_growth_factor])
    if not reasons["penalty_violation_tolerance"] and _never_grows(growth):
        reasons["penalty_violation_tolerance"] = (
            "penalty_growth_factor is 1.0, so rho never grows and the tolerance is unused"
        )

    kept: dict[str, list | dict] = {}
    dropped: dict[str, str] = {}
    for axis, values in search.grid.items():
        if axis == "lambda":
            if not soft:
                dropped[axis] = "no soft constraints"
                continue
            # A range applies to every soft constraint at once, like a flat list; only
            # the per-constraint map splits into one axis each.
            if isinstance(values, dict) and not is_range(values):
                for cname, cvalues in values.items():
                    if cname in soft:
                        kept[f"lambda_{cname}"] = cvalues
                    else:
                        dropped[f"lambda_{cname}"] = (
                            f"{cname!r} is not a soft constraint of {base.name!r}"
                        )
            else:
                kept[axis] = values
            continue
        reason = reasons.get(axis)
        if reason:
            dropped[axis] = reason
        else:
            kept[axis] = values
    return kept, dropped


def searched_columns(axes: dict[str, list | dict], base: ExperimentSpec) -> list[str]:
    """Output column names that actually vary, with a flat ``lambda`` fanned out."""
    columns = []
    for axis in axes:
        if axis == "lambda":
            columns.extend(f"lambda_{c}" for c in soft_names(base))
        else:
            columns.append(axis)
    return columns


# ---------------------------------------------------------------------------
# One trial: parameters -> experiment -> rows
# ---------------------------------------------------------------------------


def resolve_params(base: ExperimentSpec, trial: dict) -> dict:
    """Full hyperparameter dict for one trial: base values with the trial applied.

    Every knob is present whether or not it was searched, so the output columns are
    the same for every search and record the complete configuration. A flat
    ``lambda`` in ``trial`` fans out to every soft constraint.
    """
    params = {axis: getattr(base, axis) for axis in SPEC_AXES}
    for cname in soft_names(base):
        params[f"lambda_{cname}"] = float(base.constraints[cname].get("lambda", 1.0))
    for key, value in trial.items():
        if key == "lambda":
            for cname in soft_names(base):
                params[f"lambda_{cname}"] = float(value)
        else:
            params[key] = value
    return params


def with_lambdas(constraints: dict[str, dict], params: dict) -> dict[str, dict]:
    """Copy of ``constraints`` with each soft entry's ``lambda`` taken from ``params``.

    Hard entries are copied unchanged and the input dict is never mutated, so the
    base spec stays reusable across trials.
    """
    patched = {}
    for cname, entry in constraints.items():
        entry = dict(entry)
        if entry["kind"] == "soft" and f"lambda_{cname}" in params:
            entry["lambda"] = params[f"lambda_{cname}"]
        patched[cname] = entry
    return patched


def trial_spec(
    base: ExperimentSpec, search: SearchSpec, params: dict
) -> ExperimentSpec:
    """The base experiment with the search budget and one trial's parameters applied.

    ``stagnation_window: 0`` in the manifest means "no early stop": it becomes
    ``n_steps``, and ``_loss_stagnated`` needs ``2 * window`` samples before it can
    fire, so it never does and every trial gets the same budget.
    """
    n_steps = search.n_steps if search.n_steps is not None else base.n_steps
    window = search.stagnation_window or n_steps
    return replace(
        base,
        n_steps=n_steps,
        stagnation_window=window,
        dims=search.dims if search.dims is not None else base.dims,
        loss_fns=search.loss_fns if search.loss_fns is not None else base.loss_fns,
        constraints=with_lambdas(base.constraints, params),
        **{axis: params[axis] for axis in SPEC_AXES},
    )


def rows_for_trial(  # noqa: PLR0913
    search: SearchSpec,
    spec: ExperimentSpec,
    trial_id: int,
    params: dict,
    searched: list[str],
    results: dict | None,
    error: str | None,
) -> list[dict]:
    """One row per ``(dim, loss_fn)``; empty curves when the trial failed.

    ``target``/``finals`` carry the actual GM parameters — same shape as
    ``results_io.save_results`` writes for a regular run (``target``: one struct;
    ``finals``: one struct per init) — so a trial's reduced mixtures are recoverable
    with ``src.reduction.params.to_mixture`` exactly as for a `src.run` output, not
    just its divergence curve.
    """
    common = {
        "search": search.name,
        "base": search.base,
        "stem": search.stem,
        "title": search.title or spec.title,
        "k_target": search.k_target,
        "k_reduced": search.k_reduced,
        "trainable": spec.trainable,
        "n_steps": spec.n_steps,
        "n_inits": search.n_inits,
        "trial_id": trial_id,
        **params,
        "searched": searched,
        "failed": error is not None,
        "error": error,
    }
    if results is None:
        return [
            {
                **common,
                "dim": dim,
                "loss_fn": loss_fn.__name__,
                "divergence": [],
                "normalized_divergence": [],
                "mean_mahalanobis": [],
                "cov_riemannian": [],
                "augmented_loss": [],
                "constraints": [],
                "penalties": [],
                "steps_run": None,
                "final_divergence": None,
                "final_normalized_divergence": None,
                "final_mean_mahalanobis": None,
                "final_cov_riemannian": None,
                "target": None,
                "finals": [],
            }
            for dim in spec.dims
            for loss_fn in spec.loss_callables
        ]

    kinds = constraint_kinds_from_config(
        make_config_factory(spec, k_reduced=search.k_reduced)(spec.dims[0])
    )
    return [
        {
            **common,
            "dim": dim,
            "loss_fn": loss_fn,
            "divergence": history.divergence,
            "normalized_divergence": history.normalized_divergence,
            "mean_mahalanobis": history.mean_mahalanobis,
            "cov_riemannian": history.cov_riemannian,
            "augmented_loss": history.augmented_loss,
            "constraints": [
                {"name": name, "kind": kinds.get(name), "values": values}
                for name, values in history.constraint_violations.items()
            ],
            "penalties": [
                {"name": name, "values": values}
                for name, values in history.penalty_coefficients.items()
            ],
            "steps_run": history.steps_run,
            "final_divergence": history.divergence[-1] if history.divergence else None,
            "final_normalized_divergence": (
                history.normalized_divergence[-1]
                if history.normalized_divergence
                else None
            ),
            "final_mean_mahalanobis": (
                history.mean_mahalanobis[-1] if history.mean_mahalanobis else None
            ),
            "final_cov_riemannian": (
                history.cov_riemannian[-1] if history.cov_riemannian else None
            ),
            "target": history.target_params,
            "finals": history.all_final_params,
        }
        for (dim, loss_fn), history in results.items()
    ]


def run_one_trial(
    search: SearchSpec,
    base: ExperimentSpec,
    trial_id: int,
    params: dict,
    searched: list[str],
) -> list[dict]:
    """Train one hyperparameter configuration and return its rows.

    The trial's ``dims``/``loss_fns`` come from ``search``, so the Optuna driver
    passes a single-cell ``replace(search, dims=[dim], loss_fns=[loss])`` and the grid
    driver passes the search unchanged.

    A configuration that crashes the optimiser is *not* re-raised: it comes back as a
    row with ``failed=True`` and the error string, so the caller can record it and
    move on.
    """
    spec = trial_spec(base, search, params)
    results: dict | None = None
    error: str | None = None
    try:
        results = run_grid(
            spec.dims,
            spec.loss_callables,
            make_config_factory(spec, k_reduced=search.k_reduced),
            k_target=search.k_target,
            k_reduced=search.k_reduced,
            fn_run=spec.run_fn,
            n_inits=search.n_inits,
            target_gen=spec.target_generator,
            init_gen=spec.init_generator,
            warm_start=spec.warm_start_spec,
            trainable=spec.trainable,
        )
    except Exception as exc:  # noqa: BLE001 - one bad trial must not stop the sweep
        error = f"{type(exc).__name__}: {exc}"
        print(f"          FAILED: {error}")
    return rows_for_trial(search, spec, trial_id, params, searched, results, error)
