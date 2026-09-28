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
regardless of what is being optimised. A base with soft constraints adds their final
penalties at the base's ``lambda`` (:func:`search_objective`). The convex problem's
exact optimum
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

from src.experiments import (
    DEFAULT_K_REDUCED,
    DEFAULT_K_TARGET,
    SHORT_LOSS,
    SPEC_AXES,
    ExperimentSpec,
    load_experiments,
    make_config_factory,
)
from src.results_io import result_row
from src.utils import constraint_kinds_from_config, run_grid

__all__ = [
    "PENALTY_AXES",
    "SPEC_AXES",
    "SearchSpec",
    "best_params_report",
    "build_axes",
    "hard_names",
    "hard_violations",
    "is_range",
    "load_experiments",
    "load_searches",
    "rank_trials",
    "resolve_params",
    "rows_for_trial",
    "run_one_trial",
    "penalised",
    "score_rows",
    "search_objective",
    "searched_columns",
    "select_trial",
    "soft_names",
    "soft_weights",
    "trial_spec",
    "with_lambdas",
    "write_best_params",
]

ROOT = Path(__file__).parent.parent
MANIFEST_PATH = ROOT / "search.yaml"

# ``SPEC_AXES`` is re-exported from :mod:`src.experiments`, where it is defined: it
# enumerates ``ExperimentSpec`` fields, and a result row records them whether or not a
# search moved any of them.

# The settings a search's `refine:` block may give `src.refine`: the step cap and the
# convergence tolerance of the re-run.
REFINE_KEYS = ("max_steps", "min_change")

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
    # Sampler and budget are Optuna-only; the grid driver ignores both. The
    # tolerance is not -- both drivers score their rows with it (`score_rows`) and
    # write the best per cell with it, so "feasible" means the same in either file.
    sampler: str = "tpe"
    n_trials: int = 40
    feasibility_tolerance: float = 1e-4
    # How `src.refine` replays this search's winner: any of `REFINE_KEYS`. A key left
    # out takes refine's default; a CLI flag overrides either.
    refine: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.stem is None:
            self.stem = self.name
        unknown = set(self.grid) - set(SPEC_AXES) - {"lambda"}
        if unknown:
            raise ValueError(
                f"{self.name!r}: unknown grid axis/axes {sorted(unknown)} "
                f"(have {sorted((*SPEC_AXES, 'lambda'))})"
            )
        unknown = set(self.refine) - set(REFINE_KEYS)
        if unknown:
            raise ValueError(
                f"{self.name!r}: unknown refine setting(s) {sorted(unknown)} "
                f"(have {sorted(REFINE_KEYS)})"
            )

    @property
    def has_ranges(self) -> bool:
        """True when any axis is a sampled range, i.e. the search is Optuna-only."""
        return any(
            is_range(v) or (isinstance(v, dict) and any(map(is_range, v.values())))
            for v in self.grid.values()
        )


def _components(entry: dict, experiments: dict[str, ExperimentSpec]) -> dict:
    """``k_target``/``k_reduced`` for one manifest entry, resolved in layers.

    The search's own value wins; otherwise the base experiment's target generator's
    ``k`` (for ``k_target``) or init generator's ``k`` (for ``k_reduced``); otherwise
    the default. A CLI ``--k-*`` is assigned after loading, so it sits on top.
    """
    base = experiments.get(entry.get("base"))
    target_gen = base.target_generator if base else None
    init_gen = base.init_generator if base else None
    return {
        "k_target": entry.get("k_target")
        or (target_gen.k if target_gen else None)
        or DEFAULT_K_TARGET,
        "k_reduced": entry.get("k_reduced")
        or (init_gen.k if init_gen else None)
        or DEFAULT_K_REDUCED,
    }


def load_searches(path: Path = MANIFEST_PATH) -> dict[str, SearchSpec]:
    """Parse the search manifest into ``{name: SearchSpec}``.

    Top-level keys starting with ``_`` are not searches: they are YAML anchor blocks,
    which is how several searches declare *one* shared axis space (``<<: *name``)
    rather than repeating it and drifting apart.

    Component counts are resolved here (:func:`_components`), so every reader sees
    plain ints.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    experiments = load_experiments()
    return {
        name: SearchSpec(name=name, **{**entry, **_components(entry, experiments)})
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

    The untouched case is ``base.hyperparams``, which is what ``src.run`` writes for
    an experiment: a run is a search of one trial with nothing applied.
    """
    params = base.hyperparams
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

    The row itself is built by :py:func:`src.results_io.result_row`, the same
    function ``src.run`` writes an experiment with -- a trial *is* a run, plus the
    identity of the search that chose its parameters. So a search Parquet carries
    everything a run's does (``target``, ``inits``, ``cold_inits``, ``finals``, the
    warm start) and the file stacks with it.
    """
    identity = {
        "stem": search.stem,
        "title": search.title or spec.title,
        "search": search.name,
        "base": search.base,
        "k_target": search.k_target,
        "k_reduced": search.k_reduced,
        "trainable": spec.trainable,
        "warm_start": spec.warm_start,
        "n_steps": spec.n_steps,
        "n_inits": search.n_inits,
    }
    common = {
        "identity": identity,
        "params": params,
        "trial_id": trial_id,
        "searched": searched,
        "failed": error is not None,
        "error": error,
    }
    if results is None:
        return [
            result_row(
                **common,
                dim=dim,
                loss_fn=loss_fn.__name__,
                history=None,
                trial_state="FAIL",
            )
            for dim in spec.dims
            for loss_fn in spec.loss_callables
        ]

    kinds = constraint_kinds_from_config(
        make_config_factory(spec, k_reduced=search.k_reduced)(spec.dims[0])
    )
    return [
        result_row(
            **common,
            dim=dim,
            loss_fn=loss_fn,
            history=history,
            constraint_kinds=kinds,
        )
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


# ---------------------------------------------------------------------------
# Scoring and selection
# ---------------------------------------------------------------------------


def soft_weights(base: ExperimentSpec) -> dict[str, float]:
    """Each soft constraint's ``lambda`` in the base experiment -- the objective's weights."""
    return {
        name: float(entry.get("lambda", 1.0))
        for name, entry in base.constraints.items()
        if entry["kind"] == "soft"
    }


def penalised(divergence: float, soft: dict[str, float], base: ExperimentSpec) -> float:
    r"""``divergence + \sum_i \lambda_i P_i`` over the base's soft constraints.

    ``soft`` maps each soft constraint to its raw penalty ``P_i``. Each ``\lambda_i`` is
    the *base experiment's*, not the trial's: a trial that searched ``lambda`` would
    otherwise lower its own score just by shrinking its penalty weight. With no soft
    constraint this is the bare divergence.
    """
    return divergence + sum(w * soft[name] for name, w in soft_weights(base).items())


def search_objective(row: dict, base: ExperimentSpec) -> float:
    """The search objective of a finished trial row: :func:`penalised` at its last step."""
    soft = {
        c["name"]: c["values"][-1]
        for c in row["constraints"]
        if c["kind"] == "soft" and c["values"]
    }
    return penalised(row["final_divergence"], soft, base)


def _objective(row: dict) -> float:
    """A row's ``objective``, or its ``final_divergence`` when it was never scored."""
    value = row.get("objective")
    return row["final_divergence"] if value is None else value


def score_rows(
    rows: list[dict], tolerance: float, base: ExperimentSpec, **extra
) -> list[dict]:
    """Fill the scored block of finished trial rows, in place; returns ``rows``.

    ``objective`` is :func:`search_objective` -- the final divergence plus the final
    soft penalties at the base's ``lambda`` -- and ``feasible`` applies
    :py:func:`hard_violations` at ``tolerance``. Both drivers call this, so a grid
    Parquet carries feasibility as data instead of making every reader recompute it,
    and the two files answer "which trial won" the same way.

    ``extra`` sets further scored columns for every row (``sampler``, ``n_trials``);
    an unknown key raises, as it does in :py:func:`src.results_io.result_row`.
    """
    for row in rows:
        unknown = sorted(set(extra) - set(row))
        if unknown:
            raise KeyError(f"score_rows: unknown column(s) {unknown}")
        scored = not row["failed"] and row.get("final_divergence") is not None
        row["objective"] = search_objective(row, base) if scored else None
        row["feasible"] = (
            all(v <= 0 for v in hard_violations(row, tolerance)) if scored else False
        )
        row["trial_state"] = "COMPLETE" if scored else "FAIL"
        row.update(extra)
    return rows


def rank_trials(
    rows: list[dict], tolerance: float
) -> tuple[list[tuple[dict, str]], float]:
    """Every scored row of one cell in preference order, plus the cell's best violation.

    Feasible rows first, sorted by ``objective``; then infeasible rows, least-violating
    first (``objective`` breaks ties) -- the rule :func:`src.training.best_key` applies
    to iterates, so an infeasible trial cannot win by abandoning the constraints. The
    head of the list is the trial to prefer and the tail is what to fall back on when a
    preferred trial turns out not to be usable. Each row is paired with ``"feasible"`` or
    ``"infeasible"`` so the choice is recorded rather than assumed.

    The second return value is the cell's smallest max-violation, worth reporting when
    nothing is feasible so the caller can say how far off the whole cell was.

    This is the one selection rule: :mod:`src.refine` replays the head of the list, and
    :py:func:`best_params_report` writes it to YAML, so the refinement and the reported
    best are the same trial by construction.
    """
    scored = [r for r in rows if r.get("final_divergence") is not None]
    if not scored:
        raise ValueError("no trial in this cell recorded a final divergence")

    feasible, infeasible = [], []
    for row in scored:
        bucket = (
            feasible
            if all(v <= 0 for v in hard_violations(row, tolerance))
            else infeasible
        )
        bucket.append(row)

    def violation(row: dict) -> float:
        return max(hard_violations(row, tolerance), default=0.0) + tolerance

    worst = min(violation(r) for r in scored)
    return (
        [(r, "feasible") for r in sorted(feasible, key=_objective)]
        + [
            (r, "infeasible")
            for r in sorted(infeasible, key=lambda r: (violation(r), _objective(r)))
        ],
        worst,
    )


def select_trial(rows: list[dict], tolerance: float) -> tuple[dict, str, float]:
    """The single best row of one cell: :func:`rank_trials`' head."""
    ranked, worst = rank_trials(rows, tolerance)
    row, selected_by = ranked[0]
    return row, selected_by, (0.0 if selected_by == "feasible" else worst)


# ---------------------------------------------------------------------------
# The best-parameters sidecar
# ---------------------------------------------------------------------------

_BEST_HEADER = """\
# Best trial per (dim, loss_fn) of a finished search -- written by the search driver
# next to its Parquet, so a tuned configuration survives in a file rather than in
# terminal scrollback.
#
# Selection is feasible first, then lowest objective (the final divergence plus any
# soft penalties at the base's lambda); with nothing feasible, least-violating first
# (src.search_core.rank_trials); `src.refine` replays the same trial, so this file
# and a refinement never disagree about which one won. A cell where nothing scored
# is omitted, and `selected_by: infeasible` means no trial met the tolerance -- a
# search never quietly promotes an infeasible trial.
#
# Keys under `params` are ExperimentSpec field names, so the block pastes straight
# into an experiments.yaml entry; the exception is `lambda_<name>`, which belongs in
# that entry's `constraints` as the named constraint's `lambda`.
"""


def _plain(value):
    """Python scalar for YAML, so a numpy float from an averaged curve serialises."""
    return value.item() if hasattr(value, "item") else value


def best_params_report(
    rows: list[dict],
    *,
    search: SearchSpec,
    source: Path,
    tolerance: float,
    driver: str,
    **extra,
) -> dict:
    """Provenance header plus the winning trial of each ``(dim, loss_fn)`` cell.

    Cells are keyed ``dim<d>_<loss>`` with the short loss name, matching how the
    manifests spell it. A cell in which no trial scored is left out; if that is every
    cell, ``cells`` is empty and the caller does not write the file.
    """
    grouped: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["dim"], row["loss_fn"]), []).append(row)

    cells: dict[str, dict] = {}
    for (dim, loss_name), cell_rows in sorted(grouped.items()):
        try:
            row, selected_by, worst = select_trial(cell_rows, tolerance)
        except ValueError:
            continue  # every trial in this cell crashed; the Parquet still records it
        short = SHORT_LOSS.get(loss_name, loss_name)
        cells[f"dim{dim}_{short}"] = {
            "dim": dim,
            "loss_fn": short,
            "trial_id": row["trial_id"],
            "selected_by": selected_by,
            "objective": _plain(_objective(row)),
            "final_divergence": _plain(row["final_divergence"]),
            "max_violation": _plain(
                max(hard_violations(row, tolerance), default=-tolerance) + tolerance
            ),
            "steps_run": _plain(row.get("steps_run")),
            "params": {
                key: _plain(value)
                for key, value in row.items()
                if key in SPEC_AXES or key.startswith("lambda_")
            },
        }

    return {
        "search": search.name,
        "base": search.base,
        "driver": driver,
        "source": str(source),
        "k_target": search.k_target,
        "k_reduced": search.k_reduced,
        "n_steps": search.n_steps,
        "n_inits": search.n_inits,
        "feasibility_tolerance": tolerance,
        **extra,
        "cells": cells,
    }


def write_best_params(path: Path, report: dict) -> Path:
    """Write ``report`` as commented YAML. Returns the path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(report, sort_keys=False, default_flow_style=False)
    path.write_text(_BEST_HEADER + body)
    return path
