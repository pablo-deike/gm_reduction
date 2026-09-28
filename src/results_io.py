"""The result schema: one row per ``(trial, dim, loss_fn)``, shared by every driver.

Four drivers produce results and they all write *this* row, built by
:py:func:`result_row`:

* ``src.run`` -- one experiment, so one trial (``trial_id = 0``, ``searched = []``),
* ``src.grid_search`` / ``src.optuna_search`` -- the same rows, one per trial,
* ``src.refine`` -- the same rows again, with the provenance block filled in.

A run is therefore a one-trial search, and a search is a run with more entries. The
files stack: ``pl.concat`` over a run, the search that tuned it and the refinement
that finished it needs no column juggling, because the column set does not depend on
which driver wrote it. Anything a driver has no value for is null (or ``[]``), never
absent -- :py:func:`result_row` rejects an unknown key rather than letting one writer
grow a column the others lack, which is how the three schemas drifted apart before.

Three blocks make up a row.

**Core** -- identity, configuration, and what the run did::

    stem | title | search | base | k_target | k_reduced | trainable | warm_start
        | n_steps | n_inits                              # the budget it ran at
        | <SPEC_AXES> | lambda_<name>...                  # every knob, searched or not
        | trial_id | searched | failed | error            # which trial, and did it run
        | dim | loss_fn                                   # the cell
        | divergence:            list[f64]                # whole curve in one cell
        | normalized_divergence: list[f64]                # dimensionless; NaN for jr2
        | nise:                  list[f64]                # ISE / (J_NN + J_LL), any loss
        | mean_mahalanobis:      list[f64]                # overall means, target-whitened
        | cov_riemannian:        list[f64]                # overall covariances, geodesic
        | augmented_loss:        list[f64]
        | constraints:           list[struct{name, kind, values: list[f64]}]
        | penalties:             list[struct{name, values: list[f64]}]   # rho per step
        | steps_run | final_divergence | final_normalized_divergence | final_nise
        | final_mean_mahalanobis | final_cov_riemannian
        | target:     struct{weights, means, covariances} # GM being reduced
        | inits:      list[struct{...}]                   # step 0, as trained
        | cold_inits: list[struct{...}]                   # step 0, pre-warm-start
        | finals:     list[struct{...}]                   # one per init

**Scored** (:py:data:`SCORED_FIELDS`) -- ``objective``, ``feasible``,
``trial_state``, ``sampler``, ``n_trials``. A search driver fills these; a plain run
leaves ``feasible`` null because an ``ExperimentSpec`` carries no feasibility
tolerance to judge itself against.

**Refine** (:py:data:`REFINE_FIELDS`) -- ``source``, ``selected_by``, ``converged``,
``best_step`` and the rest of ``src.refine``'s provenance, plus ``final_params``: the
mixture the ``final_*`` columns describe (``finals`` holds last iterates, which is not
it when ``final_from`` is ``best``). Null everywhere else.

Naming
------

``target_gen``/``init_gen`` are ``SPEC_AXES`` fields, so they arrive in ``params``
and appear exactly once; they name the ``generators.yaml`` entries the target and
the reduced initialisations were drawn from, or are null for the historical
``GaussianMixture.random`` draw. ``warm_start`` names the ``warm_start.yaml`` entry
that produced the starting mixture, or is null. **When it is set, ``init_gen`` names
the recorded cold baseline, not what trained**: ``inits`` is always the mixture
training began from, and ``cold_inits`` holds the draw it replaced (empty when no
warm start ran, and a single entry when one did, since a warm start is
deterministic). ``trainable`` records which reduced-GM parameters the run optimised
(null = all three), which is what separates a convex weights-only run from the full
problem.

``mean_mahalanobis`` and ``cov_riemannian`` are the standardized moment distances of
:mod:`src.moments` -- reported, never optimised.

Per-constraint data is a *list* of structs (not a struct keyed by name) so an
experiment with no constraints serialises fine -- an empty list is valid Parquet, an
empty struct is not. ``means`` is a list (length dim) and ``covariances`` a nested
list (dim x dim); ``weights`` a list (length n_components).

Files written before a column existed simply lack it; :py:func:`load_results` reads
every one of them with a default, so older results keep loading unchanged.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from src.training import TrainingHistory

SUFFIX = ".parquet"

# Identity of the run, in column order. Taken from the ``identity`` mapping, which
# may leave any of them out (a plain run has no ``search``/``base``, for instance).
IDENTITY_FIELDS = (
    "stem",
    "title",
    "search",
    "base",
    "k_target",
    "k_reduced",
    "trainable",
    "warm_start",
    "n_steps",
    "n_inits",
)

# Set by whoever scores a finished trial -- ``src.search_core.score_rows`` for both
# search drivers. A plain run leaves them at these defaults.
SCORED_FIELDS: dict = {
    "objective": None,
    "feasible": None,
    "trial_state": None,
    "sampler": None,
    "n_trials": None,
}

# ``src.refine``'s provenance: where the replayed trial came from, how the re-run was
# budgeted, and which single iterate the ``final_*`` columns describe.
REFINE_FIELDS: dict = {
    "source": None,
    "source_trial_id": None,
    "source_final_divergence": None,
    "source_steps_run": None,
    "max_steps": None,
    "stagnation_window": None,
    "min_change": None,
    "converged": None,
    "final_from": None,
    "best_init": None,
    "best_step": None,
    "final_params": None,
    "best_violation": None,
    "init_summary": [],
    "selected_by": None,
}


# Every column that is *not* a hyperparameter, derived from the blocks above rather
# than restated -- ``SPEC_AXES`` lives in ``src.experiments`` and importing it here
# would pull gmtorch and the manifests into a module whose job is reading files.
# Whatever a row holds beyond these came from ``params``.
_FIXED_COLUMNS = (
    set(IDENTITY_FIELDS)
    | set(SCORED_FIELDS)
    | set(REFINE_FIELDS)
    | {"trial_id", "searched", "failed", "error", "dim", "loss_fn"}
)


def _last(series: list | None):
    """Final value of a curve, or ``None`` when it is empty (a crashed trial)."""
    return series[-1] if series else None


def _outcome(history: TrainingHistory | None, constraint_kinds: dict[str, str]) -> dict:
    """The curves and end-of-run scalars, with the same keys whether or not it ran.

    A trial that crashed has no history, and its row carries empty curves rather than
    being omitted -- ``src.grid_search`` and ``src.optuna_search`` both record the
    failure and carry on, so the file has to have somewhere to put it.
    """
    if history is None:
        return {
            "divergence": [],
            "normalized_divergence": [],
            "nise": [],
            "mean_mahalanobis": [],
            "cov_riemannian": [],
            "augmented_loss": [],
            "constraints": [],
            "penalties": [],
            "steps_run": None,
            "final_divergence": None,
            "final_normalized_divergence": None,
            "final_nise": None,
            "final_mean_mahalanobis": None,
            "final_cov_riemannian": None,
            "target": None,
            "inits": [],
            "cold_inits": [],
            "finals": [],
        }
    return {
        "divergence": history.divergence,
        "normalized_divergence": history.normalized_divergence,
        "nise": history.nise,
        "mean_mahalanobis": history.mean_mahalanobis,
        "cov_riemannian": history.cov_riemannian,
        "augmented_loss": history.augmented_loss,
        "constraints": [
            {"name": name, "kind": constraint_kinds.get(name), "values": values}
            for name, values in history.constraint_violations.items()
        ],
        "penalties": [
            {"name": name, "values": values}
            for name, values in history.penalty_coefficients.items()
        ],
        "steps_run": history.steps_run,
        "final_divergence": _last(history.divergence),
        "final_normalized_divergence": _last(history.normalized_divergence),
        "final_nise": _last(history.nise),
        "final_mean_mahalanobis": _last(history.mean_mahalanobis),
        "final_cov_riemannian": _last(history.cov_riemannian),
        "target": history.target_params,
        "inits": history.all_init_params,
        "cold_inits": history.all_cold_init_params,
        "finals": history.all_final_params,
    }


_FIXED_COLUMNS |= set(_outcome(None, {}))


def result_row(  # noqa: PLR0913
    *,
    identity: dict,
    params: dict,
    dim: int,
    loss_fn: str,
    history: TrainingHistory | None,
    constraint_kinds: dict[str, str] | None = None,
    trial_id: int = 0,
    searched: list[str] | None = None,
    failed: bool = False,
    error: str | None = None,
    **extra,
) -> dict:
    """Build one result row. The only place the column set is decided.

    Parameters
    ----------
    identity
        Any of :py:data:`IDENTITY_FIELDS`; whatever is missing is null. A run has no
        ``search``/``base``, a search has no ``warm_start`` of its own beyond the
        base experiment's -- both are ordinary nulls, not absent columns.
    params
        The complete hyperparameter dict -- ``ExperimentSpec.hyperparams`` for a run,
        ``src.search_core.resolve_params`` for a trial. Every ``SPEC_AXES`` field and
        every ``lambda_<name>`` is present whether or not it was searched, so the
        columns do not depend on which axes a particular search happened to move.
        ``target_gen`` and ``init_gen`` live here and only here.
    loss_fn
        The function's ``__name__`` ("l2_divergence"), which is what every reader
        already expects; ``src.experiments.SHORT_LOSS`` maps it back.
    history
        ``None`` for a trial that crashed, which yields empty curves.
    extra
        Values for the scored and refine blocks. An unknown key raises: a writer that
        invents a column is exactly how the schemas drifted apart, so it is rejected
        at the point of writing rather than discovered at the point of reading.
    """
    row = {
        **{field: identity.get(field) for field in IDENTITY_FIELDS},
        **params,
        "trial_id": trial_id,
        "searched": list(searched or []),
        "failed": failed,
        "error": error,
        "dim": dim,
        "loss_fn": loss_fn,
        **_outcome(history, constraint_kinds or {}),
        **SCORED_FIELDS,
        **REFINE_FIELDS,
    }
    unknown = sorted(set(extra) - set(row))
    if unknown:
        raise KeyError(
            f"result_row: unknown column(s) {unknown}. Every driver writes the same "
            f"schema, so a new column is added to IDENTITY_FIELDS, SCORED_FIELDS or "
            f"REFINE_FIELDS in src/results_io.py, not passed through `extra`."
        )
    row.update(extra)
    return row


def save_results(  # noqa: PLR0913
    data_dir: Path,
    stem: str,
    *,
    results: dict[tuple[int, str], TrainingHistory],
    title: str,
    k_target: int,
    k_reduced: int,
    constraint_kinds: dict[str, str],
    params: dict,
    n_steps: int | None = None,
    n_inits: int | None = None,
    warm_start: str | None = None,
    trainable: list[str] | None = None,
) -> Path:
    """Write one row per ``(dim, loss_fn)`` to ``<stem>.parquet``. Returns the path.

    ``params`` is ``ExperimentSpec.hyperparams``: an experiment is a search of one
    trial, so it records the configuration it ran at in the same columns a trial
    does. ``target_gen``/``init_gen`` come from there, which is why they are not
    arguments here.
    """
    identity = {
        "stem": stem,
        "title": title,
        "k_target": k_target,
        "k_reduced": k_reduced,
        "trainable": trainable,
        "warm_start": warm_start,
        "n_steps": n_steps,
        "n_inits": n_inits,
    }
    rows = [
        result_row(
            identity=identity,
            params=params,
            dim=dim,
            loss_fn=loss_fn,
            history=history,
            constraint_kinds=constraint_kinds,
            objective=_last(history.divergence),
            trial_state="COMPLETE",
        )
        for (dim, loss_fn), history in results.items()
    ]
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{stem}{SUFFIX}"
    pl.DataFrame(rows, infer_schema_length=None).write_parquet(path)
    return path


def load_results(path: Path, *, trial_id: int | None = None) -> dict:
    """Reconstruct the bundle from a result Parquet.

    Returns ``results`` (``(dim, loss_fn) -> TrainingHistory``) plus ``dims``,
    ``loss_fns`` (names, in original order), ``title``, ``k_target``, ``k_reduced``,
    ``stem``, ``constraint_kinds``, the ``target_gen``/``init_gen``/``warm_start``
    names and the row's ``params`` -- everything the plot and moment readers need.
    Values come back as ``None`` for files written before they were recorded.

    A search or refinement file holds several trials per ``(dim, loss_fn)``, which is
    one ``TrainingHistory`` too many for a bundle keyed by the cell alone; pass
    ``trial_id`` to pick one. Without it such a file raises rather than keeping
    whichever row the comprehension happened to write last.
    """
    rows = list(pl.read_parquet(path).iter_rows(named=True))
    if trial_id is not None:
        rows = [r for r in rows if r.get("trial_id") == trial_id]
        if not rows:
            raise ValueError(f"{path.name}: no row with trial_id={trial_id}")

    seen: dict[tuple[int, str], int] = {}
    for row in rows:
        cell = (row["dim"], row["loss_fn"])
        seen[cell] = seen.get(cell, 0) + 1
    repeated = sorted(cell for cell, n in seen.items() if n > 1)
    if repeated:
        available = sorted({r.get("trial_id") for r in rows})
        raise ValueError(
            f"{path.name} has several trials per cell {repeated}; pass trial_id= to "
            f"choose one (have {available})"
        )

    results = {
        (r["dim"], r["loss_fn"]): TrainingHistory(
            divergence=r["divergence"],
            normalized_divergence=r.get("normalized_divergence") or [],
            nise=r.get("nise") or [],
            mean_mahalanobis=r.get("mean_mahalanobis") or [],
            cov_riemannian=r.get("cov_riemannian") or [],
            augmented_loss=r["augmented_loss"],
            constraint_violations={c["name"]: c["values"] for c in r["constraints"]},
            all_final_params=r["finals"],
            all_init_params=r.get("inits") or [],
            all_cold_init_params=r.get("cold_inits") or [],
            target_params=r["target"],
        )
        for r in rows
    }
    first = rows[0]
    return {
        "results": results,
        "dims": sorted({r["dim"] for r in rows}),
        "loss_fns": list(dict.fromkeys(r["loss_fn"] for r in rows)),  # keep order
        "title": first["title"],
        "k_target": first["k_target"],
        "k_reduced": first.get("k_reduced", first.get("k_pred")),
        "stem": first["stem"],
        "target_gen": first.get("target_gen"),
        "init_gen": first.get("init_gen"),
        "warm_start": first.get("warm_start"),
        "trainable": first.get("trainable"),
        "trial_id": first.get("trial_id"),
        "params": {k: v for k, v in first.items() if k not in _FIXED_COLUMNS},
        "constraint_kinds": {c["name"]: c["kind"] for c in first["constraints"]},
    }
