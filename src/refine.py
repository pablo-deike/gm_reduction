r"""Continue training the best trial of a finished search.

A search trial is deliberately short — ``search.yaml`` says so — so the winning
configuration is reported and then thrown away half-trained. This driver reads a
finished search's Parquet, picks the best trial per ``(dim, loss_fn)`` cell, rebuilds
that trial's best fitted mixture and keeps optimising it with the *same*
hyperparameters **until it converges**. Nothing is re-derived from a fresh random
init: the search's compute is the starting point.

The result is the best iterate, not the last
--------------------------------------------

The violations do not settle: measured on ``nonconvex_hard_moments_k50_optuna_lbfgs``
they sat on a flat plateau for all 947 steps while the divergence halved, so the step
a run stops on is arbitrary and was both worse and infeasible there. Every step is
therefore scored — feasible first, then lowest divergence (:func:`src.training._keep_best`,
via ``TrainingConfig.feasible_tolerance``) — and the best one is what the row carries
in ``finals`` and ``final_divergence``, with ``best_step`` pointing into the curves.

``--max-steps`` is a cap; the run also stops once the divergence's window mean moves by
less than ``--min-change`` (:func:`src.training._divergence_settled`). A search sets
``stagnation_window: 0`` to keep trial budgets comparable, which a refinement must not
inherit, so it is not carried over; ``--stagnation-window 0`` restores it.

The warm start is possible because a search row already carries the mixtures.
:func:`src.search_core.rows_for_trial` writes ``target`` (one struct) and ``finals``
(one struct per init) in exactly the schema :mod:`src.results_io` uses, so the
checkpoint is on disk already and :func:`src.reduction.params.to_mixture` reads it
back.

Selection
---------

Per cell, **feasible first, then lowest divergence** — the rule
:func:`src.optuna_search.best_feasible` applies to a study, applied here to the
Parquet so it works for a grid search too (a grid Parquet has no ``feasible``
column; :func:`src.search_core.hard_violations` recomputes it). When no trial in a
cell is feasible the lowest-divergence one is refined anyway and the row records
``selected_by="infeasible"`` — a refinement never quietly promotes an infeasible
trial to a feasible one.

Which initialisation
--------------------

``final_divergence`` is the mean over inits (``src.utils.average_histories``
averages every curve element-wise) while ``finals`` holds one mixture per init, so
the row's score does not name a single mixture. Each stored final is re-scored
against the stored target — one divergence evaluation each, nothing next to the
``O(K^2)`` Gram builds one training step already does — and the best one is
continued.

``GaussianMixture`` validates sum-to-one at ``torch.isclose``'s default (~1e-5),
stricter than every ``feasibility_tolerance`` in ``search.yaml``, so a result the
search itself called feasible can still fail to reconstruct. Drift *within* the
tolerance is absorbed by clamping and renormalising — the optimiser was only ever
asked to satisfy the constraint to that tolerance — and the absorbed amount is
recorded per row as ``warm_start_weight_drift`` / ``warm_start_weight_min``, so a
repair is never invisible. Drift *beyond* it is not repaired and the cell is skipped
with the reason: that is the genuinely off-simplex result ``KNOWN_ISSUES.md`` section
3 is about, and renormalising it would turn a failure into a different mixture. A
collapsed covariance is not repairable either way and skips the cell too.

What a restart does not carry over
----------------------------------

A refined curve is **not** the tail of one long run. Three pieces of state are lost
or only approximated, and none of them is recoverable from the Parquet:

1. **The Cooper multipliers ``\lambda`` restart at 0.** They are initialised at zero
   in every loop and recorded nowhere, so a dual variable that had climbed over the
   search's budget starts again.
2. **``\rho`` is resumed only approximately.** Unlike ``\lambda`` it is recorded —
   the ``penalties`` column holds one series per constraint — but
   ``TrainingConfig.penalty_coefficient`` is a single scalar shared by every
   constraint while the schedule grows each one independently. ``--resume-rho``
   (the default) therefore takes the *maximum* over each constraint's last recorded
   ``\rho``; ``--no-resume-rho`` restores the trial's initial value instead.
3. **``SIGMA = 1e-4`` is re-added to the Cholesky diagonal on entry** (see
   :mod:`src.training`), so each warm start inflates the covariances a little. That
   floor alone puts an exact initialisation at a ``second_moment`` violation of
   ~2.3e-4, which is the tolerance a refined run's feasibility has to be read
   against.

``warm_start_divergence`` is recorded for this reason: it is the divergence of the
continued mixture before a single step is taken, so it can be compared against the
source trial's score to see how much the restart itself cost.

Usage::

    uv run python -m src.refine --list
    uv run python -m src.refine penalty_schedule_optuna --dry-run
    uv run python -m src.refine penalty_schedule_optuna
    uv run python -m src.refine penalty_schedule_optuna --min-change 1e-6
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from operator import itemgetter
from pathlib import Path

import polars as pl
import torch

from src.experiments import (
    LOSS_FNS,
    ExperimentSpec,
    load_experiments,
    make_config_factory,
)
from src.reduction.params import to_mixture
from src.search_core import (
    ROOT,
    SPEC_AXES,
    SearchSpec,
    hard_violations,
    load_searches,
    rows_for_trial,
    soft_names,
    trial_spec,
)
from src.training import TrainingHistory, set_trainable

DATA_DIR = ROOT / "data" / "refine"

# Where a finished search leaves its Parquet, tried in this order. Mirrors
# ``src.grid_search.DATA_DIR`` and ``src.optuna_search.DATA_DIR`` without importing
# either driver — refining a pure grid search must not require Optuna installed.
SOURCE_DIRS = (ROOT / "data" / "grid_search", ROOT / "data" / "optuna_search")

# The Parquet's ``loss_fn`` column stores ``loss_fn.__name__`` ("l2_divergence"),
# while the manifests are keyed by the short name ("l2").
SHORT_LOSS = {fn.__name__: name for name, fn in LOSS_FNS.items()}

# A refinement runs to convergence, so these are a *cap* and a stopping rule, not a
# budget. The window is deliberately wider than an experiment's default of 3: a search
# trial is short enough that a three-step plateau is often just a slow patch, and
# stopping there would hand back a run barely past its warm start.
DEFAULT_MAX_STEPS = 1000
DEFAULT_STAGNATION_WINDOW = 10
DEFAULT_MIN_CHANGE = 1e-5


# ---------------------------------------------------------------------------
# Source Parquet
# ---------------------------------------------------------------------------


def find_source(search: SearchSpec, explicit: Path | None = None) -> Path:
    """The Parquet to refine from, or raise ``FileNotFoundError`` naming where it looked."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"no such file: {explicit}")
        return explicit
    candidates = [d / f"{search.stem}.parquet" for d in SOURCE_DIRS]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{search.name!r}: no finished search found at "
        + " or ".join(str(c) for c in candidates)
        + ". Run the search first, or pass --source."
    )


def load_trials(path: Path) -> list[dict]:
    """Rows of a search Parquet as plain dicts, with crashed trials dropped."""
    rows = list(pl.read_parquet(path).iter_rows(named=True))
    return [r for r in rows if not r.get("failed")]


def cells(rows: list[dict]) -> dict[tuple[int, str], list[dict]]:
    """Group rows by ``(dim, loss_fn)`` — the cell across which scores are comparable."""
    grouped: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["dim"], row["loss_fn"]), []).append(row)
    return grouped


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def rank_trials(rows: list[dict], tolerance: float) -> tuple[list[tuple[dict, str]], float]:
    """Every scored row of one cell in preference order, plus the cell's best violation.

    Feasible rows first, each group sorted by ``final_divergence`` — so the head of the
    list is the trial to refine and the tail is what to fall back on when a preferred
    trial turns out not to be rebuildable. Each row is paired with ``"feasible"`` or
    ``"infeasible"`` so the choice is recorded rather than assumed.

    The second return value is the cell's smallest max-violation, worth reporting when
    nothing is feasible so the caller can say how far off the whole cell was.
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

    by_divergence = itemgetter("final_divergence")
    worst = min(
        max(hard_violations(r, tolerance), default=0.0) + tolerance for r in scored
    )
    return (
        [(r, "feasible") for r in sorted(feasible, key=by_divergence)]
        + [(r, "infeasible") for r in sorted(infeasible, key=by_divergence)],
        worst,
    )


def select_trial(rows: list[dict], tolerance: float) -> tuple[dict, str, float]:
    """The single best row of one cell: feasible first, then lowest ``final_divergence``."""
    ranked, worst = rank_trials(rows, tolerance)
    row, selected_by = ranked[0]
    return row, selected_by, (0.0 if selected_by == "feasible" else worst)


def simplex_drift(params: dict) -> tuple[float, float]:
    """``(sum - 1, most negative weight)`` of a stored mixture — how far off the simplex."""
    w = torch.tensor(params["weights"], dtype=torch.float32)
    return float(w.sum() - 1.0), float(w.min().clamp(max=0.0))


def rebuild(params: dict, tolerance: float):
    """Rebuild a ``GaussianMixture`` from a stored ``target``/``finals`` struct.

    ``GaussianMixture`` validates sum-to-one at ``torch.isclose``'s default (~1e-5),
    which is *stricter* than every ``feasibility_tolerance`` in ``search.yaml``, so a
    result the search itself called feasible can still fail to reconstruct. The drift
    within that tolerance is numerically inevitable — the optimiser is only asked to
    satisfy the constraint to ``tolerance`` — so it is absorbed by clamping and
    renormalising, exactly as ``src.toy._gm_from_params`` does and for the same reason.

    Beyond the tolerance nothing is repaired: that is the genuinely off-simplex result
    of ``KNOWN_ISSUES.md`` section 3, renormalising it would silently turn a failure
    into a different mixture, and the caller reports the cell as skipped instead. The
    drift that *was* absorbed is recorded per row, so a repair is never invisible.
    """
    drift, negative = simplex_drift(params)
    if abs(drift) > tolerance or -negative > tolerance:
        raise ValueError(
            f"stored weights are off the simplex beyond the feasibility tolerance "
            f"{tolerance:g} (sum-1 = {drift:+.3g}, most negative = {negative:.3g}): "
            f"this trial's result is not a mixture (KNOWN_ISSUES.md section 3)"
        )
    weights = torch.tensor(params["weights"], dtype=torch.float32).clamp(min=0.0)
    return to_mixture(
        weights / weights.sum(),
        torch.tensor(params["means"], dtype=torch.float32),
        torch.tensor(params["covariances"], dtype=torch.float32),
    )


def trim(history: TrainingHistory) -> None:
    """Drop the right-padding a stopped run leaves behind, in place.

    Every loop pads its histories back to ``config.n_steps`` after an early stop so a
    grid sweep stays stackable by ``average_histories``. A refinement is one run that
    is never averaged, and ``n_steps`` here is a cap rather than a budget, so a run
    that converges at step 60 of 1000 would otherwise carry 940 repeats of its last
    value — enough to bury the real curve in any plot. ``steps_run`` is recorded
    before the padding, so it is exactly where to cut.
    """
    steps = history.steps_run
    for series in (
        history.divergence,
        history.normalized_divergence,
        history.mean_mahalanobis,
        history.cov_riemannian,
        history.augmented_loss,
        *history.constraint_violations.values(),
        *history.penalty_coefficients.values(),
    ):
        del series[steps:]


def score(reduced, target, loss_fn) -> float:
    """Divergence of one mixture against the target, with no graph kept."""
    with torch.no_grad():
        return float(loss_fn(reduced, target))


def select_init(row: dict, loss_fn, tolerance: float) -> tuple[int, float]:
    """Index and score of the best stored final in ``row``.

    The row's ``final_divergence`` is averaged over inits, so each final is re-scored
    to find which single mixture is actually worth continuing. Inits that cannot be
    rebuilt at all are passed over; if none can, the caller skips the cell.
    """
    finals = row["finals"] or []
    if not finals:
        raise ValueError("trial recorded no final mixtures to continue from")
    target = rebuild(row["target"], tolerance)
    scores: dict[int, float] = {}
    reasons: list[str] = []
    for i, final in enumerate(finals):
        try:
            scores[i] = score(rebuild(final, tolerance), target, loss_fn)
        except ValueError as exc:
            reasons.append(f"init {i}: {exc}")
    if not scores:
        raise ValueError(
            f"no stored final of trial {row['trial_id']} is a usable mixture; "
            + reasons[0]
        )
    best = min(scores, key=lambda i: scores[i])
    return best, scores[best]


# ---------------------------------------------------------------------------
# Rebuilding the trial's configuration
# ---------------------------------------------------------------------------


def params_of(row: dict, base: ExperimentSpec) -> dict:
    """The trial's full hyperparameter dict, in the shape ``resolve_params`` produces."""
    params = {axis: row[axis] for axis in SPEC_AXES}
    for cname in soft_names(base):
        params[f"lambda_{cname}"] = row[f"lambda_{cname}"]
    return params


def resumed_rho(row: dict) -> float | None:
    r"""Largest last-recorded \rho over the trial's constraints, or ``None``.

    ``TrainingConfig.penalty_coefficient`` is one scalar for every constraint while
    the schedule grows each independently, so the maximum is the closest a restart
    can get — see the module docstring.
    """
    lasts = [p["values"][-1] for p in (row.get("penalties") or []) if p["values"]]
    return max(lasts) if lasts else None


def refine_spec(
    row: dict,
    search: SearchSpec,
    base: ExperimentSpec,
    *,
    max_steps: int,
    stagnation_window: int,
    rho: float | None,
) -> tuple[SearchSpec, ExperimentSpec]:
    """The single-cell search and experiment spec a refinement run needs.

    ``max_steps`` is a *cap*, not a target: the search's ``stagnation_window: 0`` ("no
    early stop", which keeps trial budgets comparable) is deliberately **not** carried
    over, because a refinement is not competing with anything and should stop when the
    divergence plateaus. ``trial_spec`` maps a window of 0 back to ``n_steps``, so
    passing ``stagnation_window=0`` here restores the fixed-budget behaviour and spends
    the whole cap.
    """
    cell = replace(
        search,
        dims=[row["dim"]],
        loss_fns=[SHORT_LOSS[row["loss_fn"]]],
        n_steps=max_steps,
        stagnation_window=stagnation_window,
        n_inits=1,
    )
    spec = trial_spec(base, cell, params_of(row, base))
    if rho is not None:
        spec = replace(spec, penalty_coefficient=rho)
    return cell, spec


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def plan_cell(
    rows: list[dict],
    search: SearchSpec,
    base: ExperimentSpec,
    *,
    tolerance: float,
    max_steps: int,
    stagnation_window: int,
    min_change: float,
    resume_rho: bool,
) -> dict:
    """Everything a refinement needs, decided without training anything.

    Shared by ``--dry-run`` and the real run so the two can never disagree about which
    trial and which init would be continued.
    """
    ranked, worst = rank_trials(rows, tolerance)
    loss_fn = LOSS_FNS[SHORT_LOSS[ranked[0][0]["loss_fn"]]]

    # Walk the ranking rather than taking only its head: the preferred trial may have
    # ended off the simplex (KNOWN_ISSUES.md section 3) and so not be rebuildable at
    # all, in which case the next-best trial is still worth continuing.
    reasons: list[str] = []
    for row, selected_by in ranked:
        try:
            init, warm_start = select_init(row, loss_fn, tolerance)
            break
        except ValueError as exc:
            reasons.append(f"trial {row['trial_id']}: {exc}")
    else:
        raise ValueError("; ".join(reasons))

    rho = resumed_rho(row) if resume_rho else None
    cell, spec = refine_spec(
        row,
        search,
        base,
        max_steps=max_steps,
        stagnation_window=stagnation_window,
        rho=rho,
    )
    return {
        "row": row,
        "base": base,
        "tolerance": tolerance,
        "min_change": min_change,
        "max_steps": max_steps,
        "selected_by": selected_by,
        "passed_over": reasons,
        "worst_violation": 0.0 if selected_by == "feasible" else worst,
        "loss_fn": loss_fn,
        "init": init,
        "warm_start": warm_start,
        "rho": rho,
        "cell": cell,
        "spec": spec,
    }


def describe_cell(dim: int, loss_name: str, plan: dict, n_trials: int) -> None:
    """One cell's decision, printed identically by ``--dry-run`` and the real run."""
    row = plan["row"]
    print(f"\n--- cell: dim={dim} loss={loss_name} ({n_trials} trials) ---")
    if plan["selected_by"] == "infeasible":
        print(
            f"  no feasible trial (smallest max-violation: {plan['worst_violation']:.3g})"
        )
    for reason in plan["passed_over"]:
        print(f"  passed over {reason}")
    print(
        f"  trial {row['trial_id']} [{plan['selected_by']}]  "
        f"searched divergence={row['final_divergence']:.6g} (mean over "
        f"{row['n_inits']} inits)"
    )
    drift, negative = simplex_drift(row["finals"][plan["init"]])
    print(
        f"  continuing init {plan['init']} of {len(row['finals'])}, "
        f"divergence={plan['warm_start']:.6g}"
    )
    print(
        f"  rebuild absorbs weight drift sum-1 = {drift:+.3g}"
        + (f", most negative = {negative:.3g}" if negative < 0 else "")
    )
    rho = plan["rho"]
    window = plan["spec"].stagnation_window
    budget = (
        f"up to {plan['max_steps']} more steps, stopping once the divergence moves "
        f"less than {plan['min_change']:g} over {window} steps"
        if window < plan["max_steps"]
        else f"{plan['max_steps']} more steps, no early stop"
    )
    print(
        f"  {budget}, "
        + (f"rho resumed at {rho:.6g}" if rho is not None else "rho at the trial value")
    )


def refine_cell(plan: dict, search: SearchSpec, source: Path) -> list[dict]:
    """Run one cell's continuation and return its rows."""
    row, spec, cell = plan["row"], plan["spec"], plan["cell"]
    dim = row["dim"]

    tolerance = plan["tolerance"]
    final = row["finals"][plan["init"]]
    target_gm = rebuild(row["target"], tolerance)
    reduced_gm = set_trainable(rebuild(final, tolerance), spec.trainable)
    drift, negative = simplex_drift(final)

    # Not ``run_grid``: its two jobs are to draw the target and to sweep over inits,
    # and a refinement must do neither. This is the direct call the reduction
    # comparison and the toy module already use.
    # The relative-change convergence test is opted into on the config; every other
    # caller leaves it None and keeps the pairwise plateau test.
    config = replace(
        make_config_factory(spec, k_reduced=search.k_reduced)(dim),
        min_abs_change=plan["min_change"],
        feasible_tolerance=tolerance,
    )
    history: TrainingHistory = spec.run_fn(
        reduced_gm, target_gm, plan["loss_fn"], config
    )
    history.target_params = row["target"]
    converged = history.steps_run < spec.n_steps
    trim(history)
    # The run's result is the best iterate it passed through, not the arbitrary point
    # its oscillation happened to stop on.
    best = history.best
    history.all_final_params = [best["params"]]

    rows = rows_for_trial(
        cell,
        spec,
        row["trial_id"],
        params_of(row, plan["base"]),
        row["searched"],
        {(dim, row["loss_fn"]): history},
        None,
    )
    return [
        {
            **r,
            "source": str(source),
            "source_trial_id": row["trial_id"],
            "source_init": plan["init"],
            "source_final_divergence": row["final_divergence"],
            "warm_start_divergence": plan["warm_start"],
            "max_steps": plan["max_steps"],
            "stagnation_window": spec.stagnation_window,
            "min_change": plan["min_change"],
            # `steps_run` (already on the row) is what it actually spent; `converged`
            # says whether it stopped on the plateau or ran out of cap.
            "converged": converged,
            # The returned mixture is `best`, so the headline numbers describe it.
            "final_divergence": best["divergence"],
            "best_step": best["step"],
            "best_violation": best["violation"],
            "feasible": best["feasible"],
            "selected_by": plan["selected_by"],
            "resumed_rho": plan["rho"],
            "warm_start_weight_drift": drift,
            "warm_start_weight_min": negative,
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# One search
# ---------------------------------------------------------------------------


def run_refine(  # noqa: PLR0913
    search: SearchSpec,
    base: ExperimentSpec,
    source: Path,
    *,
    tolerance: float,
    max_steps: int,
    stagnation_window: int,
    min_change: float,
    resume_rho: bool,
    dims: list[int] | None = None,
    loss_fns: list[str] | None = None,
    dry_run: bool = False,
) -> list[dict]:
    """Refine every cell of one finished search. Returns the rows to write."""
    grouped = cells(load_trials(source))
    if not grouped:
        print(f"  {source} has no completed trial to refine")
        return []

    wanted = {
        cell: rows
        for cell, rows in sorted(grouped.items())
        if (dims is None or cell[0] in dims)
        and (loss_fns is None or SHORT_LOSS.get(cell[1]) in loss_fns)
    }
    if not wanted:
        print(
            f"  no cell of {source.name} matches dims={dims} loss_fns={loss_fns}; "
            f"it has {sorted(grouped)}"
        )
        return []

    out: list[dict] = []
    for (dim, loss_name), rows in wanted.items():
        try:
            plan = plan_cell(
                rows,
                search,
                base,
                tolerance=tolerance,
                max_steps=max_steps,
                stagnation_window=stagnation_window,
                min_change=min_change,
                resume_rho=resume_rho,
            )
        except (ValueError, KeyError) as exc:
            print(f"\n--- cell: dim={dim} loss={loss_name} --- skipped: {exc}")
            continue
        except Exception as exc:  # noqa: BLE001 - an invalid stored mixture, reported not repaired
            print(
                f"\n--- cell: dim={dim} loss={loss_name} --- skipped: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        describe_cell(dim, loss_name, plan, len(rows))
        if dry_run:
            continue
        refined = refine_cell(plan, search, source)
        out.extend(refined)
        report_outcome(refined[-1])
    return out


def report_outcome(row: dict) -> None:
    """One line on what the continuation did and which iterate it kept."""
    stop = (
        f"settled after {row['steps_run']} steps"
        if row["converged"]
        else f"ran the full {row['max_steps']} steps"
    )
    kept = "feasible" if row["feasible"] else "least-violating (none feasible)"
    print(
        f"  {stop}; kept the best {kept} iterate, step {row['best_step']}: "
        f"divergence {row['warm_start_divergence']:.6g} -> {row['final_divergence']:.6g}, "
        f"violation {row['best_violation']:.3g}"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Continue training the best trial of a finished search."
    )
    parser.add_argument("names", nargs="*", help="Search name(s) to refine (see --list).")
    parser.add_argument("--all", action="store_true", help="Refine every search.")
    parser.add_argument(
        "--list", action="store_true", help="List searches and their sources, then exit."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pick the trial and init and print the plan without training.",
    )
    parser.add_argument(
        "--source", type=Path, default=None, help="Search Parquet to refine from."
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=DEFAULT_MAX_STEPS,
        help=(
            f"Cap on the steps to continue for (default {DEFAULT_MAX_STEPS}); "
            "a refinement normally stops on the plateau well before this."
        ),
    )
    parser.add_argument(
        "--stagnation-window",
        type=int,
        default=DEFAULT_STAGNATION_WINDOW,
        help=(
            f"Steps the divergence must hold steady to count as converged "
            f"(default {DEFAULT_STAGNATION_WINDOW}); 0 disables the early stop and "
            "spends the whole --max-steps."
        ),
    )
    parser.add_argument(
        "--min-change",
        type=float,
        default=DEFAULT_MIN_CHANGE,
        help=(
            "Converged once the divergence moves by less than this over the window "
            f"(default {DEFAULT_MIN_CHANGE:g})."
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Override the search's feasibility_tolerance.",
    )
    parser.add_argument(
        "--no-resume-rho",
        action="store_true",
        help=r"Start \rho at the trial's initial value instead of its last recorded one.",
    )
    parser.add_argument(
        "--dims", type=int, nargs="+", default=None, help="Refine only these dims."
    )
    parser.add_argument(
        "--loss-fns", nargs="+", default=None, help="Refine only these loss functions."
    )
    parser.add_argument("--out", type=Path, default=None, help="Override the output path.")
    return parser


def main(argv: list[str] | None = None) -> None:
    searches = load_searches()
    experiments = load_experiments()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list:
        width = max(len(n) for n in searches)
        for name, search in searches.items():
            try:
                where = str(find_source(search).relative_to(ROOT))
            except FileNotFoundError:
                where = "(not run yet)"
            print(f"  {name:<{width}}  base={search.base}  source={where}")
        return

    if args.all:
        selected = list(searches.values())
    elif args.names:
        unknown = [n for n in args.names if n not in searches]
        if unknown:
            parser.error(
                f"unknown search(es): {', '.join(unknown)}. Use --list to see names."
            )
        selected = [searches[n] for n in args.names]
    else:
        parser.error("specify search name(s), --all, or --list.")

    if args.source is not None and len(selected) > 1:
        parser.error("--source names one file, so it takes exactly one search.")

    for search in selected:
        base = experiments.get(search.base)
        if base is None:
            parser.error(
                f"{search.name!r}: base experiment {search.base!r} is not in "
                f"experiments.yaml"
            )
        try:
            source = find_source(search, args.source)
        except FileNotFoundError as exc:
            if args.all:  # a search nobody has run yet is simply not ours to refine
                print(f"\n=== {search.name} === skipped: {exc}")
                continue
            parser.error(str(exc))

        tolerance = (
            args.tolerance
            if args.tolerance is not None
            else search.feasibility_tolerance
        )
        print(f"\n=== {search.name} (base={search.base}) ===")
        print(f"  source: {source}")
        print(f"  feasibility tolerance: {tolerance:g}")

        rows = run_refine(
            search,
            base,
            source,
            tolerance=tolerance,
            max_steps=args.max_steps,
            stagnation_window=args.stagnation_window,
            min_change=args.min_change,
            resume_rho=not args.no_resume_rho,
            dims=args.dims,
            loss_fns=args.loss_fns,
            dry_run=args.dry_run,
        )
        if args.dry_run or not rows:
            continue

        out = args.out or DATA_DIR / f"{search.stem}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        # `error` is all-null here (a crashed continuation raises rather than being
        # recorded), but cast anyway so the schema matches the search Parquet's.
        df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
            pl.col("error").cast(pl.Utf8)
        )
        df.write_parquet(out)
        print(f"\nSaved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
