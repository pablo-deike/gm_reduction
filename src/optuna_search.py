r"""Optuna hyperparameter search over the axes declared in ``search.yaml``.

The sibling of :py:mod:`src.grid_search`: same manifest, same axes, same per-trial
body (both are built on :py:mod:`src.search_core`), but instead of enumerating a
cartesian product it lets an Optuna sampler choose where to spend the budget. That
buys two things the grid cannot do — continuous ``{low, high, log}`` ranges, which is
the natural shape for learning rates and \rho, and a sampler that concentrates trials
near what has worked so far.

The price is that a sampler needs an objective, which the grid path deliberately does
not have. Here it is:

* **minimise** :func:`src.search_core.search_objective` -- the final divergence plus
  each soft constraint's final penalty at the base experiment's ``lambda`` -- and
* hand the final **hard**-constraint violations to Optuna as constraints, so it
  prefers feasible trials and only compares the objective among them.

The divergence is the objective whether or not the base freezes its components: it is
what the training loops exist to minimise. The convex (weights-only) base has a
computable global optimum, but that optimum is *not* the objective — it is a reference
to compare a finished run against, produced separately by
``src.run_convex_weights``.

Only *hard* constraints are treated as constraints. A soft constraint is a penalty
term inside the objective, so scoring it again as a feasibility requirement would
double-count it. Its weight is the base's ``lambda``, fixed across trials, so a search
over ``lambda`` cannot win by shrinking its own penalty. A base experiment with no
hard constraints runs as plain unconstrained TPE.

One study is created per ``(dim, loss_fn)`` cell, each with its own sampler state,
because the divergences are on different scales and (as the constant-\rho runs showed)
want different learning rates; a single objective averaged over them would just track
whichever divergence is numerically largest. The best parameters are therefore
reported per cell.

Usage::

    uv run python -m src.optuna_search --list
    uv run python -m src.optuna_search penalty_schedule_optuna --dry-run
    uv run python -m src.optuna_search penalty_schedule_optuna --n-trials 40
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import optuna
import polars as pl

from src.experiments import LOSS_FNS, ExperimentSpec, load_experiments
from src.search_core import (
    ROOT,
    SearchSpec,
    best_params_report,
    build_axes,
    hard_names,
    hard_violations,
    is_range,
    load_searches,
    resolve_params,
    run_one_trial,
    score_rows,
    search_objective,
    searched_columns,
    write_best_params,
)

DATA_DIR = ROOT / "data" / "optuna_search"

# Constraint value standing in for "as violated as it gets", used for trials that
# crashed. Optuna's convention is that a constraint is satisfied when it is <= 0.
INFEASIBLE = 1e6

SAMPLERS = {
    "tpe": optuna.samplers.TPESampler,
    "random": optuna.samplers.RandomSampler,
}


def suggest(trial: optuna.Trial, axis: str, spec: list | dict):
    """Ask ``trial`` for a value of ``axis``, from a list of values or a range.

    A list becomes a categorical choice (so a list-based search runs under either
    driver); a ``{low, high, log}`` range becomes ``suggest_int`` when both bounds are
    integers — which is what ``max_iter`` and ``history_size`` need — and
    ``suggest_float`` otherwise.
    """
    if not is_range(spec):
        return trial.suggest_categorical(axis, spec)
    low, high, log = spec["low"], spec["high"], spec.get("log", False)
    if isinstance(low, int) and isinstance(high, int):
        return trial.suggest_int(axis, low, high, log=log)
    return trial.suggest_float(axis, float(low), float(high), log=log)


def _show(params: dict) -> str:
    """One-line ``k=v`` rendering of a trial's parameters.

    ``:g`` keeps the numeric axes short, but the generator axes are names, so only
    numbers go through it.
    """
    return " ".join(
        f"{k}={v:g}" if isinstance(v, (int, float)) else f"{k}={v}"
        for k, v in params.items()
    )


def _constraints_of(row: dict, tolerance: float) -> list[float]:
    """Hard-constraint violations of a finished trial, shifted so <= 0 means feasible.

    Optuna's ``constraints_func`` convention; the rule itself lives in
    :func:`src.search_core.hard_violations` because ``src.refine`` applies the same one
    to a finished search's Parquet.
    """
    return hard_violations(row, tolerance)


def make_sampler(search: SearchSpec, base: ExperimentSpec, seed: int):
    """The configured sampler, constrained by the base's hard constraints if it has any."""
    try:
        sampler_cls = SAMPLERS[search.sampler]
    except KeyError as exc:
        raise ValueError(
            f"{search.name!r}: unknown sampler {search.sampler!r} "
            f"(have {sorted(SAMPLERS)})"
        ) from exc
    n_hard = len(hard_names(base))
    if not n_hard:
        return sampler_cls(seed=seed)
    # A pruned or crashed trial never sets the attribute; Optuna needs the same
    # constraint count on every trial, hence the fixed-length fallback.
    return sampler_cls(
        seed=seed,
        constraints_func=lambda t: t.user_attrs.get(
            "constraint", [INFEASIBLE] * n_hard
        ),
    )


def run_study(
    search: SearchSpec,
    base: ExperimentSpec,
    dim: int,
    loss_fn: str,
    *,
    n_trials: int,
    seed: int,
    storage: str | None,
) -> tuple[list[dict], optuna.Study]:
    """Optimise one ``(dim, loss_fn)`` cell; returns its rows and the finished study."""
    cell = replace(search, dims=[dim], loss_fns=[loss_fn])
    axes, _ = build_axes(search, base)
    searched = searched_columns(axes, base)
    n_hard = len(hard_names(base))
    rows: list[dict] = []

    def objective(trial: optuna.Trial) -> float:
        params = resolve_params(
            base, {axis: suggest(trial, axis, spec) for axis, spec in axes.items()}
        )
        print(f"[trial {trial.number + 1:3d}/{n_trials}] {_show(trial.params)}")
        row = run_one_trial(cell, base, trial.number, params, searched)[0]
        rows.append(row)

        if row["failed"] or row["final_divergence"] is None:
            trial.set_user_attr("constraint", [INFEASIBLE] * n_hard)
            raise optuna.TrialPruned  # skipped by the sampler, still written to Parquet

        trial.set_user_attr(
            "constraint", _constraints_of(row, search.feasibility_tolerance)
        )
        return search_objective(row, base)

    study = optuna.create_study(
        direction="minimize",
        sampler=make_sampler(search, base, seed),
        storage=storage,
        study_name=f"{search.stem}_d{dim}_{loss_fn}",
        load_if_exists=storage is not None,
    )
    study.optimize(objective, n_trials=n_trials)

    # `score_rows` fills objective/feasible and a COMPLETE/FAIL `trial_state`; the
    # study knows better than that -- PRUNED is neither -- so its own state wins.
    score_rows(rows, search.feasibility_tolerance, base)
    for row, trial in zip(rows, study.trials):
        row["trial_state"] = trial.state.name
    return rows, study


def best_feasible(study: optuna.Study, n_hard: int) -> optuna.trial.FrozenTrial | None:
    """Lowest-objective trial that satisfies every constraint, or ``None``.

    ``study.best_trial`` ignores ``constraints_func`` entirely, so with constraints in
    play it can name an infeasible trial. This picks the best trial that is actually
    usable.
    """
    feasible = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and t.value is not None
        and all(c <= 0 for c in t.user_attrs.get("constraint", [INFEASIBLE] * n_hard))
    ]
    return min(feasible, key=lambda t: t.value) if feasible else None


def _report_best(study: optuna.Study, search: SearchSpec, n_hard: int) -> None:
    """Print the best feasible trial of a finished study, and the best overall.

    Deliberately never touches ``study.best_trial``: with ``constraints_func`` in play
    Optuna raises ``ValueError("No feasible trials are completed yet.")`` from it, and
    even when it succeeds it ignores the constraints entirely.
    """
    completed = [
        t
        for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
    ]
    if not completed:
        print("  no trial completed (every trial crashed or was pruned)")
        return

    best = best_feasible(study, n_hard)
    if best is None:

        def violation(t: optuna.trial.FrozenTrial) -> float:
            return max(
                t.user_attrs.get("constraint", [INFEASIBLE] * n_hard), default=0.0
            )

        # Least-violating first, as `src.search_core.rank_trials` ranks them.
        loose = min(completed, key=lambda t: (violation(t), t.value))
        worst = violation(loose)
        print(
            f"  no feasible trial at tolerance {search.feasibility_tolerance:g} "
            f"(smallest max-violation, shifted by it: {worst:.3g})"
        )
        print(
            f"  least-violating trial {loose.number}: objective={loose.value:.6g}  "
            + _show(loose.params)
        )
        return

    print(
        f"  best feasible: trial {best.number} objective={best.value:.6g}  "
        + _show(best.params)
    )


def run_search(
    search: SearchSpec,
    base: ExperimentSpec,
    *,
    n_trials: int,
    seed: int,
    storage: str | None = None,
) -> list[dict]:
    """Run one study per ``(dim, loss_fn)`` cell and return every trial's rows."""
    dims = search.dims if search.dims is not None else base.dims
    loss_fns = search.loss_fns if search.loss_fns is not None else base.loss_fns
    n_hard = len(hard_names(base))

    rows: list[dict] = []
    for dim in dims:
        for loss_name in loss_fns:
            print(f"\n--- study: dim={dim} loss={loss_name} ---")
            cell_rows, study = run_study(
                search,
                base,
                dim,
                loss_name,
                n_trials=n_trials,
                seed=seed,
                storage=storage,
            )
            rows.extend(cell_rows)

            _report_best(study, search, n_hard)
    return rows


def describe(search: SearchSpec, base: ExperimentSpec, n_trials: int) -> None:
    """Print the axes and the cost of ``search`` without running anything."""
    axes, dropped = build_axes(search, base)
    n_steps = search.n_steps if search.n_steps is not None else base.n_steps
    dims = search.dims if search.dims is not None else base.dims
    loss_fns = search.loss_fns if search.loss_fns is not None else base.loss_fns
    cells = len(dims) * len(loss_fns)

    print(
        f"\n=== {search.name} (base={search.base}, solver={base.solver}, "
        f"sampler={search.sampler}) ==="
    )
    print(
        f"  budget: n_steps={n_steps} n_inits={search.n_inits} "
        f"dims={dims} loss_fns={loss_fns}"
    )
    print(
        f"  problem: k={search.k_target}->{search.k_reduced} "
        f"trainable={base.trainable or 'all'}"
    )
    for axis, values in axes.items():
        kind = "range" if is_range(values) else "list "
        print(f"  axis    {axis:<28} {kind} {values}")
    for axis, reason in dropped.items():
        print(f"  pruned  {axis:<28} ({reason})")
    hard = hard_names(base)
    print(f"  constraints steering the sampler: {hard or 'none (unconstrained TPE)'}")
    print(
        f"  {cells} studies x {n_trials} trials = {cells * n_trials} trials -> "
        f"{cells * n_trials * search.n_inits} training runs, "
        f"{cells * n_trials} rows"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Optuna-search optimizer hyperparameters from search.yaml."
    )
    parser.add_argument("names", nargs="*", help="Search name(s) to run (see --list).")
    parser.add_argument("--all", action="store_true", help="Run every search.")
    parser.add_argument("--list", action="store_true", help="List searches and exit.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the axes and trial count without training.",
    )
    parser.add_argument(
        "--n-trials", type=int, default=None, help="Override trials per study."
    )
    parser.add_argument("--n-steps", type=int, default=None, help="Override n_steps.")
    parser.add_argument("--n-inits", type=int, default=None, help="Override n_inits.")
    parser.add_argument(
        "--dims", type=int, nargs="+", default=None, help="Override the dims to sweep."
    )
    parser.add_argument(
        "--loss-fns",
        nargs="+",
        default=None,
        help="Override the divergences to sweep (l2/cs).",
    )
    parser.add_argument(
        "--stagnation-window",
        type=int,
        default=None,
        help="Override the early-stop window (0 = no early stop).",
    )
    parser.add_argument("--k-target", type=int, default=None, help="Override k_target.")
    parser.add_argument(
        "--k-reduced", type=int, default=None, help="Override k_reduced."
    )
    parser.add_argument("--seed", type=int, default=0, help="Sampler seed (default 0).")
    parser.add_argument(
        "--storage",
        default=None,
        help="Optional Optuna storage URL (e.g. sqlite:///study.db) so studies "
        "persist and can be read by optuna-dashboard. Default: in-memory.",
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Override the output Parquet path."
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Keep Optuna's own INFO logging."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    searches = load_searches()
    experiments = load_experiments()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.verbose:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.list:
        width = max(len(n) for n in searches)
        for name, search in searches.items():
            axes, _ = build_axes(search, experiments[search.base])
            print(
                f"  {name:<{width}}  base={search.base}  sampler={search.sampler}  "
                f"n_trials={search.n_trials}  axes=[{', '.join(axes)}]"
            )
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

    for search in selected:
        for attr in ("n_steps", "n_inits", "dims", "loss_fns", "k_target", "k_reduced"):
            value = getattr(args, attr)
            if value is not None:
                setattr(search, attr, value)
        if args.stagnation_window is not None:
            search.stagnation_window = args.stagnation_window
        n_trials = args.n_trials if args.n_trials is not None else search.n_trials

        base = experiments.get(search.base)
        if base is None:
            parser.error(
                f"{search.name!r}: base experiment {search.base!r} is not in "
                f"experiments.yaml"
            )
        unknown_loss = set(search.loss_fns or ()) - set(LOSS_FNS)
        if unknown_loss:
            parser.error(f"unknown loss_fns: {sorted(unknown_loss)}")

        describe(search, base, n_trials)
        if args.dry_run:
            continue

        rows = run_search(
            search, base, n_trials=n_trials, seed=args.seed, storage=args.storage
        )
        out = args.out or DATA_DIR / f"{search.stem}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        for row in rows:
            row["sampler"], row["n_trials"] = search.sampler, n_trials
        df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
            pl.col("error").cast(pl.Utf8)
        )
        df.write_parquet(out)
        failed = sum(1 for r in rows if r["failed"])
        print(
            f"\nSaved {len(rows)} rows to {out}"
            + (f" ({failed} failed)" if failed else "")
        )

        report = best_params_report(
            rows,
            search=search,
            source=out,
            tolerance=search.feasibility_tolerance,
            driver="optuna",
            sampler=search.sampler,
            n_trials=n_trials,
        )
        if report["cells"]:
            best = write_best_params(out.with_suffix(".best.yaml"), report)
            print(f"Best per cell -> {best}")
        else:
            print("No trial scored, so no best-parameters file was written.")


if __name__ == "__main__":
    main()
