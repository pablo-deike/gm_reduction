"""Exhaustive grid search over the hyperparameters declared in ``search.yaml``.

Expands the cartesian product of a search's axes, runs the base experiment once per
combination at a reduced budget (fewer steps, fewer inits), and writes every trial's
divergence, augmented-loss and per-constraint-violation curves to one tidy Parquet.

The manifest, the axis vocabulary and the per-trial body all live in
:py:mod:`src.search_core`, which :py:mod:`src.optuna_search` shares; this module owns
only the product expansion and its CLI. An axis declared as a ``{low, high}`` range is
rejected here — a continuous range has no finite product, so those searches are
Optuna-only.

This module produces data only — no figures. Which trial to *use* is still left to
the reader: the Parquet holds every trial's curves and parameters, and `feasible` /
`objective` are recorded as data rather than as a ranking, so nothing is discarded.
The one summary written is ``<stem>.best.yaml``, the winning configuration per
``(dim, loss_fn)`` under the same rule :mod:`src.refine` replays
(:func:`src.search_core.rank_trials`) — a pointer into the Parquet, not a substitute
for it. (The Optuna driver additionally *steers* on that objective, because a sampler
cannot work without one.)

Usage::

    uv run python -m src.grid_search --list
    uv run python -m src.grid_search lbfgs_moments_tuning --dry-run
    uv run python -m src.grid_search lbfgs_moments_tuning
    uv run python -m src.grid_search --all --max-trials 20
"""

from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path

import polars as pl

from src.experiments import ExperimentSpec, load_experiments
from src.search_core import (
    ROOT,
    SearchSpec,
    best_params_report,
    build_axes,
    is_range,
    load_searches,
    resolve_params,
    run_one_trial,
    score_rows,
    searched_columns,
    write_best_params,
)

DATA_DIR = ROOT / "data" / "grid_search"
PARAMS_DIR = ROOT / "params" / "grid_search"


def expand_trials(
    axes: dict[str, list | dict], max_trials: int | None = None, seed: int = 0
) -> list[dict]:
    """Cartesian product of ``axes``, optionally subsampled to ``max_trials``.

    The subsample is drawn with a seeded ``random.Random`` and returned in grid
    order, so a given ``(axes, max_trials, seed)`` always yields the same trials.

    Raises
    ------
    ValueError
        If any axis is a ``{low, high}`` range. Ranges are sampled, not enumerated,
        so such a search has to go through ``src.optuna_search``.
    """
    ranged = [axis for axis, values in axes.items() if is_range(values)]
    if ranged:
        raise ValueError(
            f"cannot grid-expand the range axis/axes {sorted(ranged)}: a "
            f"{{low, high}} range has no finite product. Either give them explicit "
            f"value lists, or run this search with `python -m src.optuna_search`."
        )
    names = list(axes)
    trials = [dict(zip(names, values)) for values in itertools.product(*axes.values())]
    if max_trials is not None and max_trials < len(trials):
        chosen = sorted(random.Random(seed).sample(range(len(trials)), max_trials))
        trials = [trials[i] for i in chosen]
    return trials


def run_search(
    search: SearchSpec,
    base: ExperimentSpec,
    *,
    max_trials: int | None = None,
    seed: int = 0,
) -> list[dict]:
    """Run every trial of ``search`` and return the rows to write."""
    axes, _ = build_axes(search, base)
    trials = expand_trials(axes, max_trials=max_trials, seed=seed)
    searched = searched_columns(axes, base)

    rows: list[dict] = []
    for trial_id, trial in enumerate(trials):
        params = resolve_params(base, trial)
        shown = " ".join(f"{k}={v}" for k, v in trial.items())
        print(f"[{trial_id + 1:3d}/{len(trials)}] {shown}")
        rows.extend(run_one_trial(search, base, trial_id, params, searched))
    return rows


def describe(search: SearchSpec, base: ExperimentSpec, max_trials: int | None) -> None:
    """Print the pruned axes and the cost of ``search`` without running anything."""
    axes, dropped = build_axes(search, base)
    trials = expand_trials(axes, max_trials=max_trials)
    n_steps = search.n_steps if search.n_steps is not None else base.n_steps
    dims = search.dims if search.dims is not None else base.dims
    loss_fns = search.loss_fns if search.loss_fns is not None else base.loss_fns

    print(f"\n=== {search.name} (base={search.base}, solver={base.solver}) ===")
    print(
        f"  budget: n_steps={n_steps} n_inits={search.n_inits} "
        f"dims={dims} loss_fns={loss_fns}"
    )
    for axis, values in axes.items():
        print(f"  axis    {axis:<20} {values}")
    for axis, reason in dropped.items():
        print(f"  pruned  {axis:<20} ({reason})")
    runs = len(trials) * len(dims) * len(loss_fns) * search.n_inits
    print(
        f"  {len(trials)} trials -> {runs} training runs, "
        f"{len(trials) * len(dims) * len(loss_fns)} rows"
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grid-search optimizer hyperparameters from search.yaml."
    )
    parser.add_argument("names", nargs="*", help="Search name(s) to run (see --list).")
    parser.add_argument("--all", action="store_true", help="Run every search.")
    parser.add_argument("--list", action="store_true", help="List searches and exit.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the pruned axes and trial count without training.",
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
    parser.add_argument(
        "--max-trials",
        type=int,
        default=None,
        help="Randomly subsample the grid to at most this many trials.",
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Seed for --max-trials subsampling."
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Override the output Parquet path."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    searches = load_searches()
    experiments = load_experiments()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list:
        width = max(len(n) for n in searches)
        for name, search in searches.items():
            axes, _ = build_axes(search, experiments[search.base])
            optuna_only = " [ranges: optuna only]" if search.has_ranges else ""
            print(
                f"  {name:<{width}}  base={search.base}  "
                f"axes=[{', '.join(axes)}] -> {search.stem}{optuna_only}"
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

        base = experiments.get(search.base)
        if base is None:
            parser.error(
                f"{search.name!r}: base experiment {search.base!r} is not in "
                f"experiments.yaml"
            )

        try:
            describe(search, base, args.max_trials)
        except ValueError as exc:
            if args.all:  # a range-only search is simply not ours to run
                print(f"\n=== {search.name} === skipped: {exc}")
                continue
            parser.error(f"{search.name!r}: {exc}")
        if args.dry_run:
            continue

        rows = run_search(search, base, max_trials=args.max_trials, seed=args.seed)
        score_rows(rows, search.feasibility_tolerance, base)
        out = args.out or DATA_DIR / f"{search.stem}.parquet"
        out_params = PARAMS_DIR / f"{search.stem}.yaml"
        out.parent.mkdir(parents=True, exist_ok=True)
        # `error` is all-null when nothing failed; cast so every search file has the
        # same schema whether or not it hit a crash.
        df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
            pl.col("error").cast(pl.Utf8)
        )
        df.write_parquet(out)
        failed = sum(1 for r in rows if r["failed"])
        print(
            f"Saved {len(rows)} rows to {out}"
            + (f" ({failed} failed)" if failed else "")
        )

        report = best_params_report(
            rows,
            search=search,
            source=out,
            tolerance=search.feasibility_tolerance,
            driver="grid",
        )
        if report["cells"]:
            best = write_best_params(out_params.with_suffix(".best.yaml"), report)
            print(f"Best per cell -> {best}")
        else:
            print("No trial scored, so no best-parameters file was written.")


if __name__ == "__main__":
    main()
