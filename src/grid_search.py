"""Hyperparameter grid search over the experiments declared in ``experiments.yaml``.

Each entry in ``search.yaml`` names a *base* experiment and a ``grid`` of values to
try for the optimizer hyperparameters. This module expands that grid, runs the base
experiment once per combination at a reduced budget (fewer steps, fewer inits), and
writes every trial's divergence, augmented-loss and per-constraint-violation curves
to one tidy Parquet.

It reuses the whole existing pipeline rather than reimplementing it: each trial is
just a :py:class:`~src.experiments.ExperimentSpec` derived from the base with
``dataclasses.replace``, handed to ``make_config_factory`` and ``run_grid`` exactly
as ``src.run`` does. Soft-constraint weights are patched at the *manifest* level (a
copy of ``spec.constraints`` with a different ``lambda``), so ``_build_constraint``
still does the actual construction.

The searchable axes are the optimizer knobs ``lr_primal``, ``lr_dual``, ``max_iter``,
``history_size``, the augmented-Lagrangian penalty ``penalty_coefficient`` (initial ρ)
with its schedule ``penalty_growth_factor`` / ``penalty_violation_tolerance``, and
``lambda`` for the soft-constraint weights. Trials that run the ρ schedule also record
its trajectory, in the ``penalties`` column.

Two properties worth knowing:

* **Trials are paired.** ``run_grid`` seeds the target with
  ``GaussianMixture.random(..., seed=0)``, which seeds torch globally; the
  ``n_inits`` unseeded reduced-GM draws that follow are therefore a deterministic
  stream. Every trial uses the same ``(dims, loss_fns, n_inits)``, so every trial
  sees *identical* initialisations and differences are attributable to the
  hyperparameters alone.
* **One bad trial never aborts the sweep.** Extreme learning rates drive covariances
  into near-singularity and ``torch.linalg.cholesky`` raises (see KNOWN_ISSUES.md);
  such a trial is recorded with ``failed=True`` and the search continues.

This module produces data only — no figures. Ranking is deliberately left to the
reader; the Parquet holds the curves and the trial parameters, nothing derived.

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
from dataclasses import dataclass, field, replace
from pathlib import Path

import polars as pl
import yaml

from src.experiments import ExperimentSpec, load_experiments, make_config_factory
from src.run import DEFAULT_K_REDUCED, DEFAULT_K_TARGET
from src.utils import constraint_kinds_from_config, run_grid

ROOT = Path(__file__).parent.parent
MANIFEST_PATH = ROOT / "search.yaml"
DATA_DIR = ROOT / "data" / "grid_search"

# Hyperparameters that map straight onto an ``ExperimentSpec`` field of the same
# name. ``lambda`` is handled separately because it lives inside the constraints.
SPEC_AXES = (
    "lr_primal",
    "lr_dual",
    "max_iter",
    "history_size",
    "penalty_coefficient",
    "penalty_growth_factor",
    "penalty_violation_tolerance",
)

# Axes that only the augmented Lagrangian's quadratic penalty consumes: the initial
# ρ and the two knobs of its growth schedule.
PENALTY_AXES = (
    "penalty_coefficient",
    "penalty_growth_factor",
    "penalty_violation_tolerance",
)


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

    def __post_init__(self) -> None:
        if self.stem is None:
            self.stem = self.name
        unknown = set(self.grid) - set(SPEC_AXES) - {"lambda"}
        if unknown:
            raise ValueError(
                f"{self.name!r}: unknown grid axis/axes {sorted(unknown)} "
                f"(have {sorted((*SPEC_AXES, 'lambda'))})"
            )


def load_searches(path: Path = MANIFEST_PATH) -> dict[str, SearchSpec]:
    """Parse the search manifest into ``{name: SearchSpec}``."""
    raw = yaml.safe_load(path.read_text()) or {}
    return {name: SearchSpec(name=name, **entry) for name, entry in raw.items()}


# ---------------------------------------------------------------------------
# Grid expansion
# ---------------------------------------------------------------------------


def _soft_names(base: ExperimentSpec) -> list[str]:
    return [n for n, e in base.constraints.items() if e["kind"] == "soft"]


def _has_hard(base: ExperimentSpec) -> bool:
    return any(e["kind"] == "hard" for e in base.constraints.values())


def build_axes(
    search: SearchSpec, base: ExperimentSpec
) -> tuple[dict[str, list], dict[str, str]]:
    """Split ``search.grid`` into the axes that apply to ``base`` and those pruned.

    Returns ``(kept, dropped)``; ``dropped`` maps the axis name to the reason, which
    the CLI prints. A flat ``lambda`` list stays one axis named ``lambda`` (it moves
    every soft constraint together); the ``{name: [...]}`` form becomes one
    ``lambda_<name>`` axis per constraint.
    """
    soft = _soft_names(base)
    is_lbfgs = base.solver.startswith("lbfgs")
    hard = _has_hard(base)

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
    # A ρ schedule that never grows has no tolerance to speak of: drop the tolerance
    # axis when every growth factor on the grid (or the base's, if it is not
    # searched) leaves ρ constant.
    growth = search.grid.get("penalty_growth_factor", [base.penalty_growth_factor])
    if not reasons["penalty_violation_tolerance"] and all(g == 1.0 for g in growth):
        reasons["penalty_violation_tolerance"] = (
            "penalty_growth_factor is 1.0, so rho never grows and the tolerance is unused"
        )

    kept: dict[str, list] = {}
    dropped: dict[str, str] = {}
    for axis, values in search.grid.items():
        if axis == "lambda":
            if not soft:
                dropped[axis] = "no soft constraints"
                continue
            if isinstance(values, dict):
                for cname, cvalues in values.items():
                    if cname in soft:
                        kept[f"lambda_{cname}"] = list(cvalues)
                    else:
                        dropped[f"lambda_{cname}"] = (
                            f"{cname!r} is not a soft constraint of {base.name!r}"
                        )
            else:
                kept[axis] = list(values)
            continue
        reason = reasons.get(axis)
        if reason:
            dropped[axis] = reason
        else:
            kept[axis] = list(values)
    return kept, dropped


def expand_trials(
    axes: dict[str, list], max_trials: int | None = None, seed: int = 0
) -> list[dict]:
    """Cartesian product of ``axes``, optionally subsampled to ``max_trials``.

    The subsample is drawn with a seeded ``random.Random`` and returned in grid
    order, so a given ``(axes, max_trials, seed)`` always yields the same trials.
    """
    names = list(axes)
    trials = [dict(zip(names, values)) for values in itertools.product(*axes.values())]
    if max_trials is not None and max_trials < len(trials):
        chosen = sorted(random.Random(seed).sample(range(len(trials)), max_trials))
        trials = [trials[i] for i in chosen]
    return trials


def resolve_params(base: ExperimentSpec, trial: dict) -> dict:
    """Full hyperparameter dict for one trial: base values with the trial applied.

    Every knob is present whether or not it was searched, so the output columns are
    the same for every search and record the complete configuration. A flat
    ``lambda`` in ``trial`` fans out to every soft constraint.
    """
    params = {axis: getattr(base, axis) for axis in SPEC_AXES}
    for cname in _soft_names(base):
        params[f"lambda_{cname}"] = float(base.constraints[cname].get("lambda", 1.0))
    for key, value in trial.items():
        if key == "lambda":
            for cname in _soft_names(base):
                params[f"lambda_{cname}"] = float(value)
        else:
            params[key] = value
    return params


def searched_columns(axes: dict[str, list], base: ExperimentSpec) -> list[str]:
    """Output column names that actually vary, with a flat ``lambda`` fanned out."""
    columns = []
    for axis in axes:
        if axis == "lambda":
            columns.extend(f"lambda_{c}" for c in _soft_names(base))
        else:
            columns.append(axis)
    return columns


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


def trial_spec(base: ExperimentSpec, search: SearchSpec, params: dict) -> ExperimentSpec:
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


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _rows(
    search: SearchSpec,
    spec: ExperimentSpec,
    trial_id: int,
    params: dict,
    searched: list[str],
    results: dict | None,
    error: str | None,
) -> list[dict]:
    """One row per ``(dim, loss_fn)``; empty curves when the trial failed."""
    common = {
        "search": search.name,
        "base": search.base,
        "stem": search.stem,
        "title": search.title or spec.title,
        "k_target": search.k_target,
        "k_reduced": search.k_reduced,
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
                "augmented_loss": [],
                "constraints": [],
                "penalties": [],
                "steps_run": None,
                "final_divergence": None,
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
        }
        for (dim, loss_fn), history in results.items()
    ]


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
        spec = trial_spec(base, search, params)
        shown = " ".join(f"{k}={v}" for k, v in trial.items())
        print(f"[{trial_id + 1:3d}/{len(trials)}] {shown}")
        error = None
        results = None
        try:
            results = run_grid(
                spec.dims,
                spec.loss_callables,
                make_config_factory(spec, k_reduced=search.k_reduced),
                k_target=search.k_target,
                k_reduced=search.k_reduced,
                fn_run=spec.run_fn,
                n_inits=search.n_inits,
            )
        except Exception as exc:  # noqa: BLE001 - one bad trial must not stop the sweep
            error = f"{type(exc).__name__}: {exc}"
            print(f"          FAILED: {error}")
        rows.extend(_rows(search, spec, trial_id, params, searched, results, error))
    return rows


def describe(search: SearchSpec, base: ExperimentSpec, max_trials: int | None) -> None:
    """Print the pruned axes and the cost of ``search`` without running anything."""
    axes, dropped = build_axes(search, base)
    trials = expand_trials(axes, max_trials=max_trials)
    n_steps = search.n_steps if search.n_steps is not None else base.n_steps
    dims = search.dims if search.dims is not None else base.dims
    loss_fns = search.loss_fns if search.loss_fns is not None else base.loss_fns

    print(f"\n=== {search.name} (base={search.base}, solver={base.solver}) ===")
    print(f"  budget: n_steps={n_steps} n_inits={search.n_inits} "
          f"dims={dims} loss_fns={loss_fns}")
    for axis, values in axes.items():
        print(f"  axis    {axis:<20} {values}")
    for axis, reason in dropped.items():
        print(f"  pruned  {axis:<20} ({reason})")
    runs = len(trials) * len(dims) * len(loss_fns) * search.n_inits
    print(f"  {len(trials)} trials -> {runs} training runs, "
          f"{len(trials) * len(dims) * len(loss_fns)} rows")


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
        help="Override the divergences to sweep (l2/jr2/cs).",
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
            print(
                f"  {name:<{width}}  base={search.base}  "
                f"axes=[{', '.join(axes)}] -> {search.stem}"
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

        describe(search, base, args.max_trials)
        if args.dry_run:
            continue

        rows = run_search(search, base, max_trials=args.max_trials, seed=args.seed)
        out = args.out or DATA_DIR / f"{search.stem}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        # `error` is all-null when nothing failed; cast so every search file has the
        # same schema whether or not it hit a crash.
        df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
            pl.col("error").cast(pl.Utf8)
        )
        df.write_parquet(out)
        failed = sum(1 for r in rows if r["failed"])
        print(f"Saved {len(rows)} rows to {out}" + (f" ({failed} failed)" if failed else ""))


if __name__ == "__main__":
    main()
