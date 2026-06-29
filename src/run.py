"""Run GM-reduction experiments defined in ``experiments.yaml``.

This single runner replaces the dozen near-identical ``optimizer_training_*.py``
scripts. Each experiment is a declarative entry in the manifest (see
``src/experiments.py`` for the schema); this module resolves it, runs the grid,
and pickles the results with the schema the plotting scripts expect.

Usage::

    uv run python -m src.run --list                 # list available experiments
    uv run python -m src.run hard_moments           # run one (or several) by name
    uv run python -m src.run --all                  # run every experiment
    uv run python -m src.run hard_moments --n-steps 3 --n-inits 1   # quick smoke run
"""

import argparse
import json
import pickle
from pathlib import Path

from src.experiments import (
    DEFAULT_K_PRED,
    DEFAULT_K_TARGET,
    ExperimentSpec,
    load_experiments,
    make_config_factory,
)
from src.experiment_utils import constraint_kinds_from_config, run_grid

ROOT = Path(__file__).parent.parent
_DIRS = json.loads((ROOT / "dirs.json").read_text())


def _resolve_subdir(key: str) -> str:
    """Map a manifest ``subdir`` key to its path via dirs.json."""
    try:
        return _DIRS["experiments"][key]
    except KeyError as exc:
        raise KeyError(
            f"subdir {key!r} not found in dirs.json['experiments'] "
            f"(have {sorted(_DIRS['experiments'])})"
        ) from exc


def run_experiment(
    spec: ExperimentSpec,
    *,
    k_target: int = DEFAULT_K_TARGET,
    k_pred: int = DEFAULT_K_PRED,
    n_inits: int = 10,
    dims: list[int] | None = None,
    n_steps: int | None = None,
) -> Path:
    """Run one experiment and pickle its results. Returns the output path."""
    if n_steps is not None:
        spec.n_steps = n_steps
    run_dims = dims if dims is not None else spec.dims

    make_config = make_config_factory(spec, k_pred=k_pred)
    print(f"\n=== {spec.name} (solver={spec.solver}, n_steps={spec.n_steps}) ===")
    results = run_grid(
        run_dims,
        spec.loss_callables,
        make_config,
        k_target=k_target,
        k_pred=k_pred,
        fn_run=spec.run_fn,
        n_inits=n_inits,
    )

    data_dir = ROOT / "data" / _resolve_subdir(spec.subdir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / f"{spec.stem}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(
            {
                "results": results,
                "dims": run_dims,
                "loss_fns": spec.loss_callables,
                "title": spec.title,
                "stem": spec.stem,
                "constraint_kinds": constraint_kinds_from_config(
                    make_config(run_dims[0])
                ),
            },
            f,
        )
    print(f"Saved: {out_path}")
    return out_path


def _build_parser(experiments: dict[str, ExperimentSpec]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run GM-reduction experiments from experiments.yaml."
    )
    parser.add_argument(
        "names",
        nargs="*",
        help="Experiment name(s) to run (see --list).",
    )
    parser.add_argument(
        "--all", action="store_true", help="Run every experiment in the manifest."
    )
    parser.add_argument(
        "--list", action="store_true", help="List available experiments and exit."
    )
    parser.add_argument(
        "--n-steps", type=int, default=None, help="Override n_steps for this run."
    )
    parser.add_argument(
        "--dims",
        type=int,
        nargs="+",
        default=None,
        help="Override the dimensions to sweep (e.g. --dims 1 2).",
    )
    parser.add_argument(
        "--n-inits",
        type=int,
        default=10,
        help="Random initialisations to average over (default 10).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    experiments = load_experiments()
    parser = _build_parser(experiments)
    args = parser.parse_args(argv)

    if args.list:
        width = max(len(n) for n in experiments)
        for name, spec in experiments.items():
            losses = ",".join(spec.loss_fns)
            print(
                f"  {name:<{width}}  solver={spec.solver:<5} "
                f"n_steps={spec.n_steps:<4} loss=[{losses}] -> {spec.stem}"
            )
        return

    if args.all:
        selected = list(experiments.values())
    elif args.names:
        unknown = [n for n in args.names if n not in experiments]
        if unknown:
            parser.error(
                f"unknown experiment(s): {', '.join(unknown)}. "
                f"Use --list to see available names."
            )
        selected = [experiments[n] for n in args.names]
    else:
        parser.error("specify experiment name(s), --all, or --list.")

    for spec in selected:
        run_experiment(
            spec,
            n_inits=args.n_inits,
            dims=args.dims,
            n_steps=args.n_steps,
        )


if __name__ == "__main__":
    main()
