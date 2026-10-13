"""Run GM-reduction experiments defined in ``experiments.yaml``.

This single runner replaces the dozen near-identical ``optimizer_training_*.py``
scripts. Each experiment is a declarative entry in the manifest (see
``src/experiments.py`` for the schema); this module resolves it, runs the grid,
and writes the results as Parquet via ``src.results_io`` (the schema the plot scripts expect).

Usage::

    uv run python -m src.run --list                 # list available experiments
    uv run python -m src.run hard_moments           # run one (or several) by name
    uv run python -m src.run --all                  # run every experiment
    uv run python -m src.run hard_moments --n-steps 3 --n-inits 1   # quick smoke run
"""

import argparse
import json
from pathlib import Path

from src.experiments import (
    DEFAULT_K_REDUCED,
    DEFAULT_K_TARGET,
    ExperimentSpec,
    load_experiments,
    make_config_factory,
)
from src.results_io import save_results
from src.utils import constraint_kinds_from_config, run_grid

ROOT = Path(__file__).parent.parent
_DIRS = json.loads((ROOT / "dirs.json").read_text())

# The component counts are run-level parameters and this CLI is their sole source at
# run time. The defaults themselves live in ``src.experiments`` -- re-exported here,
# where every caller already looks for them -- so that ``src.search_core`` can reach
# them without importing this module.
__all__ = ["DEFAULT_K_REDUCED", "DEFAULT_K_TARGET", "main", "run_experiment"]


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
    k_target: int | None = None,
    k_reduced: int | None = None,
    n_inits: int = 10,
    dims: list[int] | None = None,
    n_steps: int | None = None,
    stagnation_window: int | None = None,
) -> Path:
    """Run one experiment and save its results (Parquet). Returns the output path.

    ``k_target`` / ``k_reduced`` default to the experiment's own.
    """
    k_target = spec.k_target if k_target is None else k_target
    k_reduced = spec.k_reduced if k_reduced is None else k_reduced
    if n_steps is not None:
        spec.n_steps = n_steps
    if stagnation_window is not None:
        spec.stagnation_window = stagnation_window
    run_dims = dims if dims is not None else spec.dims

    make_config = make_config_factory(spec, k_reduced=k_reduced)
    print(f"\n=== {spec.name} (solver={spec.solver}, n_steps={spec.n_steps}) ===")
    results = run_grid(
        run_dims,
        spec.loss_callables,
        make_config,
        k_target=k_target,
        k_reduced=k_reduced,
        fn_run=spec.run_fn,
        n_inits=n_inits,
        target_gen=spec.target_generator,
        init_gen=spec.init_generator,
        warm_start=spec.warm_start_spec,
        trainable=spec.trainable,
    )

    # Component counts go into the path (k5_to_k2/<method>/) so runs with
    # different counts never overwrite each other; k_target/k_reduced are stored in
    # the parquet so the plot can compose the "$N=a \to M=b$" title prefix. A
    # generated target adds one more level (k5_to_k2/<method>/<target_gen>/) so
    # shapes never overwrite each other, while the stem — and the legacy random
    # draw's whole path — stays as it was.
    data_dir = (
        ROOT
        / "data"
        / f"k{k_target}_to_k{k_reduced}"
        / _resolve_subdir(spec.subdir)
        / spec.data_subdir
    )
    # `params` is what makes the output self-describing: an experiment is a search
    # of one trial, so it records every knob it ran at in the same columns a trial
    # does -- including `target_gen`/`init_gen`, which is why they are not passed
    # separately. Without it a result file cannot be matched to its configuration
    # once `experiments.yaml` has been edited.
    out_path = save_results(
        data_dir,
        spec.stem,
        results=results,
        title=spec.title,
        k_target=k_target,
        k_reduced=k_reduced,
        constraint_kinds=constraint_kinds_from_config(make_config(run_dims[0])),
        params=spec.hyperparams,
        n_steps=spec.n_steps,
        n_inits=n_inits,
        warm_start=spec.warm_start,
        trainable=spec.trainable,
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
        "--stagnation-window",
        type=int,
        default=None,
        help="Override the early-stop window (TrainingConfig.stagnation_window).",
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
    parser.add_argument(
        "--k-target",
        type=int,
        default=None,
        help="Number of target components (default: the experiment's, else "
        f"{DEFAULT_K_TARGET}).",
    )
    parser.add_argument(
        "--k-reduced",
        type=int,
        default=None,
        help="Number of reduced components (default: the experiment's, else "
        f"{DEFAULT_K_REDUCED}).",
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
            stagnation_window=args.stagnation_window,
            k_target=args.k_target,
            k_reduced=args.k_reduced,
        )


if __name__ == "__main__":
    main()
