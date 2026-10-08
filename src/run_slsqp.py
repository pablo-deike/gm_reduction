r"""SLSQP benchmark of an experiment: its hard-constrained problem, solved directly.

Runs an ``experiments.yaml`` entry as :mod:`src.run` does, with
:func:`src.training.run_training_slsqp` in place of the gradient loop. ``run_grid``
draws the target and the starts from the same seed, so a search or refinement of the
same experiment at the same ``k_target``/``k_reduced`` saw the same target. Nothing has
to be trained first, and there is nothing to tune, so there is one step. The iteration
cap is the experiment's ``slsqp_max_iter`` (default :data:`DEFAULT_MAX_ITER`), which
``--max-iter`` overrides.

An experiment with a soft constraint is refused, since a penalty stands in for a
constraint only a gradient method cannot hold. So is one with softmax weights, whose
simplex is a parametrisation rather than a constraint.

Each hard equation (:data:`EQUATIONS`) is posed as one equality ``h(x) = 0``, whatever
the manifest's encoding: a problem matching both moments has ``1 + D + D(D+1)/2``
equalities, the covariance on its entries ``i \le j`` only, beside the ``M``
inequalities ``w \ge 0``. The manifest's pair ``h(x) \le 0``, ``-h(x) \le 0`` has the
gradients ``\nabla h`` and ``-\nabla h``, linearly dependent at every feasible point:
the LICQ would fail, the multipliers would not be unique, and every linearised equation
would enter the QP twice. The gradient runs keep the manifest's encoding.

With several starts, the row reports the one that terminated successfully with the
lowest final divergence (``best_init``): its last iterate fills ``final_params`` and the
``final_*`` columns, while the curves are the mean over starts, as in every driver.
``init_summary`` holds each start's termination report, and ``converged`` says whether
all of them succeeded. The optimiser settings in ``params`` are null, since none
applies.

Written to ``data/slsqp/k<target>_to_k<reduced>/<experiment>.parquet``;
:func:`src.utils.unified_experiments` joins it to every refinement whose ``base`` is
that experiment and whose target it shares.

An experiment with ``slsqp_record_path: true`` also writes ``<experiment>.path.parquet``
beside it (:func:`path_rows`): every iterate of each cell's reported start -- the mixture
and its own divergence, NISE and moment distances -- so a figure can follow the reduced
mixture step by step. Its last step is the row's ``final_params``. ``slsqp_record_init``
records that start instead, the same for every loss, so their figures leave one mixture;
its last step is then that start's, in ``init_summary``. Its own schema, not
``src.results_io``'s: one row per ``(dim, loss_fn, step)``, ``init`` naming the start.

Usage::

    uv run python -m src.run_slsqp --list
    uv run python -m src.run_slsqp sphere_runalls_warm_start --loss-fns nise cs
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import polars as pl

from src.experiments import (
    DEFAULT_K_REDUCED,
    DEFAULT_K_TARGET,
    LOSS_FNS,
    SHORT_LOSS,
    ExperimentSpec,
    load_experiments,
    make_config_factory,
)
from src.refine import trim
from src.results_io import result_row
from src.training import TrainingHistory, run_training_slsqp
from src.utils import constraint_kinds_from_config, run_grid

ROOT = Path(__file__).parent.parent
DATA_DIR = ROOT / "data" / "slsqp"

DEFAULT_MAX_ITER = 1000
DEFAULT_FTOL = 1e-12

# The `params` columns that describe the data rather than the optimiser.
DATA_AXES = ("target_gen", "init_gen")

# The hard constraint types that are equations, posed to SLSQP as equalities.
EQUATIONS = ("sum_to_one", "first_moment", "second_moment")


def unsupported(spec: ExperimentSpec) -> str | None:
    """Why SLSQP cannot pose ``spec``'s problem, or ``None`` when it can."""
    soft = [n for n, entry in spec.constraints.items() if entry["kind"] == "soft"]
    if soft:
        return f"soft constraint(s) {soft}; SLSQP solves the hard-constrained problem"
    if spec.solver == "lbfgs_softmax":
        return "softmax weights; the simplex is a parametrisation, not a constraint"
    return None


def _params(spec: ExperimentSpec) -> dict:
    """``spec.hyperparams`` with every optimiser setting nulled."""
    return {
        axis: value if axis in DATA_AXES else None
        for axis, value in spec.hyperparams.items()
    }


def best_init(runs: list[TrainingHistory]) -> int:
    """The start a row reports: a successful termination first, then the lowest final divergence."""
    return min(
        range(len(runs)),
        key=lambda i: (not runs[i].solver_result["success"], runs[i].divergence[-1]),
    )


def path_rows(
    experiment: str,
    dim: int,
    loss_fn: str,
    history: TrainingHistory,
    init: int | None = None,
) -> list[dict]:
    """Every iterate of start ``init`` of one cell, one row per step.

    ``None`` means the cell's reported start (:func:`best_init`).
    """
    start = best_init(history.init_histories) if init is None else init
    run = history.init_histories[start]
    return [
        {
            "experiment": experiment,
            "dim": dim,
            "loss_fn": loss_fn,
            "init": start,
            "step": step,
            "divergence": run.divergence[step],
            "nise": run.nise[step],
            "mean_mahalanobis": run.mean_mahalanobis[step],
            "cov_riemannian": run.cov_riemannian[step],
            **{
                key: run.snapshots[step][key]
                for key in ("weights", "means", "covariances")
            },
        }
        for step in range(run.steps_run)
    ]


def slsqp_row(  # noqa: PLR0913
    identity: dict,
    spec: ExperimentSpec,
    dim: int,
    loss_fn: str,
    history: TrainingHistory,
    kinds: dict[str, str],
) -> dict:
    """One cell's row, its ``final_*`` columns taken from the best start's last iterate."""
    runs = history.init_histories
    best = best_init(runs)
    run = runs[best]
    history.steps_run = max(r.steps_run for r in runs)
    trim(history)
    return result_row(
        identity=identity,
        params=_params(spec),
        dim=dim,
        loss_fn=loss_fn,
        history=history,
        constraint_kinds=kinds,
        final_divergence=run.divergence[-1],
        final_normalized_divergence=run.normalized_divergence[-1],
        final_nise=run.nise[-1],
        final_mean_mahalanobis=run.mean_mahalanobis[-1],
        final_cov_riemannian=run.cov_riemannian[-1],
        objective=run.divergence[-1],
        trial_state="COMPLETE",
        max_steps=spec.n_steps - 1,
        converged=all(r.solver_result["success"] for r in runs),
        final_from="last",
        best_init=best,
        best_step=run.steps_run - 1,
        final_params=history.all_final_params[best],
        best_violation=max(
            (values[-1] for values in run.constraint_violations.values()), default=0.0
        ),
        init_summary=[
            {
                "init": i,
                "steps_run": r.steps_run,
                "collapsed_at": r.collapsed_at,
                "initial_divergence": r.divergence[0],
                "final_divergence": r.divergence[-1],
                "final_nise": r.nise[-1],
                **r.solver_result,
            }
            for i, r in enumerate(runs)
        ],
    )


def report(row: dict) -> None:
    """One line per cell: how SLSQP stopped and where it landed."""
    messages = sorted({s["message"] for s in row["init_summary"]})
    iterations = [s["nit"] for s in row["init_summary"]]
    print(
        f"  dim={row['dim']} {SHORT_LOSS[row['loss_fn']]}: {'; '.join(messages)} "
        f"(iterations {iterations}): divergence {row['final_divergence']:.6g}, "
        f"NISE {row['final_nise']:.6g}, violation {row['best_violation']:.3g}"
    )


def run_slsqp(  # noqa: PLR0913
    spec: ExperimentSpec,
    *,
    k_target: int | None,
    k_reduced: int | None,
    n_inits: int,
    dims: list[int] | None,
    loss_fns: list[str] | None,
    max_iter: int | None,
    ftol: float,
) -> Path:
    """Solve every ``(dim, loss_fn)`` cell of ``spec`` and write its rows. Returns the path.

    ``k_target`` / ``k_reduced`` / ``max_iter`` default to the experiment's own.
    """
    k_target = spec.k_target if k_target is None else k_target
    k_reduced = spec.k_reduced if k_reduced is None else k_reduced
    if max_iter is None:
        max_iter = spec.slsqp_max_iter or DEFAULT_MAX_ITER
    spec.n_steps = max_iter + 1
    run_dims = dims or spec.dims
    losses = [LOSS_FNS[name] for name in loss_fns] if loss_fns else spec.loss_callables
    equalities = {
        name: {**entry, "equality": True}
        if entry["kind"] == "hard" and entry["type"] in EQUATIONS
        else entry
        for name, entry in spec.constraints.items()
    }
    make_config = make_config_factory(
        replace(spec, constraints=equalities), k_reduced=k_reduced
    )

    def make_run_config(dim: int, loss_fn: str | None = None):
        config = make_config(dim, loss_fn)
        if spec.slsqp_record_path:
            config.snapshot_steps = list(range(spec.n_steps))
        return config

    print(f"\n=== {spec.name} (slsqp, max_iter={max_iter}, ftol={ftol:g}) ===")
    results = run_grid(
        run_dims,
        losses,
        make_run_config,
        k_target=k_target,
        k_reduced=k_reduced,
        fn_run=partial(run_training_slsqp, ftol=ftol),
        n_inits=n_inits,
        target_gen=spec.target_generator,
        init_gen=spec.init_generator,
        warm_start=spec.warm_start_spec,
        trainable=spec.trainable,
    )

    identity = {
        "stem": spec.name,
        "title": spec.title,
        "base": spec.name,
        "k_target": k_target,
        "k_reduced": k_reduced,
        "trainable": spec.trainable,
        "warm_start": spec.warm_start,
        "n_steps": spec.n_steps,
        "n_inits": 1 if spec.warm_start else n_inits,
    }
    kinds = constraint_kinds_from_config(make_config(run_dims[0]))
    rows = []
    for (dim, loss_fn), history in results.items():
        rows.append(slsqp_row(identity, spec, dim, loss_fn, history, kinds))
        report(rows[-1])

    path = DATA_DIR / f"k{k_target}_to_k{k_reduced}" / f"{spec.name}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("error").cast(pl.Utf8)
    ).write_parquet(path)
    if spec.slsqp_record_path:
        steps = [
            step
            for (dim, loss_fn), history in results.items()
            for step in path_rows(
                spec.name, dim, loss_fn, history, spec.slsqp_record_init
            )
        ]
        pl.DataFrame(steps, infer_schema_length=None).write_parquet(
            path.with_suffix(".path.parquet")
        )
        print(f"Saved the recorded starts' paths: {path.with_suffix('.path.parquet')}")
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Solve experiments.yaml problems directly with SLSQP."
    )
    parser.add_argument("names", nargs="*", help="Experiment name(s) (see --list).")
    parser.add_argument(
        "--all", action="store_true", help="Every experiment SLSQP can pose."
    )
    parser.add_argument(
        "--list", action="store_true", help="List the experiments and exit."
    )
    parser.add_argument(
        "--dims", type=int, nargs="+", default=None, help="Override the dimensions."
    )
    parser.add_argument(
        "--loss-fns",
        nargs="+",
        choices=sorted(LOSS_FNS),
        default=None,
        help="Override the experiment's loss functions.",
    )
    parser.add_argument(
        "--n-inits",
        type=int,
        default=10,
        help="Starts per cell (default 10); a warm start is always one.",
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
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="SLSQP iteration cap (default: the experiment's slsqp_max_iter, else "
        f"{DEFAULT_MAX_ITER}).",
    )
    parser.add_argument(
        "--ftol",
        type=float,
        default=DEFAULT_FTOL,
        help=f"SLSQP tolerance on the objective (default {DEFAULT_FTOL:g}).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    experiments = load_experiments()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list:
        width = max(len(n) for n in experiments)
        for name, spec in experiments.items():
            why = unsupported(spec)
            print(
                f"  {name:<{width}}  loss=[{','.join(spec.loss_fns)}]"
                + (f"  [skip: {why}]" if why else "")
            )
        return

    if args.all:
        selected = [spec for spec in experiments.values() if not unsupported(spec)]
    elif args.names:
        unknown = [n for n in args.names if n not in experiments]
        if unknown:
            parser.error(
                f"unknown experiment(s): {', '.join(unknown)}. Use --list to see names."
            )
        selected = [experiments[n] for n in args.names]
        for spec in selected:
            why = unsupported(spec)
            if why:
                parser.error(f"{spec.name!r}: {why}")
    else:
        parser.error("specify experiment name(s), --all, or --list.")

    for spec in selected:
        path = run_slsqp(
            spec,
            k_target=args.k_target,
            k_reduced=args.k_reduced,
            n_inits=args.n_inits,
            dims=args.dims,
            loss_fns=args.loss_fns,
            max_iter=args.max_iter,
            ftol=args.ftol,
        )
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
