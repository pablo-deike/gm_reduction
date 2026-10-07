r"""Benchmark a refinement or an SLSQP solve against the classical reductions of Crouse et al.

For every ``dim`` of a refinement, the target GM stored on the refined row is reduced
to ``k_reduced`` components with Runnalls, COWA and GMRC (``src/reduction/``). It is the
*identical* mixture the search and the refinement trained against, read from the row
rather than regenerated, so the gradient result and the classical one answer one
problem. ``--experiments`` does the same for an ``experiments.yaml`` entry solved by
:mod:`src.run_slsqp`, reading the target from its rows.

The classical methods minimise ISE only, so they are scored in ISE and NISE, never per
training ``loss_fn``. A row per ``(dim, method)`` records:

* ``ise`` / ``nise`` -- Eq. (8) and Eq. (17) of the paper,
* ``sum_one_violation`` = ``|\sum_i w_i - 1|`` and ``positive_violation`` =
  ``\sum_i \max(-w_i, 0)`` -- the simplex,
* ``mean_mahalanobis`` / ``cov_riemannian`` -- moment preservation, the same distances
  the training loops record (:mod:`src.moments`),
* ``weights`` / ``means`` / ``covariances`` -- the reduced GM itself,
* ``seconds``, ``failed``, ``error``.

This is its own schema, not ``src.results_io``'s: a one-shot reduction has no curves,
no hyperparameters and no trials. ``src.refine`` calls :func:`classical_rows` after it
writes, so every refinement leaves ``data/classical/<stem>.parquet`` beside it; this CLI
reruns the benchmark on an existing refinement. An SLSQP solve's benchmark goes to
``data/classical/k<target>_to_k<reduced>/<experiment>.parquet``, mirroring
``data/slsqp/``, with a null ``search``.

Component counts come from the search (:func:`src.search_core.load_searches` resolves
them: search, then the base's generators, then the defaults), or from the experiment.

Usage::

    uv run python -m src.run_classical --list
    uv run python -m src.run_classical grid_quadrant_optuna
    uv run python -m src.run_classical --experiments toy_line_moments toy_circle_moments
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl
import torch

from gmtorch import GaussianMixture

from src.moments import moment_distances, overall_moments, target_reference
from src.reduction import cowa, gmrc, nise, runnalls_reduce
from src.reduction.ise import j_s
from src.experiments import load_experiments
from src.reduction.params import mixture_params, to_mixture
from src.search_core import ROOT, load_searches

DATA_DIR = ROOT / "data" / "classical"

# Where `src.refine` and `src.run_slsqp` write, mirrored rather than imported so that
# `src.refine` (which `src.run_slsqp` imports) can import this module.
SOURCE_DIR = ROOT / "data" / "refine"
SLSQP_DIR = ROOT / "data" / "slsqp"

# The methods, each with its defaults: target and component count in, reduced GM out.
METHODS: dict[str, Callable[[GaussianMixture, int], GaussianMixture]] = {
    "runnalls": lambda target, k: to_mixture(
        *runnalls_reduce(*mixture_params(target), k)
    ),
    "cowa": lambda target, k: cowa(target, k)[0],
    "gmrc": lambda target, k: gmrc(target, k)[0],
}


def _target(params: dict) -> GaussianMixture:
    """The stored target struct as a ``GaussianMixture``."""
    return to_mixture(
        *(
            torch.tensor(params[key], dtype=torch.float32)
            for key in ("weights", "means", "covariances")
        )
    )


def _score(target: GaussianMixture, reduced: GaussianMixture) -> dict:
    """ISE/NISE, simplex violations and moment distances of ``reduced``."""
    weights, means, covariances = mixture_params(reduced)
    mean_mahalanobis, cov_riemannian = moment_distances(
        target_reference(*overall_moments(*mixture_params(target))),
        *overall_moments(weights, means, covariances),
    )
    return {
        "ise": float(j_s(*mixture_params(target), weights, means, covariances)),
        "nise": float(nise(target, reduced)),
        "sum_one_violation": abs(float(weights.sum()) - 1.0),
        "positive_violation": float((-weights).clamp(min=0).sum()),
        "mean_mahalanobis": mean_mahalanobis,
        "cov_riemannian": cov_riemannian,
        "weights": weights.tolist(),
        "means": means.tolist(),
        "covariances": covariances.tolist(),
    }


def classical_rows(  # noqa: PLR0913
    source_rows: list[dict],
    *,
    stem: str,
    k_target: int,
    k_reduced: int,
    source: Path,
    search: str | None = None,
) -> list[dict]:
    """One row per ``(dim, method)``, each reducing the target stored for that ``dim``.

    ``source_rows`` are a refinement's or an SLSQP solve's -- the shared row schema,
    which stores the target. Every cell of a ``dim`` shares one target (``run_grid``
    draws it per ``dim``), so the first row seen for a ``dim`` supplies it.
    """
    targets = {}
    for row in source_rows:
        if row.get("target") is not None:
            targets.setdefault(row["dim"], (row["target"], row.get("target_gen")))

    rows = []
    for dim, (params, target_gen) in sorted(targets.items()):
        target = _target(params)
        for method, reduce in METHODS.items():
            print(f"  dim={dim} {method}: k={k_target}->{k_reduced}")
            common = {
                "search": search,
                "stem": stem,
                "source": str(source),
                "method": method,
                "dim": dim,
                "k_target": k_target,
                "k_reduced": k_reduced,
                "target_gen": target_gen,
            }
            start = time.perf_counter()
            try:
                reduced = reduce(target, k_reduced)
                seconds = time.perf_counter() - start
                rows.append(
                    {
                        **common,
                        **_score(target, reduced),
                        "seconds": seconds,
                        "failed": False,
                        "error": None,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - one bad method must not stop the rest
                error = f"{type(exc).__name__}: {exc}"
                print(f"    FAILED: {error}")
                rows.append({**common, "failed": True, "error": error})
    return rows


def write_classical(rows: list[dict], stem: str, out: Path | None = None) -> Path:
    """Write the benchmark rows to ``data/classical/<stem>.parquet``. Returns the path."""
    out = out or DATA_DIR / f"{stem}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    # A failed row lacks the scored keys and `search`, `target_gen` may be null
    # throughout, so infer over every row and pin the string columns.
    pl.DataFrame(
        rows,
        infer_schema_length=None,
        schema_overrides={
            "search": pl.String,
            "target_gen": pl.String,
            "error": pl.String,
        },
    ).write_parquet(out)
    return out


def benchmark_experiments(names: list[str], parser: argparse.ArgumentParser) -> None:
    """Benchmark the SLSQP solve of each experiment, at the experiment's component counts."""
    experiments = load_experiments()
    unknown = [name for name in names if name not in experiments]
    if unknown:
        parser.error(f"unknown experiment(s): {', '.join(unknown)}.")
    for name in names:
        spec = experiments[name]
        cell = f"k{spec.k_target}_to_k{spec.k_reduced}"
        source = SLSQP_DIR / cell / f"{name}.parquet"
        if not source.exists():
            print(f"\n=== {name} === skipped: no SLSQP solve at {source}")
            continue
        print(f"\n=== {name} ===\n  source: {source}")
        rows = classical_rows(
            list(pl.read_parquet(source).iter_rows(named=True)),
            stem=name,
            k_target=spec.k_target,
            k_reduced=spec.k_reduced,
            source=source,
        )
        out = write_classical(rows, name, DATA_DIR / cell / f"{name}.parquet")
        print(f"Saved {len(rows)} rows to {out}")


def main(argv: list[str] | None = None) -> None:
    searches = load_searches()
    parser = argparse.ArgumentParser(
        description="Run the classical reductions on the target of a refinement."
    )
    parser.add_argument("names", nargs="*", help="Search name(s) (see --list).")
    parser.add_argument("--all", action="store_true", help="Every refined search.")
    parser.add_argument(
        "--list", action="store_true", help="List searches and their refinements."
    )
    parser.add_argument(
        "--source", type=Path, default=None, help="Refine Parquet to read from."
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=None,
        metavar="NAME",
        help="Benchmark these experiments' SLSQP solves (src.run_slsqp) instead.",
    )
    args = parser.parse_args(argv)

    if args.experiments:
        benchmark_experiments(args.experiments, parser)
        return

    if args.list:
        width = max(len(n) for n in searches)
        for name, search in searches.items():
            path = SOURCE_DIR / f"{search.stem}.parquet"
            where = (
                str(path.relative_to(ROOT)) if path.exists() else "(not refined yet)"
            )
            print(
                f"  {name:<{width}}  k={search.k_target}->{search.k_reduced}  {where}"
            )
        return

    if args.all:
        selected = list(searches.values())
    elif args.names:
        unknown = [n for n in args.names if n not in searches]
        if unknown:
            parser.error(f"unknown search(es): {', '.join(unknown)}. See --list.")
        selected = [searches[n] for n in args.names]
    else:
        parser.error("specify search name(s), --all, or --list.")
    if args.source is not None and len(selected) > 1:
        parser.error("--source names one file, so it takes exactly one search.")

    for search in selected:
        source = args.source or SOURCE_DIR / f"{search.stem}.parquet"
        if not source.exists():
            print(f"\n=== {search.name} === skipped: no refinement at {source}")
            continue
        print(f"\n=== {search.name} ===\n  source: {source}")
        rows = classical_rows(
            list(pl.read_parquet(source).iter_rows(named=True)),
            search=search.name,
            stem=search.stem,
            k_target=search.k_target,
            k_reduced=search.k_reduced,
            source=source,
        )
        if rows:
            print(f"Saved {len(rows)} rows to {write_classical(rows, search.stem)}")


if __name__ == "__main__":
    main()
