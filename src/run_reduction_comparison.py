"""Generate the classical-vs-gradient reduction comparison dataset.

Runs every reduction method in this repo — Runnalls, COWA, GMRC (`src/reduction/`)
and Adam/LBFGS constrained training (`src/training.py`) — on the same targets,
reduced to the same number of components. This mirrors
`notebooks/reduction_method_comparison.ipynb`, minus the pointwise density plot
(not meaningful once gradient methods are averaged over many random inits).

Two axes of repetition give every method a real variance estimate, not just the
gradient ones: `--n-targets` independent random targets per `(dim, k_target,
k_reduced)` config (classical methods are deterministic given a target, so they
get one row per target), and `--n-inits` random initialisations per target for
each gradient method.

Each row stores ISE, NISE, weight-simplex violation, and the raw overall
moments (mean, covariance) of the target and the reduced mixture. Moment
*violation* metrics are derived from these in the analysis notebook
(`notebooks/reduction_comparison_results.ipynb`) rather than stored here.

Output is one tidy long-format Parquet — a row per (dim, k_target, k_reduced,
target_seed, method, init_seed) — at `data/reduction_comparison/scores.parquet`,
ready to be grouped by `method` and plotted in a separate script; this module
only produces the data.

Usage::

    uv run python -m src.run_reduction_comparison                                # full sweep
    uv run python -m src.run_reduction_comparison --n-targets 2 --n-inits 2 --n-steps 5  # smoke run
"""

import argparse
from pathlib import Path

from gmtorch import GaussianMixture
from gmtorch.divergences import l2_divergence
from gmtorch.optimizer import sum_to_one_hard, weights_positive_hard
import polars as pl

from src.inspect_moments import moments
from src.moments import moment_distances, target_reference
from src.reduction import cowa, gmrc, nise, runnalls_reduce
from src.reduction.params import mixture_params, to_mixture
from src.reduction.ise import j_s
from src.toy import make_demo_target
from src.training import (
    TrainingConfig,
    extract_gm_params,
    run_training,
    run_training_without_roll,
)
from src.experiments import DEFAULT_DIMS

ROOT = Path(__file__).parent.parent
DEFAULT_OUT = ROOT / "data" / "reduction_comparison" / "scores.parquet"

# (dim, k_target, k_reduced) sweep -- same component counts as experiments.yaml.
DEFAULT_GRID = [(dim, 5, 2) for dim in DEFAULT_DIMS]


def _score(
    target_params: dict,
    target: GaussianMixture,
    gm: GaussianMixture,
    weight_violation: float = 0.0,
) -> dict:
    """ISE/NISE, the standardized moment distances, and the raw overall moments.

    ``mean_mahalanobis``/``cov_riemannian`` are the same two numbers the training
    loops record per step (:mod:`src.moments`), so a classical method and a
    gradient one are scored on moment conservation the same way. The raw moments
    are kept alongside them for any other norm the analysis notebook wants.
    """
    ise = float(j_s(*mixture_params(target), *mixture_params(gm)))
    tgt_mean, tgt_cov = moments(target_params)
    mean, cov = moments(extract_gm_params(gm))
    mean_mahalanobis, cov_riemannian = moment_distances(
        target_reference(tgt_mean, tgt_cov), mean, cov
    )
    return {
        "ise": ise,
        "nise": float(nise(target, gm)),
        "weight_violation": weight_violation,
        "mean_mahalanobis": mean_mahalanobis,
        "cov_riemannian": cov_riemannian,
        "target_mean": tgt_mean.tolist(),
        "target_cov": tgt_cov.tolist(),
        "reduced_mean": mean.tolist(),
        "reduced_cov": cov.tolist(),
    }


def _run_classical(
    target: GaussianMixture, k_reduced: int, target_params: dict
) -> dict[str, dict]:
    """Runnalls, COWA and GMRC are deterministic given ``target`` -- one score each."""
    original = mixture_params(target)
    reduced = {"Runnalls": to_mixture(*runnalls_reduce(*original, k_reduced))}
    reduced["COWA"], _ = cowa(target, k_reduced)
    reduced["GMRC"], _ = gmrc(target, k_reduced)
    return {label: _score(target_params, target, gm) for label, gm in reduced.items()}


def _train(
    runner,
    reduced_gm: GaussianMixture,
    target: GaussianMixture,
    *,
    n_steps: int,
    lr_primal: float,
) -> tuple[GaussianMixture, float]:
    """Run one constrained training loop; returns the (repaired) reduced GM and its weight-simplex violation."""
    config = TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(reduced_gm.n_components),
        },
        n_steps=n_steps,
        lr_primal=lr_primal,
        use_augmented_lagrangian=True,
    )
    runner(reduced_gm, target, l2_divergence, config)

    raw = reduced_gm.weights.detach()
    weight_violation = max(
        abs(float(raw.sum()) - 1.0), float((-raw).clamp(min=0).max())
    )
    weights = raw.clamp(min=0.0)
    gm = to_mixture(
        weights / weights.sum(),
        reduced_gm.means.detach(),
        reduced_gm.covariances.detach(),
    )
    return gm, weight_violation


def _run_gradient(
    target: GaussianMixture,
    k_reduced: int,
    target_params: dict,
    *,
    n_steps: int,
    lr_primal: float,
    seed: int,
) -> dict[str, dict]:
    """One Adam and one LBFGS run, both starting from the same random init."""
    dim = target.dim
    adam_gm, adam_wv = _train(
        run_training,
        GaussianMixture.random(k_reduced, dim, seed=seed),
        target,
        n_steps=n_steps,
        lr_primal=lr_primal,
    )
    lbfgs_gm, lbfgs_wv = _train(
        run_training_without_roll,
        GaussianMixture.random(k_reduced, dim, seed=seed),
        target,
        n_steps=n_steps // 10,
        lr_primal=lr_primal,
    )
    return {
        "Adam": _score(target_params, target, adam_gm, adam_wv),
        "LBFGS": _score(target_params, target, lbfgs_gm, lbfgs_wv),
    }


def run_config(
    dim: int,
    k_target: int,
    k_reduced: int,
    *,
    n_targets: int,
    n_inits: int,
    n_steps: int,
    lr_primal: float,
    spread: float,
    base_seed: int,
) -> list[dict]:
    """Score every method on ``n_targets`` random targets for one (dim, k_target, k_reduced) config."""
    rows = []
    for target_seed in range(base_seed, base_seed + n_targets):
        print(f"  dim={dim} k={k_target}->{k_reduced} target_seed={target_seed}")
        target = make_demo_target(
            k_target=k_target, dim=dim, spread=spread, seed=target_seed
        )
        target_params = extract_gm_params(target)

        common = {
            "dim": dim,
            "k_target": k_target,
            "k_reduced": k_reduced,
            "target_seed": target_seed,
        }

        for method, scores in _run_classical(target, k_reduced, target_params).items():
            rows.append({**common, "method": method, "init_seed": None, **scores})

        for init_seed in range(n_inits):
            gradient_scores = _run_gradient(
                target,
                k_reduced,
                target_params,
                n_steps=n_steps,
                lr_primal=lr_primal,
                seed=target_seed * 1000 + init_seed,
            )
            for method, scores in gradient_scores.items():
                rows.append(
                    {**common, "method": method, "init_seed": init_seed, **scores}
                )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate the reduction-method comparison dataset."
    )
    parser.add_argument(
        "--dims",
        type=int,
        nargs="+",
        default=None,
        help="Override the dims to sweep (default: 1-5).",
    )
    parser.add_argument(
        "--k-target",
        type=int,
        default=None,
        help="Override k_target for every config (default: 5).",
    )
    parser.add_argument(
        "--k-reduced",
        type=int,
        default=None,
        help="Override k_reduced for every config (default: 2).",
    )
    parser.add_argument(
        "--n-targets",
        type=int,
        default=10,
        help="Random targets per config (default: 10).",
    )
    parser.add_argument(
        "--n-inits",
        type=int,
        default=10,
        help="Random inits per target per gradient method (default: 10).",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=300,
        help="Training steps per gradient run (default: 300).",
    )
    parser.add_argument(
        "--lr-primal",
        type=float,
        default=1e-2,
        help="Primal learning rate (default: 1e-2).",
    )
    parser.add_argument(
        "--spread",
        type=float,
        default=4.0,
        help="Target component spread, see make_demo_target (default: 4.0).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=0,
        help="First target seed; targets use base_seed..base_seed+n_targets-1 (default: 0).",
    )
    args = parser.parse_args(argv)
    if args.dims is not None:
        directory = (
            ROOT
            / "data"
            / "reduction_comparison"
            / f"scores_{'_'.join(map(str, args.dims))}.parquet"
        )
    else:
        directory = DEFAULT_OUT

    if args.dims is not None:
        grid = [(dim, args.k_target or 5, args.k_reduced or 2) for dim in args.dims]
    elif args.k_target is not None or args.k_reduced is not None:
        grid = [
            (dim, args.k_target or 5, args.k_reduced or 2) for dim, _, _ in DEFAULT_GRID
        ]
    else:
        grid = DEFAULT_GRID

    rows = []
    for dim, k_target, k_reduced in grid:
        rows.extend(
            run_config(
                dim,
                k_target,
                k_reduced,
                n_targets=args.n_targets,
                n_inits=args.n_inits,
                n_steps=args.n_steps,
                lr_primal=args.lr_primal,
                spread=args.spread,
                base_seed=args.base_seed,
            )
        )

    directory.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(directory)
    print(f"Saved {len(rows)} rows to {directory}")


if __name__ == "__main__":
    main()
