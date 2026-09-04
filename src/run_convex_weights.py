"""Solve the weights-only reduction problem exactly, for every configuration.

Holding the reduced mixture's means and covariances fixed leaves the weights as the
only free parameters, and in that regime the problem is convex with a computable
global optimum:

* **L2 / ISE** -- a quadratic in ``w``, so a convex QP on the simplex
  (Eq. 32-34; ``src.reduction.weights.optimal_weights``).
* **CS** -- degree-0 homogeneous in ``w``, so it reduces to a convex QP on the slice
  ``b.w = 1`` followed by a rescale (``src.reduction.weights.optimal_weights_cs``).
* **JR2** -- no such reduction; deliberately excluded.

This is the only ground truth available anywhere in the project. It is produced here
and nowhere else: **this script does not train**. The fixed components are exactly the
mixture ``GaussianMixture.random(k_reduced, dim, seed=init_seed)`` that a gradient run
would start from and freeze, and every row carries those components verbatim, so a
separate comparison script or notebook can pair an exact optimum with a gradient run
on the identical initialisation without re-deriving anything.

This is **not** COWA. COWA (``src.reduction.cowa``) chooses the reduced components by
repeated merging and then calls the same weight QP; here they come from the random
initialisation the gradient experiments use, so the two sides differ only in how ``w``
is obtained.

Output is one tidy long-format Parquet -- a row per (dim, k_target, k_reduced,
target_seed, init_seed, divergence) -- at
``data/convex_weights/k{k_target}_to_k{k_reduced}.parquet``. Data only, no figures.
The target of any row is reproducible as
``make_demo_target(k_target=.., dim=.., spread=.., seed=target_seed)``.

Usage::

    uv run python -m src.run_convex_weights                                  # full sweep
    uv run python -m src.run_convex_weights --dims 1 --n-targets 1 --n-inits 1   # smoke run
"""

import argparse
from pathlib import Path

from gmtorch import GaussianMixture
from gmtorch.divergences import cs_divergence, l2_divergence
import polars as pl
import torch

from src.experiments import DEFAULT_DIMS
from src.reduction._params import mixture_params, to_mixture
from src.reduction.ise import gram
from src.reduction.weights import optimal_weights, optimal_weights_cs
from src.run import DEFAULT_K_REDUCED, DEFAULT_K_TARGET
from src.toy import make_demo_target

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "data" / "convex_weights"

#: The two divergences whose weights-only problem is exactly solvable. JR2 is not.
#: The divergence callable is gmtorch's own -- the same one the training loops
#: minimise -- so a later comparison compares like with like.
DIVERGENCES = {
    "l2": (l2_divergence, optimal_weights),
    "cs": (cs_divergence, optimal_weights_cs),
}


def _conditioning(
    means_r: torch.Tensor, covariances_r: torch.Tensor
) -> tuple[float, float]:
    """``(cond(H_1), lambda_min(H_1))`` for the fixed reduced components.

    Convexity alone does not buy *uniqueness* -- that needs ``H_1 > 0``. Near-duplicate
    reduced components make ``H_1`` singular and the argmin a whole face of the
    simplex, so the optimal value is still well defined while the optimal *weights* are
    not. Recorded so any downstream comparison can split on it before claiming two
    weight vectors disagree.
    """
    eigenvalues = torch.linalg.eigvalsh(gram(means_r, covariances_r).double())
    eigmin = float(eigenvalues.min())
    cond = float(eigenvalues.max() / eigenvalues.min()) if eigmin > 0 else float("inf")
    return cond, eigmin


def solve_one(
    divergence: str, target: GaussianMixture, reduced_gm: GaussianMixture
) -> dict:
    """Exact optimal weights for one (divergence, target, fixed-components) triple.

    Returns the optimum, the weights achieving it, the fixed components themselves and
    the conditioning of ``H_1`` -- everything a comparison needs to rebuild this exact
    problem and score a gradient run against it.
    """
    loss_fn, solve = DIVERGENCES[divergence]
    means = reduced_gm.means.detach()
    covariances = reduced_gm.covariances.detach()

    best_w = solve(*mixture_params(target), means, covariances)
    optimum = float(loss_fn(to_mixture(best_w, means, covariances), target).detach())
    cond, eigmin = _conditioning(means, covariances)

    return {
        "optimum": optimum,
        "weights": best_w.tolist(),
        "means": means.tolist(),
        "covariances": covariances.tolist(),
        "h1_cond": cond,
        "h1_eigmin": eigmin,
    }


def run_config(  # noqa: PLR0913
    dim: int,
    k_target: int,
    k_reduced: int,
    *,
    divergences: list[str],
    n_targets: int,
    n_inits: int,
    spread: float,
    base_seed: int,
) -> list[dict]:
    """Solve every (target, init, divergence) for one (dim, k_target, k_reduced)."""
    rows = []
    for target_seed in range(base_seed, base_seed + n_targets):
        print(f"  dim={dim} k={k_target}->{k_reduced} target_seed={target_seed}")
        target = make_demo_target(
            k_target=k_target, dim=dim, spread=spread, seed=target_seed
        )

        for init_index in range(n_inits):
            # The very mixture a gradient run would start from and freeze; stored on
            # the row so the pairing needs no assumption about gmtorch's RNG.
            init_seed = target_seed * 1000 + init_index
            reduced_gm = GaussianMixture.random(k_reduced, dim, seed=init_seed)

            for divergence in divergences:
                common = {
                    "dim": dim,
                    "k_target": k_target,
                    "k_reduced": k_reduced,
                    "target_seed": target_seed,
                    "init_seed": init_seed,
                    "spread": spread,
                    "divergence": divergence,
                }
                try:
                    rows.append(
                        {
                            **common,
                            **solve_one(divergence, target, reduced_gm),
                            "failed": False,
                        }
                    )
                except Exception as error:  # noqa: BLE001
                    # One bad configuration must not abort a sweep; same policy as
                    # `search_core.run_one_trial`.
                    print(f"    {divergence} failed: {error}")
                    rows.append({**common, "failed": True})
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Solve the weights-only (convex) reduction problem exactly."
    )
    parser.add_argument(
        "--dims",
        type=int,
        nargs="+",
        default=None,
        help=f"Override the dims to sweep (default: {DEFAULT_DIMS}).",
    )
    parser.add_argument(
        "--k-target",
        type=int,
        default=DEFAULT_K_TARGET,
        help=f"Number of target components (default {DEFAULT_K_TARGET}).",
    )
    parser.add_argument(
        "--k-reduced",
        type=int,
        default=DEFAULT_K_REDUCED,
        help=f"Number of reduced components (default {DEFAULT_K_REDUCED}).",
    )
    parser.add_argument(
        "--divergences",
        nargs="+",
        choices=sorted(DIVERGENCES),
        default=sorted(DIVERGENCES),
        help="Divergences to sweep (default: cs l2). JR2 is not exactly solvable.",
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
        help="Random inits per target (default: 10).",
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

    dims = args.dims if args.dims is not None else DEFAULT_DIMS

    # Named by the component reduction, matching the `k{a}_to_k{b}` idiom the runner
    # uses for its data/ and figures/ subtrees. A dims override gets a suffix so a
    # partial sweep never overwrites the full one.
    stem = f"k{args.k_target}_to_k{args.k_reduced}"
    if args.dims is not None:
        stem += f"_dims{'_'.join(map(str, args.dims))}"
    out = OUT_DIR / f"{stem}.parquet"

    rows = []
    for dim in dims:
        rows.extend(
            run_config(
                dim,
                args.k_target,
                args.k_reduced,
                divergences=args.divergences,
                n_targets=args.n_targets,
                n_inits=args.n_inits,
                spread=args.spread,
                base_seed=args.base_seed,
            )
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
