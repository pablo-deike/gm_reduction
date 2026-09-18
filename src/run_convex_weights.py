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
mixture a gradient run would start from and freeze -- ``GaussianMixture.random(k_reduced,
dim, seed=target_seed * 1000 + init_index)``, or ``--init-gen NAME`` for a
``generators.yaml`` shape seeded ``[target_seed, dim, init_index]`` exactly as
``src.utils.run_grid`` seeds its inits (``--target-gen`` does the same for the target,
with ``[target_seed, dim]``). That mixture is also the point the solver starts at, and
the row records both the weights it started from (``init_weights``) and what they scored
(``initial_divergence``), so an exact optimum and a gradient run are two answers reached
from one shared starting point rather than two numbers that merely share a problem.
Every row carries the components verbatim, so nothing downstream re-derives anything.

This is **not** COWA. COWA (``src.reduction.cowa``) chooses the reduced components by
repeated merging and then calls the same weight QP; here they come from the
initialisation the gradient experiments use, so the two sides differ only in how ``w``
is obtained.

Output is one tidy long-format Parquet -- a row per (dim, k_target, k_reduced,
target_seed, target_gen, init_gen, init_index, divergence) -- at
``data/convex_weights/[<target_gen>/][<init_gen>/]k{k_target}_to_k{k_reduced}.parquet``,
so no two sweeps overwrite each other. Data only, no figures.

Usage::

    uv run python -m src.run_convex_weights                                  # full sweep
    uv run python -m src.run_convex_weights --dims 1 --n-targets 1 --n-inits 1   # smoke run
    uv run python -m src.run_convex_weights --target-gen demo_circle --init-gen init_spread
"""

import argparse
from pathlib import Path

from gmtorch import GaussianMixture
import polars as pl
import torch

from src.experiments import DEFAULT_DIMS, GENERATORS, LOSS_FNS
from src.generators import GeneratorSpec
from src.reduction.ise import gram
from src.reduction.params import mixture_params
from src.reduction.weights import WEIGHT_SOLVERS, reweight
from src.run import DEFAULT_K_REDUCED, DEFAULT_K_TARGET
from src.toy import make_demo_target

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "data" / "convex_weights"

#: gmtorch's own divergence callable for every name whose weights-only problem is
#: exactly solvable -- the same callable the training loops minimise, so a later
#: comparison compares like with like. Derived from ``WEIGHT_SOLVERS`` so the two cannot
#: drift, and from ``LOSS_FNS`` so a name here means what it means in experiments.yaml.
#: JR2 is absent because it has no exact solver, not because it is excluded here.
DIVERGENCES = {name: LOSS_FNS[name] for name in WEIGHT_SOLVERS}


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


def solve_one(divergence: str, target: GaussianMixture, init: GaussianMixture) -> dict:
    """Exact optimal weights for one (divergence, target, init) triple.

    ``init`` fixes the components *and* the point SLSQP departs from, so the optimum is
    reached from the same mixture a gradient run on this row would have started at.
    Returns the optimum, the weights achieving it, the divergence at that start, the
    fixed components themselves and the conditioning of ``H_1`` -- everything a
    comparison needs to rebuild this exact problem and score a gradient run against it.
    """
    loss_fn = DIVERGENCES[divergence]
    reduced = reweight(target, init, divergence=divergence)
    # `to_mixture` hands back trainable parameters; nothing here differentiates, and
    # leaving the graph attached only warns on every `float()` and `tolist()` below.
    weights, means, covariances = mixture_params(reduced)
    cond, eigmin = _conditioning(means, covariances)

    return {
        "optimum": float(loss_fn(reduced, target).detach()),
        # This row's own step 0: what `init` scores before its weights are solved for.
        # A gradient run from `init` starts here, so a gap is a gap from a shared point.
        "initial_divergence": float(loss_fn(init, target).detach()),
        "weights": weights.tolist(),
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
    target_gen: GeneratorSpec | None = None,
    init_gen: GeneratorSpec | None = None,
) -> list[dict]:
    """Solve every (target, init, divergence) for one (dim, k_target, k_reduced).

    Without ``init_gen`` the init is ``GaussianMixture.random(k_reduced, dim,
    seed=target_seed * 1000 + init_index)`` -- the draw ``src.run_reduction_comparison``
    pairs against, kept so rows already in ``data/`` stay comparable. With one, it is
    ``init_gen.build(k=k_reduced, dim=dim, seed=[target_seed, dim, init_index])``, and
    the target likewise ``target_gen.build(k=k_target, dim=dim, seed=[target_seed,
    dim])``: ``src.utils.run_grid``'s schemes verbatim, so a row and a gradient
    experiment naming the same generators start from the identical mixtures.
    """
    rows = []
    for target_seed in range(base_seed, base_seed + n_targets):
        print(f"  dim={dim} k={k_target}->{k_reduced} target_seed={target_seed}")
        target = (
            make_demo_target(
                k_target=k_target, dim=dim, spread=spread, seed=target_seed
            )
            if target_gen is None
            else target_gen.build(k=k_target, dim=dim, seed=[target_seed, dim])
        )

        for init_index in range(n_inits):
            # The very mixture a gradient run would start from and freeze. Its weights
            # are stored on the row and are also the point the solve starts at, so the
            # pairing needs no assumption about anyone's RNG.
            if init_gen is None:
                init_seed = target_seed * 1000 + init_index
                init = GaussianMixture.random(k_reduced, dim, seed=init_seed)
            else:
                # Reproducible from (init_gen, target_seed, dim, init_index) instead.
                init_seed = None
                init = init_gen.build(
                    k=k_reduced, dim=dim, seed=[target_seed, dim, init_index]
                )

            for divergence in divergences:
                common = {
                    "dim": dim,
                    "k_target": k_target,
                    "k_reduced": k_reduced,
                    "target_seed": target_seed,
                    "target_gen": target_gen.name if target_gen is not None else None,
                    "init_gen": init_gen.name if init_gen is not None else None,
                    "init_index": init_index,
                    "init_seed": init_seed,
                    # In `common`, not in `solve_one`, so a failed row still says where
                    # it started -- which is what you want when diagnosing one.
                    "init_weights": init.weights.detach().tolist(),
                    "spread": spread,
                    "divergence": divergence,
                }
                try:
                    rows.append(
                        {
                            **common,
                            **solve_one(divergence, target, init),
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
        help="Target component spread, see make_demo_target (default: 4.0). "
        "Ignored when --target-gen is given; the generator carries its own radius.",
    )
    parser.add_argument(
        "--target-gen",
        choices=sorted(GENERATORS),
        default=None,
        help="generators.yaml entry for the target, seeded the way run_grid seeds a "
        "generated target (default: make_demo_target).",
    )
    parser.add_argument(
        "--init-gen",
        choices=sorted(GENERATORS),
        default=None,
        help="generators.yaml entry for the fixed reduced components, seeded the way "
        "run_grid seeds its inits (default: GaussianMixture.random). Note uniform_box "
        "ignores its seed, so pair it with --n-inits 1 or every init repeats.",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=0,
        help="First target seed; targets use base_seed..base_seed+n_targets-1 (default: 0).",
    )
    args = parser.parse_args(argv)

    dims = args.dims if args.dims is not None else DEFAULT_DIMS
    target_gen = GENERATORS[args.target_gen] if args.target_gen else None
    init_gen = GENERATORS[args.init_gen] if args.init_gen else None

    # Named by the component reduction, matching the `k{a}_to_k{b}` idiom the runner
    # uses for its data/ and figures/ subtrees. A dims override gets a suffix so a
    # partial sweep never overwrites the full one, and named generators add directory
    # levels the way `src.run` puts a generated target under its own level. `Path(x) /
    # ""` is `Path(x)`, so the default random-draw path is untouched.
    stem = f"k{args.k_target}_to_k{args.k_reduced}"
    if args.dims is not None:
        stem += f"_dims{'_'.join(map(str, args.dims))}"
    out = OUT_DIR / (args.target_gen or "") / (args.init_gen or "") / f"{stem}.parquet"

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
                target_gen=target_gen,
                init_gen=init_gen,
            )
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        # Each is null for a whole sweep on one path or the other; without this polars
        # infers dtype Null and a generated sweep's file will not concat with a random
        # one's.
        schema_overrides={
            "init_seed": pl.Int64,
            "init_gen": pl.String,
            "target_gen": pl.String,
        },
    ).write_parquet(out)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
