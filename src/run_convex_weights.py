"""Audit the constrained gradient machinery against the exact convex optimum.

Freezing the reduced mixture's means and covariances leaves the *weights* as the only
free parameters, and in that regime the reduction problem becomes convex with a
computable global optimum:

* **L2 / ISE** -- a quadratic in ``w``, so a convex QP on the simplex
  (Eq. 32-34; ``src.reduction.weights.optimal_weights``).
* **CS** -- degree-0 homogeneous in ``w``, so it reduces to a convex QP on the slice
  ``b.w = 1`` followed by a rescale (``src.reduction.weights.optimal_weights_cs``).
* **JR2** -- no such reduction; deliberately excluded here.

That optimum is the only ground truth available anywhere in this project, which makes
this the one place where "how far from optimal did Adam/LBFGS actually land?" has a
numeric answer rather than a plot. The gradient methods start from *exactly* the
initialisation the QP is solved at, so the comparison is paired.

This is **not** COWA. COWA (``src.reduction.cowa``) picks the reduced components by
repeated merging and then calls the same weight QP; here the components come from the
same random initialisation the gradient experiments use, precisely so the two sides
differ only in how they solve for ``w``.

Output is one tidy long-format Parquet -- a row per (dim, k_target, k_reduced,
target_seed, init_seed, divergence, method) -- at
``data/convex_weights/scores.parquet``, ready to be grouped and plotted in a separate
script; this module only produces the data.

Usage::

    uv run python -m src.run_convex_weights                                       # full sweep
    uv run python -m src.run_convex_weights --dims 1 --n-targets 1 --n-inits 1 --n-steps 20  # smoke run
"""

import argparse
from pathlib import Path

from gmtorch import GaussianMixture
from gmtorch.divergences import cs_divergence, l2_divergence
from gmtorch.optimizer import sum_to_one_hard, weights_positive_hard
import polars as pl
import torch

from src.experiments import DEFAULT_DIMS
from src.reduction._params import mixture_params, to_mixture
from src.reduction.ise import gram, j_s
from src.reduction.weights import optimal_weights, optimal_weights_cs
from src.toy import make_demo_target
from src.training import (
    TrainingConfig,
    run_training,
    run_training_softmax_without_roll,
    run_training_without_roll,
)

ROOT = Path(__file__).parent.parent
DEFAULT_OUT = ROOT / "data" / "convex_weights" / "scores.parquet"

# (dim, k_target, k_reduced) sweep -- same component counts as experiments.yaml.
DEFAULT_GRID = [(dim, 5, 2) for dim in DEFAULT_DIMS]

#: The two divergences whose weights-only problem is exactly solvable. JR2 is not.
DIVERGENCES = {
    "l2": (l2_divergence, optimal_weights),
    "cs": (cs_divergence, optimal_weights_cs),
}

#: name -> (training entry point, whether it needs explicit simplex constraints).
#: The softmax variant parametrises the weights through a softmax, so the simplex is
#: structural and no Lagrange multipliers are involved -- the contrast this sweep exists
#: to quantify.
RUNNERS = {
    "Adam": (run_training, True),
    "LBFGS": (run_training_without_roll, True),
    "Softmax-LBFGS": (run_training_softmax_without_roll, False),
}


def _frozen_init(k_reduced: int, dim: int, seed: int) -> GaussianMixture:
    """A random reduced mixture with only its weights trainable.

    The training loops derive the Cholesky factor they optimise from ``covariances``
    and copy its ``requires_grad`` flag, so clearing these two freezes every
    component's shape and position and leaves the weights as the sole free parameters.
    A fresh mixture per method, because the loops optimise in place.
    """
    reduced = GaussianMixture.random(k_reduced, dim, seed=seed)
    reduced.means.requires_grad_(False)
    reduced.covariances.requires_grad_(False)
    return reduced


def _divergence(name: str, reduced: GaussianMixture, target: GaussianMixture) -> float:
    """Evaluate the named divergence on a *valid* mixture pair."""
    if name == "l2":
        return float(j_s(*mixture_params(target), *mixture_params(reduced)))
    return float(cs_divergence(reduced, target).detach())


def _repair(reduced_gm: GaussianMixture) -> tuple[GaussianMixture, float]:
    """Clip and renormalise the trained weights; report how far off the simplex they were.

    Same metric ``src.run_reduction_comparison._train`` uses, so the two datasets are
    directly comparable.
    """
    raw = reduced_gm.weights.detach()
    violation = max(abs(float(raw.sum()) - 1.0), float((-raw).clamp(min=0).max()))
    weights = raw.clamp(min=0.0)
    return (
        to_mixture(
            weights / weights.sum(),
            reduced_gm.means.detach(),
            reduced_gm.covariances.detach(),
        ),
        violation,
    )


def _conditioning(reduced_gm: GaussianMixture) -> tuple[float, float]:
    """``(cond(H_1), lambda_min(H_1))`` for the fixed reduced components.

    Convexity alone does not buy *uniqueness* -- that needs ``H_1 > 0``. Near-duplicate
    reduced components make ``H_1`` singular and the argmin a whole face of the simplex,
    in which case a large ``weight_dist`` at a near-zero ``gap`` is expected rather than
    a defect. Recorded so the analysis can split on it.
    """
    h_1 = gram(reduced_gm.means.detach(), reduced_gm.covariances.detach()).double()
    eigenvalues = torch.linalg.eigvalsh(h_1)
    eigmin = float(eigenvalues.min())
    cond = float(eigenvalues.max() / eigenvalues.min()) if eigmin > 0 else float("inf")
    return cond, eigmin


def _run_method(  # noqa: PLR0913
    name: str,
    divergence: str,
    target: GaussianMixture,
    k_reduced: int,
    *,
    dim: int,
    init_seed: int,
    n_steps: int,
    lr_primal: float,
    lr_dual: float,
) -> dict:
    """Train one method from the frozen init and score it against its own exact optimum.

    The optimum is recomputed from the method's **post-training** means/covariances,
    not from the pristine init: ``run_training`` seeds its Cholesky factor as
    ``chol(P) + SIGMA * I`` and writes ``L @ L.T`` back every step, so even a frozen
    covariance returns displaced by ``O(SIGMA)`` -- the same offset
    ``FROZEN_COV_TOL`` in ``tests/test_convex_l2_qp.py`` documents, and the same order
    as the gaps being measured. Solving at the method's own components keeps ``gap`` a
    statement about the weights alone.
    """
    loss_fn, solve = DIVERGENCES[divergence]
    runner, constrained = RUNNERS[name]

    reduced_gm = _frozen_init(k_reduced, dim, init_seed)
    config = TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(k_reduced),
        }
        if constrained
        else {},
        n_steps=n_steps,
        lr_primal=lr_primal,
        lr_dual=lr_dual,
        use_augmented_lagrangian=constrained,
    )
    history = runner(reduced_gm, target, loss_fn, config)

    gm, weight_violation = _repair(reduced_gm)
    final = _divergence(divergence, gm, target)

    best_w = solve(*mixture_params(target), gm.means, gm.covariances)
    optimum = _divergence(
        divergence, to_mixture(best_w, gm.means, gm.covariances), target
    )
    cond, eigmin = _conditioning(gm)

    return {
        "method": name,
        "final_divergence": final,
        "optimum": optimum,
        "gap": final - optimum,
        "rel_gap": (final - optimum) / abs(optimum) if optimum != 0 else float("nan"),
        "weight_dist": float((gm.weights.detach() - best_w).abs().max()),
        "weight_violation": weight_violation,
        "steps_run": history.steps_run,
        "h1_cond": cond,
        "h1_eigmin": eigmin,
    }


def _run_qp(
    divergence: str, target: GaussianMixture, reduced_gm: GaussianMixture
) -> dict:
    """The exact solver's own row, so every method groups uniformly."""
    solve = DIVERGENCES[divergence][1]
    means, covariances = reduced_gm.means.detach(), reduced_gm.covariances.detach()

    best_w = solve(*mixture_params(target), means, covariances)
    gm = to_mixture(best_w, means, covariances)
    optimum = _divergence(divergence, gm, target)
    cond, eigmin = _conditioning(gm)

    return {
        "method": "QP",
        "final_divergence": optimum,
        "optimum": optimum,
        "gap": 0.0,
        "rel_gap": 0.0,
        "weight_dist": 0.0,
        "weight_violation": max(
            abs(float(best_w.sum()) - 1.0), float((-best_w).clamp(min=0).max())
        ),
        "steps_run": 0,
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
    n_steps: int,
    lr_primal: float,
    lr_dual: float,
    spread: float,
    base_seed: int,
) -> list[dict]:
    """Score the exact solver and every gradient method for one (dim, k_target, k_reduced)."""
    rows = []
    for target_seed in range(base_seed, base_seed + n_targets):
        print(f"  dim={dim} k={k_target}->{k_reduced} target_seed={target_seed}")
        target = make_demo_target(
            k_target=k_target, dim=dim, spread=spread, seed=target_seed
        )

        for init_index in range(n_inits):
            init_seed = target_seed * 1000 + init_index
            for divergence in divergences:
                common = {
                    "dim": dim,
                    "k_target": k_target,
                    "k_reduced": k_reduced,
                    "target_seed": target_seed,
                    "init_seed": init_seed,
                    "divergence": divergence,
                }

                # The optimum at the *pristine* init: the number to quote as "the
                # answer" for this configuration, unaffected by any method's
                # covariance displacement.
                pristine = _frozen_init(k_reduced, dim, init_seed)
                qp_row = _run_qp(divergence, target, pristine)
                optimum_at_init = qp_row["optimum"]
                rows.append(
                    {
                        **common,
                        **qp_row,
                        "optimum_at_init": optimum_at_init,
                        "failed": False,
                    }
                )

                for name in RUNNERS:
                    try:
                        scores = _run_method(
                            name,
                            divergence,
                            target,
                            k_reduced,
                            dim=dim,
                            init_seed=init_seed,
                            n_steps=n_steps,
                            lr_primal=lr_primal,
                            lr_dual=lr_dual,
                        )
                        failed = False
                    except Exception as error:  # noqa: BLE001
                        # One bad configuration must not abort a long sweep; the same
                        # policy as `search_core.run_one_trial`.
                        print(f"    {name}/{divergence} failed: {error}")
                        scores = {"method": name}
                        failed = True
                    rows.append(
                        {
                            **common,
                            **scores,
                            "optimum_at_init": optimum_at_init,
                            "failed": failed,
                        }
                    )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Audit the gradient methods against the exact convex weight optimum."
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
        "--lr-dual",
        type=float,
        default=1e-2,
        help="Dual learning rate (default: 1e-2).",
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
        out = (
            ROOT
            / "data"
            / "convex_weights"
            / f"scores_{'_'.join(map(str, args.dims))}.parquet"
        )
        grid = [(dim, args.k_target or 5, args.k_reduced or 2) for dim in args.dims]
    else:
        out = DEFAULT_OUT
        grid = [
            (dim, args.k_target or k_target, args.k_reduced or k_reduced)
            for dim, k_target, k_reduced in DEFAULT_GRID
        ]

    rows = []
    for dim, k_target, k_reduced in grid:
        rows.extend(
            run_config(
                dim,
                k_target,
                k_reduced,
                divergences=args.divergences,
                n_targets=args.n_targets,
                n_inits=args.n_inits,
                n_steps=args.n_steps,
                lr_primal=args.lr_primal,
                lr_dual=args.lr_dual,
                spread=args.spread,
                base_seed=args.base_seed,
            )
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
