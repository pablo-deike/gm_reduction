"""Read a training-result parquet and compare the central moments (overall mean
and covariance) of the original (target) GM against the reduced GM.

The parquet stores *per-component* params for the target (`target`) and for every
random init of the reduced GM (`finals`, one entry per run). Aggregating those
components into the mixture's overall central moments is `src.moments.overall_moments`,
so this module only tensorises the stored lists and prints; the reduced moments are
then averaged over the random-init runs.

Reduced weights are only approximately normalised by the soft constraint, and the
Eq. (19)-(20) shares that `overall_moments` uses divide by their sum, so the printed
moments are those of the mixture as a density.

Usage:
    uv run python src/inspect_moments.py data/k5_to_k2/lbfgs/reduction_augmented_hard_weight_equality.parquet
"""

import sys
from pathlib import Path

import torch

from src.moments import overall_moments
from src.results_io import load_results


def moments(p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Overall mean and covariance (1st and 2nd central moments) of a stored mixture.

    ``p`` is one of the parquet's param structs; the formula itself lives in
    :func:`src.moments.overall_moments`.
    """
    return overall_moments(
        torch.tensor(p["weights"], dtype=torch.double),
        torch.tensor(p["means"], dtype=torch.double),  # [k, d]
        torch.tensor(p["covariances"], dtype=torch.double),  # [k, d, d]
    )


def main(path: str) -> None:
    run = load_results(Path(path))

    torch.set_printoptions(precision=4, sci_mode=False)
    print(f"# {run['title']}\n")

    for (dim, loss_fn), history in run["results"].items():
        print(f"=== dim={dim}  loss={loss_fn} ===")

        tgt_mean, tgt_cov = moments(history.target_params)

        # average reduced moments across the random inits
        means = torch.stack([moments(p)[0] for p in history.all_final_params])
        covs = torch.stack([moments(p)[1] for p in history.all_final_params])
        reduced_mean, reduced_cov = means.mean(0), covs.mean(0)

        print("  -- 1st central moment (mean) --")
        print(f"  original : {tgt_mean.tolist()}")
        print(f"  reduced  : {reduced_mean.tolist()}")
        print(f"  abs diff : {(reduced_mean - tgt_mean).abs().tolist()}")
        print("  -- 2nd central moment (covariance) --")
        print(f"  original :\n{tgt_cov}")
        print(f"  reduced  :\n{reduced_cov}")
        print(f"  max |diff|: {(reduced_cov - tgt_cov).abs().max().item():.4e}\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: inspect_moments.py <path-to.parquet>")
    main(sys.argv[1])
