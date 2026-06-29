"""Read a training-result .pkl and compare the central moments (overall mean and
covariance) of the original (target) GM against the reduced (predicted) GM.

The .pkl stores *per-component* params for the target (`target_params`) and for
every random init of the reduced GM (`all_final_params`, one dict per run). We
aggregate those components into the mixture's overall central moments:

    mean  = sum_i w_i mu_i
    cov   = sum_i w_i Sigma_i + sum_i w_i mu_i mu_i^T - mean mean^T

(same definition as GaussianMixture.expectation()/.covariance()). Reduced weights
are only approximately normalised by the soft constraint, so we renormalise them
to sum to 1 first (exactly what the GaussianMixture constructor does). The reduced
moments are then averaged over the random-init runs.

Usage:
    uv run python src/inspect_moments.py data/k5_to_k2/lbfgs/reduction_augmented_hard_weight_equality.pkl
"""

import pickle
import sys

import torch


def moments(p: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Overall mean and covariance (1st and 2nd central moments) of the mixture."""
    w = torch.tensor(p["weights"], dtype=torch.double)
    w = w / w.sum()  # renormalise (soft constraint is only approximate)
    mu = torch.tensor(p["means"], dtype=torch.double)  # [k, d]
    cov = torch.tensor(p["covariances"], dtype=torch.double)  # [k, d, d]

    mean = (w[:, None] * mu).sum(0)  # [d]
    within = (w[:, None, None] * cov).sum(0)  # E[Sigma_i]
    between = torch.einsum("k,ki,kj->ij", w, mu, mu)  # E[mu mu^T]
    return mean, within + between - torch.outer(mean, mean)


def main(path: str) -> None:
    with open(path, "rb") as f:
        data = pickle.load(f)

    torch.set_printoptions(precision=4, sci_mode=False)
    print(f"# {data.get('title', path)}\n")

    for key, history in data["results"].items():
        dim, loss_fn = key
        print(f"=== dim={dim}  loss={loss_fn} ===")

        tgt_mean, tgt_cov = moments(history.target_params)

        # average predicted moments across the random inits
        means = torch.stack([moments(p)[0] for p in history.all_final_params])
        covs = torch.stack([moments(p)[1] for p in history.all_final_params])
        pred_mean, pred_cov = means.mean(0), covs.mean(0)

        print("  -- 1st central moment (mean) --")
        print(f"  original : {tgt_mean.tolist()}")
        print(f"  reduced  : {pred_mean.tolist()}")
        print(f"  abs diff : {(pred_mean - tgt_mean).abs().tolist()}")
        print("  -- 2nd central moment (covariance) --")
        print(f"  original :\n{tgt_cov}")
        print(f"  reduced  :\n{pred_cov}")
        print(f"  max |diff|: {(pred_cov - tgt_cov).abs().max().item():.4e}\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: inspect_moments.py <path-to.pkl>")
    main(sys.argv[1])
