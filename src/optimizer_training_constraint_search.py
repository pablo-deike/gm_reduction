import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.divergences import cs_divergence, jr2_divergence, l2_divergence
from gmtorch.optimizer import (
    first_moment_match_hard,
    first_moment_match_soft,
    sum_to_one_hard,
    sum_to_one_soft,
    weights_positive_hard,
    weights_positive_soft,
    second_moment_match_hard,
    second_moment_match_soft,
)
from src import plot_style  # noqa: F401  (registers the thesis font on import)
from src.training import TrainingConfig, run_training

K_TARGET = 5
K_REDUCED = 2
N_STEPS = 100
RANDOM_INITIALIZATIONS = 10
DIMS = [1, 2, 3]
LAMBDA_SUM = 0.5
LAMBDA_WEIGHTS = 0.5
LAMBDA_MEANS = 0.5
LAMBDA_COV = 0.5

loss_functions = [l2_divergence, jr2_divergence, cs_divergence]

# All 8 combinations of (sum_to_one, weights_positive, first_moment) being hard (True) or soft (False).
# Ordered so (False, False, False) = all soft comes first.
constraint_combinations = list(itertools.product([False, True], repeat=4))


def _combo_label(
    sum_hard: bool, weights_hard: bool, moment_hard: bool, cov_hard: bool
) -> str:
    return (
        f"sum={'H' if sum_hard else 'S'}"
        f"  weights={'H' if weights_hard else 'S'}"
        f"  first moment={'H' if moment_hard else 'S'}"
        f"  second moment={'H' if cov_hard else 'S'}"
    )


def _combo_code(
    sum_hard: bool, weights_hard: bool, moment_hard: bool, cov_hard: bool
) -> str:
    return f"{'H' if sum_hard else 'S'}{'H' if weights_hard else 'S'}{'H' if moment_hard else 'S'}{'H' if cov_hard else 'S'}"


DATA_DIR = Path(__file__).parent.parent / "data"
FIGURES_DIR = Path(__file__).parent.parent / "figures"

parquet_records: list[dict] = []

for sum_hard, weights_hard, moment_hard, cov_hard in constraint_combinations:
    label = _combo_label(sum_hard, weights_hard, moment_hard, cov_hard)
    code = _combo_code(sum_hard, weights_hard, moment_hard, cov_hard)

    print(f"\n{'=' * 60}")
    print(f"Combination: {label}  [{code}]")
    print(f"{'=' * 60}")

    fig, axes = plt.subplots(len(DIMS), len(loss_functions), figsize=(15, 12))
    fig.suptitle(f"Constraint combination: {label}", fontsize=13)

    for row, dim in enumerate(DIMS):
        target_gm = GaussianMixture.random(n_components=K_TARGET, dim=dim, seed=0)

        for col, loss_fn in enumerate(loss_functions):
            ax = axes[row, col]
            pure_loss_runs: list[list[float]] = []
            aug_loss_runs: list[list[float]] = []
            print(f"  dim={dim}, loss={loss_fn.__name__}")

            for _ in range(RANDOM_INITIALIZATIONS):
                reduced_gm = GaussianMixture.random(n_components=K_REDUCED, dim=dim)

                hard: dict = {}
                soft: dict = {}

                if sum_hard:
                    hard["sum_one"] = sum_to_one_hard()
                else:
                    soft["sum_one"] = sum_to_one_soft(LAMBDA_SUM)

                if weights_hard:
                    hard["positive"] = weights_positive_hard(K_REDUCED)
                else:
                    soft["positive"] = weights_positive_soft(LAMBDA_WEIGHTS)

                if moment_hard:
                    hard["first_moment"] = first_moment_match_hard(dim)
                else:
                    soft["first_moment"] = first_moment_match_soft(LAMBDA_MEANS)

                if cov_hard:
                    hard["second_moment"] = second_moment_match_hard(dim)
                else:
                    soft["second_moment"] = second_moment_match_soft(LAMBDA_COV)

                history = run_training(
                    reduced_gm,
                    target_gm,
                    loss_fn,
                    TrainingConfig(
                        hard_constraints=hard, soft_constraints=soft, n_steps=N_STEPS
                    ),
                )
                pure_loss_runs.append(history.divergence)
                aug_loss_runs.append(history.augmented_loss)

            pure_loss_mean = np.mean(np.stack(pure_loss_runs), axis=0)
            aug_loss_mean = np.mean(np.stack(aug_loss_runs), axis=0)
            ax.plot(pure_loss_mean, label="divergence")
            ax.plot(aug_loss_mean, label="augmented", linestyle="--")
            ax.legend(fontsize=7)
            ax.set_title(f"{loss_fn.__name__} (dim={dim})")
            ax.set_xlabel("step")
            ax.set_ylabel("loss")

            for step, (pure_loss_value, aug_loss_value) in enumerate(
                zip(pure_loss_mean, aug_loss_mean)
            ):
                parquet_records.append(
                    {
                        "combo_code": code,
                        "combo_label": label,
                        "dim": dim,
                        "loss_fn": loss_fn.__name__,
                        "step": step,
                        "pure_loss_mean": float(pure_loss_value),
                        "aug_loss_mean": float(aug_loss_value),
                    }
                )

    plt.tight_layout()
    filename = FIGURES_DIR / f"constraint_search_{code}.png"
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"  Saved: {filename}")

parquet_path = DATA_DIR / "constraint_search_results.parquet"
pl.DataFrame(parquet_records).write_parquet(parquet_path)
print(f"\nSaved: {parquet_path}")
