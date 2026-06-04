import matplotlib.pyplot as plt

from gmtorch.divergences import cs_divergence, jr2_divergence, l2_divergence
from gmtorch.optimizer import (
    first_moment_match_soft,
    second_moment_match_soft,
    sum_to_one_hard,
    weights_positive_hard,
)
from gmtorch.training import TrainingConfig
from experiment_utils import run_grid, plot_loss_grid, plot_all_constraints_grid

K_TARGET = 5
K_PRED = 2
N_STEPS = 100
DIMS = [1, 2, 3]
LOSS_FNS = [l2_divergence, jr2_divergence, cs_divergence]


def make_config(dim: int) -> TrainingConfig:
    return TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(K_PRED),
        },
        soft_constraints={
            "first_moment": first_moment_match_soft(weight=1.0),
            "second_moment": second_moment_match_soft(weight=1.0),
        },
        n_steps=N_STEPS,
    )


results = run_grid(DIMS, LOSS_FNS, make_config, k_target=K_TARGET, k_pred=K_PRED)

plot_loss_grid(
    results, DIMS, LOSS_FNS,
    title=f"Training loss with L2 moment regularization ({K_TARGET} to {K_PRED} components)",
    output_path="loss_l2_second_moment_regularization.png",
)
plot_all_constraints_grid(
    results, DIMS, LOSS_FNS,
    title_prefix="L2 moment regularization",
    output_prefix="violation_l2_second_moment_regularization",
    ylabels={
        "sum_one": r"$\|\mathbf{1}^{\top}w - 1\|_2$",
        "positive": r"$\|\max(0, -w)\|_2$",
        "first_moment": r"$\|\mu_\mathrm{pred} - \mu_\mathrm{target}\|_2^2$",
        "second_moment": r"$\|\Sigma_\mathrm{pred} - \Sigma_\mathrm{target}\|_F^2$",
    },
)

plt.show()
