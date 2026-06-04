import matplotlib.pyplot as plt

from gmtorch.divergences import cs_divergence, jr2_divergence, l2_divergence
from gmtorch.optimizer import first_moment_match_soft, sum_to_one_hard, weights_positive_hard
from gmtorch.training import TrainingConfig
from experiment_utils import run_grid, plot_loss_grid, plot_all_constraints_grid

K_TARGET = 5
K_PRED = 2
N_STEPS = 50
DIMS = [1, 2, 3]
LOSS_FNS = [l2_divergence, jr2_divergence, cs_divergence]


def make_config(dim: int) -> TrainingConfig:
    return TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(K_PRED),
        },
        soft_constraints={"first_moment": first_moment_match_soft()},
        n_steps=N_STEPS,
        lr_primal=0.01,
    )


results = run_grid(DIMS, LOSS_FNS, make_config, k_target=K_TARGET, k_pred=K_PRED)

plot_loss_grid(
    results, DIMS, LOSS_FNS,
    title=f"Training loss with hard weight constraints and soft mean ({K_TARGET} to {K_PRED} components)",
    output_path="loss_weights_constraints.png",
)
plot_all_constraints_grid(
    results, DIMS, LOSS_FNS,
    title_prefix="Hard weight constraints with soft mean",
    output_prefix="violation_weights_constraints",
)

plt.show()
