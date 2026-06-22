import json
import pickle
from pathlib import Path

_dirs = json.loads((Path(__file__).parent.parent.parent / "dirs.json").read_text())
from gmtorch.divergences import l2_divergence
from gmtorch.optimizer import (
    first_moment_match_soft,
    sum_to_one_hard,
    weights_positive_hard,
    second_moment_match_soft,
)
from src.training import TrainingConfig, run_training_without_roll
from src.experiment_utils import constraint_kinds_from_config, run_grid

K_TARGET = 5
K_PRED = 2
N_STEPS = 50
DIMS = [1, 2, 3]
LOSS_FNS = [l2_divergence]

TITLE = r"GM Reduction $K=5 \to K=2$: Augmented Lagrangian — Hard Sum-to-One and Weight Positivity, Soft Mean and Covariance Matching"
STEM = "reduction_augmented_hard_weight_soft_moments"
SUBDIR = _dirs["experiments"]["k5_to_k2_lbfgs"]


def make_config(dim: int) -> TrainingConfig:
    return TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(K_PRED),
        },
        soft_constraints={
            "first_moment": first_moment_match_soft(),
            "second_moment": second_moment_match_soft(),
        },
        n_steps=N_STEPS,
        lr_primal=0.01,
        use_augmented_lagrangian=True,
        penalty_coefficient=1.0,
    )


results = run_grid(
    DIMS, LOSS_FNS, make_config, k_target=K_TARGET, k_pred=K_PRED, fn_run=run_training_without_roll
)

DATA_DIR = Path(__file__).parent.parent.parent / "data" / SUBDIR
with open(DATA_DIR / f"{STEM}.pkl", "wb") as f:
    pickle.dump(
        {
            "results": results,
            "dims": DIMS,
            "loss_fns": LOSS_FNS,
            "title": TITLE,
            "stem": STEM,
            "constraint_kinds": constraint_kinds_from_config(make_config(DIMS[0])),
        },
        f,
    )
print(f"Saved: {DATA_DIR / STEM}.pkl")
