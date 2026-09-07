"""Cross-measure robustness check for the LBFGS solver.

Mirror of ``tests/test_cross_measure.py`` but driving ``run_training_without_roll``
(the LBFGS primal step) instead of the Adam ``run_training``. The claim is the same:
a good reduction should be good under *every* studied divergence, not only the one it
was trained on. We train on one divergence and evaluate the result under all three
(ISE/L2, CS, JR2 — all closed-form), asserting each one ends up minimised and converged.

The reduced GM's weights are *always* optimised with the hard simplex constraints
(``sum_to_one`` + ``weights_positive``, augmented Lagrangian). Two settings:

* ``test_cross_measure_weights_only`` — means and covariances frozen (only the
  weights move). Minimising any of L2/CS/JR2 reduces all three.
* ``test_cross_measure_full`` — means and covariances are optimised too. L2 and CS
  reduce all three; see the NOTE below on why JR2 is omitted from this setting.

We don't have per-step values of the divergences we did *not* train on, so we wrap
``loss_fn`` to record all three on every evaluation (returning the trained loss, with
grad, unchanged). LBFGS calls the closure several times per outer step (line search),
so the recorded trajectory is denser than ``N_STEPS`` — the tail-window convergence
check accounts for that. The real ``run_training_without_roll`` runs untouched.
"""

# WARNING: this is an empirical test that takes a while to run
import pytest
import torch

from gmtorch import GaussianMixture
from gmtorch.divergences import cs_divergence, jr2_divergence, l2_divergence
from gmtorch.optimizer import (
    first_moment_match_soft,
    second_moment_match_soft,
    sum_to_one_hard,
    weights_positive_hard,
)
from src.training import TrainingConfig, run_training_without_roll

MEASURES = {"l2": l2_divergence, "cs": cs_divergence, "jr2": jr2_divergence}

K_TARGET, K_REDUCED = 5, 2
DIMS = [1]
# LBFGS is a quasi-Newton method: it needs far fewer outer steps than Adam but a
# much larger primal learning rate (it takes near-Newton steps along the line search).
N_STEPS = 150
LR_PRIMAL = 1.0
LR_DUAL = 1e-3
N_TAIL = 10  # number of trailing loss evaluations used to judge convergence
STAB_RTOL = 0.25  # relative spread allowed across the tail window
# LBFGS oscillates a little more than Adam near the optimum, so the absolute spread
# floor is slightly looser than in the Adam cross-measure test.
STAB_ATOL = 5e-3


def _train_and_record(
    train_name: str, dim: int, *, freeze_moments: bool
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Run the real LBFGS training on ``train_name`` while recording every divergence.

    Returns the initial value of each measure and the full per-evaluation trajectory
    of each measure.
    """
    target = GaussianMixture.random(n_components=K_TARGET, dim=dim, seed=0)
    reduced = GaussianMixture.random(n_components=K_REDUCED, dim=dim, seed=1)
    if freeze_moments:
        reduced.means.requires_grad_(False)
        reduced.covariances.requires_grad_(False)
        soft_constraints = {}
    else:
        soft_constraints = {
            "first_moment": first_moment_match_soft(),
            "second_moment": second_moment_match_soft(),
        }

    config = TrainingConfig(
        hard_constraints={
            "sum_one": sum_to_one_hard(),
            "positive": weights_positive_hard(K_REDUCED),
        },
        n_steps=N_STEPS,
        lr_primal=LR_PRIMAL,
        lr_dual=LR_DUAL,
        use_augmented_lagrangian=True,
        soft_constraints=soft_constraints,
    )

    with torch.no_grad():
        initial = {name: fn(reduced, target).item() for name, fn in MEASURES.items()}

    records: dict[str, list[float]] = {name: [] for name in MEASURES}
    train_fn = MEASURES[train_name]

    def recording_loss(p: GaussianMixture, q: GaussianMixture) -> torch.Tensor:
        # Side-effect: record every divergence (including the ones we did not train
        # on). Returns the trained loss with its grad so training is unaffected.
        with torch.no_grad():
            for name, fn in MEASURES.items():
                records[name].append(fn(p, q).item())
        return train_fn(p, q)

    run_training_without_roll(reduced, target, recording_loss, config)
    return initial, records


def _assert_all_measures_minimised_and_stable(
    initial: dict[str, float], records: dict[str, list[float]], train_name: str
) -> None:
    """Every measure must end below its starting value and be converged.

    Convergence is judged on the last ``N_TAIL`` evaluations: their spread must be
    small (so the run settled, not just got a lucky final point).
    """
    for name in MEASURES:
        tail = records[name][-N_TAIL:]
        lo, hi = min(tail), max(tail)
        mean = sum(tail) / len(tail)

        assert hi < initial[name], (
            f"training on {train_name}: {name} did not decrease "
            f"(init={initial[name]:.4e}, tail max={hi:.4e})"
        )
        assert hi - lo <= STAB_RTOL * abs(mean) + STAB_ATOL, (
            f"training on {train_name}: {name} not stable over last {N_TAIL} evals "
            f"(tail=[{lo:.4e}, {hi:.4e}])"
        )


@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("train_name", ["l2", "cs", "jr2"])
def test_cross_measure_weights_only(train_name: str, dim: int) -> None:
    """Weights-only reduction: minimising any divergence reduces all three."""
    initial, records = _train_and_record(train_name, dim, freeze_moments=True)
    _assert_all_measures_minimised_and_stable(initial, records, train_name)


# NOTE: The full setting (also optimising means + covariances) trains only on "l2"
# NOTE: and "cs". Training on "jr2" is omitted because JR2 is unbounded below over
# NOTE: free covariances: both collapsing (\int p^2 \to \infty) and spreading
# NOTE: (\int p^2 \to 0) the reduced GM drive JR2 \to -\infty. So minimising it does
# NOTE: NOT reduce the other measures (CS gets *worse*), and at dim=2 the covariances
# NOTE: collapse to non-positive-definite, crashing the Cholesky inside the
# NOTE: divergence. L2 and CS are well-posed over the moments and reduce all three.
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("train_name", ["l2", "cs"])
def test_cross_measure_full(train_name: str, dim: int) -> None:
    """Full reduction (weights+means+covs): L2/CS minimise all three measures."""
    initial, records = _train_and_record(train_name, dim, freeze_moments=False)
    _assert_all_measures_minimised_and_stable(initial, records, train_name)
