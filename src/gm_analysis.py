"""Post-hoc analysis functions for stored GM parameter snapshots.

All functions accept the plain-Python ``dict`` format produced by
``extract_gm_params``: keys ``"n_components"``, ``"dim"``, ``"weights"``,
``"means"``, ``"covariances"`` with values as nested Python lists.

Violation functions reproduce the exact scalar that used to be written into
``TrainingHistory.constraint_violations`` by ``_record_violations``:
  - hard constraints: ``spec.fn(...).clamp(min=0).sum()``
  - soft constraints: ``spec.fn(...)`` directly (the raw penalty value)

All computation reuses the existing gmtorch spec functions — no formulas
are reimplemented here.
"""

from collections.abc import Callable

import torch

from gmtorch._gaussian_mixture import GaussianMixture
from gmtorch.optimizer import (
    first_moment_match_hard,
    first_moment_match_soft,
    second_moment_match_hard,
    second_moment_match_soft,
    sum_to_one_hard,
    sum_to_one_soft,
    weights_positive_hard,
    weights_positive_soft,
)


# ---------------------------------------------------------------------------
# GM reconstruction
# ---------------------------------------------------------------------------


def params_to_gm(params: dict) -> GaussianMixture:
    """Reconstruct a ``GaussianMixture`` from a stored param dict."""
    return GaussianMixture(
        n_components=params["n_components"],
        dim=params["dim"],
        weights=torch.tensor(params["weights"]),
        means=torch.tensor(params["means"]),
        covariances=torch.tensor(params["covariances"]),
    )


# ---------------------------------------------------------------------------
# Divergences
# ---------------------------------------------------------------------------


def compute_divergence(
    pred_params: dict,
    target_params: dict,
    loss_fn: Callable[[GaussianMixture, GaussianMixture], torch.Tensor],
) -> float:
    """Evaluate ``loss_fn`` between two stored param dicts.

    Matches the value that ``divergence_history`` used to record per step.
    """
    with torch.no_grad():
        return loss_fn(params_to_gm(pred_params), params_to_gm(target_params)).item()


# ---------------------------------------------------------------------------
# Weight constraints
# ---------------------------------------------------------------------------


def weight_sum_violation_hard(params: dict) -> float:
    """Matches ``sum_to_one_hard`` tracked as ``spec.fn(...).clamp(min=0).sum()``."""
    gm = params_to_gm(params)
    with torch.no_grad():
        return sum_to_one_hard().fn(gm, gm).clamp(min=0).sum().item()


def weight_sum_violation_soft(params: dict) -> float:
    """Matches ``sum_to_one_soft`` tracked as the raw penalty value."""
    gm = params_to_gm(params)
    with torch.no_grad():
        return sum_to_one_soft().fn(gm, gm).item()


def weight_positivity_violation_hard(params: dict) -> float:
    """Matches ``weights_positive_hard`` tracked as ``spec.fn(...).clamp(min=0).sum()``."""
    gm = params_to_gm(params)
    with torch.no_grad():
        return weights_positive_hard(k=params["n_components"]).fn(gm, gm).clamp(min=0).sum().item()


def weight_positivity_violation_soft(params: dict) -> float:
    """Matches ``weights_positive_soft`` tracked as the raw penalty value."""
    gm = params_to_gm(params)
    with torch.no_grad():
        return weights_positive_soft().fn(gm, gm).item()


# ---------------------------------------------------------------------------
# First moment (mean) constraints
# ---------------------------------------------------------------------------


def first_moment_violation_hard(pred_params: dict, target_params: dict) -> float:
    """Matches ``first_moment_match_hard`` tracked as ``spec.fn(...).clamp(min=0).sum()``."""
    pred_gm = params_to_gm(pred_params)
    target_gm = params_to_gm(target_params)
    with torch.no_grad():
        return first_moment_match_hard(dim=pred_params["dim"]).fn(pred_gm, target_gm).clamp(min=0).sum().item()


def first_moment_violation_soft(pred_params: dict, target_params: dict) -> float:
    """Matches ``first_moment_match_soft`` tracked as the raw penalty value."""
    pred_gm = params_to_gm(pred_params)
    target_gm = params_to_gm(target_params)
    with torch.no_grad():
        return first_moment_match_soft().fn(pred_gm, target_gm).item()


# ---------------------------------------------------------------------------
# Second moment (covariance) constraints
# ---------------------------------------------------------------------------


def second_moment_violation_hard(pred_params: dict, target_params: dict) -> float:
    """Matches ``second_moment_match_hard`` tracked as ``spec.fn(...).clamp(min=0).sum()``."""
    pred_gm = params_to_gm(pred_params)
    target_gm = params_to_gm(target_params)
    with torch.no_grad():
        return second_moment_match_hard(dim=pred_params["dim"]).fn(pred_gm, target_gm).clamp(min=0).sum().item()


def second_moment_violation_soft(pred_params: dict, target_params: dict) -> float:
    """Matches ``second_moment_match_soft`` tracked as the raw penalty value."""
    pred_gm = params_to_gm(pred_params)
    target_gm = params_to_gm(target_params)
    with torch.no_grad():
        return second_moment_match_soft().fn(pred_gm, target_gm).item()
