"""Structured mixture sampler — directly synthesize a mixture with tunable structure.

This is the *controllable* generator (no dynamics). It exposes one knob per property
that stresses a reducer, so ablations can vary one thing at a time:

* ``separation``       — inter-mean distance in units of component std (overlap).
* ``anisotropy``       — covariance condition number (1 = spherical).
* ``weight_imbalance`` — Dirichlet concentration (high → uniform, low → few dominant).
* ``order``            — number of components.
"""

import math
from itertools import product

import torch

from gmtorch._gaussian_mixture import GaussianMixture

from src.synthetic_data.sample import SyntheticMixture

# Characteristic variance of a single component; all knobs are expressed relative to it.
# NOTE: This parameter is not exposed to the user, but it could be if we wanted to sweep over it. It may not be needed if we generate the covariances in a deterministic way (e.g. log-spaced eigenvalues) instead of randomly.
BASE_VAR = 1.0

# NOTE: We may wwant to consider how we are generating the covariances. RIght now this is mostly a random process where we generate a random rotation and then apply it to a diagonal matrix with log-spaced eigenvalues.
def _random_covariances(order: int, dim: int, anisotropy: float) -> torch.Tensor:
    """Stack ``order`` covariances each with eigenvalue condition number ``anisotropy``.

    Each covariance is ``Q diag(λ) Qᵀ`` for a random rotation ``Q``, with eigenvalues
    log-spaced over ``[BASE_VAR, BASE_VAR·anisotropy]`` (so the condition number is
    exactly ``anisotropy``). For ``dim == 1`` anisotropy is meaningless and the
    covariance is just ``[[BASE_VAR]]``.
    """
    if anisotropy < 1.0:
        msg = "anisotropy must be >= 1 (it is a condition number)"
        raise ValueError(msg)
    covs = []
    for _ in range(order):
        if dim == 1:
            covs.append(torch.tensor([[BASE_VAR]]))
            continue
        eigs = torch.logspace(0.0, math.log10(anisotropy), dim) * BASE_VAR
        a = torch.randn(dim, dim)
        q, _ = torch.linalg.qr(a)
        cov = q @ torch.diag(eigs) @ q.transpose(-1, -2)
        covs.append(0.5 * (cov + cov.transpose(-1, -2)))  # re-symmetrize
    return torch.stack(covs)


def sample_structured_mixture(
    order: int,
    dim: int,
    separation: float = 3.0,
    anisotropy: float = 1.0,
    weight_imbalance: float = 1.0,
    seed: int = 0,
) -> SyntheticMixture:
    """Synthesize one structured mixture and stamp it with its true moments.

    Returns a :class:`SyntheticMixture` carrying the GM, ``true_mean`` / ``true_cov``
    (from the GM's own ``expectation`` / ``covariance``), and the knobs in ``metadata``.
    """
    fork_devices: list = []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(seed)
        base_std = math.sqrt(BASE_VAR)
        means = separation * base_std * torch.randn(order, dim)
        covariances = _random_covariances(order, dim, anisotropy)
        concentration = weight_imbalance * torch.ones(order)
        weights = torch.distributions.Dirichlet(concentration).sample()
        weights = weights / weights.sum()

    gm = GaussianMixture(
        n_components=order,
        dim=dim,
        weights=weights,
        means=means,
        covariances=covariances,
    )
    metadata = {
        "kind": "structured",
        "order": order,
        "dim": dim,
        "separation": separation,
        "anisotropy": anisotropy,
        "weight_imbalance": weight_imbalance,
        "seed": seed,
    }
    return SyntheticMixture.from_gm(gm, metadata)


def generate_structured_grid(entry: dict) -> list[SyntheticMixture]:
    """Sweep the cartesian product of the grids in a manifest ``structured`` entry."""
    samples: list[SyntheticMixture] = []
    for dim, order, separation, anisotropy, imbalance, seed in product(
        entry["dim"],
        entry["order"],
        entry["separation"],
        entry["anisotropy"],
        entry["weight_imbalance"],
        entry["seeds"],
    ):
        samples.append(
            sample_structured_mixture(
                order=order,
                dim=dim,
                separation=separation,
                anisotropy=anisotropy,
                weight_imbalance=imbalance,
                seed=seed,
            )
        )
    return samples
