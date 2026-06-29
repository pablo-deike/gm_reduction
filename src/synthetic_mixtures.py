"""Structured synthetic Gaussian-mixture generator (resemblance, v0).

Replaces plain ``GaussianMixture.random`` (Dirichlet + uniform + Wishart noise) with
*structured* mixtures whose statistical shape resembles the mixtures real systems
produce — filter posteriors, over-densified Gaussian-splat scenes, GMM point-cloud
maps. These are the **input ("original") mixtures** fed to the reduction code; the
reduction itself lives elsewhere in ``src/`` and is out of scope here.

Every generated mixture is valid by construction (SPD covariances, positive weights
summing to one) and carries its **true mixture moments** plus a snapshot of the knobs
that produced it. Four declared knobs control the structure:

* ``weight_imbalance`` (Dirichlet concentration ``alpha``) — a few dominant components
  and many small ones; smaller ``alpha`` = more imbalanced.
* ``separation`` — how far apart component means sit; larger = less overlap.
* ``anisotropy`` (condition number ``kappa``) and ``scale_range`` — elongated,
  multi-scale components rather than isotropic equal-size blobs.
* ``order`` (N) → ``target_order`` (L) — the realistic compression regime; N in the
  hundreds, L in the tens. ``L`` is consumed downstream at reduction time.

Adversarial / optimizer-stress configurations are deliberately excluded (later
addition).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.distributions import Dirichlet

from gmtorch import GaussianMixture
from src.training import extract_gm_params

_DTYPE = torch.float32


@dataclass
class SyntheticMixture:
    """A generated original mixture plus its true moments and provenance.

    Holds a real :class:`gmtorch.GaussianMixture` (validated SPD) so it is directly
    consumable by the reduction experiments, together with the true mixture mean and
    covariance computed by the generator (the reference the moment-preservation
    objective is scored against) and a ``metadata`` snapshot of the knobs.
    """

    gm: GaussianMixture
    true_mean: list = field(default_factory=list)
    true_cov: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_gm(cls, gm: GaussianMixture, metadata: dict) -> "SyntheticMixture":
        """Build a carrier from a GM, computing its true moments."""
        return cls(
            gm=gm,
            true_mean=gm.expectation().detach().tolist(),
            true_cov=gm.covariance().detach().tolist(),
            metadata=dict(metadata),
        )

    def to_dict(self) -> dict:
        """Return a plain-Python dict that pickles cleanly."""
        return {
            "params": extract_gm_params(self.gm),
            "true_mean": self.true_mean,
            "true_cov": self.true_cov,
            "metadata": self.metadata,
        }


def _random_spd_covariances(
    n: int, dim: int, anisotropy: float, scale_range: tuple[float, float]
) -> Tensor:
    """Sample ``n`` SPD covariances of shape ``(n, dim, dim)``.

    Each covariance is ``R diag(eigs) R^T`` with ``R`` a random orthogonal matrix
    (Q-factor of a random Gaussian), so it is positive-definite by construction.
    Eigenvalues span ``[scale, scale * anisotropy]`` (``anisotropy`` is the condition
    number ``kappa``), and the per-component ``scale`` is drawn log-uniformly from
    ``scale_range`` to give components a range of overall sizes (multi-scale).
    """
    if anisotropy < 1.0:
        msg = f"anisotropy (condition number) must be >= 1, got {anisotropy}"
        raise ValueError(msg)

    lo, hi = scale_range
    log_lo, log_hi = math.log(lo), math.log(hi)
    # base_eigs spans [1, kappa] across the dim axes; min/max ratio == anisotropy.
    base_eigs = torch.logspace(0.0, math.log10(anisotropy), steps=dim, dtype=_DTYPE)

    covs = torch.empty((n, dim, dim), dtype=_DTYPE)
    for i in range(n):
        q, _ = torch.linalg.qr(torch.randn(dim, dim, dtype=_DTYPE))
        log_scale = log_lo + (log_hi - log_lo) * torch.rand((), dtype=_DTYPE)
        eigs = torch.exp(log_scale) * base_eigs
        cov = q @ torch.diag(eigs) @ q.T
        covs[i] = 0.5 * (cov + cov.T)  # symmetrize to pass the strict SPD check
    return covs


def sample_synthetic_mixture(
    order: int,
    dim: int,
    weight_imbalance: float,
    separation: float,
    anisotropy: float,
    scale_range: tuple[float, float] = (0.05, 1.0),
    target_order: int | None = None,
    seed: int = 0,
) -> SyntheticMixture:
    """Sample one structured original mixture of the given ``order`` (N).

    Parameters mirror the four structural knobs. ``target_order`` (L) is recorded in
    the metadata for downstream reduction but does not affect generation.
    """
    torch.manual_seed(seed)

    weights = Dirichlet(weight_imbalance * torch.ones(order, dtype=_DTYPE)).sample()
    means = separation * torch.randn(order, dim, dtype=_DTYPE)
    covariances = _random_spd_covariances(order, dim, anisotropy, scale_range)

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
        "target_order": target_order,
        "dim": dim,
        "weight_imbalance": weight_imbalance,
        "separation": separation,
        "anisotropy": anisotropy,
        "scale_range": list(scale_range),
        "seed": seed,
    }
    return SyntheticMixture.from_gm(gm, metadata)


def generate_dataset(config: dict) -> tuple[list[SyntheticMixture], dict]:
    """Generate a dataset of mixtures over the grid declared in ``config``.

    Sweeps ``itertools.product`` over the per-mixture grid lists (``order``, ``dim``,
    ``weight_imbalance``, ``separation``, ``anisotropy``, ``seeds``). ``scale_range``
    is a global pair and ``target_orders`` (L) are carried in the returned manifest
    for downstream reporting of the N->L ratio. Returns the list of mixtures plus a
    ``manifest`` echoing the config for traceability.
    """
    scale_range = tuple(config.get("scale_range", (0.05, 1.0)))

    grid = itertools.product(
        config["order"],
        config["dim"],
        config["weight_imbalance"],
        config["separation"],
        config["anisotropy"],
        config["seeds"],
    )

    mixtures: list[SyntheticMixture] = []
    for order, dim, imbalance, separation, anisotropy, seed in grid:
        mixtures.append(
            sample_synthetic_mixture(
                order=order,
                dim=dim,
                weight_imbalance=imbalance,
                separation=separation,
                anisotropy=anisotropy,
                scale_range=scale_range,
                seed=seed,
            )
        )

    manifest = dict(config)
    manifest["n_mixtures"] = len(mixtures)
    return mixtures, manifest
