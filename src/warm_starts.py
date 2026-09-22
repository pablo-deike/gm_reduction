"""Warm-start *catalog*: reduced-GM initialisations derived from the target.

The counterpart of :mod:`src.generators`. A generator builds a mixture from
geometry -- a region, a spacing, a fill -- and knows nothing about what it will
be compared against. A warm start builds one from the *target*, by running a
classical reduction (``src/reduction/``) on it, so the optimiser begins where a
merge-based method would have stopped.

The two are declared the same way and resolve the same way:

===========================  =========================================
``generators.yaml``          ``warm_start.yaml``
``GeneratorSpec``            ``WarmStartSpec``
``.build(k, dim, seed)``     ``.build(target, k_reduced)``
===========================  =========================================

A warm start is a pure function of the target, so nothing is persisted: the
reduction is recomputed per run, which for the sizes here costs milliseconds.
That also means it is deterministic -- every initialisation would be identical,
which is why ``run_grid`` runs exactly one when a warm start is set and ignores
``n_inits`` (a random-start concept).

``runnalls`` merges unconditionally and each merge preserves the mixture's mean
and covariance, so its output matches the target's overall mean and raw second
moment exactly and is already feasible under the hard ``first_moment`` /
``second_moment`` constraints. ``gmrc`` refines afterwards and need not be.

Extension points: a new *method* is an entry in :data:`METHODS` (the vocabulary,
in Python); a new *preset* of an existing method is a key in the manifest.

Example
-------
>>> from src.generators import make_gm
>>> from src.warm_starts import make_warm_start
>>> target = make_gm("demo_circle", k=16, dim=2, seed=0)
>>> reduced = make_warm_start("runnalls", target=target, k_reduced=5)
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from gmtorch._gaussian_mixture import GaussianMixture

from src.reduction.cowa import cowa
from src.reduction.gmrc import gmrc
from src.reduction.greedy import runnalls_reduce
from src.reduction.params import mixture_params, to_mixture


def _runnalls(target: GaussianMixture, k_reduced: int) -> GaussianMixture:
    """Greedy KL-cost pairwise merges (Runnalls 2007), raw tensors in and out.

    ``runnalls_reduce`` works on ``(weights, means, covariances)`` because merge
    intermediates need not satisfy what the ``GaussianMixture`` constructor
    validates, so the mixture is rebuilt only at this boundary.
    """
    weights, means, covariances = mixture_params(target)
    return to_mixture(*runnalls_reduce(weights, means, covariances, k_reduced))


def _gmrc(target: GaussianMixture, k_reduced: int, **kwargs) -> GaussianMixture:
    """GMRC: Runnalls, k-means reassignment, then ISE refinement. Drops the J_S history."""
    return gmrc(target, k_reduced, **kwargs)[0]


def _cowa(target: GaussianMixture, k_reduced: int, **kwargs) -> GaussianMixture:
    """COWA: enhanced-West merges with optimal reweighting. Drops the J_S history."""
    return cowa(target, k_reduced, **kwargs)[0]


# The vocabulary: manifest `method` -> builder. Every entry takes the target and
# the reduced component count, and returns the mixture training starts from.
METHODS: dict[str, Callable[..., GaussianMixture]] = {
    "runnalls": _runnalls,
    "gmrc": _gmrc,
    "cowa": _cowa,
}


@dataclass
class WarmStartSpec:
    """One warm start, parsed from a manifest entry."""

    name: str
    method: str
    params: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(
                f"{self.name!r}: unknown method {self.method!r} "
                f"(have {sorted(METHODS)})"
            )

    def build(self, target: GaussianMixture, k_reduced: int) -> GaussianMixture:
        """Reduce ``target`` to ``k_reduced`` components with this spec's method."""
        return METHODS[self.method](target, k_reduced, **self.params)


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

MANIFEST_PATH = Path(__file__).parent.parent / "warm_start.yaml"


def load_warm_starts(path: Path = MANIFEST_PATH) -> dict[str, WarmStartSpec]:
    """Parse the YAML manifest into ``{name: WarmStartSpec}``.

    Every field other than ``method`` is passed through to the method as a keyword
    argument, so a preset is declared without touching Python.
    """
    raw = yaml.safe_load(path.read_text()) or {}
    return {
        name: WarmStartSpec(
            name=name,
            method=entry["method"],
            params={k: v for k, v in entry.items() if k != "method"},
        )
        for name, entry in raw.items()
    }


def make_warm_start(
    name: str,
    *,
    target: GaussianMixture,
    k_reduced: int,
    path: Path = MANIFEST_PATH,
) -> GaussianMixture:
    """Build the mixture declared by warm start ``name`` in the manifest."""
    warm_starts = load_warm_starts(path)
    spec = warm_starts.get(name)
    if spec is None:
        raise KeyError(f"unknown warm start {name!r} (have {sorted(warm_starts)})")
    return spec.build(target, k_reduced)
