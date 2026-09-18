"""Classical Gaussian-mixture reduction algorithms.

Implements GMRC and COWA from Crouse, Willett, Pattipati and Svensson, *A Look At
Gaussian Mixture Reduction Algorithms* (FUSION 2011), together with the primitives
they share: the moment-preserving merge, ISE/NISE evaluation, and the
simplex-constrained weight QP.

These are the *classical* counterparts to the constrained gradient-based reduction in
:mod:`src.training`, and exist so experiments have a reference point to compare
against. Both entry points take and return :class:`gmtorch.GaussianMixture`::

    from gmtorch import GaussianMixture
    from src.reduction import cowa, gmrc, nise

    target = GaussianMixture.random(n_components=8, dim=2, seed=0)
    reduced, history = gmrc(target, 3)
    quality = nise(target, reduced)
"""

from src.reduction.cowa import cowa
from src.reduction.gmrc import gmrc
from src.reduction.greedy import runnalls_reduce, west_step
from src.reduction.ise import ise, j_s, nise
from src.reduction.kmeans import kl_distance_matrix, kmeans_refine
from src.reduction.merge import merge_components, merge_pair
from src.reduction.refine import ise_gradients, refine_ise
from src.reduction.weights import (
    optimal_weights,
    optimal_weights_cs,
    reweight,
    solve_cs_weights_qp,
    solve_weights_qp,
)

__all__ = [
    "cowa",
    "gmrc",
    "ise",
    "ise_gradients",
    "j_s",
    "kl_distance_matrix",
    "kmeans_refine",
    "merge_components",
    "merge_pair",
    "nise",
    "optimal_weights",
    "optimal_weights_cs",
    "refine_ise",
    "reweight",
    "runnalls_reduce",
    "solve_cs_weights_qp",
    "solve_weights_qp",
    "west_step",
]
