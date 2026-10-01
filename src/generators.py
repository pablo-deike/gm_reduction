"""Generator catalog: ``generators.yaml`` entries -> ``GaussianMixture`` objects.

The "what data exists" layer, counterpart of ``experiments.py``. A generator is
agnostic about the role of its mixture: the same entry can serve as a target or
as a reduced-GM initialisation.

Build recipe
------------
``make_gm(name, k=.., dim=.., seed=..)`` draws, for each component ``i``:

1. mean ``\\mu_i = r_i u_i + \\epsilon_i``, ``\\|u_i\\|_2 = 1``,
   ``\\epsilon_i \\sim N(0, jitter^2 I)`` (placement below);
2. covariance ``\\Sigma_i = \\mathrm{diag}(\\sigma_{i1}^2, \\ldots, \\sigma_{iD}^2)``,
   each ``\\sigma_{ij} \\sim U(std\\_range)`` independently: an axis-aligned
   ellipsoid, not a sphere, independent of the region and of ``D``;
3. weight ``w_i \\sim U(weight\\_range)``, normalised so ``\\sum_i w_i = 1``.

``grid`` replaces all three with a deterministic build (see ``_grid_gm``).

Placement of the means
----------------------
``r_i u_i`` factors into three independent knobs:

* ``spacing`` -> direction ``u_i``. ``random``: uniform on the unit sphere.
  ``even``: equal angles, defined on 1 or 2 active axes only; above that it
  falls back to ``random``.
* ``region`` -> ``r^*(u)``, the distance from the origin to the boundary along
  ``u``, in closed form (facets ``a_i^T x \\le b_i``)::

      ball:      r^*(u) = R / \\|u\\|_p
      polytope:  r^*(u) = \\min_{i:\\, a_i^T u > 0} b_i / (a_i^T u)

  ``p = 2`` gives the interval, circle or ``d``-ball; ``p = \\infty`` the
  hypercube; ``p = 1`` the cross-polytope.
* ``fill`` -> radius ``r_i``:

  - ``boundary``: ``r_i = r^*(u_i)``, means exactly on the frontier;
  - ``interior``: ``r_i = r^*(u_i)\\, t_i^{1/d}``, ``t_i \\sim U[0, 1)``, means
    strictly inside, ``r_i < r^*(u_i)``, never on the frontier;
  - ``surface``: means on the frontier, uniform by area (see ``_surface``).
    Sphere (``p = 2``) and hypercube (``p = \\infty``) only; ignores
    ``spacing``. ``boundary`` with ``random`` spacing is the same on the
    sphere, but on the cube it crowds the means towards the face centres.

``axes`` picks the ``d`` active axes (default all, ``d = D``); the rest stay at
0, so a circle can be a ring in ``R^3``.

Interior fill is uniform by volume
----------------------------------
Equal volumes are equally likely to receive a mean. A ball of radius ``\\rho``
has volume ``\\propto \\rho^d``, so the fraction of means within ``\\rho`` must
be ``(\\rho / R)^d``; ``r = R\\, t^{1/d}`` gives exactly that. ``r \\sim U(0, R)``
would over-populate the centre.

In high ``d`` nearly all the volume, hence nearly all the means, sits near the
frontier: half lie beyond ``R\\, 2^{-1/d}`` (for ``R = 4``: 2.83 at ``d = 2``,
3.73 at ``d = 10``). Exact for a ball; in a polytope mildly biased towards the
centre (exactness would need directions with density ``\\propto r^*(u)^d``).

Caveats
-------
* ``jitter`` is added after placement, so means near the frontier can land
  outside the region; ``jitter: 0`` keeps interior means strictly inside.
* The region bounds the means only; each component's density extends past the
  frontier by about its std.
* ``std_range`` does not scale with ``D``: as ``D`` grows the means spread
  apart and the components overlap less.

Extension points: a new *shape* is a new ``r^*`` branch in ``Region.support``; a
new *limit* is a new field on ``GeneratorSpec`` (and a line in the manifest
header). A placement that does not factor into ``spacing`` / ``region`` /
``fill`` at all is a third kind: its own builder plus one ``GeneratorSpec``
field that short-circuits ``build``. ``grid`` is the only one, and folding it
back into the polar form is left for a future refactor.

Example
-------
>>> from src.generators import make_gm
>>> target = make_gm("demo_line", k=5, dim=1, seed=0)
>>> sphere = make_gm("demo_sphere", k=8, dim=4, seed=0)   # on a 4-ball's surface
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial import ConvexHull

from gmtorch._gaussian_mixture import GaussianMixture

# Anything ``np.random.default_rng`` accepts. A sequence is the convenient form for
# a composite key such as ``[seed, dim, init]``: it gives an independent stream per
# combination without hand-rolled seed arithmetic.
Seed = int | Sequence[int] | None

REGION_TYPES = ("ball", "polytope")
FILLS = ("boundary", "interior", "surface")
SPACINGS = ("even", "random")

# Above this many active axes "evenly spaced directions" has no elementary
# definition, so `spacing: even` falls back to random directions.
_MAX_EVEN_AXES = 2


# ---------------------------------------------------------------------------
# Regions: the radial function r^*(u)
# ---------------------------------------------------------------------------


@dataclass
class Region:
    """A region of ``R^d`` centred on the origin, described by its ``r^*(u)``.

    ``type: ball`` is the ``p``-norm ball ``\\{x : \\|x\\|_p \\le R\\}`` of radius
    ``R = radius``, defined in any dimension (``p: 2`` sphere, ``p: .inf`` cube,
    ``p: 1`` cross-polytope). ``type: polytope`` is the convex hull of
    ``vertices``, or of the ``regular: {n_vertices: n}`` polygon of circumradius
    ``radius`` (2-D only); it must contain the origin.
    """

    type: str = "ball"
    radius: float = 4.0
    p: float = 2.0
    vertices: list[list[float]] | None = None
    regular: dict | None = None

    def __post_init__(self) -> None:
        if self.type not in REGION_TYPES:
            raise ValueError(
                f"unknown region type {self.type!r} (have {list(REGION_TYPES)})"
            )
        if self.radius <= 0:
            raise ValueError(f"region radius must be positive, got {self.radius}")
        if self.p <= 0:
            raise ValueError(f"region p must be positive, got {self.p}")
        if self.type != "polytope":
            return
        # scipy returns the facets as [n_i, c_i] with n_i^T x + c_i <= 0 inside,
        # i.e. a_i = n_i and b_i = -c_i in the a_i^T x <= b_i convention above.
        hull = ConvexHull(self._vertex_array())
        self._facet_normals = hull.equations[:, :-1]
        self._facet_offsets = -hull.equations[:, -1]
        if np.any(self._facet_offsets <= 0):
            raise ValueError("polytope must contain the origin")

    def _vertex_array(self) -> np.ndarray:
        """Vertices as an ``(n_vertices, d)`` array.

        A regular ``n``-gon of circumradius ``R`` has vertices
        ``v_j = R (\\cos \\theta_j, \\sin \\theta_j)``, ``\\theta_j = 2\\pi j / n``.
        """
        if self.regular is not None:
            n = int(self.regular["n_vertices"])
            angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
            return self.radius * np.stack([np.cos(angles), np.sin(angles)], axis=1)
        if self.vertices is None:
            raise ValueError("polytope needs either `vertices` or `regular`")
        return np.asarray(self.vertices, dtype=float)

    @property
    def n_axes(self) -> int | None:
        """Axis count the region is fixed to, or ``None`` if it fits any."""
        return None if self.type == "ball" else self._facet_normals.shape[1]

    def support(self, directions: np.ndarray) -> np.ndarray:
        """``r^*(u)`` for each unit row ``u`` of ``directions``.

        ``ball``: ``\\|r u\\|_p \\le R`` gives ``r^*(u) = R / \\|u\\|_p``.
        ``polytope``: the ray ``r u`` leaves facet ``i`` at
        ``r = b_i / (a_i^T u)``, so ``r^*(u) = \\min_i b_i / (a_i^T u)`` over the
        facets the ray actually points at (``a_i^T u > 0``).
        """
        if self.type == "ball":
            return self.radius / np.linalg.norm(directions, ord=self.p, axis=1)
        projections = directions @ self._facet_normals.T
        with np.errstate(divide="ignore", invalid="ignore"):
            radii = np.where(projections > 0, self._facet_offsets / projections, np.inf)
        return radii.min(axis=1)


# ---------------------------------------------------------------------------
# Placement: directions from `spacing`, radii from the region and `fill`
# ---------------------------------------------------------------------------


def _directions(k: int, d: int, spacing: str, rng: np.random.Generator) -> np.ndarray:
    """``k`` unit directions in ``R^d``, as a ``(k, d)`` array.

    ``even`` means equally spaced angles, which has an elementary meaning only
    on one axis (the two signs) and on two (``u_j = (\\cos \\theta_j, \\sin
    \\theta_j)`` with ``\\theta_j = 2\\pi j / k``); above that it falls back to
    ``random``.

    ``random`` draws ``g \\sim N(0, I_d)`` and normalises, ``u = g / \\|g\\|_2``,
    which is uniform on the unit sphere in any dimension because the standard
    normal is rotationally invariant.
    """
    if spacing == "even" and d == 1:
        return np.where(np.arange(k)[:, None] % 2 == 0, 1.0, -1.0)
    if spacing == "even" and d == _MAX_EVEN_AXES:
        angles = np.linspace(0, 2 * np.pi, k, endpoint=False)
        return np.stack([np.cos(angles), np.sin(angles)], axis=1)
    gaussians = rng.normal(size=(k, d))
    return gaussians / np.linalg.norm(gaussians, axis=1, keepdims=True)


def _place(
    k: int, d: int, region: Region, fill: str, spacing: str, rng: np.random.Generator
) -> np.ndarray:
    """``k`` mean positions ``x_i = r_i u_i`` in the region's ``d`` active axes.

    ``fill: boundary`` takes ``r_i = r^*(u_i)``; ``fill: interior`` takes
    ``r_i = r^*(u_i) t_i^{1/d}`` with ``t_i \\sim U[0, 1)``, uniform by volume
    (see the module docstring).

    ``even`` spacing on a single axis is the exception: the ``k`` means are
    spread evenly across the diameter, ``x_i = s_i r^*(\\mathrm{sign}\\, s_i)``
    with ``s_i`` evenly spaced in ``[-1, 1]`` — the classic 1-D row of peaks.
    """
    if fill == "surface":
        return _surface(k, d, region, rng)
    if fill == "interior" and spacing == "even" and d == 1:
        fractions = np.linspace(-1.0, 1.0, k)
        signs = np.where(fractions < 0, -1.0, 1.0)[:, None]
        return signs * (region.support(signs) * np.abs(fractions))[:, None]
    u = _directions(k, d, spacing, rng)
    r = region.support(u)
    if fill == "interior":
        r = r * rng.uniform(size=k) ** (1.0 / d)
    return u * r[:, None]


def _surface(k: int, d: int, region: Region, rng: np.random.Generator) -> np.ndarray:
    """``k`` points uniform by area on the sphere or hypercube of radius ``R``.

    Sphere: ``x = R u`` with ``u`` uniform on the unit sphere (``_directions``).
    Hypercube: its ``2d`` faces ``x_j = \\pm R`` have equal area, so pick a face
    uniformly (an axis ``j`` and a sign), set ``x_j = \\pm R`` and draw every
    other coordinate from ``U(-R, R)``.
    """
    radius = region.radius
    if region.p == 2:
        return radius * _directions(k, d, "random", rng)
    points = rng.uniform(-radius, radius, size=(k, d))
    face_axes = rng.integers(d, size=k)
    points[np.arange(k), face_axes] = rng.choice([-radius, radius], size=k)
    return points


# ---------------------------------------------------------------------------
# Grid placement: the uniform-on-a-box approximation
# ---------------------------------------------------------------------------


def _grid_gm(k: int, dim: int, side: float) -> GaussianMixture:
    """Moment-matched Gaussian approximation of the uniform on a box.

    The box ``[-L/2, L/2]^{dim}`` of side ``L = side`` is cut into ``k = m^{dim}``
    subcells of side ``\\Delta = L / m``. Component ``i`` is the moment-matched
    Gaussian of the uniform restricted to subcell ``i``: ``\\mu_i`` is that
    subcell's centre and, its coordinates being independent uniforms on an
    interval of length ``\\Delta``, ``\\Sigma_i = (\\Delta^2 / 12) I``. Weights
    are uniform, ``w_i = 1 / k``.

    The law of total covariance makes the family self-consistent across
    resolutions: merging the cells of a fine grid quadrant by quadrant
    reproduces the coarser grid on the *same* box exactly, so one entry serves
    both as a target and as the moment-matched initialisation of its own
    reduction.

    Deliberately independent of the ``x = r u`` placement above: ``region``,
    ``fill``, ``spacing`` and the ``jitter`` / ``std_range`` / ``weight_range``
    limits play no part, and the build is deterministic, so ``seed`` is unused.
    ``k`` must be a perfect ``dim``-th power.
    """
    m = round(k ** (1.0 / dim))
    if m**dim != k:
        raise ValueError(f"grid needs k = m^dim, got k={k}, dim={dim}")
    delta = side / m
    offsets = delta * (np.arange(m) - (m - 1) / 2.0)
    means = np.stack(np.meshgrid(*([offsets] * dim), indexing="ij"), axis=-1)
    covariances = np.repeat((delta**2 / 12.0 * np.eye(dim))[None], k, axis=0)
    return GaussianMixture(
        n_components=k,
        dim=dim,
        weights=torch.tensor(np.full(k, 1.0 / k), dtype=torch.float32),
        means=torch.tensor(means.reshape(k, dim), dtype=torch.float32),
        covariances=torch.tensor(covariances, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Generator specification
# ---------------------------------------------------------------------------


@dataclass
class GeneratorSpec:
    """One generator, parsed from a manifest entry.

    ``region``/``fill``/``spacing`` place the means; ``axes`` selects which axes
    of the ``dim``-dimensional space the region lives in (the rest stay at 0, so
    a circle can be a ring inside ``R^3``); the remaining fields are the limits
    the rest of the mixture is drawn within.
    """

    name: str
    region: Region = field(default_factory=Region)
    fill: str = "boundary"
    spacing: str = "even"
    axes: list[int] | None = None  # active axes, default: all of them
    jitter: float = 0.2  # std of the gaussian noise added to the means
    std_range: tuple[float, float] = (0.35, 0.7)  # per-axis component std
    weight_range: tuple[float, float] = (0.4, 1.0)  # weights, renormalised after
    grid: dict | None = None  # {side: L}: self-contained build, see `_grid_gm`
    # Default component count, read by a search that sets none of its own: the target
    # generator's for `k_target`, the init generator's for `k_reduced`. `build` still
    # takes `k` explicitly and ignores this.
    k: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.region, dict):
            self.region = Region(**self.region)
        if self.fill not in FILLS:
            raise ValueError(
                f"{self.name!r}: fill must be one of {list(FILLS)}, got {self.fill!r}"
            )
        if self.fill == "surface" and not (
            self.region.type == "ball" and self.region.p in (2, np.inf)
        ):
            raise ValueError(
                f"{self.name!r}: fill 'surface' needs a ball with p = 2 or p = .inf"
            )
        if self.spacing not in SPACINGS:
            raise ValueError(
                f"{self.name!r}: spacing must be one of {list(SPACINGS)}, "
                f"got {self.spacing!r}"
            )
        # YAML gives lists; the dataclass advertises tuples.
        self.std_range = tuple(self.std_range)
        self.weight_range = tuple(self.weight_range)
        for field_name in ("std_range", "weight_range"):
            lo, hi = getattr(self, field_name)
            if lo > hi or lo <= 0:
                raise ValueError(
                    f"{self.name!r}: {field_name} must be a positive (lo, hi), "
                    f"got {(lo, hi)}"
                )

    def build(self, *, k: int, dim: int, seed: Seed = 0) -> GaussianMixture:
        """Draw a ``k``-component, ``dim``-dimensional mixture from this spec.

        Means come from the region placement plus ``N(0, jitter^2)`` noise;
        covariances are diagonal, ``\\Sigma_i = \\mathrm{diag}(\\sigma_{i1}^2,
        \\ldots, \\sigma_{id}^2)`` with each ``\\sigma_{ij} \\sim
        U(std\\_range)``; weights are drawn from ``U(weight\\_range)`` and
        normalised so ``\\sum_i w_i = 1``.

        ``grid`` short-circuits all of that: it builds the box grid directly and
        ignores every other field, ``seed`` included.
        """
        if self.grid is not None:
            return _grid_gm(k=k, dim=dim, **self.grid)
        axes = list(range(dim)) if self.axes is None else list(self.axes)
        if any(not 0 <= a < dim for a in axes):
            raise ValueError(f"{self.name!r}: axes {axes} out of range for dim {dim}")
        n_axes = self.region.n_axes
        if n_axes is not None and n_axes != len(axes):
            raise ValueError(
                f"{self.name!r}: region is {n_axes}-dimensional but "
                f"{len(axes)} axes are active"
            )
        rng = np.random.default_rng(seed)
        means = np.zeros((k, dim))
        means[:, axes] = _place(k, len(axes), self.region, self.fill, self.spacing, rng)
        means = means + rng.normal(0, self.jitter, means.shape)
        stds = rng.uniform(*self.std_range, size=(k, dim))
        covariances = np.stack([np.diag(s**2) for s in stds])
        weights = rng.uniform(*self.weight_range, size=k)
        weights /= weights.sum()
        return GaussianMixture(
            n_components=k,
            dim=dim,
            weights=torch.tensor(weights, dtype=torch.float32),
            means=torch.tensor(means, dtype=torch.float32),
            covariances=torch.tensor(covariances, dtype=torch.float32),
        )


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

MANIFEST_PATH = Path(__file__).parent.parent / "generators.yaml"


def load_generators(path: Path = MANIFEST_PATH) -> dict[str, GeneratorSpec]:
    """Parse the YAML manifest into ``{name: GeneratorSpec}``."""
    raw = yaml.safe_load(path.read_text()) or {}
    return {name: GeneratorSpec(name=name, **entry) for name, entry in raw.items()}


def make_gm(
    name: str,
    *,
    k: int,
    dim: int,
    seed: Seed = 0,
    path: Path = MANIFEST_PATH,
) -> GaussianMixture:
    """Build the mixture declared by generator ``name`` in the manifest."""
    generators = load_generators(path)
    spec = generators.get(name)
    if spec is None:
        raise KeyError(f"unknown generator {name!r} (have {sorted(generators)})")
    return spec.build(k=k, dim=dim, seed=seed)
