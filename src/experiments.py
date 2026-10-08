"""Experiment *catalog*: translate the YAML manifest into runnable objects.

This is the "what experiments exist" layer. It owns the mapping between the
declarative ``experiments.yaml`` and the concrete callables/config the training
pipeline consumes, and nothing else:

* the ``LOSS_FNS`` and ``SOLVERS`` registries (manifest strings -> functions),
* the constraint *vocabulary* (``_HARD_BUILDERS`` / ``_SOFT_BUILDERS``) — kept in
  Python because the hard builders are dimension/component dependent
  (e.g. ``first_moment_match_hard(dim)``), which is exactly why the per-experiment
  knobs live in YAML while the builders live here,
* the ``ExperimentSpec`` dataclass, ``load_experiments()`` (YAML -> specs), and
  ``make_config_factory()`` (spec -> ``make_config(dim) -> TrainingConfig``).

Distinct from its two neighbours:

* ``utils.py`` is the *engine* (``run_grid``, averaging, plotting) — it
  is experiment-agnostic and never reads the manifest.
* ``run.py`` is the *CLI* that wires the two together: it asks this module to build
  a config, then hands it to ``utils.run_grid`` and saves the result as Parquet.

To add an experiment, edit ``experiments.yaml``. To add a new constraint *type* or
loss/solver, extend the registries here.

Schema of one manifest entry::

    my_experiment:
      title: "..."                  # figure suptitle (LaTeX allowed)
      subdir: k5_to_k2_lagrangian   # key into dirs.json["experiments"]
      stem: reduction_my_experiment # output file stem
      n_steps: 100
      loss_fns: [l2, cs, nise]      # keys into LOSS_FNS
      solver: adam                  # adam | lbfgs
      augmented: false              # use_augmented_lagrangian
      lr_primal: 0.001              # optional, default 1e-3
      lr_dual: 0.01                 # optional, default 1e-2 (hard constraints only)
      max_iter: 10                  # optional, default 10 (LBFGS solvers only)
      history_size: 10              # optional, default 10 (LBFGS solvers only)
      slsqp_max_iter: 2000          # optional, default 1000 (src.run_slsqp only; --max-iter overrides)
      slsqp_record_path: true       # optional, default false (src.run_slsqp only): also write
                                    #   every iterate of each reported start, <experiment>.path.parquet
      slsqp_record_init: 0          # optional (src.run_slsqp only): record start 0 instead,
                                    #   so every loss's path leaves the same mixture
      penalty_coefficient: 1.0      # optional, default 1.0 (initial rho)
      penalty_growth_factor: 1.05   # optional, default 1.0 = no rho schedule
      penalty_violation_tolerance: 1.0e-4  # optional, default 1e-4
      dims: [1, 2, 3]               # optional, default [1, 2, 3]
      k_target: 100                 # optional, default 5 (a --k-target flag overrides)
      k_reduced: 10                 # optional, default 2 (a --k-reduced flag overrides)
      stagnation_window: 3          # optional, default 3; early-stop window (src.run --stagnation-window overrides)
      target_gen: demo_circle       # optional, a generators.yaml name; default: GaussianMixture.random
      init_gen: init_spread         # optional, likewise, for the reduced-GM initialisations
      warm_start: runnalls          # optional, a warm_start.yaml name; replaces the init with a
                                    #   reduction of the target and forces one initialisation
      trainable: [weights]          # optional, default: all of weights/means/covariances
      constraints:
        sum_one:      {type: sum_to_one,       kind: hard}
        positive:     {type: weights_positive, kind: hard}
        first_moment: {type: first_moment,     kind: soft, lambda: 1.0}
        # a hard sum_to_one / first_moment / second_moment takes an extra
        # `equality: true`: one equality h(x) = 0 instead of the pair h <= 0, -h <= 0
        # (second_moment then on the entries i <= j only)

The dict key of each constraint ("sum_one", "first_moment", ...) becomes the
constraint name recorded in ``TrainingHistory`` and shown in the violation plots,
so it is preserved verbatim from the manifest.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from gmtorch.divergences import cs_divergence, jr2_divergence, l2_divergence
from gmtorch.optimizer import (
    HardConstraintSpec,
    SoftConstraintSpec,
    first_moment_match_hard,
    first_moment_match_hard_equality,
    first_moment_match_soft,
    second_moment_match_hard,
    second_moment_match_hard_equality,
    second_moment_match_soft,
    sum_to_one_equality_hard,
    sum_to_one_hard,
    sum_to_one_soft,
    weights_positive_hard,
    weights_positive_soft,
)

from src.generators import GeneratorSpec, load_generators
from src.reduction.ise import nise_divergence
from src.warm_starts import WarmStartSpec, load_warm_starts
from src.training import (
    TRAINABLE_PARAMS,
    TrainingConfig,
    TrainingHistory,
    run_training,
    run_training_softmax_without_roll,
    run_training_unrolled,
    run_training_without_roll,
)

# Default dimensions swept by every experiment (constant across all original scripts).
DEFAULT_DIMS: list[int] = [1, 2, 3]

# Default component counts. These are run-level parameters -- ``src.run`` is still
# their sole source at run time -- but they live here rather than in ``src.run`` so
# that ``src.search_core`` can default a ``SearchSpec`` without importing the CLI,
# which would close the loop ``search_core -> run -> results_io``.
DEFAULT_K_TARGET = 5
DEFAULT_K_REDUCED = 2

# ---------------------------------------------------------------------------
# Registries: short manifest keys -> concrete callables
# ---------------------------------------------------------------------------

LOSS_FNS: dict[str, Callable] = {
    "l2": l2_divergence,
    # Not trained on: the order-2 Jensen-Renyi divergence can be negative for two valid
    # densities (a narrower q scores below q = p), so its minimum is not the target.
    # Kept so results that recorded it still load; no manifest names it.
    "jr2": jr2_divergence,
    "cs": cs_divergence,
    # The ISE over the mixtures' joint energy: dimensionless, so it does not shrink
    # with ``dim`` the way the raw ``l2`` does.
    "nise": nise_divergence,
}

# The Parquet ``loss_fn`` column stores ``loss_fn.__name__`` ("l2_divergence"),
# while every manifest is keyed by the short name ("l2"). This is the way back.
SHORT_LOSS: dict[str, str] = {fn.__name__: name for name, fn in LOSS_FNS.items()}

SOLVERS: dict[str, Callable[..., TrainingHistory]] = {
    "adam": run_training,
    "adam_unrolled": run_training_unrolled,
    "lbfgs": run_training_without_roll,
    "lbfgs_softmax": run_training_softmax_without_roll,
}

# The data-generation catalog (generators.yaml), so a manifest entry can name a
# target/initialisation shape instead of the default random draw.
GENERATORS: dict[str, GeneratorSpec] = load_generators()

# The warm-start catalog (warm_start.yaml), so a manifest entry can start the
# reduced GM at a classical reduction of the target instead of a fresh draw.
WARM_STARTS: dict[str, WarmStartSpec] = load_warm_starts()

# Hard constraint builders keyed by constraint `type`. They receive the current
# `dim`, the reduced component count `k_reduced`, and the `equality` flag.
_HARD_BUILDERS: dict[str, Callable[[int, int, bool], HardConstraintSpec]] = {
    "sum_to_one": lambda dim, k_reduced, equality: (
        sum_to_one_equality_hard() if equality else sum_to_one_hard()
    ),
    "weights_positive": lambda dim, k_reduced, equality: weights_positive_hard(
        k_reduced
    ),
    "first_moment": lambda dim, k_reduced, equality: (
        first_moment_match_hard_equality(dim)
        if equality
        else first_moment_match_hard(dim)
    ),
    "second_moment": lambda dim, k_reduced, equality: (
        second_moment_match_hard_equality(dim)
        if equality
        else second_moment_match_hard(dim)
    ),
}

# Soft constraint builders keyed by constraint `type`. They receive the penalty
# weight (`lambda` in the manifest, default 1.0).
_SOFT_BUILDERS: dict[str, Callable[[float], SoftConstraintSpec]] = {
    "sum_to_one": sum_to_one_soft,
    "weights_positive": weights_positive_soft,
    "first_moment": first_moment_match_soft,
    "second_moment": second_moment_match_soft,
}


# ---------------------------------------------------------------------------
# Experiment specification
# ---------------------------------------------------------------------------

# The hyperparameters that are a plain ``ExperimentSpec`` field of the same name,
# and therefore both what a search may vary (``src.search_core.SPEC_AXES``) and
# what a result row records. ``lambda`` is not here: it lives inside the
# constraints and fans out to one ``lambda_<name>`` per soft constraint.
SPEC_AXES = (
    "lr_primal",
    "target_gen",
    "init_gen",
    "lr_dual",
    "max_iter",
    "history_size",
    "penalty_coefficient",
    "penalty_growth_factor",
    "penalty_violation_tolerance",
)


@dataclass
class ExperimentSpec:
    """One experiment, parsed from a manifest entry."""

    name: str
    title: str  # descriptive part only; the "$K=a \\to K=b$:" prefix is composed at run time
    subdir: str  # key into dirs.json["experiments"] (the method, e.g. "lagrangian")
    stem: str
    n_steps: int
    loss_fns: list[str]
    constraints: dict[str, dict]
    solver: str = "adam"
    augmented: bool = False
    lr_primal: float = 1e-3
    lr_dual: float = 1e-2
    max_iter: int = 10
    history_size: int = 10
    penalty_coefficient: float = 1.0
    penalty_growth_factor: float = 1.0
    penalty_violation_tolerance: float = 1e-4
    stagnation_window: int = 3
    dims: list[int] = field(default_factory=lambda: list(DEFAULT_DIMS))
    # Data generation: names in generators.yaml. ``None`` keeps the historical
    # ``GaussianMixture.random`` draw, which is why existing entries need no edit.
    target_gen: str | None = None
    init_gen: str | None = None
    # Name in warm_start.yaml. ``None`` keeps the ``init_gen`` draw as the starting
    # point; set, it reduces the *target* with that method and trains from the
    # result instead. ``init_gen`` still names the cold draw, which is recorded at
    # step 0 but never trained, so a run carries both starting points.
    warm_start: str | None = None
    # Which reduced-GM parameters are optimised. ``None`` means all three, the
    # historical behaviour; ``[weights]`` freezes the means and covariances, which
    # is the convex weights-only problem.
    trainable: list[str] | None = None
    # Component counts of the target and the reduced GM. A driver's `--k-target` /
    # `--k-reduced` overrides them; a search resolves its own (`src.search_core`).
    k_target: int = DEFAULT_K_TARGET
    k_reduced: int = DEFAULT_K_REDUCED
    # SLSQP iteration cap for `src.run_slsqp`; ``None`` means its default. Not
    # ``max_iter``, which is LBFGS's inner loop and a search axis.
    slsqp_max_iter: int | None = None
    # Whether `src.run_slsqp` also writes every iterate of each cell's reported start,
    # for figures of how the reduced mixture moves (`toy_reduction.ipynb`).
    slsqp_record_path: bool = False
    # The start whose iterates that path records; ``None`` means each cell's reported
    # start. Fixing it makes every loss's figure start from the same mixture.
    slsqp_record_init: int | None = None

    def __post_init__(self) -> None:
        if self.solver not in SOLVERS:
            raise ValueError(
                f"{self.name!r}: unknown solver {self.solver!r} (have {sorted(SOLVERS)})"
            )
        for loss_name in self.loss_fns:
            if loss_name not in LOSS_FNS:
                raise ValueError(
                    f"{self.name!r}: unknown loss {loss_name!r} (have {sorted(LOSS_FNS)})"
                )
        for role in ("target_gen", "init_gen"):
            name = getattr(self, role)
            if name is not None and name not in GENERATORS:
                raise ValueError(
                    f"{self.name!r}: unknown {role} {name!r} (have {sorted(GENERATORS)})"
                )
        if self.warm_start is not None and self.warm_start not in WARM_STARTS:
            raise ValueError(
                f"{self.name!r}: unknown warm_start {self.warm_start!r} "
                f"(have {sorted(WARM_STARTS)})"
            )
        if self.trainable is not None:
            unknown = set(self.trainable) - set(TRAINABLE_PARAMS)
            if unknown:
                raise ValueError(
                    f"{self.name!r}: unknown trainable parameter(s) {sorted(unknown)} "
                    f"(have {sorted(TRAINABLE_PARAMS)})"
                )
            if not self.trainable:
                raise ValueError(f"{self.name!r}: `trainable` must not be empty")

    @property
    def hyperparams(self) -> dict:
        """Every tunable knob of this experiment, in the shape a result row stores.

        One key per :py:data:`SPEC_AXES` field plus ``lambda_<name>`` for each soft
        constraint, so the dict is complete whether or not anything was searched.
        :py:func:`src.search_core.resolve_params` is this with one trial applied, and
        ``src.run`` writes it unchanged -- which is how a plain run comes to record
        the configuration it ran at.
        """
        return {
            **{axis: getattr(self, axis) for axis in SPEC_AXES},
            **{
                f"lambda_{cname}": float(entry.get("lambda", 1.0))
                for cname, entry in self.constraints.items()
                if entry["kind"] == "soft"
            },
        }

    @property
    def loss_callables(self) -> list[Callable]:
        return [LOSS_FNS[name] for name in self.loss_fns]

    @property
    def run_fn(self) -> Callable[..., TrainingHistory]:
        return SOLVERS[self.solver]

    @property
    def target_generator(self) -> GeneratorSpec | None:
        return GENERATORS[self.target_gen] if self.target_gen else None

    @property
    def init_generator(self) -> GeneratorSpec | None:
        return GENERATORS[self.init_gen] if self.init_gen else None

    @property
    def warm_start_spec(self) -> WarmStartSpec | None:
        return WARM_STARTS[self.warm_start] if self.warm_start else None

    @property
    def data_subdir(self) -> str:
        """Directory component naming the data generation (``""`` for the legacy draw).

        A generated target gets its own level under the method subdir so shapes never
        overwrite each other; the historical random draw keeps its original path.
        """
        return self.target_gen or ""


def _build_constraint(entry: dict, dim: int, k_reduced: int):
    """Resolve a single manifest constraint entry into a constraint spec."""
    ctype = entry["type"]
    kind = entry["kind"]
    if kind == "hard":
        builder = _HARD_BUILDERS.get(ctype)
        if builder is None:
            raise ValueError(f"unknown hard constraint type {ctype!r}")
        return builder(dim, k_reduced, entry.get("equality", False))
    if kind == "soft":
        builder = _SOFT_BUILDERS.get(ctype)
        if builder is None:
            raise ValueError(f"unknown soft constraint type {ctype!r}")
        return builder(float(entry.get("lambda", 1.0)))
    raise ValueError(f"constraint kind must be 'hard' or 'soft', got {kind!r}")


def make_config_factory(
    spec: ExperimentSpec, k_reduced: int
) -> Callable[[int, str | None], TrainingConfig]:
    """Return a ``make_config(dim, loss_fn)`` closure for ``spec`` (as ``run_grid`` expects).

    ``loss_fn`` is accepted and ignored: one ``spec`` is one configuration, the same for
    every divergence. It is part of the signature because ``run_grid`` passes it, so that
    a caller whose configuration *does* vary per cell -- ``src.refine``, where each
    ``(dim, loss_fn)`` cell has its own winning trial -- can supply its own closure of the
    same shape rather than needing a second sweep entry point.
    """

    def make_config(dim: int, loss_fn: str | None = None) -> TrainingConfig:  # noqa: ARG001
        hard: dict = {}
        soft: dict = {}
        for cname, entry in spec.constraints.items():
            built = _build_constraint(entry, dim, k_reduced)
            if entry["kind"] == "hard":
                hard[cname] = built
            else:
                soft[cname] = built
        return TrainingConfig(
            hard_constraints=hard,
            soft_constraints=soft,
            n_steps=spec.n_steps,
            lr_primal=spec.lr_primal,
            lr_dual=spec.lr_dual,
            max_iter=spec.max_iter,
            history_size=spec.history_size,
            use_augmented_lagrangian=spec.augmented,
            penalty_coefficient=spec.penalty_coefficient,
            penalty_growth_factor=spec.penalty_growth_factor,
            penalty_violation_tolerance=spec.penalty_violation_tolerance,
            stagnation_window=spec.stagnation_window,
        )

    return make_config


# ---------------------------------------------------------------------------
# Manifest loading
# ---------------------------------------------------------------------------

MANIFEST_PATH = Path(__file__).parent.parent / "experiments.yaml"


def load_experiments(path: Path = MANIFEST_PATH) -> dict[str, ExperimentSpec]:
    """Parse the YAML manifest into ``{name: ExperimentSpec}``."""
    raw = yaml.safe_load(path.read_text()) or {}
    return {name: ExperimentSpec(name=name, **entry) for name, entry in raw.items()}
