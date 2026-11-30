"""Shared utilities for running and plotting training experiments.

Three layers, in the order a notebook meets them:

* :func:`run_grid` and :func:`average_histories` -- running a sweep;
* :func:`unified_experiments` -- reading finished ones back as *one* frame with one
  set of column names, so a notebook never re-derives what a run already recorded;
* :func:`plot_loss_history` and the ``plot_*_grid`` family -- drawing them.

The middle layer is what keeps the notebooks thin: every metric a figure needs is
already on the Parquet row, so the frame reads it rather than rebuilding mixtures.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import polars as pl
import torch

from gmtorch._gaussian_mixture import GaussianMixture
from src import plot_style  # noqa: F401  (registers the thesis font on import)
from src.experiments import SHORT_LOSS, load_experiments
from src.generators import GeneratorSpec
from src.reduction.params import mixture_params, to_mixture
from src.training import (
    TrainingConfig,
    TrainingHistory,
    extract_gm_params,
    run_training,
    set_trainable,
)
from src.warm_starts import WarmStartSpec

# ---------------------------------------------------------------------------
# Display-name registries
# ---------------------------------------------------------------------------

_LOSS_FN_DISPLAY_NAMES: dict[str, str] = {
    "l2_divergence": "L2 (ISE)",
    "cs_divergence": "Cauchy-Schwarz",
    "jr2_divergence": "Jeffrey-Renyi 2",
    "tb2_divergence": "Total Bregman 2",
    "nise_divergence": "NISE",
}

CONSTRAINT_LABELS = {
    "sum_one": "Sum to one",
    "positive": "Positive weights",
    "first_moment": "First moment",
    "second_moment": "Second moment",
}
# Mathematical formula (LaTeX) for the scalar violation that is actually
# recorded per step, given separately for the hard and soft encodings:
#   hard, inequality -> fn(...).clamp(min=0).sum()  (an L1 / relu magnitude)
#   hard, equality   -> fn(...).abs().sum()         (an L1 magnitude)
#   soft             -> fn(...)                     (the squared L2 penalty)
# Both hard forms are the same L1 for the constraints below, which is why one
# LaTeX string covers them: a two-sided inequality carries the negative direction
# in its own entry, and an equality takes the absolute value instead.
# These are shown in the plot titles so the figure documents exactly how the
# violation is measured.
_CONSTRAINT_VIOLATION_FORMULAS: dict[str, dict[str, str]] = {
    "sum_one": {
        "hard": r"$\left|\sum_i w_i - 1\right|$",
        "soft": r"$\left(\sum_i w_i - 1\right)^2$",
    },
    "positive": {
        "hard": r"$\sum_i \max(-w_i,\,0) = \frac{1}{2}\sum_i\left(|w_i| - w_i\right)$",
        "soft": r"$\sum_i \max(-w_i,\,0)^2$",
    },
    "first_moment": {
        "hard": r"$\sum_d |m_d - m^*_d|,\quad m=\sum_i w_i\mu_i$",
        "soft": r"$\sum_d (m_d - m^*_d)^2,\quad m=\sum_i w_i\mu_i$",
    },
    "second_moment": {
        "hard": r"$\sum_{j,k}|S_{jk}-S^*_{jk}|,\quad S=\sum_i w_i(\Sigma_i+\mu_i\mu_i^\top)$",
        "soft": r"$\sum_{j,k}(S_{jk}-S^*_{jk})^2,\quad S=\sum_i w_i(\Sigma_i+\mu_i\mu_i^\top)$",
    },
}


#: The metrics every comparison figure reports, and how to label them. Each is the
#: value at the iterate a row reports, so a gradient run and a classical merge are read
#: on one axis. Keyed by the column carrying it in :func:`unified_experiments`, which
#: mirrors ``src.results_io``: a ``final_`` prefix is the scalar, the bare name the
#: whole curve.
METRIC_LABELS: dict[str, str] = {
    "final_nise": "NISE",
    # "final_normalized_cs": "Normalized Cauchy-Schwarz divergence",
    "final_mean_mahalanobis": "Mean's Mahalanobis distance",
    "final_cov_riemannian": "Covariance's Riemannian distance",
}

#: The dimensionless curves :func:`plot_loss_history` draws, *fixed* -- they do not
#: change with the divergence a run was trained on, which is the point:
#: ``normalized_divergence`` is ISE / ``J_NN`` in an ``l2`` run and ``1 - cos(theta)``
#: in a ``cs`` one, so a panel built on it compares nothing across runs. A run that did
#: not record one of these leaves it out of its figure rather than substituting.
HISTORY_METRIC_LABELS: dict[str, str] = {
    "nise": "NISE",
    "normalized_cs": r"$CS^{norm}$",
}

ROOT = Path(__file__).parent.parent
REFINE_DIR = ROOT / "data" / "refine"
CLASSICAL_DIR = ROOT / "data" / "classical"
SLSQP_DIR = ROOT / "data" / "slsqp"
THESIS_IMAGES = ROOT.parent / "6a0593a46c48b8dbaaf80a5c" / "images"

def _loss_fn_label(loss_fn: str) -> str:
    """Display label for a loss-function *name* (e.g. ``"l2_divergence"``)."""
    return _LOSS_FN_DISPLAY_NAMES.get(loss_fn, loss_fn)


def _violation_formula(name: str, kind: str | None) -> str | None:
    """LaTeX formula for the recorded violation of ``name`` under the given kind.

    ``kind`` is ``"hard"`` or ``"soft"``; if unknown, falls back to the hard
    form (the default encoding recorded as an L1/relu magnitude).
    """
    entry = _CONSTRAINT_VIOLATION_FORMULAS.get(name)
    if entry is None:
        return None
    return entry.get(kind or "hard") or entry.get("hard") or next(iter(entry.values()))


def constraint_kinds_from_config(config: TrainingConfig) -> dict[str, str]:
    """Map each constraint name to ``"hard"`` or ``"soft"`` as used in ``config``.

    Stored alongside experiment results so the violation plots can show the
    formula that matches what is actually recorded for that encoding.
    """
    kinds = {name: "hard" for name in config.hard_constraints}
    kinds.update({name: "soft" for name in config.soft_constraints})
    return kinds


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------


def average_histories(runs: list[TrainingHistory]) -> TrainingHistory:
    """Average per-step metrics across multiple training runs.

    Scalar histories (divergence, normalised divergence, moment distances,
    loss, violations, penalty coefficients) are averaged element-wise, as is
    ``steps_run`` (rounded, so it stays an integer step count).
    ``all_final_params`` is collected as-is from every run so no information
    is lost — callers get one param dict per initialisation, and ``init_bests``
    likewise keeps each run's best iterate, since the mean of several iterates
    names no mixture that was ever fitted.
    """
    names = list(runs[0].constraint_violations)
    penalty_names = list(runs[0].penalty_coefficients)
    return TrainingHistory(
        divergence=np.mean([r.divergence for r in runs], axis=0).tolist(),
        normalized_divergence=np.mean(
            [r.normalized_divergence for r in runs], axis=0
        ).tolist(),
        mean_mahalanobis=np.mean([r.mean_mahalanobis for r in runs], axis=0).tolist(),
        cov_riemannian=np.mean([r.cov_riemannian for r in runs], axis=0).tolist(),
        nise=np.mean([r.nise for r in runs], axis=0).tolist(),
        augmented_loss=np.mean([r.augmented_loss for r in runs], axis=0).tolist(),
        steps_run=round(float(np.mean([r.steps_run for r in runs]))),
        constraint_violations={
            name: np.mean(
                [r.constraint_violations[name] for r in runs], axis=0
            ).tolist()
            for name in names
        },
        penalty_coefficients={
            name: np.mean([r.penalty_coefficients[name] for r in runs], axis=0).tolist()
            for name in penalty_names
        },
        all_final_params=[p for r in runs for p in r.all_final_params],
        init_bests=[r.best for r in runs],
        init_histories=list(runs),
    )


def run_grid(
    dims: list[int],
    loss_fns: list[Callable],
    make_config: Callable[[int, str], TrainingConfig],
    k_target: int = 5,
    k_reduced: int = 2,
    fn_run: Callable[..., TrainingHistory] = run_training,
    n_inits: int = 10,
    seed: int = 0,
    target_gen: GeneratorSpec | None = None,
    init_gen: GeneratorSpec | None = None,
    warm_start: WarmStartSpec | None = None,
    trainable: list[str] | None = None,
) -> dict[tuple[int, str], TrainingHistory]:
    """Run training over every (dim, loss_fn) pair and average across random initialisations.

    Parameters
    ----------
    make_config
        Called with the current ``dim`` and loss-function name, and returns the
        ``TrainingConfig`` for that cell. Use ``dim`` to set constraints that depend on
        dimensionality (e.g. ``first_moment_match_hard(dim)``). The loss name is there
        for the one caller whose configuration differs per cell -- ``src.refine``, where
        each cell replays its own winning trial; ``make_config_factory`` ignores it.
    target_gen, init_gen
        Optional ``GeneratorSpec`` (see ``src.generators``) for the target GM and for
        the reduced-GM initialisations. ``None`` keeps the historical
        ``GaussianMixture.random`` draw, so existing experiments are unaffected.
    warm_start
        Optional ``WarmStartSpec`` (see ``src.warm_starts``): reduce the *target*
        with a classical method and train from that instead of the drawn
        initialisation. The reduction is a pure function of the target, so it runs
        once per ``dim`` -- before the loss loop, not per cell -- and every cell
        starts from an identical mixture. That makes ``n_inits`` meaningless here,
        so exactly one run is performed; ``n_inits`` is a random-start concept.
        The drawn initialisation is still built and recorded as
        ``all_cold_init_params`` so the cold and warm starting points can be
        compared from the saved run, but it is never trained.
    trainable
        Which of ``weights`` / ``means`` / ``covariances`` the run may optimise;
        ``None`` means all three. ``["weights"]`` freezes the components and leaves
        the convex weights-only problem (see ``set_trainable``).

    Determinism differs slightly between the two paths. ``GaussianMixture.random``
    consumes torch's global RNG, so the unseeded initialisations form one stream and
    each loss function sees *different* draws; a generated ``init_gen`` is seeded per
    ``(seed, dim, init)`` instead, so every loss sees the *same* initialisations and
    the divergences are compared on identical starting points. Both paths are
    reproducible and both keep runs sharing ``(dims, loss_fns, n_inits)`` paired.
    """
    results: dict[tuple[int, str], TrainingHistory] = {}
    for dim in dims:
        if target_gen is None:
            target_gm = GaussianMixture.random(
                n_components=k_target, dim=dim, seed=seed
            )
        else:
            target_gm = target_gen.build(k=k_target, dim=dim, seed=[seed, dim])
            # ``GaussianMixture.random(seed=...)`` seeds torch globally, which is what
            # makes the unseeded draws below reproducible. A generated target never
            # touches torch's RNG, so seed it here to keep that guarantee.
            torch.manual_seed(seed)
        target_params = extract_gm_params(target_gm)
        # Deterministic given the target, so the reduction is computed once here
        # rather than per cell -- it is the same mixture every time, and for GMRC
        # or COWA recomputing it would mean re-running an inner optimisation.
        warm_params = (
            None
            if warm_start is None
            else mixture_params(warm_start.build(target_gm, k_reduced))
        )
        n_runs = n_inits if warm_start is None else 1
        for loss_fn in loss_fns:
            print(f"  dim={dim}, loss={loss_fn.__name__}")
            runs: list[TrainingHistory] = []
            init_params: list[dict] = []
            cold_params: list[dict] = []
            for i in range(n_runs):
                cold_gm = (
                    GaussianMixture.random(n_components=k_reduced, dim=dim)
                    if init_gen is None
                    else init_gen.build(k=k_reduced, dim=dim, seed=[seed, dim, i])
                )
                if warm_params is None:
                    start_gm = cold_gm
                else:
                    # A fresh mixture per cell: the loops optimise in place, so a
                    # shared object would carry the first loss's solution into the
                    # next one.
                    start_gm = to_mixture(*(t.clone() for t in warm_params))
                    cold_params.append(extract_gm_params(cold_gm))
                # Before `fn_run`, which mutates `start_gm` in place.
                init_params.append(extract_gm_params(start_gm))
                runs.append(
                    fn_run(
                        set_trainable(start_gm, trainable),
                        target_gm,
                        loss_fn,
                        make_config(dim, loss_fn.__name__),
                    )
                )
            history = average_histories(runs)
            history.target_params = target_params
            history.all_init_params = init_params
            history.all_cold_init_params = cold_params
            results[(dim, loss_fn.__name__)] = history
    return results


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def plot_loss_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[str],
    title: str,
    output_path: str,
) -> None:
    """Plot divergence and augmented loss curves in a (dims x loss_fns) grid.

    ``loss_fns`` are loss-function *names* (the keys of ``results``).
    """
    fig, axes = plt.subplots(
        len(dims),
        len(loss_fns),
        figsize=(max(5 * len(loss_fns), 8), 4 * len(dims)),
        squeeze=False,
    )
    for row, dim in enumerate(dims):
        for col, loss_fn in enumerate(loss_fns):
            ax = axes[row, col]
            history = results[(dim, loss_fn)]
            ax.plot(history.divergence, label="Divergence")
            # ax.plot(history.augmented_loss, label="Augmented objective", linestyle="--")
            ax.legend(fontsize=8)
            ax.set_title(f"{_loss_fn_label(loss_fn)}, $d={dim}$")
            ax.set_xlabel("Training step")
            ax.set_ylabel("Loss")
    fig.suptitle(title, fontsize=13, wrap=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)


def plot_moment_distance_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[str],
    title: str,
    output_path: str,
) -> None:
    """Plot both standardized moment distances in a (dims x loss_fns) grid.

    The two curves share one log axis per cell: both are dimensionless, both are
    ``0`` at a perfect match, and neither carries the units of the state space,
    so they are on a comparable scale in a way raw moment residuals are not
    (:mod:`src.moments`).

    Silently skips a cell whose history has no moment distances, which is what a
    Parquet written before they were recorded reads back as.
    """
    fig, axes = plt.subplots(
        len(dims),
        len(loss_fns),
        figsize=(max(5 * len(loss_fns), 8), 4 * len(dims)),
        squeeze=False,
    )
    for row, dim in enumerate(dims):
        for col, loss_fn in enumerate(loss_fns):
            ax = axes[row, col]
            history = results[(dim, loss_fn)]
            if not history.mean_mahalanobis:
                ax.set_axis_off()
                continue
            ax.plot(history.mean_mahalanobis, label="Mean (Mahalanobis)")
            ax.plot(
                history.cov_riemannian,
                label="Covariance (Riemannian)",
                linestyle="--",
            )
            ax.set_yscale("log")
            ax.legend(fontsize=8)
            ax.set_title(f"{_loss_fn_label(loss_fn)}, $d={dim}$")
            ax.set_xlabel("Training step")
            ax.set_ylabel("Distance to target moments")
    fig.suptitle(title, fontsize=13, wrap=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)


def plot_constraint_violation_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[str],
    constraint_name: str,
    ylabel: str,
    title: str,
    output_path: str,
    kind: str | None = None,
) -> None:
    """Plot a single constraint's violation over training steps in a (dims x loss_fns) grid.

    For hard constraints the value is the sum of positive (violated) constraint values.
    For soft constraints it is the raw penalty value.

    ``kind`` (``"hard"``/``"soft"``) selects which violation formula is shown in
    the figure title; if omitted the hard form is assumed.
    """
    formula = _violation_formula(constraint_name, kind)
    suptitle = f"{title}\nViolation measure: {formula}" if formula else title
    fig, axes = plt.subplots(
        len(dims),
        len(loss_fns),
        figsize=(max(5 * len(loss_fns), 8), 4 * len(dims)),
        squeeze=False,
    )
    for row, dim in enumerate(dims):
        for col, loss_fn in enumerate(loss_fns):
            ax = axes[row, col]
            history = results[(dim, loss_fn)]
            violations = history.constraint_violations.get(constraint_name, [])
            ax.plot(violations)
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
            ax.set_title(f"{_loss_fn_label(loss_fn)}, $d={dim}$")
            ax.set_xlabel("Training step")
            ax.set_ylabel(ylabel)
    fig.suptitle(suptitle, fontsize=13, wrap=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.2)


def plot_all_constraints_grid(
    results: dict[tuple[int, str], TrainingHistory],
    dims: list[int],
    loss_fns: list[str],
    title_prefix: str,
    output_prefix: str,
    ylabels: dict[str, str] | None = None,
    constraint_kinds: dict[str, str] | None = None,
) -> None:
    """Convenience wrapper: call ``plot_constraint_violation_grid`` for every tracked constraint.

    ``constraint_kinds`` maps each constraint name to ``"hard"`` or ``"soft"`` so
    the title can show the formula that matches the recorded encoding; when a
    name is missing the hard form is assumed.
    """
    sample_history = next(iter(results.values()))
    for name in sample_history.constraint_violations:
        ylabel = (ylabels or {}).get(name) or CONSTRAINT_LABELS.get(name, name)
        plot_constraint_violation_grid(
            results=results,
            dims=dims,
            loss_fns=loss_fns,
            constraint_name=name,
            ylabel=ylabel,
            title=f"{title_prefix}: {ylabel.lower()}",
            output_path=f"{output_prefix}_{name}.png",
            kind=(constraint_kinds or {}).get(name),
        )


def save_figure(fig, name: str) -> None:
    """Write `fig` to the thesis as `<name>.png`."""
    fig.savefig(THESIS_IMAGES / f"{name}.png", dpi=300, bbox_inches="tight")
# ---------------------------------------------------------------------------
# Unified experiment frames
# ---------------------------------------------------------------------------


def _gradient_row(row: dict, experiments: dict, family: str = "gradient") -> dict:
    """One refined gradient run, renamed into the shared columns.

    Every value is the one ``src.refine`` wrote: ``final_*`` for the iterate the row
    reports, the bare names for the whole curve. ``normalized_cs`` is only filled for a
    ``cs`` run, whose ``normalized_divergence`` *is* ``1 - cos(theta)``; nothing here
    computes the missing ones for the other losses -- the loops are where a metric gets
    measured.

    The configuration columns come from the *base* experiment in ``experiments.yaml``:
    a search varies learning rates and penalty coefficients, never the solver or a
    constraint's kind, so they describe the run and save every notebook its own table
    of stems.

    ``family="slsqp"`` reads a ``src.run_slsqp`` row, which shares the schema: its
    solver is SLSQP rather than the base's, and it has no Lagrangian to augment.
    """
    reduced = row.get("final_params") or row["finals"][row["best_init"]]
    loss = SHORT_LOSS[row["loss_fn"]]
    is_cs = loss == "cs"
    spec = experiments.get(row.get("base"))
    kinds = {} if spec is None else spec.constraints
    slsqp = family == "slsqp"
    return {
        "stem": row["stem"],
        "base": row.get("base"),
        "dim": row["dim"],
        "k_target": row["k_target"],
        "k_reduced": row["k_reduced"],
        "family": family,
        "method": f"{family} ({loss})",
        "loss": loss,
        "loss_fn": row["loss_fn"],
        "iterate": "best" if row.get("final_params") else "last",
        "solver": "slsqp" if slsqp else None if spec is None else spec.solver,
        "augmented": None if slsqp or spec is None else spec.augmented,
        "start": row.get("warm_start") or "cold",
        "trainable": ", ".join(row["trainable"]) if row.get("trainable") else "all",
        "hard": ", ".join(n for n, c in kinds.items() if c["kind"] == "hard") or None,
        "soft": ", ".join(n for n, c in kinds.items() if c["kind"] == "soft") or None,
        "final_nise": row.get("final_nise"),
        "final_normalized_cs": row["final_normalized_divergence"] if is_cs else None,
        "final_normalized_divergence": row.get("final_normalized_divergence"),
        "final_mean_mahalanobis": row.get("final_mean_mahalanobis"),
        "final_cov_riemannian": row.get("final_cov_riemannian"),
        "final_divergence": row.get("final_divergence"),
        "steps_run": row.get("steps_run"),
        "n_inits": row.get("n_inits"),
        "best_init": row.get("best_init"),
        "best_step": row.get("best_step"),
        "feasible": row.get("feasible"),
        "divergence": row["divergence"],
        "nise": row.get("nise"),
        "normalized_cs": row["normalized_divergence"] if is_cs else None,
        "normalized_divergence": row.get("normalized_divergence"),
        "mean_mahalanobis": row.get("mean_mahalanobis"),
        "cov_riemannian": row.get("cov_riemannian"),
        "augmented_loss": row.get("augmented_loss"),
        "constraints": row.get("constraints"),
        "target": row["target"],
        **{key: reduced[key] for key in ("weights", "means", "covariances")},
    }


def _classical_row(row: dict, target: dict) -> dict:
    """One classical merge, in the gradient rows' columns.

    ``src.run_classical`` scores in ISE and NISE -- the merges minimise nothing else --
    and the curve columns stay empty: a merge is one shot, not a trajectory, so a
    classical row is a bar in a comparison and never a history figure.
    """
    return {
        "stem": row["stem"],
        "dim": row["dim"],
        "k_target": row["k_target"],
        "k_reduced": row["k_reduced"],
        "family": "classical",
        "method": row["method"],
        "iterate": None,
        "final_nise": row["nise"],
        "final_mean_mahalanobis": row["mean_mahalanobis"],
        "final_cov_riemannian": row["cov_riemannian"],
        "final_divergence": row["ise"],
        "target": target,
        **{key: row[key] for key in ("weights", "means", "covariances")},
    }


def _same_target(stored: dict | None, other: dict) -> bool:
    """Whether two stored targets are one mixture, up to float32 rounding.

    A re-run on another machine draws the same target from the same seed but may round
    its normalised weights differently in the last bit, which ``==`` reads as another
    target.
    """
    return (
        stored is not None
        and (stored["n_components"], stored["dim"]) == (other["n_components"], other["dim"])
        and all(
            np.allclose(stored[key], other[key], rtol=1e-6, atol=0.0)
            for key in ("weights", "means", "covariances")
        )
    )


def unified_experiments(
    pattern: str | Sequence[str] = "*",
    *,
    refine_dir: Path = REFINE_DIR,
    classical_dir: Path = CLASSICAL_DIR,
    slsqp_dir: Path = SLSQP_DIR,
) -> pl.DataFrame:
    """Every refined run, and every classical and SLSQP benchmark beside it, as one frame.

    One row per ``(stem, dim, method)`` under one set of column names, so the same
    filter, the same bar chart and the same :func:`plot_loss_history` work on any
    experiment in any notebook. Nothing is computed: each number is the one its own
    driver wrote (``src.refine`` for the gradient rows, ``src.run_classical`` for the
    merges, ``src.run_slsqp`` for the ``slsqp`` rows), so a metric a run never recorded
    is null here rather than re-derived.

    ``pattern`` is a glob over the refinement stems (``"circle_*"``) or an explicit
    sequence of them. SLSQP rows are per experiment, so they join a refinement through
    its ``base`` -- or an experiment named like the search itself -- and component
    counts, and only where they solved the same target (:func:`_same_target`); ``base``
    then queries the frame by experiment rather than by search. A missing classical or
    SLSQP file is not an error: that search comes back without those rows.
    """
    stems = (
        sorted(path.stem for path in refine_dir.glob(f"{pattern}.parquet"))
        if isinstance(pattern, str)
        else list(pattern)
    )
    if not stems:
        raise FileNotFoundError(f"no refinement in {refine_dir} matches {pattern!r}")

    experiments = load_experiments()
    frames = []
    for stem in stems:
        refined = pl.read_parquet(refine_dir / f"{stem}.parquet")
        targets = {row["dim"]: row["target"] for row in refined.iter_rows(named=True)}
        rows = [
            _gradient_row(row, experiments) for row in refined.iter_rows(named=True)
        ]
        classical_path = classical_dir / f"{stem}.parquet"
        if classical_path.exists():
            classical = pl.read_parquet(classical_path).filter(~pl.col("failed"))
            rows += [
                _classical_row(row, targets[row["dim"]])
                for row in classical.iter_rows(named=True)
                if row["dim"] in targets
            ]
        for base, k_target, k_reduced in {
            (name, row["k_target"], row["k_reduced"])
            for row in refined.iter_rows(named=True)
            for name in (row["base"], stem)
        }:
            slsqp_path = slsqp_dir / f"k{k_target}_to_k{k_reduced}" / f"{base}.parquet"
            if slsqp_path.exists():
                rows += [
                    {**_gradient_row(row, experiments, family="slsqp"), "stem": stem}
                    for row in pl.read_parquet(slsqp_path).iter_rows(named=True)
                    if _same_target(targets.get(row["dim"]), row["target"])
                ]
        frames.append(pl.DataFrame(rows, infer_schema_length=None))
    return pl.concat(frames, how="diagonal_relaxed")


### Manual plotting helpers for the thesis figures, which are not part of the grid-based. Soporting polars dataframes.


def plot_loss_history(
    curves: dict,
    name: str,
    title: str | None = None,
    constraint_labels: dict = CONSTRAINT_LABELS,
    broad: bool = False,
    metric_labels: dict = HISTORY_METRIC_LABELS,
):
    """The four panels of one run, from a row of :func:`unified_experiments`.

    The dimensionless panel draws ``metric_labels`` -- by default
    :data:`HISTORY_METRIC_LABELS`, NISE and the normalized Cauchy-Schwarz divergence --
    and *only* those, whatever the run minimised, so two figures of two losses can be
    read against each other. A metric the row does not carry is left out of the panel.

    ``broad`` puts the two divergence panels on a linear axis anchored at zero. A log
    axis rescales itself to whatever range a curve occupies, so one that falls by a
    third fills the panel and reads as a collapse.
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()
    axes[0].plot(curves["divergence"])
    axes[0].set(title=f"{name} divergence", xlabel="Step", ylabel="Divergence")
    for constraint_entry in curves["constraints"]:
        cname = constraint_entry["name"]
        curve = constraint_entry["values"]
        axes[1].plot(
            curve[1:],
            label=constraint_labels.get(cname, cname.replace("_", " ").capitalize()),
        )
    axes[1].set(
        title="Constraint violation", xlabel="Step", ylabel="Violation", yscale="log"
    )
    axes[1].legend()

    metrics = {
        label: curves[column]
        for column, label in metric_labels.items()
        if curves.get(column)
    }
    for label, curve in metrics.items():
        axes[2].plot(curve, label=label)
    axes[2].set(title="Dimensionless divergence", xlabel="Step", ylabel="Value")
    axes[2].legend()

    axes[3].plot(curves["mean_mahalanobis"], label="Mean (Mahalanobis)")
    axes[3].plot(curves["cov_riemannian"], label="Covariance (Riemannian)")
    axes[3].set(
        title="Moment distance",
        xlabel="Step",
        ylabel="Distance to target",
        yscale="log",
    )
    axes[3].legend()

    for axis, series in (
        (axes[0], [curves["divergence"]]),
        (axes[2], metrics.values()),
    ):
        if broad:
            axis.set_ylim(0, 1.1 * max(max(curve) for curve in series))
        else:
            axis.set_yscale("log")

    fig.suptitle(title or name)
    fig.tight_layout()
    return fig
