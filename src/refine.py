r"""Re-run the best trial of a finished search, to convergence.

A search trial is deliberately short — ``search.yaml`` says so — so the winning
configuration is reported and then thrown away half-trained. This driver reads a
finished search's Parquet, picks the best trial per ``(dim, loss_fn)`` cell, and runs
that trial's *configuration* again **from step 0 until it converges**, on the identical
target and the identical initialisations.

Re-running rather than warm-starting
------------------------------------

Continuing a stored mixture would be cheaper, and it is what this module used to do.
It produced a row whose curves covered only the continuation, so the history before the
restart was simply absent and a refined row could not be plotted like a search row. The
missing prefix could not be spliced back on either: ``run_grid`` averages the ``n_inits``
initialisations away (:func:`src.utils.average_histories`) while a warm start continues
*one* of them, so the two segments describe different populations.

Re-running removes the problem instead of managing it. The history is one continuous run
by construction, and three sources of error disappear with the restart: the Cooper
multipliers ``\lambda`` no longer reset to 0 mid-history, ``\rho`` is no longer resumed
approximately from a maximum over constraints, and ``SIGMA`` is no longer re-added to a
Cholesky diagonal that already had it. The price is redoing the search's steps — tens of
them against a ``--max-steps`` in the hundreds.

It is reproducible because nothing in :mod:`src.training` consumes torch's RNG: given the
same seed, ``run_grid`` rebuilds the same target and the same initialisations, whether
they come from a named ``init_gen`` (seeded per ``(seed, dim, init)``) or from the
unseeded — but still deterministic — torch stream. So the refined run's first
``n_steps`` do not merely resemble the search's curve, they *are* it, value for value.
:func:`check_target` asserts the half of that which can be checked cheaply.

The one way to break it is to change when a run stops: ``--min-change`` and
``--stagnation-window`` move the early-stop, and a run that stops at a different step
diverges from there on.

The result is the best iterate, not the last
--------------------------------------------

The violations do not settle: measured on ``nonconvex_hard_moments_k50_optuna_lbfgs``
they sat on a flat plateau for all 947 steps while the divergence halved, so the step
a run stops on is arbitrary and was both worse and infeasible there. Every step is
therefore scored — feasible first, then lowest divergence (:func:`src.training.best_key`,
via ``TrainingConfig.feasible_tolerance``) — and ``--final best`` (the default) reports
that step, with ``best_step`` pointing into the curves and ``best_init`` naming which
initialisation it came from. ``--final last`` reports the last step of the best-scoring
run instead; either way every ``final_*`` column describes *one* iterate, and
``final_from`` records which convention was used.

Because every initialisation is replayed, the row's curves are means over ``n_inits``
runs, exactly as the search's were — so ``final_divergence`` (one run's value) does not
sit on the plotted ``divergence`` curve (their mean). ``init_summary`` carries each
initialisation's own starting and ending divergence and its best iterate, which is where
the spread behind the average is legible.

``--max-steps`` is a cap; the run also stops once the divergence's window mean moves by
less than ``--min-change`` (:func:`src.training._divergence_settled`). Both can be
declared per search in ``search.yaml`` as ``refine: {max_steps, min_change}``; a CLI
flag overrides the block, and a key it leaves out takes the default. A search sets
``stagnation_window: 0`` to keep trial budgets comparable, which a refinement must not
inherit, so it is not carried over; ``--stagnation-window 0`` restores it.

Selection
---------

Per cell, **feasible first, then lowest objective** — the rule
:func:`src.optuna_search.best_feasible` applies to a study, applied here to the
Parquet so it works for a grid search too (a grid Parquet has no ``feasible``
column; :func:`src.search_core.hard_violations` recomputes it). When no trial in a
cell is feasible the least-violating one is refined anyway and the row records
``selected_by="infeasible"`` — a refinement never quietly promotes an infeasible
trial to a feasible one.

An off-simplex stored result (``KNOWN_ISSUES.md`` section 3) no longer disqualifies a
trial, which it did while the mixtures were being continued: what a replay needs from the
winning trial is its hyperparameters, and those are always readable. :func:`rebuild` and
:func:`simplex_drift` survive for :func:`check_target` and for notebook use.

After writing, the target of every refined ``dim`` is also reduced with the classical
methods (:mod:`src.run_classical`) into ``data/classical/<stem>.parquet``, so each
refinement comes with its benchmark. Skipped on ``--dry-run``.

Usage::

    uv run python -m src.refine --list
    uv run python -m src.refine penalty_schedule_optuna --dry-run
    uv run python -m src.refine penalty_schedule_optuna
    uv run python -m src.refine penalty_schedule_optuna --min-change 1e-6
    uv run python -m src.refine penalty_schedule_optuna --final last
"""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import polars as pl
import torch

from src.experiments import (
    LOSS_FNS,
    SHORT_LOSS,
    ExperimentSpec,
    load_experiments,
    make_config_factory,
)
from src.reduction.params import to_mixture
from src.run_classical import classical_rows, write_classical
from src.search_core import (
    ROOT,
    SearchSpec,
    load_searches,
    penalised,
    rank_trials,
    rows_for_trial,
    soft_names,
    soft_weights,
    trial_spec,
)
from src.training import TrainingConfig, TrainingHistory, best_key
from src.utils import run_grid

DATA_DIR = ROOT / "data" / "refine"

# Where a finished search leaves its Parquet, tried in this order. Mirrors
# ``src.grid_search.DATA_DIR`` and ``src.optuna_search.DATA_DIR`` without importing
# either driver — refining a pure grid search must not require Optuna installed.
SOURCE_DIRS = (ROOT / "data" / "grid_search", ROOT / "data" / "optuna_search")

# A refinement runs to convergence, so these are a *cap* and a stopping rule, not a
# budget. The window is deliberately wider than an experiment's default of 3: a search
# trial is short enough that a three-step plateau is often just a slow patch, and
# stopping there would hand back a run barely past its warm start.
DEFAULT_MAX_STEPS = 1000
DEFAULT_STAGNATION_WINDOW = 10
DEFAULT_MIN_CHANGE = 1e-5


# ---------------------------------------------------------------------------
# Source Parquet
# ---------------------------------------------------------------------------


def find_source(search: SearchSpec, explicit: Path | None = None) -> Path:
    """The Parquet to refine from, or raise ``FileNotFoundError`` naming where it looked."""
    if explicit is not None:
        if not explicit.exists():
            raise FileNotFoundError(f"no such file: {explicit}")
        return explicit
    candidates = [d / f"{search.stem}.parquet" for d in SOURCE_DIRS]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"{search.name!r}: no finished search found at "
        + " or ".join(str(c) for c in candidates)
        + ". Run the search first, or pass --source."
    )


def load_trials(path: Path) -> list[dict]:
    """Rows of a search Parquet as plain dicts, with crashed trials dropped."""
    rows = list(pl.read_parquet(path).iter_rows(named=True))
    return [r for r in rows if not r.get("failed")]


def cells(rows: list[dict]) -> dict[tuple[int, str], list[dict]]:
    """Group rows by ``(dim, loss_fn)`` — the cell across which scores are comparable."""
    grouped: dict[tuple[int, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault((row["dim"], row["loss_fn"]), []).append(row)
    return grouped


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


def simplex_drift(params: dict) -> tuple[float, float]:
    """``(sum - 1, most negative weight)`` of a stored mixture — how far off the simplex."""
    w = torch.tensor(params["weights"], dtype=torch.float32)
    return float(w.sum() - 1.0), float(w.min().clamp(max=0.0))


def rebuild(params: dict, tolerance: float):
    """Rebuild a ``GaussianMixture`` from a stored ``target``/``finals`` struct.

    ``GaussianMixture`` validates sum-to-one at ``torch.isclose``'s default (~1e-5),
    which is *stricter* than every ``feasibility_tolerance`` in ``search.yaml``, so a
    result the search itself called feasible can still fail to reconstruct. The drift
    within that tolerance is numerically inevitable — the optimiser is only asked to
    satisfy the constraint to ``tolerance`` — so it is absorbed by clamping and
    renormalising, exactly as ``src.toy._gm_from_params`` does and for the same reason.

    Beyond the tolerance nothing is repaired: that is the genuinely off-simplex result
    of ``KNOWN_ISSUES.md`` section 3, renormalising it would silently turn a failure
    into a different mixture, and the caller reports the cell as skipped instead. The
    drift that *was* absorbed is recorded per row, so a repair is never invisible.
    """
    drift, negative = simplex_drift(params)
    if abs(drift) > tolerance or -negative > tolerance:
        raise ValueError(
            f"stored weights are off the simplex beyond the feasibility tolerance "
            f"{tolerance:g} (sum-1 = {drift:+.3g}, most negative = {negative:.3g}): "
            f"this trial's result is not a mixture (KNOWN_ISSUES.md section 3)"
        )
    weights = torch.tensor(params["weights"], dtype=torch.float32).clamp(min=0.0)
    return to_mixture(
        weights / weights.sum(),
        torch.tensor(params["means"], dtype=torch.float32),
        torch.tensor(params["covariances"], dtype=torch.float32),
    )


def trim(history: TrainingHistory) -> None:
    """Drop the right-padding a stopped run leaves behind, in place.

    Every loop pads its histories back to ``config.n_steps`` after an early stop so a
    grid sweep stays stackable by ``average_histories``. A refinement is one run that
    is never averaged, and ``n_steps`` here is a cap rather than a budget, so a run
    that converges at step 60 of 1000 would otherwise carry 940 repeats of its last
    value — enough to bury the real curve in any plot. ``steps_run`` is recorded
    before the padding, so it is exactly where to cut.
    """
    steps = history.steps_run
    for series in (
        history.divergence,
        history.normalized_divergence,
        history.mean_mahalanobis,
        history.cov_riemannian,
        history.nise,
        history.augmented_loss,
        *history.constraint_violations.values(),
        *history.penalty_coefficients.values(),
    ):
        del series[steps:]


def score(reduced, target, loss_fn) -> float:
    """Divergence of one mixture against the target, with no graph kept."""
    with torch.no_grad():
        return float(loss_fn(reduced, target))


# ---------------------------------------------------------------------------
# Rebuilding the trial's configuration
# ---------------------------------------------------------------------------


def params_of(row: dict, base: ExperimentSpec) -> dict:
    """The trial's full hyperparameter dict, in the shape ``resolve_params`` produces.

    A column the row predates falls back to the base experiment's own value, which is
    what that trial ran with: an axis the search could not vary because it did not yet
    exist was necessarily left at the base's setting. Without the fallback a search
    Parquet written before ``target_gen``/``init_gen`` became axes raises ``KeyError``
    and every one of its cells is skipped as unrefinable.
    """
    return {key: row.get(key, default) for key, default in base.hyperparams.items()}


def refine_spec(
    row: dict,
    search: SearchSpec,
    base: ExperimentSpec,
    *,
    max_steps: int,
    stagnation_window: int,
) -> tuple[SearchSpec, ExperimentSpec]:
    """The single-cell search and experiment spec a refinement run needs.

    ``max_steps`` is a *cap*, not a target: the search's ``stagnation_window: 0`` ("no
    early stop", which keeps trial budgets comparable) is deliberately **not** carried
    over, because a refinement is not competing with anything and should stop when the
    divergence plateaus. ``trial_spec`` maps a window of 0 back to ``n_steps``, so
    passing ``stagnation_window=0`` here restores the fixed-budget behaviour and spends
    the whole cap.

    ``n_inits`` is the search's own: the refinement replays every initialisation the
    trial averaged over, so its curves are the mean of the same population.
    """
    cell = replace(
        search,
        dims=[row["dim"]],
        loss_fns=[SHORT_LOSS[row["loss_fn"]]],
        n_steps=max_steps,
        stagnation_window=stagnation_window,
        # From the row, not the manifest: a `--k-target` / `--n-inits` override at
        # search time is part of what has to be replayed.
        n_inits=row.get("n_inits") or search.n_inits,
        k_target=row.get("k_target") or search.k_target,
        k_reduced=row.get("k_reduced") or search.k_reduced,
    )
    return cell, trial_spec(base, cell, params_of(row, base))


# ---------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------


def plan_cell(
    rows: list[dict],
    search: SearchSpec,
    base: ExperimentSpec,
    *,
    tolerance: float,
    max_steps: int,
    stagnation_window: int,
    min_change: float,
    final_from: str = "best",
) -> dict:
    """Everything a refinement needs, decided without training anything.

    Shared by ``--dry-run`` and the real run so the two can never disagree about which
    trial would be replayed.
    """
    ranked, worst = rank_trials(rows, tolerance)
    row, selected_by = ranked[0]
    loss_fn = LOSS_FNS[SHORT_LOSS[row["loss_fn"]]]

    # A refinement re-runs rather than continuing a stored mixture, so an off-simplex
    # final (KNOWN_ISSUES.md section 3) no longer disqualifies a trial: what is replayed
    # is its hyperparameters, and those are always readable. Hence the head of the
    # ranking, with no walk down it.
    cell, spec = refine_spec(
        row,
        search,
        base,
        max_steps=max_steps,
        stagnation_window=stagnation_window,
    )
    return {
        "row": row,
        "base": base,
        "tolerance": tolerance,
        "min_change": min_change,
        "max_steps": max_steps,
        "final_from": final_from,
        "selected_by": selected_by,
        "worst_violation": 0.0 if selected_by == "feasible" else worst,
        "loss_fn": loss_fn,
        "cell": cell,
        "spec": spec,
    }


def describe_cell(dim: int, loss_name: str, plan: dict, n_trials: int) -> None:
    """One cell's decision, printed identically by ``--dry-run`` and the real run."""
    row = plan["row"]
    print(f"\n--- cell: dim={dim} loss={loss_name} ({n_trials} trials) ---")
    if plan["selected_by"] == "infeasible":
        print(
            f"  no feasible trial (smallest max-violation: {plan['worst_violation']:.3g})"
        )
    print(
        f"  trial {row['trial_id']} [{plan['selected_by']}]  "
        f"searched divergence={row['final_divergence']:.6g} (mean over "
        f"{row['n_inits']} inits)"
    )
    print(
        f"  replaying its {row['n_inits']} initialisations from step 0, so the first "
        f"{row['n_steps']} steps reproduce the search"
    )
    window = plan["spec"].stagnation_window
    budget = (
        f"up to {plan['max_steps']} steps, stopping once the divergence moves "
        f"less than {plan['min_change']:g} over {window} steps"
        if window < plan["max_steps"]
        else f"{plan['max_steps']} steps, no early stop"
    )
    print(f"  {budget}")


def check_target(history: TrainingHistory, row: dict, tolerance: float) -> None:
    """Fail unless the regenerated target is the one the trial was scored against.

    The whole design rests on the replay posing the *same* problem, and every way that
    can quietly stop being true -- an edited ``generators.yaml``, a changed ``k_target``,
    a rewritten ``base`` in ``experiments.yaml`` -- shows up here and nowhere else. The
    check costs one tensor comparison against a target that has already been built.
    """
    rebuilt = rebuild(history.target_params, tolerance)
    stored = rebuild(row["target"], tolerance)
    if rebuilt.means.shape != stored.means.shape or not torch.allclose(
        rebuilt.means, stored.means, atol=1e-6
    ):
        raise ValueError(
            f"regenerated target differs from the one trial {row['trial_id']} was "
            "scored against: the search's data generation has changed since it ran "
            "(generators.yaml, k_target, or the base experiment), so a replay would "
            "not reproduce it"
        )


def init_summary(history: TrainingHistory) -> list[dict]:
    """Per-initialisation scalars, ordered like ``finals``.

    The row's curves are means, and a mean names no run that happened. This keeps each
    initialisation's own starting and ending divergence, its NISE, and its best
    iterate, which is what makes a single refined row enough to see the spread behind
    its average.
    """
    return [
        {
            "init": i,
            "initial_divergence": run.divergence[0] if run.divergence else None,
            "final_divergence": run.divergence[-1] if run.divergence else None,
            "steps_run": run.steps_run,
            # The step a covariance collapsed on (`src.training._roll_back`), or None.
            "collapsed_at": run.collapsed_at,
            "best_step": best.get("step"),
            "best_divergence": best.get("divergence"),
            # This initialisation's own NISE, at its last step and at `best_step` --
            # the row's `nise` curve is the mean over inits, so neither is readable
            # from it. `best_nise` is the one `final_nise` reports under `--final best`.
            "final_nise": run.nise[-1] if run.nise else None,
            "best_nise": run.nise[best["step"]]
            if run.nise and best.get("step") is not None
            else None,
            "best_objective": best.get("objective"),
            "best_violation": best.get("violation"),
            "feasible": best.get("feasible"),
            # The mixture at `best_step`; `finals` holds the last iterate instead.
            "best_params": best.get("params"),
        }
        for i, (run, best) in enumerate(zip(history.init_histories, history.init_bests))
    ]


def headline(history: TrainingHistory, final_from: str, base: ExperimentSpec) -> dict:
    r"""The single iterate the row's ``final_*`` columns describe.

    ``best`` is the best iterate any initialisation passed through, chosen across them
    by :func:`~src.training.best_key` -- the same rule each run used internally. ``last``
    is the last step of the best-scoring run instead, which is what the columns meant
    before this was made explicit.

    Whichever is chosen, every ``final_*`` column comes from *this* step of *this*
    run. They used to disagree: ``final_divergence`` was the best iterate while the three
    moment columns fell out as last-step values.
    """
    bests, runs = history.init_bests, history.init_histories
    if final_from == "best" and all(b for b in bests):
        index = min(range(len(bests)), key=lambda i: best_key(bests[i]))
        step = bests[index]["step"]
    else:
        # No `best` recorded (no feasible_tolerance) or `--final last`: rank the runs on
        # where they actually stopped, by the search objective, and report that step.
        def last_objective(run: TrainingHistory) -> float:
            if not run.divergence:
                return math.inf
            soft = {n: run.constraint_violations[n][-1] for n in soft_names(base)}
            return penalised(run.divergence[-1], soft, base)

        index = min(range(len(runs)), key=lambda i: last_objective(runs[i]))
        step = runs[index].steps_run - 1
    run, best = runs[index], bests[index]
    return {
        "init": index,
        "step": step,
        # The mixture itself, so the row can be rescored: `finals` only holds last
        # iterates, which is not this one when `final_from` is `best`.
        "params": best["params"]
        if final_from == "best" and best
        else history.all_final_params[index],
        "divergence": run.divergence[step],
        "normalized_divergence": run.normalized_divergence[step]
        if run.normalized_divergence
        else None,
        "nise": run.nise[step] if run.nise else None,
        "mean_mahalanobis": run.mean_mahalanobis[step]
        if run.mean_mahalanobis
        else None,
        "cov_riemannian": run.cov_riemannian[step] if run.cov_riemannian else None,
        "violation": best.get("violation"),
        "feasible": best.get("feasible"),
    }


def refine_cell(plan: dict, search: SearchSpec, source: Path) -> list[dict]:
    """Re-run one cell's winning trial from step 0 and return its rows."""
    row, spec, cell = plan["row"], plan["spec"], plan["cell"]
    dim, tolerance = row["dim"], plan["tolerance"]
    # The component counts the search *ran* with, which a `--k-target` override at
    # search time makes differ from the manifest's. A replay must follow the run, not
    # the manifest; `check_target` would catch the mismatch, but only after wasting it.
    k_target = row.get("k_target") or search.k_target
    k_reduced = row.get("k_reduced") or search.k_reduced

    # `run_grid`, not a direct `run_fn` call: its two jobs -- draw the target, sweep the
    # initialisations -- are exactly what a replay needs done identically. Given the same
    # seed it rebuilds both, so the first `n_steps` reproduce the search rather than
    # merely resembling it. The relative-change convergence test is opted into on the
    # config; every other caller leaves it None and keeps the pairwise plateau test.
    def make_config(cfg_dim: int, loss_fn: str | None = None) -> TrainingConfig:  # noqa: ARG001
        return replace(
            make_config_factory(spec, k_reduced=k_reduced)(cfg_dim),
            min_abs_change=plan["min_change"],
            feasible_tolerance=tolerance,
            # Rank iterates as the search ranked trials: soft penalties at the base's
            # lambda, whatever lambda this trial trained with.
            objective_weights=soft_weights(plan["base"]),
        )

    results = run_grid(
        [dim],
        [plan["loss_fn"]],
        make_config,
        k_target=k_target,
        k_reduced=k_reduced,
        fn_run=spec.run_fn,
        n_inits=cell.n_inits,
        target_gen=spec.target_generator,
        init_gen=spec.init_generator,
        warm_start=spec.warm_start_spec,
        trainable=spec.trainable,
    )
    history = results[(dim, row["loss_fn"])]
    check_target(history, row, tolerance)
    # A collapse stops a run early too, but on a broken state rather than a plateau.
    converged = history.steps_run < spec.n_steps and not any(
        run.collapsed_at is not None for run in history.init_histories
    )
    trim(history)

    best = headline(history, plan["final_from"], plan["base"])
    # The search objective, at this iterate: its soft penalties come from the run that
    # produced it, at the same step.
    run = history.init_histories[best["init"]]
    objective = penalised(
        best["divergence"],
        {
            n: run.constraint_violations[n][best["step"]]
            for n in soft_names(plan["base"])
        },
        plan["base"],
    )
    summary = init_summary(history)

    rows = rows_for_trial(
        cell,
        spec,
        row["trial_id"],
        params_of(row, plan["base"]),
        row["searched"],
        {(dim, row["loss_fn"]): history},
        None,
    )
    return [
        {
            **r,
            "source": str(source),
            "source_trial_id": row["trial_id"],
            "source_final_divergence": row["final_divergence"],
            "source_steps_run": row.get("steps_run"),
            "max_steps": plan["max_steps"],
            "stagnation_window": spec.stagnation_window,
            "min_change": plan["min_change"],
            # `steps_run` (already on the row) is what it actually spent; `converged`
            # says whether it stopped on the plateau or ran out of cap.
            "converged": converged,
            # All of them describe one iterate: init `best_init` at `best_step`.
            "final_from": plan["final_from"],
            "best_init": best["init"],
            "best_step": best["step"],
            "final_params": best["params"],
            "final_divergence": best["divergence"],
            "final_normalized_divergence": best["normalized_divergence"],
            "final_nise": best["nise"],
            "final_mean_mahalanobis": best["mean_mahalanobis"],
            "final_cov_riemannian": best["cov_riemannian"],
            "best_violation": best["violation"],
            "feasible": best["feasible"],
            "objective": objective,
            "trial_state": "COMPLETE",
            "init_summary": summary,
            "selected_by": plan["selected_by"],
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# One search
# ---------------------------------------------------------------------------


def run_refine(  # noqa: PLR0913
    search: SearchSpec,
    base: ExperimentSpec,
    source: Path,
    *,
    tolerance: float,
    max_steps: int,
    stagnation_window: int,
    min_change: float,
    final_from: str = "best",
    dims: list[int] | None = None,
    loss_fns: list[str] | None = None,
    dry_run: bool = False,
) -> list[dict]:
    """Refine every cell of one finished search. Returns the rows to write."""
    grouped = cells(load_trials(source))
    if not grouped:
        print(f"  {source} has no completed trial to refine")
        return []

    wanted = {
        cell: rows
        for cell, rows in sorted(grouped.items())
        if (dims is None or cell[0] in dims)
        and (loss_fns is None or SHORT_LOSS.get(cell[1]) in loss_fns)
    }
    if not wanted:
        print(
            f"  no cell of {source.name} matches dims={dims} loss_fns={loss_fns}; "
            f"it has {sorted(grouped)}"
        )
        return []

    out: list[dict] = []
    for (dim, loss_name), rows in wanted.items():
        try:
            plan = plan_cell(
                rows,
                search,
                base,
                tolerance=tolerance,
                max_steps=max_steps,
                stagnation_window=stagnation_window,
                min_change=min_change,
                final_from=final_from,
            )
        except (ValueError, KeyError) as exc:
            print(f"\n--- cell: dim={dim} loss={loss_name} --- skipped: {exc}")
            continue
        except Exception as exc:  # noqa: BLE001 - an invalid stored mixture, reported not repaired
            print(
                f"\n--- cell: dim={dim} loss={loss_name} --- skipped: "
                f"{type(exc).__name__}: {exc}"
            )
            continue

        describe_cell(dim, loss_name, plan, len(rows))
        if dry_run:
            continue
        refined = refine_cell(plan, search, source)
        out.extend(refined)
        report_outcome(refined[-1])
    return out


def report_outcome(row: dict) -> None:
    """One line on what the re-run did and which iterate it kept."""
    collapsed = [
        s["init"] for s in row["init_summary"] if s.get("collapsed_at") is not None
    ]
    stop = (
        f"settled after {row['steps_run']} steps"
        if row["converged"]
        else f"inits {collapsed} stopped on a covariance collapse"
        if collapsed
        else f"ran the full {row['max_steps']} steps"
    )
    kept = "feasible" if row["feasible"] else "least-violating (none feasible)"
    violation = row["best_violation"]
    print(
        f"  {stop}; kept the {row['final_from']} {kept} iterate of init "
        f"{row['best_init']}, step {row['best_step']}: searched "
        f"{row['source_final_divergence']:.6g} -> {row['final_divergence']:.6g}"
        + (f", violation {violation:.3g}" if violation is not None else "")
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Continue training the best trial of a finished search."
    )
    parser.add_argument(
        "names", nargs="*", help="Search name(s) to refine (see --list)."
    )
    parser.add_argument("--all", action="store_true", help="Refine every search.")
    parser.add_argument(
        "--list",
        action="store_true",
        help="List searches and their sources, then exit.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pick the trial and init and print the plan without training.",
    )
    parser.add_argument(
        "--source", type=Path, default=None, help="Search Parquet to refine from."
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help=(
            "Cap on the steps to continue for (default: the search's "
            f"`refine.max_steps`, else {DEFAULT_MAX_STEPS}); a refinement normally "
            "stops on the plateau well before this."
        ),
    )
    parser.add_argument(
        "--stagnation-window",
        type=int,
        default=DEFAULT_STAGNATION_WINDOW,
        help=(
            f"Steps the divergence must hold steady to count as converged "
            f"(default {DEFAULT_STAGNATION_WINDOW}); 0 disables the early stop and "
            "spends the whole --max-steps."
        ),
    )
    parser.add_argument(
        "--min-change",
        type=float,
        default=None,
        help=(
            "Converged once the divergence moves by less than this over the window "
            f"(default: the search's `refine.min_change`, else {DEFAULT_MIN_CHANGE:g})."
        ),
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Override the search's feasibility_tolerance.",
    )
    parser.add_argument(
        "--final",
        choices=("best", "last"),
        default="best",
        help="Which step the final_* columns describe: the best iterate any "
        "initialisation passed through (default), or the last step of the best-scoring "
        "run. Recorded as `final_from`.",
    )
    parser.add_argument(
        "--dims", type=int, nargs="+", default=None, help="Refine only these dims."
    )
    parser.add_argument(
        "--loss-fns", nargs="+", default=None, help="Refine only these loss functions."
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Override the output path."
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    searches = load_searches()
    experiments = load_experiments()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.list:
        width = max(len(n) for n in searches)
        for name, search in searches.items():
            try:
                where = str(find_source(search).relative_to(ROOT))
            except FileNotFoundError:
                where = "(not run yet)"
            print(f"  {name:<{width}}  base={search.base}  source={where}")
        return

    if args.all:
        selected = list(searches.values())
    elif args.names:
        unknown = [n for n in args.names if n not in searches]
        if unknown:
            parser.error(
                f"unknown search(es): {', '.join(unknown)}. Use --list to see names."
            )
        selected = [searches[n] for n in args.names]
    else:
        parser.error("specify search name(s), --all, or --list.")

    if args.source is not None and len(selected) > 1:
        parser.error("--source names one file, so it takes exactly one search.")

    for search in selected:
        base = experiments.get(search.base)
        if base is None:
            parser.error(
                f"{search.name!r}: base experiment {search.base!r} is not in "
                f"experiments.yaml"
            )
        try:
            source = find_source(search, args.source)
        except FileNotFoundError as exc:
            if args.all:  # a search nobody has run yet is simply not ours to refine
                print(f"\n=== {search.name} === skipped: {exc}")
                continue
            parser.error(str(exc))

        tolerance = (
            args.tolerance
            if args.tolerance is not None
            else search.feasibility_tolerance
        )
        print(f"\n=== {search.name} (base={search.base}) ===")
        print(f"  source: {source}")
        # CLI flag, else the search's `refine:` block, else the default.
        max_steps = (
            args.max_steps
            if args.max_steps is not None
            else search.refine.get("max_steps", DEFAULT_MAX_STEPS)
        )
        min_change = (
            args.min_change
            if args.min_change is not None
            else search.refine.get("min_change", DEFAULT_MIN_CHANGE)
        )
        print(f"  feasibility tolerance: {tolerance:g}")
        print(f"  max steps: {max_steps}  min change: {min_change:g}")

        rows = run_refine(
            search,
            base,
            source,
            tolerance=tolerance,
            max_steps=max_steps,
            stagnation_window=args.stagnation_window,
            min_change=min_change,
            final_from=args.final,
            dims=args.dims,
            loss_fns=args.loss_fns,
            dry_run=args.dry_run,
        )
        if args.dry_run or not rows:
            continue

        out = args.out or DATA_DIR / f"{search.stem}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        # `error` is all-null here (a crashed continuation raises rather than being
        # recorded), but cast anyway so the schema matches the search Parquet's.
        df = pl.DataFrame(rows, infer_schema_length=None).with_columns(
            pl.col("error").cast(pl.Utf8)
        )
        df.write_parquet(out)
        print(f"\nSaved {len(rows)} rows to {out}")

        # The classical benchmark on the same targets, in its own file and schema.
        print("\n  classical reductions (src.run_classical):")
        classical = classical_rows(rows, search, out)
        print(
            f"Saved {len(classical)} rows to {write_classical(classical, search.stem)}"
        )


if __name__ == "__main__":
    main()
