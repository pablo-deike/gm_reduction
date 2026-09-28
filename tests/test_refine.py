"""Unit tests for the refinement driver in ``src.refine``.

Pure bookkeeping only — which trial is selected, which stored init is continued, how
an off-simplex result is handled, and the provenance columns. The one test that goes
near training stubs ``run_fn`` out, so nothing optimises and the file runs in
milliseconds. Actual optimisation behaviour is covered by ``tests/test_training*.py``.
"""

from dataclasses import replace

import pytest

from src.experiments import ExperimentSpec
from src.optuna_search import _constraints_of
from src.experiments import SHORT_LOSS
from src.refine import (
    cells,
    load_trials,
    params_of,
    plan_cell,
    rebuild,
    refine_cell,
    refine_spec,
    simplex_drift,
    trim,
)
from src.search_core import (
    SearchSpec,
    hard_violations,
    rank_trials,
    search_objective,
    select_trial,
)
from src.training import (
    TrainingConfig,
    best_key,
    _divergence_settled,
    _keep_best,
    _loss_stagnated,
    _should_stop,
)

TOL = 1e-2

# The plan arguments every test shares; `max_steps` is a cap, not a budget.
PLAN_KW = {
    "tolerance": TOL,
    "max_steps": 20,
    "stagnation_window": 5,
    "min_change": 1e-5,
    "final_from": "best",
}


def make_base(**overrides) -> ExperimentSpec:
    """A minimal ExperimentSpec with hard weights and one soft moment constraint."""
    spec = ExperimentSpec(
        name="base",
        title="t",
        subdir="lagrangian",
        stem="s",
        n_steps=10,
        loss_fns=["l2"],
        constraints={
            "sum_one": {"type": "sum_to_one", "kind": "hard"},
            "first_moment": {"type": "first_moment", "kind": "soft", "lambda": 2.0},
        },
        solver="adam",
        augmented=True,
    )
    return replace(spec, **overrides) if overrides else spec


def make_search(**overrides) -> SearchSpec:
    overrides.setdefault("grid", {"lr_primal": [0.001, 0.01]})
    overrides.setdefault("feasibility_tolerance", TOL)
    return SearchSpec(name="search", base="base", **overrides)


def gm_params(weights, mean=0.0):
    """A stored ``finals``/``target`` struct: 1-D, one component per weight."""
    return {
        "n_components": len(weights),
        "dim": 1,
        "weights": list(weights),
        "means": [[mean + i] for i in range(len(weights))],
        "covariances": [[[1.0]] for _ in weights],
    }


def make_row(**overrides) -> dict:
    """A search-Parquet row with every column ``src.refine`` reads."""
    row = {
        "search": "search",
        "base": "base",
        "dim": 1,
        "loss_fn": "l2_divergence",
        "trial_id": 0,
        "n_inits": 2,
        "failed": False,
        "final_divergence": 0.5,
        "searched": ["lr_primal"],
        "constraints": [
            {"name": "sum_one", "kind": "hard", "values": [0.1, 0.001]},
            {"name": "first_moment", "kind": "soft", "values": [1.0, 0.4]},
        ],
        "penalties": [{"name": "sum_one", "values": [1.0, 4.0]}],
        "target": gm_params([0.5, 0.5]),
        "finals": [gm_params([0.5, 0.5]), gm_params([0.5, 0.5])],
        "lr_primal": 0.01,
        "lr_dual": 0.02,
        "max_iter": 10,
        "history_size": 10,
        "penalty_coefficient": 1.0,
        "penalty_growth_factor": 1.0,
        "penalty_violation_tolerance": 1e-4,
        "target_gen": None,
        "init_gen": None,
        "lambda_first_moment": 2.0,
    }
    row.update(overrides)
    return row


def hard(violation: float) -> list[dict]:
    return [{"name": "sum_one", "kind": "hard", "values": [1.0, violation]}]


# --- the shared feasibility rule --------------------------------------------


def test_hard_violations_matches_the_optuna_driver():
    """Guards the promotion of the rule out of ``optuna_search`` into ``search_core``."""
    row = make_row()
    for tolerance in (1e-4, 1e-2, 1.0):
        assert hard_violations(row, tolerance) == _constraints_of(row, tolerance)


def test_hard_violations_ignores_soft_constraints():
    """Soft penalties are already inside the objective; counting them twice would
    reject trials never asked to satisfy them exactly."""
    assert len(hard_violations(make_row(), TOL)) == 1


# --- selecting the trial ----------------------------------------------------


def test_feasible_trial_beats_a_better_scoring_infeasible_one():
    """The whole point: a great divergence off the simplex must not win."""
    good_but_infeasible = make_row(
        trial_id=0, final_divergence=0.1, constraints=hard(5.0)
    )
    feasible = make_row(trial_id=1, final_divergence=0.2, constraints=hard(1e-6))
    row, selected_by, _ = select_trial([good_but_infeasible, feasible], TOL)
    assert row["trial_id"] == 1
    assert selected_by == "feasible"


def test_lowest_divergence_wins_among_feasible_trials():
    rows = [
        make_row(trial_id=0, final_divergence=0.3, constraints=hard(1e-6)),
        make_row(trial_id=1, final_divergence=0.2, constraints=hard(1e-6)),
    ]
    assert select_trial(rows, TOL)[0]["trial_id"] == 1


def test_no_feasible_trial_falls_back_to_the_least_violating_and_says_so():
    """Not the lowest divergence: that one can win by abandoning the constraints."""
    rows = [
        make_row(trial_id=0, final_divergence=0.3, constraints=hard(5.0)),
        make_row(trial_id=1, final_divergence=0.2, constraints=hard(7.0)),
    ]
    row, selected_by, worst = select_trial(rows, TOL)
    assert row["trial_id"] == 0
    assert selected_by == "infeasible"
    assert worst == pytest.approx(5.0)  # the cell's smallest max-violation


def test_the_objective_adds_soft_penalties_at_the_base_lambda():
    """A trial that shrank its own lambda must not shrink its penalty in the score."""
    row = make_row(lambda_first_moment=0.1)  # final soft penalty 0.4; base lambda 2.0
    assert search_objective(row, make_base()) == pytest.approx(0.5 + 2.0 * 0.4)


def test_ranking_puts_every_feasible_trial_ahead_of_every_infeasible_one():
    rows = [
        make_row(trial_id=0, final_divergence=0.1, constraints=hard(5.0)),
        make_row(trial_id=1, final_divergence=0.4, constraints=hard(1e-6)),
        make_row(trial_id=2, final_divergence=0.3, constraints=hard(1e-6)),
        make_row(trial_id=3, final_divergence=0.2, constraints=hard(9.0)),
    ]
    ranked, _ = rank_trials(rows, TOL)
    assert [(r["trial_id"], k) for r, k in ranked] == [
        (2, "feasible"),
        (1, "feasible"),
        (0, "infeasible"),
        (3, "infeasible"),
    ]


def test_selection_no_longer_falls_through_an_unrebuildable_trial():
    """The best trial wins even when its stored mixtures are not mixtures.

    While refine continued a stored final, a trial that ended off the simplex had to
    be passed over for the next-best one. A replay reads only hyperparameters, so the
    ranking is now followed exactly -- the better trial is no longer skipped for a
    reason that has stopped applying.
    """
    rows = [
        make_row(
            trial_id=0,
            final_divergence=0.1,  # the better trial
            constraints=hard(1e-6),
            finals=[gm_params([0.2, 0.3])],  # not a mixture
        ),
        make_row(trial_id=1, final_divergence=0.4, constraints=hard(1e-6)),
    ]
    plan = plan_cell(rows, make_search(), make_base(), **PLAN_KW)
    assert plan["row"]["trial_id"] == 0
    assert plan["spec"].lr_primal == rows[0]["lr_primal"]


def test_trials_without_a_score_are_not_selectable():
    with pytest.raises(ValueError, match="no trial in this cell"):
        select_trial([make_row(final_divergence=None)], TOL)


def test_crashed_trials_are_dropped_before_grouping(tmp_path):
    import polars as pl

    path = tmp_path / "s.parquet"
    pl.DataFrame(
        [
            {"failed": True, "dim": 1, "loss_fn": "l2_divergence", "trial_id": 0},
            {"failed": False, "dim": 1, "loss_fn": "l2_divergence", "trial_id": 1},
        ]
    ).write_parquet(path)
    rows = load_trials(path)
    assert [r["trial_id"] for r in rows] == [1]
    assert list(cells(rows)) == [(1, "l2_divergence")]


def test_cells_group_by_dim_and_loss():
    rows = [
        make_row(dim=1, loss_fn="l2_divergence"),
        make_row(dim=1, loss_fn="cs_divergence"),
        make_row(dim=2, loss_fn="l2_divergence"),
    ]
    assert set(cells(rows)) == {
        (1, "l2_divergence"),
        (1, "cs_divergence"),
        (2, "l2_divergence"),
    }


# --- rebuilding a stored mixture --------------------------------------------


def test_drift_within_tolerance_is_absorbed():
    """``GaussianMixture`` validates sum-to-one far tighter than any
    ``feasibility_tolerance``, so a feasible result must still reconstruct."""
    gm = rebuild(gm_params([0.5, 0.505]), tolerance=TOL)
    assert float(gm.weights.detach().sum()) == pytest.approx(1.0)


def test_drift_beyond_tolerance_is_refused_not_repaired():
    with pytest.raises(ValueError, match="off the simplex"):
        rebuild(gm_params([0.2, 0.3]), tolerance=TOL)


def test_negative_weight_beyond_tolerance_is_refused():
    with pytest.raises(ValueError, match="off the simplex"):
        rebuild(gm_params([-0.2, 1.2]), tolerance=TOL)


def test_simplex_drift_reports_both_directions():
    drift, negative = simplex_drift(gm_params([-0.1, 1.05]))
    assert drift == pytest.approx(-0.05, abs=1e-6)
    assert negative == pytest.approx(-0.1, abs=1e-6)
    assert simplex_drift(gm_params([0.5, 0.5]))[1] == 0.0


# --- picking the iterate across initialisations ------------------------------


def test_best_key_prefers_feasible_then_lowest_divergence():
    """The rule `_keep_best` applies within a run, used across runs by `src.refine`."""
    feasible_good = {"feasible": True, "objective": 0.2, "violation": 1e-9}
    feasible_bad = {"feasible": True, "objective": 0.9, "violation": 1e-9}
    infeasible_better_divergence = {
        "feasible": False,
        "objective": 0.01,
        "violation": 0.5,
    }
    infeasible_less_violating = {"feasible": False, "objective": 9.0, "violation": 0.1}

    ranked = sorted(
        [
            feasible_bad,
            infeasible_better_divergence,
            feasible_good,
            infeasible_less_violating,
        ],
        key=best_key,
    )

    # every feasible iterate outranks every infeasible one, however good its divergence
    assert ranked[:2] == [feasible_good, feasible_bad]
    # and among infeasible ones it is the violation that decides, not the divergence
    assert ranked[2] is infeasible_less_violating


def test_an_off_simplex_final_no_longer_disqualifies_a_trial():
    """A replay needs the trial's hyperparameters, not its stored mixtures.

    While refine continued a stored mixture, a result off the simplex
    (KNOWN_ISSUES.md section 3) made a trial unusable. Re-running reads only the
    hyperparameter columns, which are always readable, so the same row is now fine.
    """
    row = make_row(finals=[gm_params([0.2, 0.3]), gm_params([-0.5, 1.9])])
    plan = plan_cell([row], make_search(), make_base(), **PLAN_KW)

    assert plan["row"] is row
    assert plan["selected_by"] == "feasible"


def test_a_trial_with_no_stored_finals_is_still_refinable():
    """Same reason: `finals` is not read at all on the replay path."""
    plan = plan_cell([make_row(finals=[])], make_search(), make_base(), **PLAN_KW)
    assert plan["spec"].lr_primal == make_row()["lr_primal"]


# --- the convergence test a refinement stops on ------------------------------
#
# ``_divergence_settled`` lives in ``src.training`` (the stop happens inside the loop)
# but exists for ``src.refine``, and it is a pure function, so it is tested here rather
# than in the slow training suites.


def test_a_settled_divergence_counts_as_converged():
    assert _divergence_settled([1.0] * 20, window=10, min_abs_change=1e-5)


def test_a_still_improving_divergence_does_not():
    falling = [1.0 - 0.01 * i for i in range(20)]
    assert not _divergence_settled(falling, window=10, min_abs_change=1e-5)


def test_a_rising_divergence_counts_as_still_moving():
    rising = [1.0 + 0.01 * i for i in range(20)]
    assert not _divergence_settled(rising, window=10, min_abs_change=1e-5)


def test_a_converged_but_noisy_run_is_detected():
    """The pairwise test demands near bit-exact repetition, so real noise defeats it
    and the run burns its whole cap; comparing window means does not."""
    import random

    random.seed(0)
    noisy = [0.01 * (1 + 0.005 * random.uniform(-1, 1)) for _ in range(40)]
    assert _divergence_settled(noisy, window=10, min_abs_change=1e-5)
    assert not _loss_stagnated(noisy, window=10)


def test_window_means_beat_endpoints_on_an_oscillation():
    """An oscillation sampled an even number of steps apart looks identical at its two
    endpoints however wide it swings; the means still see it settled correctly."""
    oscillating = [1.0 + 0.2 * (-1) ** i for i in range(40)]
    assert _divergence_settled(oscillating, window=10, min_abs_change=1e-5)


def test_the_test_needs_two_full_windows_before_it_can_fire():
    assert not _divergence_settled([1.0] * 19, window=10, min_abs_change=1e-5)
    assert _divergence_settled([1.0] * 20, window=10, min_abs_change=1e-5)


def test_a_zero_window_never_converges():
    """The manifest convention that ``stagnation_window: 0`` means no early stop."""
    assert not _divergence_settled([1.0] * 100, window=0, min_abs_change=1e-5)


def test_the_settled_test_is_opt_in():
    """Every existing experiment and search must keep the pairwise plateau test."""
    assert TrainingConfig().min_abs_change is None
    config = TrainingConfig(stagnation_window=10)
    creeping = [1.0 - 1e-5 * i for i in range(40)]
    assert not _should_stop(creeping, config, rel_tol=1e-6)
    assert _should_stop(creeping, replace(config, min_abs_change=1e-3), rel_tol=1e-6)


# --- keeping the best iterate ------------------------------------------------


def _cfg(**kw):
    return TrainingConfig(
        hard_constraints={"sum_one": None}, feasible_tolerance=1e-2, **kw
    )


def _offer(best, cfg, divs, viols):
    """Replay a run through _keep_best, one step at a time."""
    gm = rebuild(gm_params([0.5, 0.5]), tolerance=TOL)
    d, c = [], {"sum_one": []}
    for x, v in zip(divs, viols):
        d.append(x)
        c["sum_one"].append(v)
        _keep_best(best, cfg, gm, d, c)
    return best


def test_best_keeps_the_lowest_divergence_among_feasible_steps():
    best = _offer({}, _cfg(), [0.5, 0.2, 0.3], [1e-3, 1e-3, 1e-3])
    assert best["step"] == 1
    assert best["divergence"] == 0.2
    assert best["feasible"] is True


def test_a_feasible_step_beats_a_lower_infeasible_one():
    """The whole point: the run's best divergence is often off the constraint set."""
    best = _offer({}, _cfg(), [0.1, 0.4], [5.0, 1e-3])
    assert best["step"] == 1
    assert best["divergence"] == 0.4
    assert best["feasible"] is True


def test_the_last_step_does_not_win_by_being_last():
    """The failure this exists for: the run drifts back out and ends worse."""
    best = _offer({}, _cfg(), [0.5, 0.2, 0.3], [1e-3, 1e-3, 5.0])
    assert best["step"] == 1
    assert best["feasible"] is True


def test_with_nothing_feasible_the_least_violating_step_is_kept():
    best = _offer({}, _cfg(), [0.1, 0.4], [5.0, 2.0])
    assert best["step"] == 1
    assert best["violation"] == 2.0
    assert best["feasible"] is False


def test_the_untrained_start_is_never_the_best():
    """Step 0 sits on the simplex, so "feasible first" would otherwise always pick it."""
    best = _offer({}, _cfg(), [0.1, 0.4], [1e-3, 5.0])
    assert best["step"] == 1
    assert best["feasible"] is False


def test_keeping_the_best_is_opt_in():
    assert TrainingConfig().feasible_tolerance is None
    best = _offer({}, TrainingConfig(hard_constraints={"sum_one": None}), [0.5], [1e-3])
    assert best == {}


# --- trimming the padding ----------------------------------------------------


def test_trim_drops_the_padding_a_stopped_run_leaves():
    """``n_steps`` is a cap here, so a converged run would otherwise carry hundreds of
    repeats of its last value and bury the real curve."""
    from src.training import TrainingHistory

    history = TrainingHistory(
        divergence=[0.3, 0.2, 0.2, 0.2],
        normalized_divergence=[0.1] * 4,
        augmented_loss=[0.4] * 4,
        mean_mahalanobis=[0.0] * 4,
        cov_riemannian=[0.0] * 4,
        steps_run=2,
        constraint_violations={"sum_one": [1.0, 0.5, 0.5, 0.5]},
        penalty_coefficients={"sum_one": [1.0, 2.0, 2.0, 2.0]},
    )
    trim(history)
    assert history.divergence == [0.3, 0.2]
    assert history.constraint_violations["sum_one"] == [1.0, 0.5]
    assert history.penalty_coefficients["sum_one"] == [1.0, 2.0]
    assert len(history.augmented_loss) == 2


# --- rebuilding the configuration -------------------------------------------


def test_loss_column_maps_back_to_the_manifest_name():
    """The Parquet stores ``loss_fn.__name__``; the manifests use the short name."""
    assert SHORT_LOSS["l2_divergence"] == "l2"
    assert SHORT_LOSS["cs_divergence"] == "cs"
    assert SHORT_LOSS["jr2_divergence"] == "jr2"


def test_params_of_recovers_every_knob_including_lambdas():
    params = params_of(make_row(), make_base())
    assert params["lr_primal"] == 0.01
    assert params["lr_dual"] == 0.02
    assert params["lambda_first_moment"] == 2.0


def test_refine_spec_is_one_cell_all_inits_that_stops_on_convergence():
    """The search's ``stagnation_window: 0`` keeps trial budgets comparable; a
    refinement is not competing with anything and must not inherit it.

    ``n_inits`` *is* inherited, and from the row rather than the manifest: the replay
    reruns every initialisation the trial averaged over -- including when a
    `--n-inits` override at search time made that differ from the spec."""
    search = make_search(stagnation_window=0, n_inits=2)
    cell, spec = refine_spec(
        make_row(n_inits=7),
        search,
        make_base(),
        max_steps=1000,
        stagnation_window=10,
    )
    assert cell.dims == [1]
    assert cell.loss_fns == ["l2"]
    assert cell.n_inits == 7
    assert spec.n_steps == 1000  # a cap, not a target
    assert spec.stagnation_window == 10
    assert spec.lr_primal == 0.01


def test_a_zero_window_restores_the_fixed_budget():
    """The manifest convention: 0 means no early stop, so spend the whole cap."""
    _, spec = refine_spec(
        make_row(),
        make_search(),
        make_base(),
        max_steps=300,
        stagnation_window=0,
    )
    assert spec.stagnation_window == 300  # trial_spec maps 0 -> n_steps


# --- the output rows --------------------------------------------------------


def replayed_target(k_target: int = 5, dim: int = 1) -> dict:
    """The target ``run_grid`` regenerates, in the stored-struct shape.

    ``check_target`` refuses a replay whose target is not the one the trial was scored
    against, so a stub row must carry the very mixture the seed produces.
    """
    from gmtorch import GaussianMixture

    from src.training import extract_gm_params

    return extract_gm_params(
        GaussianMixture.random(n_components=k_target, dim=dim, seed=0)
    )


def stub_history(config, divergence=0.4, best_step=3, best_divergence=0.35):
    """A `run_fn` result with no optimisation in it.

    `best` is kept consistent with the curve -- a real run records
    `best["divergence"]` *as* `divergence[best_step]`, and `headline` reads the curve,
    so a stub where the two disagree would test nothing real.
    """
    from src.training import TrainingHistory

    n = config.n_steps
    curve = [divergence] * n
    curve[best_step] = best_divergence
    return TrainingHistory(
        divergence=curve,
        normalized_divergence=[0.1] * n,
        mean_mahalanobis=[0.0] * n,
        cov_riemannian=[0.0] * n,
        nise=[0.1] * n,
        augmented_loss=list(curve),
        steps_run=n,
        constraint_violations={"sum_one": [1e-6] * n, "first_moment": [0.2] * n},
        penalty_coefficients={"sum_one": [4.0] * n},
        all_final_params=[gm_params([0.5, 0.5])],
        best={
            "step": best_step,
            "divergence": best_divergence,
            "objective": best_divergence,
            "violation": 1e-6,
            "feasible": True,
            "params": gm_params([0.5, 0.5]),
        },
    )


def test_refined_rows_carry_provenance_on_top_of_the_search_schema(monkeypatch):
    """The per-cell schema must stay what the search writes, so readers still work."""
    from pathlib import Path

    monkeypatch.setattr(
        ExperimentSpec,
        "run_fn",
        property(lambda self: lambda gm, target, loss_fn, config: stub_history(config)),
    )

    search = make_search(n_inits=2)
    base = make_base()
    row_in = make_row(constraints=hard(1e-6), target=replayed_target())
    plan = plan_cell([row_in], search, base, **PLAN_KW)
    rows = refine_cell(plan, search, Path("data/grid_search/search.parquet"))

    assert len(rows) == 1
    row = rows[0]
    # provenance
    assert row["source_trial_id"] == 0
    assert row["source_final_divergence"] == 0.5
    assert row["selected_by"] == "feasible"
    assert row["max_steps"] == 20
    assert row["stagnation_window"] == 5
    assert row["min_change"] == pytest.approx(1e-5)
    assert row["feasible"] is True
    # the stub spent the whole cap, so this run did not converge
    assert row["converged"] is False
    # the row describes the best iterate of a named init, not the last step
    assert row["final_from"] == "best"
    assert row["best_step"] == 3
    assert row["best_init"] in (0, 1)
    assert row["final_divergence"] == pytest.approx(0.35)
    assert row["best_violation"] == pytest.approx(1e-6)
    # every initialisation was replayed, and each is accounted for
    assert row["n_inits"] == 2
    assert [entry["init"] for entry in row["init_summary"]] == [0, 1]
    assert row["init_summary"][row["best_init"]]["best_divergence"] == pytest.approx(
        0.35
    )
    # the search's own per-cell schema, unchanged
    for column in (
        "divergence",
        "normalized_divergence",
        "augmented_loss",
        "constraints",
        "penalties",
        "steps_run",
        "final_divergence",
        "target",
        "finals",
        "dim",
        "loss_fn",
        "trial_id",
        "searched",
        "failed",
        "error",
    ):
        assert column in row
    assert row["n_steps"] == 20  # the cap, carried onto the cell


def test_every_final_column_describes_the_same_step(monkeypatch):
    """They used to disagree: `final_divergence` was the best iterate while the three
    moment columns fell out of `rows_for_trial` as last-step values."""
    from pathlib import Path

    def run(gm, target, loss_fn, config):
        n = config.n_steps
        history = stub_history(config)
        # make every curve differ per step, so reading the wrong one is visible
        history.divergence = [1.0 / (i + 1) for i in range(n)]
        history.normalized_divergence = [10.0 / (i + 1) for i in range(n)]
        history.mean_mahalanobis = [100.0 / (i + 1) for i in range(n)]
        history.cov_riemannian = [1000.0 / (i + 1) for i in range(n)]
        history.nise = [10000.0 / (i + 1) for i in range(n)]
        history.best["divergence"] = history.divergence[3]
        history.best["objective"] = history.divergence[3]
        return history

    monkeypatch.setattr(ExperimentSpec, "run_fn", property(lambda self: run))

    search = make_search(n_inits=1)
    plan = plan_cell(
        [make_row(constraints=hard(1e-6), target=replayed_target())],
        search,
        make_base(),
        **PLAN_KW,
    )
    row = refine_cell(plan, search, Path("data/grid_search/search.parquet"))[0]

    step = row["best_step"]
    assert step == 3
    assert row["final_divergence"] == pytest.approx(1.0 / (step + 1))
    assert row["final_normalized_divergence"] == pytest.approx(10.0 / (step + 1))
    assert row["final_mean_mahalanobis"] == pytest.approx(100.0 / (step + 1))
    assert row["final_cov_riemannian"] == pytest.approx(1000.0 / (step + 1))
    assert row["final_nise"] == pytest.approx(10000.0 / (step + 1))


def test_final_last_reports_the_last_step_instead(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(
        ExperimentSpec,
        "run_fn",
        property(lambda self: lambda gm, target, loss_fn, config: stub_history(config)),
    )

    search = make_search(n_inits=1)
    plan = plan_cell(
        [make_row(constraints=hard(1e-6), target=replayed_target())],
        search,
        make_base(),
        **{**PLAN_KW, "final_from": "last"},
    )
    row = refine_cell(plan, search, Path("data/grid_search/search.parquet"))[0]

    assert row["final_from"] == "last"
    assert row["best_step"] == row["steps_run"] - 1
    assert row["final_divergence"] == pytest.approx(0.4)  # the curve, not best=0.35


def test_a_replay_whose_target_moved_is_refused(monkeypatch):
    """The one check standing between "same problem" and a silently different one."""
    from pathlib import Path

    monkeypatch.setattr(
        ExperimentSpec,
        "run_fn",
        property(lambda self: lambda gm, target, loss_fn, config: stub_history(config)),
    )

    search = make_search(n_inits=1)
    # a stored target that is not what this seed and k_target regenerate
    plan = plan_cell(
        [make_row(constraints=hard(1e-6), target=gm_params([0.5, 0.5], mean=7.0))],
        search,
        make_base(),
        **PLAN_KW,
    )
    with pytest.raises(ValueError, match="regenerated target differs"):
        refine_cell(plan, search, Path("data/grid_search/search.parquet"))


def test_an_infeasible_fallback_is_recorded_as_such(monkeypatch):
    from pathlib import Path

    from src.training import TrainingHistory

    def fake_run(reduced_gm, target_gm, loss_fn, config):
        n = config.n_steps
        return TrainingHistory(
            divergence=[0.4] * n,
            normalized_divergence=[0.1] * n,
            mean_mahalanobis=[0.0] * n,
            cov_riemannian=[0.0] * n,
            augmented_loss=[0.4] * n,
            steps_run=n,
            constraint_violations={"sum_one": [5.0] * n, "first_moment": [0.2] * n},
            penalty_coefficients={},
            all_final_params=[gm_params([0.5, 0.5])],
            best={
                "step": 2,
                "divergence": 0.4,
                "objective": 0.4,
                "violation": 5.0,
                "feasible": False,
                "params": gm_params([0.5, 0.5]),
            },
        )

    monkeypatch.setattr(ExperimentSpec, "run_fn", property(lambda self: fake_run))

    search, base = make_search(n_inits=1), make_base()
    plan = plan_cell(
        [make_row(constraints=hard(5.0), target=replayed_target())],
        search,
        base,
        **PLAN_KW,
    )
    row = refine_cell(plan, search, Path("s.parquet"))[0]
    assert plan["selected_by"] == "infeasible"
    assert row["selected_by"] == "infeasible"
    assert row["feasible"] is False  # recomputed on the refined run's own violations
