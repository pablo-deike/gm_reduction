"""Unit tests for the Optuna driver in ``src.optuna_search``.

Pure bookkeeping only — suggestion mapping, range/lambda disambiguation, the
constraint vector, and the study loop with the training call stubbed out. Nothing
trains, so nothing asserts convergence and the file runs in milliseconds. Actual
optimisation behaviour is covered by ``tests/test_training*.py``.
"""

from dataclasses import replace

import optuna
import pytest

from src.experiments import ExperimentSpec
from src.grid_search import expand_trials
from src.optuna_search import (
    INFEASIBLE,
    _constraints_of,
    best_feasible,
    make_sampler,
    run_search,
    suggest,
)
from src.search_core import SearchSpec, build_axes, is_range

optuna.logging.set_verbosity(optuna.logging.WARNING)


def make_base(**overrides) -> ExperimentSpec:
    """A minimal ExperimentSpec with one hard and one soft constraint."""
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
        solver="lbfgs",
        augmented=True,
    )
    return replace(spec, **overrides) if overrides else spec


def make_search(**overrides) -> SearchSpec:
    overrides.setdefault("grid", {"lr_primal": [0.001, 0.01]})
    return SearchSpec(name="search", base="base", **overrides)


def fixed(params: dict) -> optuna.trial.FixedTrial:
    return optuna.trial.FixedTrial(params)


# --- is_range ---------------------------------------------------------------


def test_is_range_distinguishes_ranges_from_value_lists():
    assert is_range({"low": 0.1, "high": 1.0})
    assert not is_range([0.1, 1.0])
    # the per-constraint lambda map is a dict too, but has no `low`
    assert not is_range({"first_moment": [0.1, 1.0]})


# --- suggest ----------------------------------------------------------------


def test_list_axis_becomes_a_categorical_choice():
    assert suggest(fixed({"lr_primal": 0.01}), "lr_primal", [0.001, 0.01]) == 0.01


def test_float_range_becomes_suggest_float():
    value = suggest(
        fixed({"lr_dual": 0.5}), "lr_dual", {"low": 1e-4, "high": 1.0, "log": True}
    )
    assert isinstance(value, float)
    assert value == 0.5


def test_int_bounded_range_becomes_suggest_int():
    """max_iter / history_size are ints and must stay ints, not become floats."""
    value = suggest(fixed({"max_iter": 7}), "max_iter", {"low": 5, "high": 20})
    assert isinstance(value, int)
    assert value == 7


def test_log_flag_is_honoured():
    """A log range must actually be sampled log-uniformly, not uniformly."""
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(
        lambda t: suggest(t, "lr", {"low": 1e-6, "high": 1.0, "log": True}),
        n_trials=40,
    )
    values = [t.params["lr"] for t in study.trials]
    # Under a uniform prior over [1e-6, 1] almost nothing lands below 0.01;
    # log-uniform puts roughly two-thirds of its mass there.
    assert sum(v < 0.01 for v in values) > len(values) / 3


# --- axes -------------------------------------------------------------------


def test_range_axis_survives_build_axes():
    search = make_search(grid={"lr_dual": {"low": 1e-4, "high": 1.0, "log": True}})
    kept, dropped = build_axes(search, make_base())
    assert kept == {"lr_dual": {"low": 1e-4, "high": 1.0, "log": True}}
    assert dropped == {}


def test_flat_lambda_range_covers_every_soft_constraint():
    """`lambda: {low, high}` is one range, not a per-constraint map."""
    search = make_search(grid={"lambda": {"low": 0.1, "high": 10.0}})
    kept, _ = build_axes(search, make_base())
    assert kept == {"lambda": {"low": 0.1, "high": 10.0}}


def test_per_constraint_lambda_range_splits_into_one_axis_each():
    base = make_base(
        constraints={
            "first_moment": {"type": "first_moment", "kind": "soft"},
            "second_moment": {"type": "second_moment", "kind": "soft"},
        },
        augmented=False,
    )
    search = make_search(
        grid={
            "lambda": {
                "first_moment": {"low": 0.1, "high": 10.0},
                "second_moment": [0.5, 1.0],
            }
        }
    )
    kept, _ = build_axes(search, base)
    assert kept == {
        "lambda_first_moment": {"low": 0.1, "high": 10.0},
        "lambda_second_moment": [0.5, 1.0],
    }


def test_growth_range_above_one_keeps_the_tolerance_axis():
    search = make_search(
        grid={
            "penalty_growth_factor": {"low": 1.0, "high": 1.3},
            "penalty_violation_tolerance": [1e-4, 1e-2],
        }
    )
    kept, dropped = build_axes(search, make_base())
    assert set(kept) == {"penalty_growth_factor", "penalty_violation_tolerance"}
    assert dropped == {}


def test_growth_range_capped_at_one_prunes_the_tolerance_axis():
    search = make_search(
        grid={
            "penalty_growth_factor": {"low": 0.5, "high": 1.0},
            "penalty_violation_tolerance": [1e-4, 1e-2],
        }
    )
    kept, dropped = build_axes(search, make_base())
    assert "penalty_violation_tolerance" in dropped
    assert "penalty_violation_tolerance" not in kept


def test_grid_driver_rejects_a_range_axis_by_name():
    search = make_search(
        grid={
            "lr_primal": [0.001],
            "lr_dual": {"low": 1e-4, "high": 1.0},
        }
    )
    kept, _ = build_axes(search, make_base())
    with pytest.raises(ValueError, match="lr_dual"):
        expand_trials(kept)


# --- constraints ------------------------------------------------------------


def _row(**violations) -> dict:
    kinds = {"sum_one": "hard", "positive": "hard", "first_moment": "soft"}
    return {
        "constraints": [
            {"name": n, "kind": kinds[n], "values": [9.0, v]}
            for n, v in violations.items()
        ],
        "failed": False,
        "final_divergence": 0.5,
    }


def test_only_hard_constraints_enter_the_constraint_vector():
    """A soft penalty is part of the objective, not a feasibility requirement."""
    row = _row(sum_one=0.5, positive=0.0, first_moment=99.0)
    assert _constraints_of(row, tolerance=0.1) == pytest.approx([0.4, -0.1])


def test_tolerance_shifts_so_that_non_positive_means_feasible():
    row = _row(sum_one=0.05)
    assert _constraints_of(row, tolerance=0.1)[0] < 0  # feasible
    assert _constraints_of(row, tolerance=0.01)[0] > 0  # not feasible


def test_sampler_is_unconstrained_when_the_base_has_no_hard_constraints():
    soft_only = make_base(
        constraints={"first_moment": {"type": "first_moment", "kind": "soft"}},
        augmented=False,
    )
    assert make_sampler(make_search(), soft_only, seed=0)._constraints_func is None
    assert (
        make_sampler(make_search(), make_base(), seed=0)._constraints_func is not None
    )


def test_unknown_sampler_is_rejected():
    with pytest.raises(ValueError, match="unknown sampler"):
        make_sampler(make_search(sampler="nope"), make_base(), seed=0)


# --- best_feasible ----------------------------------------------------------


def test_best_feasible_skips_lower_scoring_infeasible_trials():
    """The whole point: a great divergence off the simplex must not win."""
    # GridSampler so all three candidates are tried exactly once: this test is
    # about best_feasible's choice, not about sampling.
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.GridSampler({"x": [0, 1, 2]}),
    )

    def objective(trial):
        x = trial.suggest_categorical("x", [0, 1, 2])
        # x=0 scores best but is infeasible; x=1 is the best feasible one
        trial.set_user_attr("constraint", [[5.0, -1.0, -1.0][x]])
        return [0.1, 0.2, 0.3][x]

    study.optimize(objective, n_trials=3)
    best = best_feasible(study, n_hard=1)
    assert best is not None
    assert best.params["x"] == 1
    assert best.value == pytest.approx(0.2)


def test_best_feasible_is_none_when_nothing_is_feasible():
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.GridSampler({"x": [0, 1]}),
    )

    def objective(trial):
        trial.suggest_categorical("x", [0, 1])
        trial.set_user_attr("constraint", [1.0])
        return 0.1

    study.optimize(objective, n_trials=2)
    assert best_feasible(study, n_hard=1) is None


# --- study loop -------------------------------------------------------------


def _stub_rows(monkeypatch, sink):
    """Replace the training call with a canned row, recording what it was asked for."""

    def fake(search, base, trial_id, params, searched):
        sink.append((search.dims[0], search.loss_fns[0], trial_id))
        return [
            {
                **_row(sum_one=0.0, positive=0.0, first_moment=1.0),
                "dim": search.dims[0],
                "loss_fn": search.loss_fns[0],
                "trial_id": trial_id,
            }
        ]

    monkeypatch.setattr("src.optuna_search.run_one_trial", fake)


def test_one_study_per_dim_loss_cell(monkeypatch):
    calls: list = []
    _stub_rows(monkeypatch, calls)
    search = make_search(dims=[1, 2], loss_fns=["l2", "cs"])

    rows = run_search(search, make_base(), n_trials=3, seed=0)

    assert len(rows) == 4 * 3  # 2 dims x 2 losses x 3 trials
    assert {(d, loss) for d, loss, _ in calls} == {
        (1, "l2"),
        (1, "cs"),
        (2, "l2"),
        (2, "cs"),
    }
    # trial ids restart per study, i.e. each cell got its own sampler
    assert sorted(t for d, loss, t in calls if (d, loss) == (1, "l2")) == [0, 1, 2]


def test_rows_are_tagged_with_state_and_feasibility(monkeypatch):
    _stub_rows(monkeypatch, [])
    rows = run_search(
        make_search(dims=[1], loss_fns=["l2"]), make_base(), n_trials=2, seed=0
    )
    assert all(r["trial_state"] == "COMPLETE" for r in rows)
    assert all(r["feasible"] for r in rows)  # stub reports zero hard violations
    assert all(r["objective"] == 0.5 for r in rows)


def test_a_failed_trial_is_pruned_not_fatal(monkeypatch):
    """A crashing config must be recorded and skipped, never abort the study."""

    def fake(search, base, trial_id, params, searched):
        failed = trial_id == 1
        return [
            {
                "constraints": [],
                "failed": failed,
                "final_divergence": None if failed else 0.5,
                "dim": 1,
                "loss_fn": "l2",
                "trial_id": trial_id,
            }
        ]

    monkeypatch.setattr("src.optuna_search.run_one_trial", fake)
    rows = run_search(
        make_search(dims=[1], loss_fns=["l2"]), make_base(), n_trials=3, seed=0
    )

    assert len(rows) == 3  # the failed trial is still written out
    states = [r["trial_state"] for r in rows]
    assert states == ["COMPLETE", "PRUNED", "COMPLETE"]
    assert rows[1]["objective"] is None and rows[1]["feasible"] is False


def test_constraints_func_tolerates_a_pruned_trial(monkeypatch):
    """A pruned trial sets no constraint attr; the fallback keeps the sampler alive."""
    sampler = make_sampler(make_search(), make_base(), seed=0)
    trial = optuna.trial.create_trial(
        params={},
        distributions={},
        value=None,
        state=optuna.trial.TrialState.PRUNED,
    )
    assert sampler._constraints_func(trial) == [INFEASIBLE]
