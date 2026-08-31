"""Unit tests for the grid-search machinery in ``src.grid_search``.

Everything here is pure manifest/grid bookkeeping — parsing, axis pruning, trial
expansion, parameter resolution and the failure path. Nothing trains, so nothing
asserts convergence and the whole file runs in milliseconds. Actual optimisation
behaviour is covered by ``tests/test_training*.py``.
"""

from dataclasses import replace

import pytest

from src.experiments import ExperimentSpec, load_experiments
from src.grid_search import expand_trials, run_search
from src.search_core import (
    PENALTY_AXES,
    SPEC_AXES,
    SearchSpec,
    build_axes,
    load_searches,
    resolve_params,
    searched_columns,
    trial_spec,
    with_lambdas,
)

FULL_GRID = {
    "lr_primal": [0.001, 0.01],
    "lr_dual": [0.01, 0.1],
    "max_iter": [5, 10],
    "history_size": [5, 10],
    "penalty_coefficient": [0.1, 1.0],
    "penalty_growth_factor": [1.0, 1.05],
    "penalty_violation_tolerance": [1e-4, 1e-2],
    "lambda": [0.5, 1.0],
}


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
    overrides.setdefault("grid", dict(FULL_GRID))
    return SearchSpec(name="search", base="base", **overrides)


# --- manifest ---------------------------------------------------------------


def test_manifest_parses_and_every_base_resolves():
    searches = load_searches()
    experiments = load_experiments()
    assert searches, "search.yaml declares no searches"
    for name, search in searches.items():
        assert search.base in experiments, f"{name}: unknown base {search.base!r}"
        assert search.stem, f"{name}: stem defaulted to nothing"


def test_manifest_axes_all_apply_to_their_base():
    """Every declared axis survives pruning — no manifest entry is dead weight."""
    experiments = load_experiments()
    for name, search in load_searches().items():
        _, dropped = build_axes(search, experiments[search.base])
        assert not dropped, f"{name}: pruned axes {dropped}"


def test_unknown_axis_rejected():
    with pytest.raises(ValueError, match="unknown grid axis"):
        SearchSpec(name="s", base="b", grid={"lr_primal": [1], "momentum": [0.9]})


def test_stem_defaults_to_name():
    assert SearchSpec(name="my_search", base="b").stem == "my_search"


# --- pruning ----------------------------------------------------------------


def test_no_axes_pruned_when_all_apply():
    kept, dropped = build_axes(make_search(), make_base())
    assert set(kept) == set(FULL_GRID)
    assert dropped == {}


def test_lambda_pruned_without_soft_constraints():
    base = make_base(constraints={"sum_one": {"type": "sum_to_one", "kind": "hard"}})
    kept, dropped = build_axes(make_search(), base)
    assert "lambda" not in kept
    assert "lambda" in dropped


def test_lr_dual_pruned_without_hard_constraints():
    base = make_base(
        constraints={"first_moment": {"type": "first_moment", "kind": "soft"}},
        augmented=False,
    )
    kept, dropped = build_axes(make_search(), base)
    assert "lr_dual" not in kept
    assert "lr_dual" in dropped


def test_lbfgs_axes_pruned_for_adam():
    kept, dropped = build_axes(make_search(), make_base(solver="adam"))
    assert "max_iter" not in kept and "history_size" not in kept
    assert "max_iter" in dropped and "history_size" in dropped


def test_penalty_pruned_when_not_augmented():
    kept, dropped = build_axes(make_search(), make_base(augmented=False))
    assert "penalty_coefficient" not in kept
    assert "penalty_coefficient" in dropped


def test_whole_penalty_schedule_pruned_when_not_augmented():
    search = make_search(
        grid={
            "penalty_coefficient": [0.1, 1.0],
            "penalty_growth_factor": [1.0, 1.05],
            "penalty_violation_tolerance": [1e-4, 1e-2],
        }
    )
    kept, dropped = build_axes(search, make_base(augmented=False))
    assert kept == {}
    assert set(dropped) == set(PENALTY_AXES)


def test_violation_tolerance_pruned_when_rho_never_grows():
    """With growth pinned at 1.0 the schedule is off, so its tolerance does nothing."""
    search = make_search(
        grid={
            "penalty_growth_factor": [1.0],
            "penalty_violation_tolerance": [1e-4, 1e-2],
        }
    )
    kept, dropped = build_axes(search, make_base())
    assert "penalty_violation_tolerance" not in kept
    assert "penalty_violation_tolerance" in dropped


def test_violation_tolerance_kept_when_rho_grows():
    search = make_search(
        grid={
            "penalty_growth_factor": [1.0, 1.05],
            "penalty_violation_tolerance": [1e-4, 1e-2],
        }
    )
    kept, dropped = build_axes(search, make_base())
    assert set(kept) == {"penalty_growth_factor", "penalty_violation_tolerance"}
    assert dropped == {}


def test_violation_tolerance_pruned_when_the_base_holds_rho_constant():
    """growth is not searched and the base leaves it at 1.0 -> the tolerance is dead."""
    search = make_search(grid={"penalty_violation_tolerance": [1e-4, 1e-2]})
    kept, dropped = build_axes(search, make_base(penalty_growth_factor=1.0))
    assert kept == {}
    assert "penalty_violation_tolerance" in dropped

    kept, dropped = build_axes(search, make_base(penalty_growth_factor=1.05))
    assert set(kept) == {"penalty_violation_tolerance"}
    assert dropped == {}


def test_per_constraint_lambda_becomes_one_axis_each():
    base = make_base(
        constraints={
            "first_moment": {"type": "first_moment", "kind": "soft"},
            "second_moment": {"type": "second_moment", "kind": "soft"},
        },
        augmented=False,
    )
    search = make_search(
        grid={"lambda": {"first_moment": [0.5, 1.0], "second_moment": [1.0, 2.0, 3.0]}}
    )
    kept, dropped = build_axes(search, base)
    assert kept == {
        "lambda_first_moment": [0.5, 1.0],
        "lambda_second_moment": [1.0, 2.0, 3.0],
    }
    assert dropped == {}


def test_per_constraint_lambda_for_a_hard_constraint_is_pruned():
    search = make_search(grid={"lambda": {"sum_one": [0.5]}})
    kept, dropped = build_axes(search, make_base())
    assert kept == {}
    assert "lambda_sum_one" in dropped


# --- expansion --------------------------------------------------------------


def test_product_size():
    kept, _ = build_axes(make_search(), make_base())
    trials = expand_trials(kept)
    assert len(trials) == 2**8
    assert all(set(t) == set(kept) for t in trials)


def test_max_trials_is_capped_and_deterministic():
    kept, _ = build_axes(make_search(), make_base())
    first = expand_trials(kept, max_trials=7, seed=3)
    second = expand_trials(kept, max_trials=7, seed=3)
    assert len(first) == 7
    assert first == second
    assert first != expand_trials(kept, max_trials=7, seed=4)


def test_max_trials_above_grid_size_is_a_noop():
    kept, _ = build_axes(make_search(), make_base())
    assert len(expand_trials(kept, max_trials=10_000)) == 2**8


def test_searched_columns_fans_out_flat_lambda():
    base = make_base(
        constraints={
            "sum_one": {"type": "sum_to_one", "kind": "hard"},
            "first_moment": {"type": "first_moment", "kind": "soft"},
            "second_moment": {"type": "second_moment", "kind": "soft"},
        }
    )
    kept, _ = build_axes(make_search(grid={"lambda": [0.5, 1.0]}), base)
    assert searched_columns(kept, base) == [
        "lambda_first_moment",
        "lambda_second_moment",
    ]


# --- parameter resolution ---------------------------------------------------


def test_resolve_params_fills_unsearched_knobs_from_the_base():
    base = make_base()
    params = resolve_params(base, {"lr_primal": 0.5})
    assert params["lr_primal"] == 0.5
    assert params["lr_dual"] == base.lr_dual
    assert params["max_iter"] == base.max_iter
    assert params["lambda_first_moment"] == 2.0  # the base's declared lambda
    assert set(SPEC_AXES) <= set(params)


def test_flat_lambda_fans_out_to_every_soft_constraint():
    base = make_base(
        constraints={
            "sum_one": {"type": "sum_to_one", "kind": "hard"},
            "first_moment": {"type": "first_moment", "kind": "soft"},
            "second_moment": {"type": "second_moment", "kind": "soft"},
        }
    )
    params = resolve_params(base, {"lambda": 7.0})
    assert params["lambda_first_moment"] == 7.0
    assert params["lambda_second_moment"] == 7.0
    assert "lambda_sum_one" not in params


def test_with_lambdas_patches_soft_only_and_does_not_mutate():
    base = make_base()
    original = {k: dict(v) for k, v in base.constraints.items()}
    patched = with_lambdas(base.constraints, {"lambda_first_moment": 9.0})
    assert patched["first_moment"]["lambda"] == 9.0
    assert patched["sum_one"] == original["sum_one"]
    assert base.constraints == original, "input constraints were mutated"


def test_trial_spec_applies_budget_and_params():
    base = make_base()
    search = make_search(n_steps=5, dims=[2], loss_fns=["cs"])
    spec = trial_spec(base, search, resolve_params(base, {"lr_dual": 0.42}))
    assert spec.n_steps == 5
    assert spec.dims == [2]
    assert spec.loss_fns == ["cs"]
    assert spec.lr_dual == 0.42
    assert spec.solver == base.solver


def test_stagnation_window_zero_disables_early_stopping():
    """A window of n_steps can never fire: _loss_stagnated needs 2 * window samples."""
    spec = trial_spec(
        make_base(),
        make_search(n_steps=5, stagnation_window=0),
        resolve_params(make_base(), {}),
    )
    assert spec.stagnation_window == spec.n_steps

    kept = trial_spec(
        make_base(),
        make_search(n_steps=5, stagnation_window=2),
        resolve_params(make_base(), {}),
    )
    assert kept.stagnation_window == 2


# --- failure isolation ------------------------------------------------------


def test_a_crashing_trial_is_recorded_and_the_sweep_continues(monkeypatch):
    """A trial that raises must not abort the sweep (KNOWN_ISSUES.md: cholesky crashes)."""

    def boom(*args, **kwargs):
        raise RuntimeError("cholesky exploded")

    monkeypatch.setattr("src.search_core.run_grid", boom)
    base = make_base()
    search = make_search(grid={"lr_primal": [0.001, 0.01]}, dims=[1], loss_fns=["l2"])

    rows = run_search(search, base)

    assert len(rows) == 2  # 2 trials x 1 dim x 1 loss
    assert all(r["failed"] for r in rows)
    assert all("cholesky exploded" in r["error"] for r in rows)
    assert all(r["divergence"] == [] and r["steps_run"] is None for r in rows)
    assert [r["trial_id"] for r in rows] == [0, 1]
