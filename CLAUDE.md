# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Research code for **Gaussian Mixture (GM) reduction** — compressing a large GM into a smaller one by minimising a divergence, optionally subject to moment-matching constraints. This is a master's thesis project at KIT.
It defines different training loops for reducing the number of components in an objective GM, and measuring the effect of this reduction via different divergences.
Each script defines a different experiment where we sweep over different dimensions and divergences, and use different constraints on each of the scripts.
The main goal is to understand the effect of constraints and obtain the best possible reduction results.
The measure of the correctness of results can be done in terms of divergence, information theoretic measure, and conservation of central moments.

The project depends on a local sibling package `gmtorch` (at `../gmtorch/`) which provides the `GaussianMixture` class, divergence functions, and the `GmOptimizer` / constraint specs. The package is installed as an editable dependency via `uv`.

## Environment setup

```bash
uv sync                 # install dependencies (including local gmtorch)
python setup_dirs.py    # create data/ and figures/ subdirectories from dirs.json
```

## Running scripts and tests

```bash
# Run all tests
uv run pytest

# Run a single test
uv run pytest tests/test_training.py::test_same_k_different_starts_converges_to_zero

# Run an experiment script (scripts import from src/ directly, not as a package)
cd src && uv run python optimizer_training_weights_constraints.py

# Plot results from all saved experiment runs
cd src && uv run python plot_training_results.py
```

Scripts in `src/` use bare imports (`from training import ...`, `from experiment_utils import ...`) so they must be run from the `src/` directory.

## Architecture

**`src/training.py`** — core training loop. `run_training` uses Adam + Cooper's constrained optimisation; `run_training_without_roll` uses LBFGS for the primal step. Both accept a `TrainingConfig` (hard/soft constraints, learning rates, steps) and return a `TrainingHistory` (divergence, augmented loss, per-constraint violations per step).

**`src/experiment_utils.py`** — shared helpers used by all experiment scripts: `run_grid` sweeps over `(dim, loss_fn)` pairs with multiple random initialisations and averages `TrainingHistory`; `plot_loss_grid` and `plot_all_constraints_grid` generate the standard figures.

**`src/optimizer_training_*.py`** — individual experiment scripts. Each defines a `make_config(dim)` factory, runs `run_grid`, pickles results to `data/<subdir>/`, and follows a naming convention (`STEM`, `SUBDIR`, `TITLE`).

**`src/plot_training_results.py`** — standalone script that loads every `.pkl` under `data/` and regenerates all figures into the mirrored `figures/` tree.

**`src/plot_constraint_search_results.py`** — plots results from the constraint-search experiment stored in `data/constraint_search_results.parquet`.

**`tests/`** — integration tests that verify convergence and zero-loss behaviour. Fixtures are built with `tests/utils.make_diagonal_gmm`.

## Data and output layout

`dirs.json` is the authoritative list of subdirectories under `data/` and `figures/`. Run `setup_dirs.py` to materialise them. Experiment pickle files mirror the `data/<subdir>/` layout into `figures/<subdir>/` for plots.
Just edit `dirs.json` and run `setup_dirs.py` to add new experiment subdirectories.

## Key dependencies

- `gmtorch` (local editable) — `GaussianMixture`, divergences (`l2_divergence`, `cs_divergence`, `jr2_divergence`), `GmOptimizer`, constraint specs (`sum_to_one_hard/soft`, `weights_positive_hard/soft`, `first_moment_match_soft`, etc.)
- `cooper` — constrained optimisation framework used for Lagrangian / Augmented Lagrangian formulations
- `torch` — autograd and optimisers (Adam, LBFGS)
