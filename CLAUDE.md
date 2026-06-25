# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Maintenance

Whenever the architecture changes — new experiment scripts, new modules, changes to the training loop interface, new constraint types, or changes to the data/figures layout — update this file to reflect the new state before finishing the task.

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
uv run python src/optimizer_training_weights_constraints.py

# Plot results from all saved experiment runs
uv run python src/plot_training_results.py
```

## Architecture

**`src/training.py`** — core training loop. `run_training` uses Adam + Cooper's constrained optimisation; `run_training_without_roll` uses LBFGS for the primal step. Both accept a `TrainingConfig` (hard/soft constraints, learning rates, steps) and return a `TrainingHistory` (divergence, augmented loss, per-constraint violations per step).

**`src/experiment_utils.py`** — shared helpers used by all experiment scripts: `run_grid` sweeps over `(dim, loss_fn)` pairs with multiple random initialisations and averages `TrainingHistory`; `plot_loss_grid` and `plot_all_constraints_grid` generate the standard figures; `constraint_kinds_from_config` maps each constraint name to `"hard"`/`"soft"`. Constraint-violation plot titles show the LaTeX formula for the recorded violation (from `_CONSTRAINT_VIOLATION_FORMULAS`), choosing the hard or soft form via the `constraint_kinds` passed in (hard records an L1/relu magnitude, soft records the squared penalty).

**`src/optimizer_training_*.py`** — individual experiment scripts. All reduce K=5→K=2 over `DIMS=[1,2,3]` and `LOSS_FNS=[l2, jr2, cs]`. Six scripts share a fixed template; one (`constraint_search`) is structurally different.

**src/deep_trainings/** - contains deeper training runs (e.g. 1000 steps) for selected constraint types 

**`src/synthetic_data/`** — generators for the *input* ("original") mixtures fed to the GMR pipeline, each carrying the ground-truth moments (`true_mean`, `true_cov`) a moment-preserving reduction is scored against. Reduction/divergence/optimization logic is out of scope here (referenced only as an optional injected hook).
- `sample.py` — `SyntheticMixture` dataclass (the GM + `true_mean`/`true_cov` from `gm.expectation()`/`gm.covariance()` + free-form `metadata`); `to_dict()` serialises via `extract_gm_params` so it pickles like experiment results.
- `structured_sampler.py` — `sample_structured_mixture(order, dim, separation, anisotropy, weight_imbalance, seed)`, the *controllable* generator with one knob per reducer-stressing property (separation = inter-mean distance in component-std units; anisotropy = covariance condition number; weight_imbalance = Dirichlet concentration, high→uniform/low→few-dominant; order = #components). `generate_structured_grid(entry)` sweeps the manifest grids.
- `digital_twin.py` — `simulate_twin_step(...)`, the *realistic* generator: one Gaussian-sum-filter update (branch the prior by each regime hypothesis → Kalman predict+update → likelihood-reweight), producing a grown posterior of `prior_order × n_regimes` components plus traceability metadata (timestep, ground-truth state, true regime, measurement). Deliberately a single step, not a stateful loop; takes an optional `reducer` hook applied after the snapshot.
- `generate.py` — reads `synthetic_manifest.json`, runs both generators, and pickles `{"samples": [s.to_dict()...], "manifest": <entry>, "kind": "structured"|"twin"}` into `data/synthetic/<name>.pkl`. Run: `uv run python src/synthetic_data/generate.py`.

`synthetic_manifest.json` (repo root) holds the sweep grids and sim settings as data. The `synthetic` key in `dirs.json` maps to `data/synthetic/` + `figures/synthetic/`.

**Shared template** (six scripts):
1. Load `dirs.json` to resolve `SUBDIR`.
2. Declare top-level constants: `K_TARGET=5`, `K_PRED=2`, `N_STEPS`, `DIMS`, `LOSS_FNS`, `TITLE`, `STEM`, `SUBDIR`.
3. Define `make_config(dim) -> TrainingConfig` — the only thing that varies between scripts.
4. Call `run_grid(DIMS, LOSS_FNS, make_config, k_target=K_TARGET, k_pred=K_PRED)`.
5. Pickle `{"results", "dims", "loss_fns", "title", "stem", "constraint_kinds"}` to `data/<SUBDIR>/<STEM>.pkl` (`constraint_kinds` comes from `constraint_kinds_from_config(make_config(DIMS[0]))` and drives the violation-formula titles; pickles missing it fall back to the hard formula).

| Script suffix | STEM | SUBDIR key | N_STEPS | Constraint mix |
|---|---|---|---|---|
| `weights_constraints` | `reduction_hard_weight_soft_mean` | `k5_to_k2_lagrangian` | 50 | Hard sum+weights; soft mean |
| `augmented_weights_constraints` | `reduction_augmented_hard_weight_soft_moments` | `k5_to_k2_augmented` | 50 | Hard sum+weights; soft mean+cov; **augmented Lagrangian** |
| `l2_regularization` | `reduction_soft_weight_mean` | `k5_to_k2_lagrangian` | 1000 | Hard sum; soft weights+mean |
| `l2_second_moment_regularization` | `reduction_hard_weight_soft_moments` | `k5_to_k2_lagrangian` | 100 | Hard sum+weights; soft mean+cov |
| `mean_constraint` | `reduction_hard_mean` | `k5_to_k2_lagrangian` | 100 | Hard sum+weights+mean |
| `moments_constraint` | `reduction_hard_moments` | `k5_to_k2_lagrangian` | 100 | Hard sum+weights+mean+cov |

**`optimizer_training_constraint_search.py`** — structurally different. Iterates all 16 combinations of hard/soft for (sum, weights, mean, cov); runs `run_training` directly (not `run_grid`); saves per-combination figures and a single `data/constraint_search_results.parquet` (columns: `combo_code`, `combo_label`, `dim`, `loss_fn`, `step`, `pure_loss_mean`, `aug_loss_mean`). No `STEM`/`SUBDIR` constants.

**`src/plot_training_results.py`** — standalone script that loads every `.pkl` under `data/` and regenerates all figures into the mirrored `figures/` tree. It has additional flags that allow you to select a subdirectory or ignore all the files with errors 

**`src/plot_constraint_search_results.py`** — plots results from the constraint-search experiment stored in `data/constraint_search_results.parquet`.

**`tests/`** — integration tests that verify convergence and zero-loss behaviour. Fixtures are built with `tests/utils.make_diagonal_gmm`.

## Optimizer and constraints setup

There are certain constraints (weight positivity and sum-to-one) that are almost always (including tests) enforced as hard constraints, and others (mean and covariance matching) that can be enforced as either hard or soft constraints.

## Data and output layout

`dirs.json` is the authoritative list of subdirectories under `data/` and `figures/`. Run `setup_dirs.py` to materialise them. Experiment pickle files mirror the `data/<subdir>/` layout into `figures/<subdir>/` for plots.
Just edit `dirs.json` and run `setup_dirs.py` to add new experiment subdirectories.

## Key dependencies

- `gmtorch` (local editable) — `GaussianMixture`, divergences (`l2_divergence`, `cs_divergence`, `jr2_divergence`), `GmOptimizer`, constraint specs (`sum_to_one_hard/soft`, `weights_positive_hard/soft`, `first_moment_match_soft`, etc.)
- `cooper` — constrained optimisation framework used for Lagrangian / Augmented Lagrangian formulations
- `torch` — autograd and optimisers (Adam, LBFGS)
