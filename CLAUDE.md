# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Maintenance

Whenever the architecture changes — new experiment scripts, new modules, changes to the training loop interface, new constraint types, or changes to the data/figures layout — update this file to reflect the new state before finishing the task.

## Project overview

Research code for **Gaussian Mixture (GM) reduction** — compressing a large GM into a smaller one by minimising a divergence, optionally subject to moment-matching constraints. This is a master's thesis project at KIT.
It defines different training loops for reducing the number of components in an objective GM, and measuring the effect of this reduction via different divergences.
Experiments are declared as data in `experiments.yaml` and run by name through a single CLI (`src/run.py`); each sweeps over dimensions and divergences with a different constraint mix.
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

# List / run experiments declared in experiments.yaml
uv run python -m src.run --list
uv run python -m src.run hard_moments            # one or more names
uv run python -m src.run --all                   # everything
uv run python -m src.run hard_moments --n-steps 3 --n-inits 1   # quick smoke run
uv run python -m src.run hard_moments --k-target 8 --k-pred 3   # different component counts

# Plot results from all saved experiment runs
uv run python src/plot_training_results.py
```

## Architecture

**`src/training.py`** — core training loop. `run_training` uses Adam + Cooper's constrained optimisation; `run_training_without_roll` uses LBFGS for the primal step. Both accept a `TrainingConfig` (hard/soft constraints, learning rates, steps) and return a `TrainingHistory` (divergence, augmented loss, per-constraint violations per step).

**`src/utils.py`** — shared helpers: `run_grid` sweeps over `(dim, loss_fn)` pairs with multiple random initialisations and averages `TrainingHistory`; `plot_loss_grid` and `plot_all_constraints_grid` generate the standard figures; `constraint_kinds_from_config` maps each constraint name to `"hard"`/`"soft"`. Constraint-violation plot titles show the LaTeX formula for the recorded violation (from `_CONSTRAINT_VIOLATION_FORMULAS`), choosing the hard or soft form via the `constraint_kinds` passed in (hard records an L1/relu magnitude, soft records the squared penalty).

**`experiments.yaml`** (project root) — the experiment manifest. Each top-level key is an experiment name; the entry declares `title` (the **descriptive part only** — the `$K=a \to K=b$:` prefix is composed at plot time from the run's component counts), `subdir` (a key into `dirs.json["experiments"]`, i.e. the *method* such as `lagrangian`/`lbfgs`), `stem`, `n_steps`, `loss_fns` (keys into the loss registry: `l2`/`jr2`/`cs`), `solver` (`adam`/`lbfgs`), optional `augmented`/`lr_primal`/`penalty_coefficient`/`dims`, and a `constraints` map. The component counts (`k_target`/`k_pred`) are **not** per-experiment — they are run-level parameters defined once in `src/run.py` (defaults 5 → 2, overridable with `--k-target`/`--k-pred`). Each constraint entry is `{type, kind, …}` where `type` ∈ {`sum_to_one`, `weights_positive`, `first_moment`, `second_moment`}, `kind` ∈ {`hard`, `soft`}; soft constraints take an optional `lambda` (default 1.0) and `sum_to_one` hard takes an optional `equality: true`. The constraint dict key (e.g. `sum_one`) is the name recorded in `TrainingHistory` and shown in violation plots. **To add an experiment, append a manifest entry — no new Python file.**

**`src/experiments.py`** — turns manifest data into pipeline objects. Holds the `LOSS_FNS` and `SOLVERS` registries, the constraint *vocabulary* (`_HARD_BUILDERS`/`_SOFT_BUILDERS`, where the hard builders are dim-/k_pred-dependent), the `ExperimentSpec` dataclass, `load_experiments(yaml)`, and `make_config_factory(spec)` which returns the `make_config(dim) -> TrainingConfig` closure. New constraint *types* are added here.

**`src/run.py`** — the CLI runner (`python -m src.run`). `--list`, one-or-more names, or `--all`; optional `--n-steps`/`--dims`/`--n-inits`/`--k-target`/`--k-pred` overrides. Holds the single source of truth for the component counts (`DEFAULT_K_TARGET = 5`, `DEFAULT_K_PRED = 2`). For each experiment it resolves the *method* subdir via `dirs.json`, calls `run_grid(dims, loss_callables, make_config, k_target, k_pred, fn_run=solver)`, and writes the results via `results_io.save_results` to `data/k{k_target}_to_k{k_pred}/<subdir>/<stem>.parquet` — the count prefix keeps runs with different component counts from overwriting each other (the single copy of the run+save logic formerly duplicated in every script).

**`src/results_io.py`** — reads/writes result bundles as **Parquet** (replaces pickle, which baked module/class references into the file and broke on refactors). `save_results`/`load_results` store one row per `(dim, loss_fn)` with list/struct cells (`divergence`, `augmented_loss`, a `constraints` list of `{name, kind, values}`, `target`, and `finals`) plus `stem`/`title`/`k_target`/`k_pred` — pure data, no class refs. `src/convert_pickles.py` is the one-time `.pkl → .parquet` migration and `src/validate_parquet.py` checks each translation field-by-field against the source pickle.

**`src/inspect_moments.py`** — loads a result `.parquet` and compares the central moments (overall mean/covariance) of the target GM against the reduced GM, averaged over inits. Run as `python src/inspect_moments.py <path-to.parquet>`.

**`src/reduction/`** — the **classical** reduction algorithms, GMRC and COWA, from Crouse, Willett, Pattipati & Svensson, *A Look At Gaussian Mixture Reduction Algorithms* (FUSION 2011). These are baselines for the gradient-based reduction in `training.py`: `gmrc(target, n_reduced)` and `cowa(target, n_reduced)` each take and return a `GaussianMixture` plus a `J_S` history. Both are one-shot procedures — they are **not** wired into `experiments.yaml` / `src/run.py` and have no `TrainingConfig`. Layout mirrors the paper's sections:

| module | contents |
| --- | --- |
| `merge.py` | moment-preserving merge, Eq. (18)–(20) — the only step that preserves global moments |
| `ise.py` | `gram()` (Eq. 12, dispatching to gmtorch's blocked Gram builders), `j_s` / `j_nn_term` on raw tensors, `nise` (Eq. 17), and `ise` as an alias of `l2_divergence` |
| `weights.py` | the simplex-constrained weight QP, Eq. (32)–(34), via multi-start scipy SLSQP |
| `greedy.py` | Runnalls (Eq. 21) and enhanced West (Eq. 22–23, one merge per call) |
| `kmeans.py` | KL distance Eq. (25) and the Lloyd loop |
| `refine.py` | analytic ISE gradients Eq. (26), (28)–(31) driven by `torch.optim.LBFGS` |
| `gmrc.py` / `cowa.py` | Algorithms 1 and 2 |
| `_params.py` | the raw-tensor ↔ `GaussianMixture` boundary |
| `demo.py` | notebook helpers (`compare_reductions`, `plot_comparison`, `plot_cowa_history`) |

Two conventions worth knowing before editing: **internals pass raw `(weights, means, covariances)` triples**, because the `GaussianMixture` constructor re-validates (per-component `eigvalsh`, sum-to-one) every intermediate a merge loop produces; mixtures are built only at the public boundary. And **the algorithms minimise ISE, while NISE is the reported metric** — the two can disagree, since NISE also divides by a term refinement moves. The weight QP was lifted here out of `tests/test_convex_l2_qp.py`, which now imports it back.

**`src/toy.py` + `notebooks/`** — interactive toy demos. `toy_reduction(...)` builds a random target and reduces it (in-place via `run_training`); `plot_reduction(...)` draws 1-D/2-D target-vs-reduced densities and the loss curve. `notebooks/toy_reduction.ipynb` demonstrates them, and `notebooks/gmrc_cowa_reduction.ipynb` does the same for `src/reduction/`. (Demo notebooks are un-ignored in `.gitignore`.)

**`src/optimizer_training_constraint_search.py`** — structurally different, kept as its own script. Iterates all 16 combinations of hard/soft for (sum, weights, mean, cov); runs `run_training` directly (not `run_grid`); saves per-combination figures and a single `data/constraint_search_results.parquet` (columns: `combo_code`, `combo_label`, `dim`, `loss_fn`, `step`, `pure_loss_mean`, `aug_loss_mean`).

**`src/plot_training_results.py`** — standalone script that loads every `.pkl` under `data/` and regenerates all figures into the mirrored `figures/` tree. It has additional flags that allow you to select a subdirectory or ignore all the files with errors 

**`src/plot_constraint_search_results.py`** — plots results from the constraint-search experiment stored in `data/constraint_search_results.parquet`.

**`tests/`** — integration tests that verify convergence and zero-loss behaviour. Fixtures are built with `tests/utils.make_diagonal_gmm`. `tests/test_reduction.py` covers `src/reduction/`, checking each transcribed formula against an independent oracle (merge vs. brute-force moments, Eq. 25 vs. `torch.distributions.kl_divergence`, the analytic gradients vs. `torch.autograd`).

## Optimizer and constraints setup

There are certain constraints (weight positivity and sum-to-one) that are almost always (including tests) enforced as hard constraints, and others (mean and covariance matching) that can be enforced as either hard or soft constraints.

## Data and output layout

`dirs.json` is the authoritative list of *method* subdirectories (e.g. `lagrangian`, `lbfgs`) under `data/` and `figures/`. At run time the runner nests these under a component-count prefix, so outputs land in `data/k{k_target}_to_k{k_pred}/<subdir>/<stem>.pkl` and figures mirror that into `figures/k{k_target}_to_k{k_pred}/<subdir>/`. `setup_dirs.py` materialises the tree for the default counts (from `src/run.py`); runs with other counts create their directories on demand (the runner makes the data dir, `plot_training_results.py` makes the figure dir). Just edit `dirs.json` and run `setup_dirs.py` to add new method subdirectories.

## Key dependencies

- `gmtorch` (local editable) — `GaussianMixture`, divergences (`l2_divergence`, `cs_divergence`, `jr2_divergence`), `GmOptimizer`, constraint specs (`sum_to_one_hard/soft`, `weights_positive_hard/soft`, `first_moment_match_soft`, etc.)
- `cooper` — constrained optimisation framework used for Lagrangian / Augmented Lagrangian formulations
- `torch` — autograd and optimisers (Adam, LBFGS)
