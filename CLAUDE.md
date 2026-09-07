# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Maintenance

Whenever the architecture changes — new experiment scripts, new modules, changes to the training loop interface, new constraint types, or changes to the data/figures layout — update this file to reflect the new state before finishing the task. Keep it a specification of the current state: no changelog, no rationale for past decisions.

## Project overview

Research code for **Gaussian Mixture (GM) reduction** — compressing a large GM into a smaller one by minimising a divergence, optionally subject to moment-matching constraints. This is a master's thesis project at KIT.
It defines different training loops for reducing the number of components in an objective GM, and measuring the effect of this reduction via different divergences.
Experiments are declared as data in `experiments.yaml` and run by name through a single CLI (`src/run.py`); each sweeps over dimensions and divergences with a different constraint mix.
The main goal is to understand the effect of constraints and obtain the best possible reduction results.
The measure of the correctness of results can be done in terms of divergence, information theoretic measure, and conservation of central moments.
In the docstrings as well as in the documentation, it should be concise use clear notation and terminology, and avoid unnecessary verbosity.
In case of mathematics do NOT insert symbols, just insert the latex code in the text, e.g. `\Sigma` instead of Σ and same with superindices and subindices, use `_` and `^`.


Two families of reduction coexist: the **gradient-based** constrained training (`src/training.py`, driven by `experiments.yaml`) and the **classical** merge-based algorithms (`src/reduction/`).

The project depends on a local sibling package `gmtorch` (at `../gmtorch/`) which provides the `GaussianMixture` class, divergence functions, and the `GmOptimizer` / constraint specs. The package is installed as an editable dependency via `uv`.

## Variables
The variables in the code and in the paper have different names. The following table maps the paper's notation to the code's variable names:
| Paper | Code | Description |
| --- | --- | --- |
| $N$ | `k_target` | number of components in the target GM |
| $M$ | `k_reduced` | number of components in the reduced GM |
| $D$ | `dim` | dimension of the GM |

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
uv run python -m src.run hard_moments --k-target 8 --k-reduced 3   # different component counts

# Plot results from all saved experiment runs
uv run python src/plot_training_results.py

# Hyperparameter searches declared in search.yaml (two drivers, one manifest)
uv run python -m src.grid_search --list
uv run python -m src.grid_search lbfgs_moments_tuning --dry-run   # axes + trial count, no training
uv run python -m src.grid_search lbfgs_moments_tuning --max-trials 20

uv run python -m src.optuna_search --list
uv run python -m src.optuna_search penalty_schedule_optuna --dry-run
uv run python -m src.optuna_search penalty_schedule_optuna --n-trials 40
```

## Architecture

**`src/training.py`** — core training loop. `run_training` uses Adam + Cooper's constrained optimisation; `run_training_without_roll` uses LBFGS for the primal step (`run_training_unrolled` / `run_training_softmax_without_roll` are variants). All accept a `TrainingConfig` (hard/soft constraints, learning rates, steps, `stagnation_window`) plus a `rel_tol` kwarg, and return a `TrainingHistory` (divergence, augmented loss, per-constraint violations per step). All optimise the reduced GM **in place**, reparametrising covariances as `Σ = L Lᵀ`. Every loop early-stops once the divergence plateaus — the last `config.stagnation_window` values each within `rel_tol` of the `stagnation_window` before them (`_loss_stagnated`), engaging only after `2 * stagnation_window` steps — then right-pads all per-step histories back to `config.n_steps` so `average_histories` can still stack runs. `TrainingHistory.steps_run` records how many steps actually ran, captured *before* the padding, so a plateaued run stays distinguishable from one that used its whole budget. Under `use_augmented_lagrangian`, the quadratic penalty ρ starts at `penalty_coefficient` and is grown by Cooper's `MultiplicativePenaltyCoefficientUpdater` (Nocedal & Wright Alg. 17.4, `has_restart=False` for monotone growth): each step it multiplies ρ by `penalty_growth_factor` for every constraint still violated by more than `penalty_violation_tolerance`, per constraint, so a satisfied constraint's ρ stops growing. `penalty_growth_factor = 1.0` (the default) holds ρ constant. The per-step ρ of every hard constraint is recorded in `TrainingHistory.penalty_coefficients`. `run_training_unrolled` is the exception — it rejects the augmented formulation, so it has no ρ.

**`src/utils.py`** — shared helpers: `run_grid` sweeps over `(dim, loss_fn)` pairs with multiple random initialisations and averages `TrainingHistory` — the target and the initialisations come from `GaussianMixture.random` unless a `target_gen`/`init_gen` `GeneratorSpec` is passed, and a generated `init_gen` is seeded per `(seed, dim, init)` so every loss function sees the same starting points; `plot_loss_grid` and `plot_all_constraints_grid` generate the standard figures; `constraint_kinds_from_config` maps each constraint name to `"hard"`/`"soft"`. Constraint-violation plot titles show the LaTeX formula for the recorded violation (from `_CONSTRAINT_VIOLATION_FORMULAS`), choosing the hard or soft form via the `constraint_kinds` passed in (hard records an L1/relu magnitude, soft records the squared penalty).

**`experiments.yaml`** (project root) — the experiment manifest. Each top-level key is an experiment name; the entry declares `title` (the **descriptive part only** — the `$K=a \to K=b$:` prefix is composed at plot time from the run's component counts), `subdir` (a key into `dirs.json["experiments"]`, i.e. the *method* such as `lagrangian`/`lbfgs`), `stem`, `n_steps`, `loss_fns` (keys into the loss registry: `l2`/`jr2`/`cs`), `solver` (`adam`/`lbfgs`), optional `augmented`/`lr_primal`/`lr_dual`/`max_iter`/`history_size`/`penalty_coefficient`/`penalty_growth_factor`/`penalty_violation_tolerance`/`stagnation_window`/`dims`, optional `target_gen`/`init_gen` (names in `generators.yaml` for the target GM and the reduced-GM initialisations; omitted = the historical `GaussianMixture.random` draw, which is what every pre-existing entry uses), and a `constraints` map. The optimizer knobs all default to the `TrainingConfig` defaults; `lr_dual` only matters with a hard constraint, `max_iter`/`history_size` only for the LBFGS solvers, and the three `penalty_*` knobs only when `augmented`. The component counts (`k_target`/`k_reduced`) are **not** per-experiment — they are run-level parameters defined once in `src/run.py` (defaults 5 → 2, overridable with `--k-target`/`--k-reduced`). Each constraint entry is `{type, kind, …}` where `type` ∈ {`sum_to_one`, `weights_positive`, `first_moment`, `second_moment`}, `kind` ∈ {`hard`, `soft`}; soft constraints take an optional `lambda` (default 1.0) and `sum_to_one` hard takes an optional `equality: true`. The constraint dict key (e.g. `sum_one`) is the name recorded in `TrainingHistory` and shown in violation plots. **To add an experiment, append a manifest entry — no new Python file.**

**`src/experiments.py`** — turns manifest data into pipeline objects. Holds the `LOSS_FNS` and `SOLVERS` registries, the constraint *vocabulary* (`_HARD_BUILDERS`/`_SOFT_BUILDERS`, where the hard builders are dim-/k_reduced-dependent), the `GENERATORS` catalog loaded from `generators.yaml`, the `ExperimentSpec` dataclass (whose `target_generator`/`init_generator` properties resolve the manifest's generator names and whose `data_subdir` is the path component naming the data generation, empty for the legacy draw), `load_experiments(yaml)`, and `make_config_factory(spec, k_reduced)` which returns the `make_config(dim) -> TrainingConfig` closure. New constraint *types* are added here.

**`generators.yaml`** (project root) — the data-generation manifest, the declarative source of *mixtures* (as `experiments.yaml` is of runs). Each top-level key is a generator name; the entry declares `region` (`{type: ball, radius, p}` or `{type: polytope, vertices | regular: {n_vertices}, radius}`), `fill` (`boundary`/`interior`), `spacing` (`even`/`random`), `axes` (which axes the region occupies, default all — e.g. `[0, 1]` is a ring in `R^3`), `jitter` (std of the noise added to the means), `std_range` (per-axis component std, diagonal covariances) and `weight_range` (weights, renormalised to sum to one). A generator is role-agnostic: pick one name for the target and another for the reduced-GM initialisation. **To add a generator, append a manifest entry — no new Python file.**

**`src/generators.py`** — turns manifest data into `GaussianMixture` objects. A mean is placed as `x = r u`: `spacing` gives the unit direction `u` (`even` = equal angles, exact on 1–2 active axes and falling back to random above that; `random` = normalised Gaussian, uniform on the sphere in any dimension), `Region.support` gives the radial function `r^*(u)` (`ball`: `R / \|u\|_p`, so one `p` covers interval / circle / `n`-sphere / hypercube at `p = \infty` / cross-polytope at `p = 1`; `polytope`: `\min_i b_i / (a_i^T u)` over the facets from a scipy `ConvexHull`), and `fill` sets `r = r^*(u)` on the boundary or `r = r^*(u) t^{1/d}`, `t \sim U(0,1)`, inside. Holds the `Region` and `GeneratorSpec` dataclasses (the latter with `build(k, dim, seed)`), `load_generators(yaml)` and `make_gm(name, k=, dim=, seed=)`. New *shapes* are new `support` branches; new *limits* are new `GeneratorSpec` fields. `src.toy.make_demo_target` is a thin wrapper over the `demo_line` / `demo_circle` generators.

**`src/run.py`** — the CLI runner (`python -m src.run`). `--list`, one-or-more names, or `--all`; optional `--n-steps`/`--stagnation-window`/`--dims`/`--n-inits`/`--k-target`/`--k-reduced` overrides. Holds the single source of truth for the component counts (`DEFAULT_K_TARGET = 5`, `DEFAULT_K_REDUCED = 2`). For each experiment it resolves the *method* subdir via `dirs.json`, calls `run_grid(dims, loss_callables, make_config, k_target, k_reduced, fn_run=solver, target_gen=…, init_gen=…)`, and writes the results via `results_io.save_results` to `data/k{k_target}_to_k{k_reduced}/<subdir>/<stem>.parquet` — with a `<target_gen>/` level inserted before the stem when the experiment names a generator, so shapes never overwrite each other while the stem and the legacy paths stay as they are.

**`search.yaml`** (project root) — the hyperparameter-search manifest, shared by both search drivers (`src/grid_search.py` and `src/optuna_search.py`). Each top-level key is a search name; the entry declares `base` (an experiment name from `experiments.yaml`), a `grid` of values to try, and search-only budget overrides (`n_steps`, `n_inits`, `dims`, `loss_fns`, `stagnation_window`, `stem`, `title`, `k_target`, `k_reduced`). Axes are `lr_primal`, `lr_dual`, `max_iter`, `history_size`, `penalty_coefficient`, `penalty_growth_factor`, `penalty_violation_tolerance`, `target_gen`, `init_gen` (all `ExperimentSpec` fields of the same name) and `lambda` — either applied to every soft constraint at once, or a `{constraint_name: ...}` map giving one axis per named soft constraint. Each axis value is **either a list** (usable by both drivers) **or a `{low, high, log}` range** (sampled, so `src/optuna_search.py` only — `expand_trials` rejects a range by name). A dict is a range iff it has a `low` key, which is what separates `lambda: {low: .., high: ..}` from the per-constraint `lambda: {first_moment: ..}`. Optuna-only entries also take `sampler` (`tpe`/`random`), `n_trials` per study, and `feasibility_tolerance`. `stagnation_window: 0` means "no early stop" (it becomes `n_steps`, which `_loss_stagnated` can never reach), so every trial gets the same budget and the curves stay comparable. **To add a search, append a manifest entry — no new Python file.**

**`src/search_core.py`** — everything the two search drivers share, so the trial body exists once and neither driver imports the other. Owns the manifest (`SearchSpec`, `load_searches`), the axis vocabulary and its pruning rules (`SPEC_AXES`, `PENALTY_AXES`, `build_axes`, `is_range`, `searched_columns`), the translation of one parameter set into a runnable experiment (`resolve_params`, `with_lambdas`, `trial_spec`), and the per-trial body (`run_one_trial`, `rows_for_trial`). It reuses the experiment pipeline rather than reimplementing it: a trial is the base `ExperimentSpec` under `dataclasses.replace` (soft λ patched at the *manifest* level by `with_lambdas`, so `_build_constraint` still does the construction), handed to `make_config_factory` and `run_grid` exactly as `src/run.py` does. Two properties both drivers rely on: `build_axes` prunes axes that cannot affect the base (no `lr_dual` without a hard constraint, no `max_iter`/`history_size` off the LBFGS solvers, no `penalty_*` unless `augmented`, no `penalty_violation_tolerance` when the `penalty_growth_factor` axis cannot exceed 1.0, no `lambda` without a soft constraint; `target_gen`/`init_gen` are never pruned); and because `run_grid` seeds the target globally, trials sharing `(dims, loss_fns, n_inits)` see identical initialisations, so trials are paired — except when the generators themselves are searched, which compares different problems on purpose. `run_one_trial` never re-raises — a crashing config comes back as a row with `failed=True` so a sweep is never aborted by one bad configuration.

**`src/grid_search.py`** — the exhaustive driver (`python -m src.grid_search`). `--list`, one-or-more names, or `--all`; `--dry-run` prints the axes and trial count without training; overrides `--n-steps`/`--n-inits`/`--dims`/`--loss-fns`/`--stagnation-window`/`--k-target`/`--k-reduced`/`--max-trials`/`--seed`/`--out`. Owns only `expand_trials` (the cartesian product, which raises a naming error on a range axis and is skipped under `--all`), `run_search` and `describe`. Writes one tidy long-format Parquet (a row per `(trial_id, dim, loss_fn)`, carrying every hyperparameter whether searched or not (`target_gen`/`init_gen` included), the divergence / augmented-loss / per-constraint-violation curves, the per-constraint ρ trajectory in `penalties`, `steps_run` and `final_divergence`) to `data/grid_search/<stem>.parquet`. **Data only — no figures, and no score or ranking column.**

**`src/optuna_search.py`** — the sampling driver (`python -m src.optuna_search`), same manifest and same flags plus `--n-trials`, `--storage` (an Optuna storage URL, e.g. `sqlite:///study.db`, so studies persist and `optuna-dashboard` can read them) and `--verbose`. Unlike the grid it needs an objective: it **minimises the trial's final divergence** and hands the final **hard**-constraint violations, shifted by `feasibility_tolerance` so `<= 0` means feasible, to `TPESampler(constraints_func=...)` — so the sampler prefers feasible trials and compares divergence only among them. Soft constraints are deliberately excluded: a soft constraint is a penalty term inside the objective (already in `augmented_loss`), not a feasibility requirement, and a base with no hard constraints runs as plain unconstrained TPE. `suggest` maps a list axis to `suggest_categorical` and a range to `suggest_int` (both bounds integers) or `suggest_float`. **One study per `(dim, loss_fn)`**, each with its own sampler state, because the divergences sit on different scales and want different learning rates; the objective would otherwise just track whichever is numerically largest. A failed trial is recorded then `TrialPruned`, never fatal. Reporting uses `best_feasible`, not `study.best_trial` — the latter ignores `constraints_func` entirely and raises when nothing is feasible. Output mirrors the grid schema plus `sampler`, `n_trials`, `objective`, `feasible` and `trial_state`, at `data/optuna_search/<stem>.parquet`.

**`src/results_io.py`** — reads/writes result bundles as Parquet. `save_results`/`load_results` store one row per `(dim, loss_fn)` with list/struct cells (`divergence`, `augmented_loss`, a `constraints` list of `{name, kind, values}`, `target`, and `finals`) plus `stem`/`title`/`k_target`/`k_reduced`/`target_gen`/`init_gen` — pure data, no class references. The two generator columns record how the data was made and read back as `None` for files written before they existed.

**`src/inspect_moments.py`** — loads a result `.parquet` and compares the central moments (overall mean/covariance) of the target GM against the reduced GM, averaged over inits. Run as `python src/inspect_moments.py <path-to.parquet>`.

**`src/reduction/`** — the **classical** reduction algorithms, GMRC and COWA, from Crouse, Willett, Pattipati & Svensson, *A Look At Gaussian Mixture Reduction Algorithms* (FUSION 2011). `gmrc(target, n_reduced)` and `cowa(target, n_reduced)` each take and return a `GaussianMixture` plus a `J_S` history. They are one-shot procedures: not wired into `experiments.yaml` / `src/run.py`, and they take no `TrainingConfig`. Layout mirrors the paper's sections:

| module | contents |
| --- | --- |
| `merge.py` | moment-preserving merge, Eq. (18)–(20) — the only step that preserves global moments |
| `ise.py` | `gram()` (Eq. 12, dispatching to gmtorch's blocked Gram builders), `j_s` / `j_nn_term` on raw tensors, `nise` (Eq. 17), and `ise` as an alias of `l2_divergence` |
| `weights.py` | the simplex-constrained weight QP, Eq. (32)–(34), via multi-start scipy SLSQP (`optimal_weights`/`solve_weights_qp`); also `optimal_weights_cs`/`solve_cs_weights_qp`, which go **beyond** the paper by solving the Cauchy–Schwarz weight problem exactly — `D_CS` is degree-0 homogeneous in the weights, so it reduces to `min wᵀH₁w s.t. bᵀw = 1, w ≥ 0` plus a rescale onto the simplex. JR2 admits no such reduction. Imported by `tests/test_convex_l2_qp.py`, `tests/test_convex_cs_qp.py` and `src/run_convex_weights.py` |
| `greedy.py` | Runnalls (Eq. 21) and enhanced West (Eq. 22–23, one merge per call) |
| `kmeans.py` | KL distance Eq. (25) and the Lloyd loop |
| `refine.py` | analytic ISE gradients Eq. (26), (28)–(31) driven by `torch.optim.LBFGS` |
| `gmrc.py` / `cowa.py` | Algorithms 1 and 2 |
| `_params.py` | the raw-tensor ↔ `GaussianMixture` boundary |

Two rules when editing this package:

- **Internals pass raw `(weights, means, covariances)` triples.** The `GaussianMixture` constructor re-validates every mixture (per-component `eigvalsh`, sum-to-one), which a merge loop's intermediates need not satisfy. Build mixtures only at the public boundary.

**`src/reduction_plots.py`** — algorithm-agnostic plots for comparing finished reductions: `plot_densities(target, {label: gm})`, `plot_metric_bars({label: value})`, `plot_convergence({label: curve}, references={label: value})`. **Running and plotting are separate**: callers invoke the algorithms directly (`gmrc`/`cowa`/`runnalls_reduce` from `src.reduction`, `run_training`/`run_training_without_roll` from `src.training`) and pass the results in as plain dicts, so a new reduction method needs no change here and no runner wrapper.

**`src/toy.py` + `notebooks/`** — interactive toy demos. `toy_reduction(...)` builds a random target and reduces it (in-place via `run_training`); `plot_reduction(...)` draws 1-D/2-D target-vs-reduced densities and the loss curve; `make_demo_target(...)` builds a clearly multimodal target. Notebooks: `toy_reduction.ipynb` (gradient training), `gmrc_cowa_reduction.ipynb` (the classical algorithms), `reduction_method_comparison.ipynb` (classical vs. gradient descent — ISE/NISE, weight-constraint violation, and first/second-central-moment violation; each configuration is kept under its own name via `run_all(...)` so earlier results stay referenceable), `information_reduction.ipynb`. (Demo notebooks are un-ignored in `.gitignore`.)

**`src/optimizer_training_constraint_search.py`** — its own script. Iterates all 16 combinations of hard/soft for (sum, weights, mean, cov); runs `run_training` directly (not `run_grid`); saves per-combination figures and a single `data/constraint_search_results.parquet` (columns: `combo_code`, `combo_label`, `dim`, `loss_fn`, `step`, `pure_loss_mean`, `aug_loss_mean`).

**`src/plot_training_results.py`** — standalone script that loads every `data/k*_to_k*/**/*.parquet` and regenerates all figures into the mirrored `figures/` tree.

**`src/plot_constraint_search_results.py`** — plots results from the constraint-search experiment stored in `data/constraint_search_results.parquet`.

**`src/run_reduction_comparison.py`** (`python -m src.run_reduction_comparison`) — generates the classical-vs-gradient comparison dataset for the paper: Runnalls/COWA/GMRC vs. Adam/LBFGS, scored on ISE, NISE, weight-simplex violation, and first-/second-central-moment violation (absolute and relative). Mirrors `notebooks/reduction_method_comparison.ipynb` minus the pointwise density plot, which isn't meaningful once gradient methods are averaged over many random inits. Sweeps a `(dim, k_target, k_reduced)` grid (default: `k_target=5`, `k_reduced=2`, `dim=1..5`, overridable with `--dims`/`--k-target`/`--k-reduced`); for each config it draws `--n-targets` independent random targets via `src.toy.make_demo_target` (classical methods are deterministic given a target, so one row each) and `--n-inits` random initialisations per target per gradient method. Writes one tidy long-format Parquet — a row per `(dim, k_target, k_reduced, target_seed, method, init_seed)` — to `data/reduction_comparison/scores.parquet`, ready to `group_by("method")` for a paper figure. Running and plotting stay separate: this script only produces the data.

**`src/run_convex_weights.py`** (`python -m src.run_convex_weights`) — solves the **weights-only (convex)** reduction problem exactly. Holding the reduced means and covariances fixed makes the problem convex with a computable global optimum — a QP on the simplex for `l2`, and for `cs` the homogenised QP of `src/reduction/weights.py`; JR2 has no such reduction and is excluded. **This script does not train**: it produces ground truth only, and comparing it against the gradient methods belongs in a separate script/notebook. The fixed components are the very mixture `GaussianMixture.random(k_reduced, dim, seed=init_seed)` a gradient run would start from and freeze, and each row stores those `means`/`covariances` verbatim alongside the optimal `weights`, so a comparison can pair an exact optimum with a gradient run on the identical initialisation without re-deriving anything (the target is reproducible from `k_target`/`dim`/`spread`/`target_seed` via `src.toy.make_demo_target`). Rows also carry `h1_cond`/`h1_eigmin`, because convexity gives uniqueness only when `H₁ ≻ 0` and near-duplicate reduced components make the argmin a whole face — the optimal *value* stays well defined while the optimal *weights* do not. A configuration that raises yields `failed=True` rather than aborting the sweep. Flags: `--dims`/`--k-target`/`--k-reduced`/`--divergences`/`--n-targets`/`--n-inits`/`--spread`/`--base-seed`. Writes one tidy long-format Parquet — a row per `(dim, k_target, k_reduced, target_seed, init_seed, divergence)` — to `data/convex_weights/k{k_target}_to_k{k_reduced}.parquet` (a `--dims` override appends a `_dims…` suffix). Not COWA: COWA picks its components by merging, this takes them from the same random init the gradient experiments use. **Data only — no figures.**

**`src/plot_style.py`** — importing it (as every plotting module above does, purely for its side effect) registers the bundled TeX Gyre Pagella fonts (`assets/fonts/tex-gyre-pagella/`, the free metric-compatible successor to URW Palladio — what LaTeX's `palatino` package loads) with matplotlib and sets them as the default text/mathtext font, so figures visually match the thesis body text. To add a new plotting entry point, import this module for its side effect before creating any figure.

**`tests/`** — integration tests that verify convergence and zero-loss behaviour. Fixtures are built with `tests/utils.make_diagonal_gmm`; there are no pytest fixtures. `tests/test_reduction.py` covers `src/reduction/`, checking each formula against an independent oracle (merge vs. brute-force moments, Eq. 25 vs. `torch.distributions.kl_divergence`, the analytic gradients vs. `torch.autograd`). `tests/test_convex_l2_qp.py` and `tests/test_convex_cs_qp.py` cover the weights-only convex case, each checking a solver against an independent oracle (the L2 one runs the real `run_training`; the CS one is pure numerics and does not train). `tests/test_grid_search.py` and `tests/test_optuna_search.py` cover the search machinery's pure bookkeeping — manifest parsing, axis pruning, trial expansion, λ patching, range/`lambda` disambiguation, the constraint vector, `best_feasible`, and the failure paths (monkeypatching `search_core.run_grid` / `optuna_search.run_one_trial` rather than training). Neither trains, so together they run in a few seconds.

## Optimizer and constraints setup

There are certain constraints (weight positivity and sum-to-one) that are almost always (including tests) enforced as hard constraints, and others (mean and covariance matching) that can be enforced as either hard or soft constraints.

## Data and output layout

`dirs.json` is the authoritative list of *method* subdirectories (e.g. `lagrangian`, `lbfgs`) under `data/` and `figures/`. At run time the runner nests these under a component-count prefix, so outputs land in `data/k{k_target}_to_k{k_reduced}/<subdir>/<stem>.parquet` and figures mirror that into `figures/k{k_target}_to_k{k_reduced}/<subdir>/`. `setup_dirs.py` materialises the tree for the default counts (from `src/run.py`); runs with other counts create their directories on demand (the runner makes the data dir, `plot_training_results.py` makes the figure dir). Edit `dirs.json` and run `setup_dirs.py` to add new method subdirectories. Hyperparameter-search results sit outside that tree, at `data/grid_search/<stem>.parquet` and `data/optuna_search/<stem>.parquet`.

## Key dependencies

- `gmtorch` (local editable) — `GaussianMixture`, divergences (`l2_divergence`, `cs_divergence`, `jr2_divergence`), `GmOptimizer`, constraint specs (`sum_to_one_hard/soft`, `weights_positive_hard/soft`, `first_moment_match_soft`, etc.)
- `cooper` — constrained optimisation framework used for Lagrangian / Augmented Lagrangian formulations
- `torch` — autograd and optimisers (Adam, LBFGS)
- `scipy` — SLSQP for the reduction weight QP
- `polars` — Parquet result I/O
