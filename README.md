# GM Reduction

Compress a Gaussian Mixture (GM) of K components into a smaller one of K' < K components by minimising a divergence, optionally subject to moment-matching and weight constraints.

## Prerequisites

- Python ≥ 3.10
- [uv](https://docs.astral.sh/uv/)
- The `gmtorch` package checked out as a sibling directory at `../gmtorch/`

## Setup

```bash
# Install dependencies (including local gmtorch)
uv sync

# Create the data/ and figures/ output subdirectories
python setup_dirs.py
```

## Running experiments

Experiments are declared as data in [`experiments.yaml`](experiments.yaml) and run
by name through a single CLI (`src/run.py`). Each entry sets the constraint mix,
number of steps, loss functions, solver, and output location; see
[`src/experiments.py`](src/experiments.py) for the schema and the constraint
vocabulary.

```bash
# List every available experiment
uv run python -m src.run --list

# Run one (or several) by name
uv run python -m src.run hard_moments
uv run python -m src.run hard_moments lbfgs_hard_weight_l2

# Run all of them
uv run python -m src.run --all

# Quick smoke run with overrides (fewer steps / inits / dims)
uv run python -m src.run hard_moments --n-steps 3 --n-inits 1 --dims 1

# Reduce a different number of components (default is 5 -> 2)
uv run python -m src.run hard_moments --k-target 8 --k-reduced 3
```

Each run averages over random initialisations and writes its results (Parquet,
via `src/results_io.py`) to `data/k{k_target}_to_k{k_reduced}/<subdir>/<stem>.parquet`
— the component-count prefix keeps runs with different counts from overwriting
each other, and the `subdir` (method) key is resolved via `dirs.json`. The
component counts default to 5 → 2 (set once in `src/run.py`) and are overridden
with `--k-target`/`--k-reduced`. Results are stored as plain tabular data (no pickled
objects), so they survive code refactors.

To add an experiment, append an entry to `experiments.yaml` — no new Python file
is needed. New constraint *types* go in the registry in `src/experiments.py`.

### Constraint search

The exhaustive sweep over all 16 hard/soft constraint combinations is a separate
script (it writes a single parquet rather than one result file per experiment):

```bash
uv run python src/optimizer_training_constraint_search.py
```

Results land in `data/constraint_search_results.parquet`.

### Hyperparameter searches

Searches are declared in [`search.yaml`](search.yaml) and shared by two drivers —
an exhaustive grid and an Optuna sampler. Each entry names a `base` experiment
from `experiments.yaml` and the axes to vary.

```bash
uv run python -m src.grid_search --list
uv run python -m src.grid_search lbfgs_smoke_tuning --dry-run   # axes + trial count only
uv run python -m src.grid_search lbfgs_smoke_tuning --max-trials 20

uv run python -m src.optuna_search --list
uv run python -m src.optuna_search penalty_schedule_optuna --n-trials 40
```

To add a search, append an entry to `search.yaml` — no new Python file is needed.

### Comparing reduction methods

Two standalone scripts produce comparison datasets. Both write **data only**;
plotting happens separately in a notebook.

```bash
# Classical (Runnalls/COWA/GMRC) vs. gradient (Adam/LBFGS)
uv run python -m src.run_reduction_comparison

# Exact optimum of the weights-only (convex) problem — the ground truth to
# score gradient runs against. Does not train.
uv run python -m src.run_convex_weights
```

### Toy problems (notebooks)

Interactive 1-D/2-D demos live in [`notebooks/`](notebooks/). `toy_reduction.ipynb`
draws the `src.run_slsqp` solves of the `toy_*` entries of `experiments.yaml` as
densities, with the plots in [`src/toy.py`](src/toy.py):

```bash
uv run jupyter lab notebooks/toy_reduction.ipynb
```

### Plotting results

After running experiments, generate all figures from saved results:

```bash
uv run python src/plot_training_results.py           # plots all experiment result parquets
uv run python src/plot_constraint_search_results.py  # plots constraint search parquet
```

Figures are saved to the mirrored `figures/` tree.

#### Plotting a subset

`plot_training_results.py` accepts one or more positional filters to plot only
selected results. Each filter matches either a **directory segment** under
`data/` or a **file stem** (the `.parquet` filename without extension):

```bash
# By directory segment (any contiguous part of the path under data/)
uv run python src/plot_training_results.py lbfgs
uv run python src/plot_training_results.py k5_to_k2/lbfgs
uv run python src/plot_training_results.py augmented_lagrangian

# By file stem (plots every matching file, in any subdir)
uv run python src/plot_training_results.py reduction_hard_moments

# Multiple filters at once
uv run python src/plot_training_results.py lbfgs augmented_lagrangian
```

Add `--ignore-errors` to skip any file that fails to load or plot instead of
crashing:

```bash
uv run python src/plot_training_results.py --ignore-errors
```

## Data outputs

| Path | Written by | Contents |
| --- | --- | --- |
| `data/k{a}_to_k{b}/<method>/<stem>.parquet` | `src.run` | One row per `(dim, loss_fn)`: the per-step `divergence` and `augmented_loss` curves, per-constraint violations, and the final/target GM parameters. |
| `data/grid_search/<stem>.parquet` | `src.grid_search` | One row per `(trial_id, dim, loss_fn)`: every hyperparameter (searched or not) plus that trial's curves and `final_divergence`. |
| `data/optuna_search/<stem>.parquet` | `src.optuna_search` | Same schema plus `sampler`, `objective`, `feasible`, `trial_state`. |
| `data/refine/<stem>.parquet` | `src.refine` | One row per refined `(dim, loss_fn)` cell: the search schema (curves trimmed to `steps_run`, not padded) plus provenance — `source_trial_id`, `source_init`, `selected_by`, `warm_start_divergence`, `resumed_rho`, and `best_step` / `converged` for which iterate was kept and whether the run settled. `finals` and `final_divergence` describe that best iterate, not the last step. |
| `data/reduction_comparison/scores.parquet` | `src.run_reduction_comparison` | One row per `(config, method, init_seed)`: ISE, NISE, weight-simplex violation, and raw moments for classical vs. gradient methods. |
| `data/convex_weights/[<target_gen>/][<init_gen>/]k{a}_to_k{b}.parquet` | `src.run_convex_weights` | The exact solution of the weights-only (convex) problem — see below. |
| `data/constraint_search_results.parquet` | `src.optimizer_training_constraint_search` | One row per `(combo, dim, loss_fn, step)` over all 16 hard/soft constraint combinations. |

### `data/convex_weights/`

Ground truth for the weights-only problem: means and covariances frozen, so the
optimum is computable rather than approached. One row per `(dim, k_target, k_reduced,
target_seed, target_gen, init_gen, init_index, divergence)`. Beyond the key columns:

| Column | What it is / why it's saved |
| --- | --- |
| `optimum` | The exact global minimum of that divergence for those frozen components. The reference value a gradient run is scored against. |
| `weights` | The weight vector achieving it. |
| `init_weights` | The initial mixture's weights — the components' weights *before* solving, and the point SLSQP started from. Convexity makes the start irrelevant to `optimum`; storing it is what makes the comparison against a gradient run launched from the same mixture an honest one. |
| `initial_divergence` | What that start scored: the row's own step 0, directly comparable to a gradient run's `divergence[0]`. `initial_divergence >= optimum` always. |
| `means`, `covariances` | The frozen components verbatim, so a comparison script can rebuild the *identical* problem without relying on the RNG reproducing the same init. |
| `h1_cond`, `h1_eigmin` | Condition number and smallest eigenvalue of the Gram matrix `H₁` of the frozen components. Convexity makes the optimal **value** unique, but the optimal **weights** only when `H₁ ≻ 0`; near-duplicate components make `H₁` singular and the argmin a whole face. Filter on these before treating a weight mismatch as a defect. `h1_cond` is scale-free, `h1_eigmin` is not — use `h1_cond` across dimensions. |
| `failed` | The configuration raised; the sweep continued. The key columns and `init_weights` are still populated, so a failed row still says which problem it was. |

By default the target is reproducible via
`make_demo_target(k_target=…, dim=…, spread=…, seed=target_seed)` and the init via
`GaussianMixture.random(k_reduced, dim, seed=init_seed)`. With `--target-gen NAME` /
`--init-gen NAME` they come from those `generators.yaml` entries instead, seeded
`[target_seed, dim]` and `[target_seed, dim, init_index]` — exactly as `run_grid` seeds
a gradient run's target and inits, so a row and an experiment naming the same generators
start from bit-identical mixtures. Those rows land under
`data/convex_weights/<target_gen>/<init_gen>/` and carry a null `init_seed`, because the
seed is the triple already on the row. `convex_weights_adam` and `convex_weights_lbfgs`
in `experiments.yaml` name `demo_circle` / `init_spread` for exactly this reason.

This script does **not** train — comparing against the gradient methods belongs in a
separate script/notebook.

## Variables and other theoretical details
The variables in the code and in the paper have different names. The following table maps the paper's notation to the code's variable names:
| Paper | Code | Description |
| --- | --- | --- |
| $N$ | `k_target` | number of components in the target GM |
| $M$ | `k_reduced` | number of components in the reduced GM |
| $D$ | `dim` | dimension of the GM |
| $p$ | --- | reduced GM |
| $q$ | --- | target GM |

## Running tests

```bash
uv run pytest
```

## Adding a new experiment subdirectory

Edit [`dirs.json`](dirs.json), then re-run `python setup_dirs.py`:

- `"experiments"` maps an experiment's `subdir` key to a path, and gets a directory
  under **both** `data/k{a}_to_k{b}/` and `figures/k{a}_to_k{b}/`.
- `"figures_extra"` is a plain list of paths created under `figures/` only.

`setup_dirs.py` materialises the tree for the default component counts (read from
`src/run.py`); runs with other counts create their directories on demand.
