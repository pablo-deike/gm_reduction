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

All scripts live in `src/` and can be run directly with uv

### Individual training experiments

Each script runs a grid of training configurations and saves results to `data/`:

| Script | Description |
|--------|-------------|
| `optimizer_training_weights_constraints.py` | Hard weight constraints (sum-to-one, positivity), soft mean matching |
| `optimizer_training_moments_constraint.py` | Hard/soft moment constraints |
| `optimizer_training_mean_constraint.py` | Mean-matching constraints |
| `optimizer_training_augmented_weights_constraints.py` | Augmented Lagrangian formulation |
| `optimizer_training_l2_regularization.py` | L2 regularisation on weights |
| `optimizer_training_l2_second_moment_regularization.py` | L2 regularisation on second moments |
| `optimizer_training_constraint_search.py` | Exhaustive search over all hard/soft constraint combinations |

Run any of them directly:

```bash
uv run python src/optimizer_training_weights_constraints.py
```

Results are saved as `.pkl` files under `data/k5_to_k2/` (or `data/constraint_search_results.parquet` for the constraint search).

### Plotting results

After running experiments, generate all figures from saved results:

```bash
uv run python src/plot_training_results.py           # plots all .pkl experiment results
uv run python src/plot_constraint_search_results.py  # plots constraint search parquet
```

Figures are saved to the mirrored `figures/` tree.

#### Plotting a subset

`plot_training_results.py` accepts one or more positional filters to plot only
selected results. Each filter matches either a **directory segment** under
`data/` or a **file stem** (the `.pkl` filename without extension):

```bash
# By directory segment (any contiguous part of the path under data/)
uv run python src/plot_training_results.py lbfgs
uv run python src/plot_training_results.py k5_to_k2/lbfgs
uv run python src/plot_training_results.py deep_training/l2

# By file stem (plots every matching pickle, in any subdir)
uv run python src/plot_training_results.py reduction_hard_moments

# Multiple filters at once
uv run python src/plot_training_results.py lbfgs deep_training/l2
```

Add `--ignore-errors` to skip any pickle that fails to load or plot instead of
crashing:

```bash
uv run python src/plot_training_results.py --ignore-errors
```

## Running tests

```bash
uv run pytest
```

## Adding a new experiment subdirectory

Edit `dirs.json` to add entries under `"data"` and/or `"figures"`, then re-run `python setup_dirs.py`.
