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
uv run python -m src.run hard_moments lbfgs_hard_weight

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
script (it produces a parquet rather than per-experiment pickles):

```bash
uv run python src/optimizer_training_constraint_search.py
```

Results land in `data/constraint_search_results.parquet`.

### Toy problems (notebooks)

Interactive 1-D/2-D demos live in [`notebooks/`](notebooks/) and use the helpers
in [`src/toy.py`](src/toy.py):

```bash
uv run jupyter lab notebooks/toy_reduction.ipynb
```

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

## Variables and other theoretical details
The variables in the code and in the paper have different names. The following table maps the paper's notation to the code's variable names:
| Paper | Code | Description |
| --- | --- | --- |
| $N$ | `k_target` | number of components in the target GM |
| $M$ | `k_reduced` | number of components in the reduced GM |
| $D$ | `dim` | dimension of the GM |

## Running tests

```bash
uv run pytest
```

## Adding a new experiment subdirectory

Edit `dirs.json` to add entries under `"data"` and/or `"figures"`, then re-run `python setup_dirs.py`.
