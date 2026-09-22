# CLAUDE.md

Master's thesis on **Gaussian Mixture reduction**: compress a large GM into a
smaller one by minimising a divergence, optionally under moment-matching
constraints. Judged by divergence, information-theoretic measures, and conservation
of central moments. Two independent families:

- **gradient** — `src/training.py`, declared in `experiments.yaml`, run by `src/run.py`.
- **classical merge** — `src/reduction/` (GMRC, COWA; Crouse et al., FUSION 2011).
  One-shot, no `TrainingConfig`, outside the manifests.

Sibling dependency `gmtorch` (`../gmtorch/`, editable) supplies `GaussianMixture`,
the divergences, `GmOptimizer`, and the constraint specs.

## Notation

| Paper | Code | Meaning |
| --- | --- | --- |
| $N$ | `k_target` | components in the target |
| $M$ | `k_reduced` | components in the reduced GM |
| $D$ | `dim` | dimension |

Docstrings and docs stay concise and write maths as LaTeX source — `\Sigma`,
`x_i`, `r^*` — never Unicode `Σ` or superscripts.

## Commands

```bash
uv sync && uv run python setup_dirs.py         # deps; data/ and figures/ trees from dirs.json
uv run pytest # do not run tests as they are incredibly slow
uv run python -m src.run --list         # also: <names>, --all
uv run python -m src.run hard_moments --n-steps 3 --n-inits 1     # smoke run
uv run python src/plot_training_results.py
uv run python -m src.grid_search   lbfgs_moments_tuning --dry-run  # axes + trial count
uv run python -m src.optuna_search penalty_schedule_optuna --n-trials 40
uv run python -m src.refine        penalty_schedule_optuna   # warm-start the winner
```

All four drivers share `--list`/`--dry-run` and the budget overrides (`--n-steps`,
`--n-inits`, `--dims`, ...); see `--help`.

## Conventions

- **Declarative first.** A new experiment, generator, warm start or search is a
  YAML entry, never a new Python file. Python is for new *vocabulary* only:
  constraint types (`src/experiments.py`), region shapes (`src/generators.py`),
  reduction methods (`src/warm_starts.py`).
- **Running and plotting are separate.** Run scripts write Parquet and nothing else;
  plot scripts read it back, importing `src/plot_style.py` for its side effect
  (thesis fonts) before creating any figure.
- Weight positivity and sum-to-one are almost always hard, including in tests.
  Mean and covariance matching are the ones worth varying.

## Where things are

Filenames cover the rest; these don't explain themselves.

| Path | Role |
| --- | --- |
| `experiments.yaml` / `generators.yaml` / `search.yaml` / `warm_start.yaml` | the four manifests; a `search.yaml` key starting with `_` is a YAML anchor, not a search |
| `dirs.json` | authoritative list of *method* subdirs |
| `src/run.py` | experiment CLI; **sole source of `k_target` / `k_reduced`** |
| `src/utils.py` | `run_grid` (sweep + average over inits), standard grid plots |
| `src/experiments.py` / `src/generators.py` | manifest → objects; the vocabularies |
| `src/results_io.py` | the row schema — every driver's sole writer |
| `src/search_core.py` | shared search logic; neither driver imports the other |
| `src/run_convex_weights.py` | exact optimum of the weights-only problem — **reference, not training** |
| `src/reduction/params.py` | raw-tensor ↔ `GaussianMixture` boundary |
| `notebooks/` | scratch; not thesis output, but the only place the divergences are seen in action |

## Invariants

Not obvious from any single file, and they break quietly.

**Training**

- Loops optimise the reduced GM in place; covariances as `\Sigma = L L^T`.
- Optimiser parameters are filtered on `requires_grad`, so
  `set_trainable(gm, ["weights"])` is the *entire* mechanism behind the convex
  weights-only runs — same loops, no separate path.
- Loops early-stop on a divergence plateau, then right-pad histories back to
  `n_steps` so runs still stack. `steps_run` is captured *before* padding.
- `run_training_unrolled` rejects the augmented formulation, so it has no ρ.
- A `warm_start` reduces the *target* at run time, never persisted. It forces one
  initialisation (`n_inits` is a random-start concept); `init_gen` stays the cold
  draw, recorded at step 0 but never trained.

**Results**

- One row schema for all four drivers, built only by `results_io.result_row`: a run
  is a one-trial search, a search is more rows, a refinement fills the provenance
  block. What a driver lacks is null, never absent, so the files stack; an unknown
  column raises at the writer. Only `lambda_<name>` varies — one per soft constraint.
- `search_core.rank_trials` is the *only* "which trial won" rule: `src.refine`
  replays its head and `.best.yaml` records it, so they cannot disagree.

**`src/reduction/`**

- Internals pass raw `(weights, means, covariances)`. The `GaussianMixture`
  constructor re-validates (`eigvalsh`, sum-to-one) what merge intermediates need
  not satisfy — build mixtures only at the public boundary.

**Searches**

- `run_grid` seeds the target globally, so trials are paired — except when the
  generators are themselves an axis, which compares different problems on purpose.
- `run_one_trial` never re-raises; a bad config returns `failed=True`.
- Optuna minimises final divergence *always*; only **hard** violations go to
  `constraints_func` (soft ones are already in the objective). Report via
  `best_feasible` — `study.best_trial` ignores the constraints.
- One study per `(dim, loss_fn)` — the divergences sit on different scales.
- `stagnation_window: 0` means no early stop, keeping trial budgets comparable.
- `src.refine` re-runs the winner from step 0 on the same target and inits (read
  from the row, not the manifest), so its first `n_steps` reproduce the search
  exactly; `--min-change`/`--stagnation-window` forfeit that prefix.

**Convexity**

- Fixed means and covariances make the problem convex with an exact optimum: a
  simplex QP for `l2`, the homogenised QP for `cs`; JR2 admits neither. Unique only
  when `H_1 \succ 0`, hence `h1_cond` / `h1_eigmin`.

## Data layout

Under `data/`. Runs go to `k<target>_to_k<reduced>/<method>/<target_gen>/`, where
`<method>` comes from `dirs.json` and the `<target_gen>` level appears only when the
experiment names a generator — so no two runs overwrite each other. Searches and
refinements keep their own top level (`grid_search/`, `optuna_search/`, `refine/`),
each Parquet beside a `<stem>.best.yaml` giving the winning config per cell.

## Maintaining this file

Budget: **~900 words**; it is loaded into every context. Update it when a convention
or invariant changes. Add nothing recoverable by opening one file — algorithm
internals, derivations, option lists, past rationale. Those go in the module
docstring, updated by the same edit that changes the code. No changelog.
