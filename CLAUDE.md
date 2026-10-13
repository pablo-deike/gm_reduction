# CLAUDE.md

Master's thesis on **Gaussian Mixture reduction**: compress a large GM into a
smaller one by minimising a divergence, optionally under moment-matching
constraints. Judged by divergence, information-theoretic measures, and conservation
of central moments. Two independent families:

- **gradient** — `src/training.py`, declared in `experiments.yaml`, run by `src/run.py`.
- **classical merge** — `src/reduction/` (Runnalls, GMRC, COWA; Crouse et al., FUSION
  2011). One-shot, no `TrainingConfig`, outside the manifests.

Sibling dependency `gmtorch` (`../gmtorch/`, editable) supplies `GaussianMixture`,
the divergences, `GmOptimizer`, and the constraint specs.

## Notation

| Paper | Code | Meaning |
| --- | --- | --- |
| $N$ | `k_target` | components in the target |
| $M$ | `k_reduced` | components in the reduced GM |
| $D$ | `dim` | dimension |
| $p$ | --- | reduced GM |
| $q$ | --- | target GM |

Docstrings and docs stay concise and write maths as LaTeX source — `\Sigma`,
`x_i`, `r^*` — never Unicode `Σ` or superscripts.

## Commands

```bash
uv sync && uv run python setup_dirs.py         # deps; data/ and figures/ trees from dirs.json
uv run pytest # do not run tests as they are incredibly slow
uv run python -m src.run --list         # also: <names>, --all
uv run python -m src.run hard_moments --n-steps 3 --n-inits 1     # smoke run
uv run python src/plot_training_results.py
uv run python -m src.grid_search   lbfgs_smoke_tuning --dry-run    # axes + trial count
uv run python -m src.optuna_search penalty_schedule_optuna --n-trials 40
uv run python -m src.refine        penalty_schedule_optuna   # re-run the winner
```

The drivers share `--list`/`--dry-run` and the budget overrides; see `--help`.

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

| Path | Role |
| --- | --- |
| `experiments.yaml` / `generators.yaml` / `search.yaml` / `warm_start.yaml` | the four manifests; a `search.yaml` key starting with `_` is a YAML anchor, not a search |
| `src/utils.py` | `run_grid` (sweep + average over inits), standard grid plots |
| `src/results_io.py` | the row schema — every driver's sole writer |
| `src/search_core.py` | shared search logic; neither driver imports the other |
| `src/run_classical.py` | Crouse benchmark of a refinement (called by `src.refine`) or, with `--experiments`, of an SLSQP solve; own schema, ISE only |
| `src/run_slsqp.py` | SLSQP solve of an experiment, hard constraints only, each equation posed as one equality whatever the manifest says; `run_grid` as in `src.run`, shared schema |
| `src/run_convex_weights.py` | exact optimum of the weights-only problem — **reference, not training** |
| `notebooks/` | scratch; not thesis output, but the only place the divergences are seen in action |

## Invariants

Not obvious from any single file, and they break quietly.

**Training**

- Loops optimise the reduced GM in place, covariances as `\Sigma = L L^T`; `SIGMA`
  jitter goes on `L` only when the covariances are trainable.
- Every loop records through `training._record_state`, *before* its update: index 0
  is the untrained start (never a best-iterate candidate) and no update follows the
  last record, so `finals` is the last recorded state — `n_steps - 1` updates.
- Optimiser parameters are filtered on `requires_grad`, so
  `set_trainable(gm, ["weights"])` is the *entire* mechanism behind the convex
  weights-only runs.
- Early stops right-pad histories back to `n_steps` so runs stack; `steps_run` is
  captured before padding.
- A `warm_start` reduces the target at run time and forces one initialisation;
  `init_gen` stays the cold draw, recorded but never trained.

**Results**

- One row schema for every driver, built only by `results_io.result_row`: a run is a
  one-trial search, a refinement fills the provenance block. Missing values are null,
  never absent; an unknown column raises. Only `lambda_<name>` varies.
- `src/reduction/` internals pass raw `(weights, means, covariances)`; build a
  `GaussianMixture` only at the public boundary, since its constructor re-validates
  what merge intermediates need not satisfy.

**Searches**

- `search_core.rank_trials` is the *only* "which trial won" rule — `src.refine` replays
  its head, `.best.yaml` records it. Feasible trials by `search_objective` (final
  divergence plus each soft penalty at the *base's* `lambda`), then infeasible ones
  least-violating first. `training.best_key` ranks iterates the same way, with
  `src.refine` passing the base's soft weights.
- Only **hard** violations go to Optuna's `constraints_func`; report via
  `best_feasible`, since `study.best_trial` ignores the constraints.
- `run_grid` seeds the target globally, so trials are paired — except when the
  generators are themselves an axis.
- `k_target` / `k_reduced` resolve in `load_searches`: the search's own, else the
  base generators' `k`, else the default.
- `jr2` stays in `LOSS_FNS` so old results load, but no manifest trains on it: it can
  go negative, so its minimum is not the target.
- `src.refine` re-runs the winner from step 0 on the same target and inits (read from
  the row, not the manifest), so its first `n_steps` reproduce the search;
  `--min-change`/`--stagnation-window` forfeit that prefix. `src.run_classical` reads
  the target from the refine or SLSQP row too, never regenerating it.

## Data layout

Under `data/`. Runs go to `k<target>_to_k<reduced>/<method>/<target_gen>/` (`<method>`
from `dirs.json`; the `<target_gen>` level only when a generator is named). Searches
and refinements have their own top level (`grid_search/`, `optuna_search/`,
`refine/`), each Parquet beside a `<stem>.best.yaml`; `classical/<stem>.parquet` is
the benchmark of each refinement. `slsqp/k<target>_to_k<reduced>/<experiment>.parquet`
is an experiment's SLSQP solve, joined to refinements by `base` and target; beside it
`<experiment>.path.parquet` holds each reported start's iterates (`slsqp_record_path`),
and `classical/k<target>_to_k<reduced>/<experiment>.parquet` is its classical benchmark.

## Maintaining this file

Budget: **~900 words**; it is loaded into every context. Update it when a convention
or invariant changes. Add nothing recoverable by opening one file — algorithm
internals, derivations, option lists, past rationale. Those go in the module
docstring, updated by the same edit that changes the code. No changelog.
