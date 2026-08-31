# Known issues — GM reduction training (2026-08-17)

Memo from a debugging session on `run_training_softmax_without_roll` that
uncovered a broader, pre-existing bug. Kept here so none of this has to be
re-derived or re-run later.

## 2. Open: dead-component covariance blowup under softmax saturation

Running the *full* config (`n_steps=50`, `n_inits=10`, all dims) still
crashes, now downstream of the fix above:

```
uv run python -m src.run lbfgs_softmax_weight_hard_moments_l2
# ... dim=1 OK ...
# dim=2:
torch._C._LinAlgError: linalg.cholesky: (Batch element 0): The factorization
could not be completed because the input is not positive-definite (the
leading minor of order 2 is not positive-definite).
```

Root cause (confirmed via instrumented repro, target `GaussianMixture.random(n_components=5, dim=2, seed=0)`,
prediction init #9 of 10 unseeded `GaussianMixture.random(n_components=2, dim=2)` calls,
fails at LBFGS closure evaluation #42):

- One component's softmax weight saturates to exactly `0.0` (`weights == [1., 0.]`).
- Softmax's gradient w.r.t. its raw logit is `w_i(1 - w_i) ≈ 0` once saturated
  — the dead component gets essentially no more gradient signal.
- With zero weight it contributes ~nothing to the L2 loss, so nothing
  constrains its covariance. It drifts to extreme, ill-conditioned values
  under continued LBFGS steps (observed:
  `cov = [[26580.50, -26580.61], [-26580.61, 26580.72]]`, eigenvalues
  `[1.95e-3, 5.32e4]` — nearly singular by construction).
- `SIGMA * eye` jitter (`src/training.py`, `SIGMA = 1e-4`) is only added
  once, when `lower_cholesky_raw` is first built from the initial
  covariance — not reapplied on every closure evaluation — so it doesn't
  protect against a covariance that drifts into near-singularity later in
  training. Eventually floating-point rounding pushes the near-singular
  Gram matrix `L @ Lᵀ` just barely non-PD, and `torch.linalg.cholesky`
  (called inside `gmtorch/divergences.py::_calc_integral_self_gm_lower_blocked`,
  which needs strict PD, not just PSD) raises with no recovery path.

Not fixed. Options discussed but not decided: leave as-is (rare, only
surfaces with real training runs, not the smoke tests); add per-closure
covariance jitter; clamp `weights_raw` away from saturation; add a minimum
weight floor; catch the Cholesky failure inside the LBFGS line search and
return a large loss instead of crashing.

## 3. Open, broader, more important: hard `sum_to_one`/`weights_positive`
   constraints don't reliably converge for `jr2`/`cs` divergences (and
   sometimes `l2` at dim > 1)

This is what's actually behind the "reduction collapses all components onto
one" behavior seen in the notebooks — it is **not** specific to the softmax
path above, and **not** the mathematically-expected mode-covering behavior
of squared-error divergences. It's a real bug: when the hard weight
constraints (enforced via Cooper's Lagrangian / AugmentedLagrangian dual
ascent, in `run_training`/`run_training_without_roll`) fail to bind, the
optimizer produces an invalid weight vector (doesn't sum to 1, and/or has
negative entries), at which point "the reduced GM" isn't a real probability
mixture any more, and downstream comparisons/plots read as if the
components had collapsed together.

Evidence gathered (background investigation, `run_training`, Adam +
Cooper, 5→2 components, `make_demo_target(seed=0)`, dim=1 unless noted):

- **l2, dim=1**: converges fine. Augmented Lagrangian, 500 steps → valid
  final weights (e.g. `[0.293, 0.709]`, sums to 1.001), means correctly
  spread apart (separation ≈ 5.18). Consistent across seeds.
- **l2, dim=3**: same setup produced an *invalid* weight vector,
  e.g. `[-0.172, -0.101]` — so the failure isn't purely a jr2/cs thing;
  higher dimensionality alone can also break constraint convergence for l2.
- **jr2**: sum-to-one violation plateaus around `0.18` and does not
  decrease from step 200→500, even with the augmented Lagrangian. Final
  weights e.g. `[1.464, -0.280]` (invalid on both counts).
- **cs**: sum-to-one is satisfied (violation → 0), but **positivity is
  not**: across 6 seeds, 4/6 runs ended with a negative-weight component
  (e.g. `[-0.054, 1.054]`, `[1.028, -0.028]`). The same 4 runs are exactly
  the ones where both means collapse onto nearly the same point (separation
  0.13–1.2), while the 2 seeds that happened to stay positive spread
  normally (separation ≈ 5.43). Final divergence is nearly identical
  (4.64–4.69) whether the run collapsed or spread — i.e. once positivity
  breaks, cs's loss landscape goes flat/degenerate rather than having a
  genuine sharp minimum at the collapsed point. That flatness is itself a
  symptom that the "collapsed" solutions are optimizer artifacts, not
  correct answers.

Not yet checked (ran out of scope in this session, not because it's
unimportant):

- Whether `run_training_without_roll` (LBFGS primal / Cooper dual, no
  `.roll()`) shows the same jr2/cs non-convergence, or fares differently
  since it alternates primal/dual per-outer-step rather than rolling them
  together.
- How far the dim > 1 issue extends for l2 (only dim=1 and dim=3 were
  spot-checked; dim=2 untested for this specific question).
- `data/reduction_comparison/scores.parquet` / `scores_2.parquet` (from
  `src/run_reduction_comparison.py`) only store aggregate mixture moments,
  not per-component weights, so they couldn't confirm or deny this
  per-component-level failure either way — not a useful signal source for
  this specific question without re-running with per-component logging.
- `notebooks/gmrc_cowa_reduction.ipynb` and `reduction_method_comparison.ipynb`
  contain no baked-in cell outputs (unexecuted in the checked-in state), so
  they offered no additional direct evidence — the "mixing into one" the
  user recalled seeing must have been observed interactively, not from
  anything persisted in the repo.

### Test coverage gap

`tests/test_training.py::test_separated_clusters_components_split` and
`tests/test_training_without_roll.py::test_separated_clusters_components_split`
are the tests specifically designed to catch collapse-to-one, but **both
only exercise `l2` at `dim=1`**, which is exactly the one combination that
converges reliably. Neither test asserts weight validity (sums to 1,
non-negative) as a first-class check — they only check that means end up
separated, which is a downstream symptom, not the constraint itself. There
is no test file at all for `run_training_softmax_without_roll`.

There is also one pre-existing, currently-failing test, of possibly the
same character (borderline hard-constraint convergence under Adam+roll):

```
uv run pytest tests/test_training.py tests/test_training_without_roll.py -q
# FAILED tests/test_training.py::test_same_k_different_starts_converges_to_zero_hard_constraints
# AssertionError: final loss 1.28e-03 did not reach near zero
# assert 0.0012836456298828125 < 0.001
```
(1 failed, 7 passed as of this session.)

### Suggested next steps (not started)

1. Check the constraint-violation sign/formula in the sibling `gmtorch`
   package (`gmtorch/optimizer.py`: `sum_to_one_hard`, `weights_positive_hard`)
   against Cooper's expected convention — a sign error there would explain
   non-convergence that's consistent across jr2/cs but not l2.
2. Check whether `lr_dual`/`penalty_coefficient` defaults (tuned presumably
   against l2's gradient scale) are simply mismatched for jr2/cs, whose
   gradients may be on a very different scale.
3. Repro the same jr2/cs configs through `run_training_without_roll` to see
   if LBFGS's manual primal/dual alternation is more or less robust than
   Cooper's `.roll()`.
4. Once root-caused, extend `test_separated_clusters_components_split` (or
   add a new, more direct "weights stay on the simplex" test) across all
   three divergences and a couple of dims, for both `run_training` and
   `run_training_without_roll`, so this class of bug is caught by `pytest`
   going forward.
