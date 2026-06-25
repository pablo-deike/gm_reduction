# Synthetic mixture generators

Produces *input* mixtures for the GMR pipeline plus the ground-truth moments
(`true_mean = E[x]`, `true_cov = Cov[x]`, from `gm.expectation()` / `gm.covariance()`)
a moment-preserving reduction is scored against.

## Structured sampler (`structured_sampler.py`)

One knob per property, each chosen so the knob maps to a single, exact quantity.

- **Means**: `μ_k = separation · σ · z_k`, `z_k ~ N(0, I)`. Pairwise distance
  `‖μ_i − μ_j‖ = separation · σ · ‖z_i − z_j‖`, i.e. scales **linearly** with
  `separation` at fixed seed so the overlap is controlled directly.
- **Covariances**: `Σ_k = Q diag(λ) Qᵀ`, `Q` a random rotation, `λ` log-spaced over
  `[σ², σ²·anisotropy]`. Condition number `κ(Σ_k) = λ_max/λ_min = anisotropy` **exactly**;
  only orientation is random (so components aren't identical and axis-aligned). For
  `dim = 1`, `Σ = [[σ²]]` (anisotropy is undefined).
- **Weights**: `w ~ Dir(weight_imbalance · 1)`. Concentration → uniformity:
    `Var[w_k]` decreases as `weight_imbalance` increases(if it's large near-uniform, otherwise few dominant
  components, the recursive-posterior shape).

`σ² = BASE_VAR = 1`, so `separation`/`anisotropy` are in component-std / variance units.

## Digital-twin step (`digital_twin.py`)

One recursive-estimator step; component count grows `k → k · n_regimes`, which is why
reduction is needed.

- **Time update**: each prior component branches per regime: `μ ← μ + drift`,
  `Σ ← Σ + process_var · I`, weight `← w · (1/n_regimes)`.
- **Measurement update**: `posterior ∝ prior · N(y, R)`, computed by
  `bayesian_fusion_gmm` (normalized product of densities). With `H = I` this is the
  information-form Kalman update `Σ⁺ = (Σ⁻¹ + R⁻¹)⁻¹` plus reweighting by the overlap
  `N(y; μ_pred, Σ_pred + R)`: no hand-rolled Kalman algebra.
- **Ground truth** — true state advanced under `true_regime`, observed as
  `y = x + N(0, R)`; stored for traceability.

## Manifest (`synthetic_manifest.json`)

`structured`: lists swept by cartesian product —
`dim`, `order` (k), `separation`, `anisotropy`, `weight_imbalance`, `seeds`.

`twin`:
- `prior`: args to the structured sampler for the step-0 belief.
- `regimes`: latent hypotheses `{name, drift, process_var}` (one branch each).
- `measurement`: `obs_var` = R, `true_regime` = generator of the ground truth.
- `seed`: RNG for the ground-truth draw.
