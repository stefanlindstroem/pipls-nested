# Decision 0009: public parameter validation and statistical-support warning

Status: accepted and implemented. [0166](0166-compositional-selection-and-nested-validation.md)
owns rank-policy configuration and fit-local resolution. Direct regression accepts prescribed
integer dimensions and warns at $n/r_\Pi<3$; infeasible ranks raise errors.

## Decision

Constructor parameters are validated at the start of `fit()` before array copying, cross-validation
materialization, or numerical decomposition.

- `n_components` and an integer `predictor_rank` must be positive Python or NumPy integers.
  Booleans and integral-valued floats are rejected.
- Integer `cv` values must be at least 2. NumPy integers are normalized to Python integers.
  Cross-validation splitter objects and explicit split iterables remain supported.
- `n_jobs` must be `None` or a nonzero Python or NumPy integer. Negative joblib values remain
  valid.
- `scale_x`, `scale_y`, and `copy` accept only Python or NumPy booleans (Decision 0153).
- Invalid scalar `scoring` and rank-policy values fail with package-level `ValueError`
  messages rather than incidental errors from dependencies.

When `EPVRank(samples_per_rank=c)` uses finite $1<c<5$, the search emits one public
`PredictorRankSupportWarning` per fit. The EPV coefficient does not constrain integer-rank search.
The rank-bound calculation saturates safely at the algebraic limit.

## Consequences

- Invalid exposed controls fail early and consistently.
- NumPy scalar integers and booleans receive deliberate, tested treatment.
- Low-support rank rules remain permitted but cannot be used silently.
- Internal CV candidate fits do not repeat the warning because they use explicit integer ranks.
- API-level tests cover invalid, boundary, NumPy-scalar and degenerate values.
