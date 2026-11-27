# Decision 0092: cap path selection by fold numerical rank

## Status

Accepted and implemented. Decision 0154 preserves fold numerical-rank preflight, removes the
$n/c$ term from the general search ceiling, and confines it to the explicit EPV policy.

## Context

`PiPLSSearchCV` previously bounded predictor rank by total-sample support, transformed feature count,
and centered training-fold dimensions. The fixed Pi-PLS core separately rejects a requested rank
above the numerical rank of its preprocessed predictor matrix. A rank-deficient training fold could
therefore make one otherwise admissible candidate abort the complete path search, even when lower
ranks were valid.

Rank deficiency is an expected numerical condition. The search meta-estimator should construct only
candidates that every materialized training fold can fit, including when a supported pipeline
changes the predictor representation inside each fold.

## Decision

Determine the hard rank ceiling across the materialized training partitions and the full-input
refit partition, including with `refit=False`. For each partition, fit preprocessing only on its
training observations, apply the terminal regression's predictor centering/scaling, and use the
full thin predictor SVD under [0008](0008-predictor-svd-policy.md). No response-subspace fit is
needed for predictor feasibility. Use the same verified numerical rank as fixed fitting.

The hard domain and integer cap are defined in [0154](0154-full-domain-predictor-rank-selection.md)
and [Mathematics](../maintainers/mathematics.md#path-selection-boundary). Resolve local policies
per partition under [0166](0166-compositional-selection-and-nested-validation.md); do not replace
all realized ranks with the common minimum. Validate explicit candidate domains before scoring.
If a partition has no feasible positive rank, fail clearly and transactionally. Unrelated
preprocessing warnings remain visible. Reuse and pipeline preparation follow
[0168](0168-reference-implementation-cleanup.md).

## Consequences

`max_predictor_rank_` records the common feasibility bound, which limits admissible component
counts for data-dependent local policies. This does not necessarily equal every realized rank.
