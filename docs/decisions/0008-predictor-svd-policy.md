# Decision 0008: predictor SVD policy

## Status

Accepted and implemented; revised after A03 to supersede the original randomized/automatic
solver policy and the N25 retention decision in [0168](0168-reference-implementation-cleanup.md).

## Decision

Use NumPy full thin SVD for predictor decomposition, regardless of matrix dimensions or retained
rank. The numerical rank and tolerance are calculated from the complete singular spectrum;
only the retained right singular vectors are used in regression. Response-side factorizations
and final coupling remain unchanged. Both response-subspace policies remain supported.

Remove the `svd_solver` and regression `random_state` parameters and the redundant solver and
rank-exactness result fields, without compatibility aliases. CV splitter, synthetic generator
and pipeline transformer random states are unaffected. Adaptive rank search remains a candidate
coverage policy, not a linear-algebra approximation.

Retain partition-local predictor basis reuse under Decision 0168, which also defines
prepared standard pipelines for data-dependent local policies and the subclass boundary.

## Rationale

N25 measured a direct-fit speed advantage for randomized SVD on a large low-rank synthetic
problem, but did not establish a corresponding advantage for optimized complete searches.
The maintainer chose a single numerical route to simplify scientific rank evidence, API,
implementation, testing and documentation. Large individual low-rank fits may become slower.
Historical solver benchmarks are available in Git history of Decision 0168.
