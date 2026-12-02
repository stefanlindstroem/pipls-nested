# Decision 0094: finite inspection calculations and immutable result storage

## Status

Accepted. Revised to separate producer-side numerical validation from result-record storage.

## Context

The inspection layer returns frozen records including `LatentStructure`, `BiplotCoordinates`,
`PiPLSDisplayFactors`, and `ObservationDiagnostics`. Inspection helpers perform sums of squares,
norms, means, covariance products, and factor products that can overflow even when their inputs
are finite.

An earlier implementation also made every result constructor an exhaustive cross-field validation
boundary. That duplicated checks already performed while producing the records and mixed numerical
safety with storage semantics.

## Decision

1. Public inspection functions validate their user/model inputs and own the semantic consistency of
   the records they return.
2. Inspection result records store array fields as defensive read-only float64 or platform-integer
   copies. Their constructors do not independently revalidate all producer-owned cross-field
   relationships.
3. Array-containing records reconstruct through their constructors during unpickling so read-only
   NumPy storage is restored.
4. Biplot norms use max-scaled Euclidean calculations, and the balancing factor is formed as a
   quotient of square roots rather than by first forming a potentially overflowing norm ratio.
5. Observation score covariance is formed after one common finite scaling of the centered training
   scores. This preserves the Moore--Penrose score distance while avoiding overflow in the
   covariance product. X-reconstruction residuals use scaled row-wise squared norms.
6. If a mathematically requested inspection quantity cannot be represented as finite float64, the
   producing helper raises `ValueError` naming that quantity. Expected floating-point warnings are
   suppressed only around the checked operation; nonfinite produced results never escape.
7. These safeguards do not add thresholds, probability limits, outlier labels, uncertainty claims,
   or rendering behavior.

## Consequences

The retained fitted-model inspection results preserve their values, shapes, defensive copies,
and numerical safety. Conventional response assessment follows
[Decision 0042](0042-model-inspection-and-post-analysis.md#response-assessment-contract). The package no longer maintains a second exhaustive validation model for
arbitrary direct construction of inspection result records.

Dataset metadata policy is owned separately by Decision 0015 and is not part of this
inspection-result contract.
