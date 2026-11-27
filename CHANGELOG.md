# Changelog

## 0.1.0 - 2026-09-29

Initial public release of `pipls`, the Python implementation of panoramic partial least squares
(Π-PLS).

- Provide scikit-learn-style estimators for fixed Π-PLS fitting and cross-validated model
  selection across component count and retained predictor rank, with composable selection rules
  and fit-local EPV rank resolution.
- Support automatic refitting, prediction, nested and selection-conditioned out-of-fold
  diagnostics with fold-level evidence extracted from native scikit-learn `cross_validate`
  results, and inspection of paired predictor and response directions, coupling strengths,
  and regression coefficients.
- Reuse verified exact predictor decompositions across eligible search candidates within a
  training partition, retaining randomized SVD and ordinary pipeline fitting where reuse is
  not applicable.
- Include the peer-reviewed cross-covariance construction and an explicit least-squares
  response-subspace extension.
- Ship the Pulp, Sugarcane, and Tobacco reference datasets with provenance and license notices, plus
  a validated synthetic-data generator.
- Provide maintained tutorials, executable examples, strict documentation, package-distribution
  checks, and automated tests across Python 3.10 through 3.14.
