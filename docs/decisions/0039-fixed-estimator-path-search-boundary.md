# Decision 0039: fixed estimator and path-search boundary

## Status

Accepted and implemented. [0166](0166-compositional-selection-and-nested-validation.md) owns
current selection and refitting. [0154](0154-full-domain-predictor-rank-selection.md) owns the
rank-domain boundary; [0155](0155-response-subspace-selection-policies.md) owns response-subspace
configuration. [0167](0167-native-validation-and-report-construction.md) owns OOF extraction.

## Context

`PiPLSRegression` once mixed fixed-rank fitting with internal predictor-rank selection while a
separate search object evaluated the triangular component/rank path. That duplicated
model-selection responsibility and made an apparently ordinary estimator fit perform hidden
cross-validation.

The package instead needs one direct estimator for an explicit Pi-PLS model and one dedicated
meta-estimator for package-owned path evaluation and selection.

## Decision

`PiPLSRegression` fits prescribed integer `n_components` and `predictor_rank`.

- Rank policy configuration and resolution belong to `PiPLSSearchCV` under Decision 0166.
- `fit()` performs no cross-validation or CV-based parameter selection.
- Cross-validation controls, scoring controls, OOF reporting, and search-result state do not belong
  to the fixed estimator.
- A direct fit emits `PredictorRankSupportWarning` when $n/r_\Pi < 3$; algebraically
  infeasible ranks remain errors.

`PiPLSSearchCV` is the standard package interface for Pi-PLS model selection.

- With `RankSearch`, it evaluates the admissible triangular surface $1 \leq h \leq r_\Pi \leq r_{\Pi,\mathrm{max}}$.
- Its ordinary optimized rank domain is bounded by hard fold feasibility plus any explicit user
  restriction; the statistical $n/c$ heuristic belongs only to the explicit EPV policy.
- It materializes the splits and evaluates integer-configured estimator clones. A local policy
  instead resolves a rank per fitting partition and searches the admissible component counts.
- `fit()` selects a conditioned row and refits by default; `refit=False` retains evidence
  without a predictive model (Decision 0166).
- Selected-row lookup and explicit refitting are post-fit search operations; OOF reporting uses
  native validation and the separate report constructor.
- Controlled internal candidate fits suppress only the expected `PredictorRankSupportWarning`; other
  warnings and errors remain visible.

Direct `PiPLSRegression` instances remain compatible with ordinary scikit-learn meta-estimators when
users supply explicit valid rank pairs. Repository examples use `PiPLSSearchCV` for the standard
Pi-PLS path rather than presenting a rectangular external `GridSearchCV` grid as the primary
workflow.

`response_subspace` remains fixed-estimator configuration under Decision 0155. Search preserves the
configured estimator-template policy while optimizing only component count and predictor rank; a
comparison of response-subspace policies therefore uses separate estimator templates rather than a
third search dimension.

## Consequences

- Fixed fitting and model selection have separate public owners.
- Search fitting produces inspectable path evidence and refits automatically unless disabled.
- Ordinary path analysis uses one CV layer; independent post-selection assessment requires a separate
  outer resampling design or untouched external data.
- Decision 0154 defines the full-feasible integer domain and its coverage boundary; Decision 0166
  defines fit-local rank policies.
- Supported pipelines require no public parameter-prefix control because the terminal Pi-PLS step
  is unique and inferred.
