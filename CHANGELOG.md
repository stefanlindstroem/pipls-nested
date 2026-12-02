# Changelog

## Unreleased

- Simplify downstream analysis by removing `pipls.inspection.PredictionDiagnostics`,
  `PredictionKind`, `prediction_diagnostics()`, `LatentStructure`, `latent_structure()`,
  `PiPLSDisplayFactors`, and `pipls_display_factors()` without compatibility aliases.
  Use response estimates from `predict()` or `OOFReport.oof_predictions`, conventional
  regression metrics, fitted scores, loadings, coefficients, and `model.decomposition_`
  directly. Calculate weighted response directions and choose consistent paired component
  signs downstream.

- Use fitted-model response coordinates in maintained assessment figures rather than
  re-estimating display centers and scales. Evaluate Tobacco predictor reconstruction
  errors in fitted-model predictor coordinates. CV metrics and fitted models are unchanged.

- Make the remaining inspection functions estimator-independent: `biplot_coordinates()`
  accepts matching X-score and X-loading matrices, and `observation_diagnostics()` accepts
  assessed X scores, predictor reconstruction errors, and explicit `training_scores` instead
  of an estimator and predictor matrix. The balancing, score-distance, and squared row-norm
  algorithms are unchanged.

- Add `PiPLSSearchCV.with_fixed_rank(X, y=None)` to resolve a predictor-information policy
  once using the configured preprocessing and return an unfitted search with `FixedRank`.
  Fixed EPV uses matrix dimensions without numerical clipping or a predictor SVD.
  Rename the callable `LocalRankPolicy` protocol to `RankPolicy`, without an alias.

- Change the default predictor-rank policy of `PiPLSSearchCV` from `EPVRank()` to
  exhaustive `RankSearch()` over all feasible integer ranks. To retain the former
  default behavior, explicitly pass `rank_selection=EPVRank()` (with `samples_per_rank=10`).
  Existing explicit rank policies and the default component-selection rule are unchanged.

## 0.2.0 - 2026-11-29

This release continues development of the `pipls` distribution and import package in the
[`pipls-nested` repository](https://github.com/stefanlindstroem/pipls-nested). It includes
backward-incompatible API changes from 0.1.0.

- Revise the public documentation, tutorials, and diagnostic figures. Explain predictor-rank
  policies, adaptive search, model selection, final refitting, and the distinction between
  fitted, out-of-fold, and independent-test response estimates.

- Rename `PredictionDiagnostics.predicted` and `predicted_standardized` to `estimated` and
  `estimated_standardized` to cover fitted and predicted responses consistently. The result
  constructor uses `estimated`; no compatibility aliases are retained. The `prediction_diagnostics()`
  function signature, provenance labels and numerical calculations are unchanged.

- Raise valid data-dependent local policy ranks to the candidate component count without a
  warning. Component feasibility uses the common hard predictor-rank ceiling; EPV caps apply
  to the baseline only. Record the realized ranks in CV and refit evidence.

- Validate raw inputs to manual refitting before any preprocessing, consistently with search
  fitting; reject mismatched sample counts rather than truncating observations.

- Accept user-defined callable spectral rank policies in `PiPLSSearchCV`, using `PredictorInfo`
  from each prepared training partition. Validate returned ranks without clipping, retain the
  saved policy independently of selection evidence, and reuse standard pipeline preparation.
  Custom pipeline subclasses are not supported with user-defined spectral policies.

- Require integer `n_components` and `predictor_rank` in `PiPLSRegression`. Move EPV and
  all rank selection to `PiPLSSearchCV`; ordinary CV of a selected model now retains both
  dimensions. Report fixed full-input dimensions in `best_params_`.

- Separate saved executable selection configurations from immutable rank evidence. Record
  local policy descriptions, full-input ranks and per-search fit identifiers; reject selection
  handoffs from separate search fits even when the numerical evidence agrees.

- Retain the exact predictor spectrum and introduce callable built-in local rank policies.
  EPV pipeline searches reuse the training-local preprocessing realization for candidates and
  automatic refit, without changing the regression interface.

- Rename `CVRank` to `RankSearch` in `pipls.selection`, without changing its parameters or
  search behavior. No compatibility alias is retained.

- Reject nested OOF report construction when the fitted regression no longer retains the
  search selection provenance.

- Consolidate latest-compatible dependency checks into the supported-Python CI matrix, qualify
  examples with their dedicated extra, and limit non-deployment workflows to read-only access.

- Require all maintained documentation figure groups and standalone diagrams during source-
  distribution qualification, and reject special filesystem entries during archive extraction.

- Restrict cleanup to repository outputs, preserve unrelated renderer files, and protect tracked
  files during dependency-independent snapshot creation. Existing snapshot archives remain replaceable.

- Align documentation and development build requirements, declare PyYAML for documentation, and
  keep maintainer records, tests and Git snapshot tooling out of source distributions.

- Remove the `textalloc` dependency from all extras; Pulp biplot labels use Matplotlib directly.

- Reject complex-valued numerical inputs to standardized scoring, inspection and OOF evidence
  rather than discarding imaginary components during conversion.

- Remove the algebraic ceiling attribute `PiPLSRegression.max_predictor_rank_`.
  Numerical predictor rank remains available in `decomposition_.predictor_numerical_rank`;
  the search estimator retains its common feasibility bound `max_predictor_rank_`.

- Store fitted selection provenance on the terminal `PiPLSRegression` rather than on its
  enclosing pipeline. Refitting the regression clears the previous selection.

- Remove the legacy regression `scale` parameter. Use independent Boolean `scale_x` and
  `scale_y` controls, both defaulting to `True`. Default numerical behavior is unchanged.

- Shorten public result names to `ComponentPath`, `PredictorRankEvidence`,
  `PredictorRankProfile`, `Selection`, `FoldResult`, and `OOFReport`, retaining their
  existing module locations. Estimator and method-specific representation names are unchanged.

- Use aggregation-first component-path and selection statistics: `mean_cv_mse`, `std_cv_mse`,
  `reference_mean_cv_mse`, and `reference_std_cv_mse`. Rank rules use `max_rank` rather than
  `max_predictor_rank` (the search estimator retains `max_predictor_rank_`).
- Use `"cv"` instead of `"optimized"` for CV predictor-rank policy evidence. Prediction-kind
  identifiers are `"fitted"`, `"fixed_oof"`, `"selection_conditioned_oof"`, `"nested_oof"`, and
  `"external"`; human-readable figure labels are unchanged.

- Use full thin SVD exclusively. Remove regression `svd_solver` and `random_state` and
  decomposition `predictor_svd_solver` and `predictor_numerical_rank_is_exact`.
  Numerical rank and rank tolerance remain available.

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
