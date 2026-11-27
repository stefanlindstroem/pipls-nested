# PiPLSSearchCV

Use `PiPLSSearchCV` for cross-validated model selection. The search evaluates admissible
candidate configurations: `n_components` is the paired latent-mode count $h$, and predictor
rank is determined by a local policy or selected by CV. Use [`PiPLSRegression`](regression.md)
when both structural dimensions are prescribed and no model selection is required.

`fit()` evaluates the search, selects a conditioned path row, and by default refits it on
the complete input. `best_estimator_` retains that model; `predict()` delegates to it and
`score()` uses the configured scorer. Set `refit=False` for evidence-only fitting.
`select()` inspects an immutable row, `fit_selected()` fits a fresh model without changing
the search. Native `cross_validate()` evaluates either estimator; `OOFReport.from_cv_results()`
constructs scientific diagnostics.

Candidate-estimator settings such as scaling, response-subspace policy, and copy policy belong
to the supplied `PiPLSRegression` estimator or terminal pipeline step. Search replaces
the two integer parameters `n_components` and `predictor_rank` on cloned candidates. The search
owns both policies independently of the template; the defaults are `EPVRank()` and
`MinimumCVMSE()`.

Exact search-domain, predictor-rank-policy, scoring, validation, selection, provenance, and
computational contracts are defined in [Path and selection](../path_selection.md). Exact stored-split
reuse and OOF reporting contracts are defined in [OOF diagnostics](../oof_diagnostics.md).
Worked model-selection procedures belong to the [tutorials](../tutorials/synthetic.md) and
[examples](../examples.md).

::: pipls.PiPLSSearchCV
    options:
      members:
        - fit
        - select
        - fit_selected
        - predict
        - score
        - predictor_rank_profile

## Selection rules

Configuration objects; strategy-specific parameters belong to the corresponding rule.
`FixedRank` and `EPVRank` are also callable with `PredictorInfo`. The search accepts
user-defined callables satisfying `LocalRankPolicy`.

### User-defined local rank policies { #custom-local-rank-policies }

A `LocalRankPolicy` is a callable with interface `policy(info: PredictorInfo) -> int`. The input
supplies the number of training observations and transformed predictors, the full descending
singular spectrum (read-only), and the verified numerical rank. It describes
exactly the centered, optionally scaled predictor block used by regression, after any fitted
pipeline preprocessing. The policy receives neither responses nor validation data, nor the
candidate component count. Pass the callable itself as `rank_selection`, not its evaluated
integer result.

The search evaluates the policy once for each prepared inner training partition and the full
search input, including when `refit=False`. The returned rank must be an integer (Python or
NumPy, not Boolean or floating point) between 1 and
`min(info.n_features, info.n_samples - 1, info.numerical_rank)` inclusive. Invalid ranks raise an
error identifying the partition. Each candidate uses the larger of the valid returned rank and
its component count, without a warning for this adjustment. The common component domain is
bounded by the response dimension and the hard predictor-rank limit, not the policy returns.
See the [local rank rule](../path_selection.md#epv-policy).

Policies must be deterministic for the supplied information and configuration, must not mutate
that input or their configuration, and must support independent cloning. No inheritance is
required. Scikit-learn clones parameterized estimators and deep-copies ordinary callable
configurations. Inheriting from `sklearn.base.BaseEstimator` additionally supports nested
parameter inspection and `set_params()`. Use importable classes or functions for standard
pickle serialization, and avoid mutable external state or closures that defeat cloning. The
policy must be serializable for parallel and persistence workflows in which it is used.

Use direct regression or a standard scikit-learn `Pipeline` as the search template; custom
pipeline subclasses are not supported with user-defined spectral policies (see the
[preparation contract](../path_selection.md#pipelines-and-fold-local-preprocessing)).
No extra SVD is needed to obtain the supplied spectrum. See
[local-policy evidence](../path_selection.md#epv-policy) and
[refitting](../path_selection.md#final-model-refitting) for the corresponding result contracts. The
saved executable configuration is cloned separately from immutable evidence; for user-defined
policies the informational description is the qualified class or function name, not a
serialization of its parameters.

::: pipls.selection.PredictorInfo
    options:
      members: false

::: pipls.selection.LocalRankPolicy
    options:
      members: false

### Built-in rank and component rules

::: pipls.selection.FixedRank
    options:
      members: false

::: pipls.selection.EPVRank
    options:
      members: false

::: pipls.selection.RankSearch
    options:
      members: false

::: pipls.selection.FixedComponents
    options:
      members: false

::: pipls.selection.MinimumCVMSE
    options:
      members: false

::: pipls.selection.BestScore
    options:
      members: false
