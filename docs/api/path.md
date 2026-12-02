# PiPLSSearchCV

`PiPLSSearchCV` evaluates admissible component counts $h$ (`n_components`) by cross-validation
and resolves the predictor rank using the configured rank policy. By default, `RankSearch()`
evaluates every feasible integer rank at each component count and selects the rank by CV.
Explicitly pass `rank_selection=EPVRank()` to use the training-sample-size heuristic instead. Use
[`PiPLSRegression`](regression.md) to fit a model with prescribed structural dimensions.

`fit()` evaluates the candidates, selects a configuration from the component path, and
by default fits the selected model on all supplied data. `best_estimator_` stores this
model; `predict()` evaluates it and `score()` uses the configured scorer. Set `refit=False`
to inspect the selection evidence before fitting the final model. `select()` returns a selection
from the stored path, and `fit_selected()` fits a separate model while preserving the search.
`with_fixed_rank()` returns an unfitted clone with a rank policy resolved once on supplied
data. See [fixing a predictor-rank policy](../path_selection.md#fixing-a-predictor-rank-policy).
Use scikit-learn's `cross_validate()` for validation and `OOFReport.from_cv_results()` to
construct out-of-fold diagnostics.

Configure scaling, response-subspace selection and copying on the supplied
`PiPLSRegression` estimator or terminal pipeline step. The search sets `n_components`
and `predictor_rank` on cloned candidates according to its own selection policies,
which default to `RankSearch()` (exhaustive) and `MinimumCVMSE()`.

[Path and selection](../path_selection.md) describes the search domain, selection rules,
scoring and refitting. [OOF diagnostics](../oof_diagnostics.md) explains validation evidence
and split reuse. See the [tutorials](../tutorials/synthetic.md) and [examples](../examples.md)
for worked procedures.

::: pipls.PiPLSSearchCV
    options:
      members:
        - fit
        - with_fixed_rank
        - select
        - fit_selected
        - predict
        - score
        - predictor_rank_profile

## Selection rules

Each rule is a configuration object with parameters specific to its selection strategy.
`FixedRank` and `EPVRank` are also callable with `PredictorInfo`. The search accepts
user-defined callables satisfying `RankPolicy`.

### User-defined rank policies { #custom-local-rank-policies }

A `RankPolicy` is a callable with interface `policy(info: PredictorInfo) -> int`. The
input supplies the number of training observations and transformed predictors, the full
descending singular spectrum (read-only), and the verified numerical rank. It describes the
centered, optionally scaled training predictor block after any fitted pipeline preprocessing.
This predictor information is the policy's sole data input. Pass the callable itself as
`rank_selection`.

For local application, the search evaluates the policy once for each prepared inner training
partition and the full search input, including when `refit=False`. The returned rank must be an integer (Python or
NumPy, not Boolean or floating point) between 1 and
`min(info.n_features, info.n_samples - 1, info.numerical_rank)` inclusive. Invalid ranks raise an
error identifying the partition. Each candidate uses the larger of the valid returned rank and
its component count, without a warning for this adjustment. The common component domain is
bounded by the response dimension and the hard predictor-rank limit, not the policy returns.
See the [local rank rule](../path_selection.md#epv-policy). With `with_fixed_rank()`, the
search instead evaluates a custom policy once using the same preparation and validation
contract and prescribes the returned integer without a component-count adjustment.

Policies must return deterministic results for their input and configuration, preserve both
unchanged, and support independent cloning. Ordinary callable objects are sufficient.
Scikit-learn clones parameterized estimators and deep-copies ordinary callable configurations.
Inheriting from `sklearn.base.BaseEstimator` additionally supports nested parameter inspection
and `set_params()`. Use importable classes or functions for standard pickle serialization, and
avoid mutable external state or closures that defeat cloning. The policy must be serializable
for parallel and persistence workflows in which it is used.

User-defined spectral policies support direct regression or a standard scikit-learn `Pipeline`
(see [pipeline preparation](../path_selection.md#pipelines-and-fold-local-preprocessing)). The
supplied spectrum comes from the predictor decomposition already computed by the search. See
[local-policy evidence](../path_selection.md#local-policy-evidence) and
[selection and refit provenance](../path_selection.md#selection-and-refit-provenance) for the
corresponding result contracts.
The search stores a clone of the executable policy separately from the immutable evidence. For
user-defined policies, the evidence describes the policy by its qualified class or function
name.

::: pipls.selection.PredictorInfo
    options:
      members: false

::: pipls.selection.RankPolicy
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
