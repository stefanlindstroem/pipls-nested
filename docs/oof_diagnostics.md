# OOF diagnostics and predictive assessment

Use scikit-learn's `cross_validate()` to evaluate a regression estimator or predictive search.
Every split clones the estimator, fits on its training partition and scores held-out observations.
An out-of-fold (OOF) estimate comes from a fit excluding the corresponding observation.
Independence of model selection additionally requires that the observation be excluded
from all data-dependent choices.
For display terminology, see
[Response assessment](model_inspection.md#response-assessment).

## Native scikit-learn results

```python
from sklearn.model_selection import cross_validate
from pipls.metrics import neg_response_standardized_mse
from pipls.validation import OOFReport

results = cross_validate(
    search, X, Y, cv=outer_cv,
    scoring=neg_response_standardized_mse,
    return_estimator=True, return_indices=True, error_score="raise",
)
report = OOFReport.from_cv_results(results, X, Y, cv=outer_cv)
```

The constructor evaluates the returned fitted estimators on their held-out observations,
without refitting, and recomputes the package's metrics independently of the native scorer.
Responses, estimates, and response scales must be real-valued. Supply the original data in row
order together with the results from that execution; the caller is responsible for estimator
provenance. For nested results, the fitted regression must retain the selection recorded by
that search fit, including its fit identifier. Independently refitting the selected regression
clears this record and invalidates nested report construction. The optional `cv` supplies
repetition metadata; the stored results supply the splits. The fold count must match the
configured `RepeatedKFold` split and repetition counts when membership is inferred. Explicit
`repetition_ids` take precedence. Native Boolean masks must match the original sample count and
are normalized to integer indices. For grouped CV, route groups during native execution and
pass `groups=groups` to the constructor to check outer and inner separation using the same
group-label requirements as [search
fitting](path_selection.md#cross-validation-protocols-and-metadata). Native results temporarily
retain all fitted estimators; release `results` when no longer needed. By default, the report
retains compact numerical evidence. Request `return_estimator=True` to retain the fitted
estimators as well.

## Selection and split provenance { #selection-and-split-provenance }

For nested assessment, supply the configured search and outer CV protocol as above. Within the
configured procedure, each outer training partition determines inner splits, search-wide
feasibility, preprocessing, model selection and refitting. The assessment is conditional on any
choices made using all data before this execution. See [Search
domain](path_selection.md#search-bounds) for the distinction between common feasibility and
fold-local estimation. Learned preprocessing belongs inside the search estimator template. For
inexpensive assessment of a selected configuration, fit the search and pass its selected
regression estimator:

```python
search.fit(X, Y)
results = cross_validate(
    search.best_estimator_, X, Y, cv=search.cv_splits_,
    scoring=neg_response_standardized_mse,
    return_estimator=True, return_indices=True, error_score="raise",
)
report = OOFReport.from_cv_results(results, X, Y)
del results
```

A manually accepted configuration can instead be obtained with `search.fit_selected()`. Passing
`search.cv_splits_` explicitly reuses the exact search splits. Supply the original row-aligned
observations when reusing indices; the report cannot verify their identity. Ordinary CV
assesses independently prescribed configurations. When the configuration was selected on these
same data, the resulting CV diagnostics are selection-conditioned. Ordinary CV of the selected
regression holds both structural dimensions fixed, even if a data-dependent local policy
determined its original full-input rank. The rank must be feasible in every new training
partition; warnings or errors may occur when it is not well supported or infeasible. To repeat
local rank resolution, evaluate the search instead. To prescribe only the rank before CV
and repeat component selection within outer training partitions, use a search configured via
[`with_fixed_rank()`](path_selection.md#fixing-a-predictor-rank-policy). When rank determination
uses measured values from the complete dataset, the assessment is conditional on that choice.
Fold evidence records fitted integer ranks;
nested evidence also records the local `rank_policy_description` from the search selection, not
later constructor changes. See [Path and selection](path_selection.md) for the selection rules.

### Nested CV with a prescribed rank

Determine the rank before CV, then pass the configured search to `cross_validate()`
to repeat component selection in each outer training partition. For example:

```python
from pipls import PiPLSSearchCV
from pipls.selection import EPVRank

search = PiPLSSearchCV(
    rank_selection=EPVRank(samples_per_rank=5),
    cv=5,
).with_fixed_rank(X)

results = cross_validate(
    search, X, Y, cv=5,
    scoring=neg_response_standardized_mse,
    return_estimator=True, return_indices=True, error_score="raise",
)
report = OOFReport.from_cv_results(results, X, Y)
```

With direct regression, this EPV rank depends only on the supplied matrix dimensions
and the prescribed heuristic parameters. Each fit still estimates its own predictor
subspace, response directions and regression coefficients. The component count is
selected independently within each outer training partition. The report's fold results
contain the prescribed predictor rank and the selected component count. The original
search remains unfitted; call `search.fit(X, Y)` to select and fit the final model.

For data-dependent spectral policies or transformations whose output dimensions depend
on measured values, see the qualifications under [fixing a predictor-rank
policy](path_selection.md#fixing-a-predictor-rank-policy).

## Ordered out-of-fold predictions { #ordered-out-of-fold-predictions }

The report preserves observation order, averages repeated out-of-fold estimates, and records
their counts. Covered estimates must be finite; if ordinary accumulation overflows, the report
tries summing contributions divided by their coverage counts, raising `ValueError` if the
averages are still nonfinite. Uncovered rows have count zero and NaN estimates.
`has_complete_oof_coverage` indicates whether every row has an out-of-fold estimate.
`pooled_oof_r2` computes the arithmetic mean of response-wise $R^2$ values from the averaged
estimates on covered rows; it returns `None` for fewer than two covered observations. Both
pooled and foldwise $R^2$ use the scikit-learn convention of 1 for perfectly estimated constant
responses and 0 for other estimates of constant responses.

## Response assessment and interpretation { #oof-prediction-diagnostics }

Plot the averaged `report.oof_predictions` on covered rows directly with the corresponding
observed responses; see [Response assessment](model_inspection.md#response-assessment)
for coordinate transformations and display conventions. Label their provenance appropriately. Their pooled $R^2$ describes the averaged estimates, whereas the mean
outer-fold $R^2$ summarizes individual fits. Averaging repeated estimates can reduce error. Use
individual fold scores to summarize held-out performance, subject to the selection and split
provenance. The companion paper calls the inner model-selection criterion CV-MSE and held-out
outer-fold metrics Test-MSE and Test-$R^2$. Those outer-fold metrics summarize individual
held-out fits. Interpretation of nested assessment depends on the sampling and CV design and
the intended deployment population. Unbiased assessment requires appropriate assumptions about
that population and the sampling process. If outer CV results are used to choose among modeling
policies, they become selection evidence; independent assessment then requires further held-out
data or another validation level.

## OOF computation { #oof-computation }

Pass integer, splitter or explicit splits to native `cross_validate`. Use `n_jobs` there for
outer parallelism; avoid parallelizing both levels at full capacity. Native warnings remain
visible. Use `error_score="raise"` to propagate failed fits.

For grouped nested CV, route group labels to both levels. With metadata routing enabled:

```python
from sklearn import config_context
from sklearn.model_selection import GroupKFold

search = PiPLSSearchCV(cv=GroupKFold(3))
with config_context(enable_metadata_routing=True):
    search.set_fit_request(groups=True)
    results = cross_validate(
        search, X, Y, cv=GroupKFold(5), params={"groups": groups},
        scoring=neg_response_standardized_mse,
        return_estimator=True, return_indices=True, error_score="raise",
    )
report = OOFReport.from_cv_results(results, X, Y, groups=groups)
```

With routing disabled, supply `groups=groups` to the outer splitter and
`params={"groups": groups}` to the search fit through `cross_validate`.
Supplying groups enables separation checks during report construction, after native
execution. Choose a group-aware splitter to enforce separation during execution.

## Result object

Each `FoldResult` contains train/validation indices, individual out-of-fold estimates, training
response scales, realized ranks, standardized MSE and uniform-average $R^2$ (`None` for
singleton validation). For nested fits it also contains the selected configuration and inner
indices mapped to original row coordinates. The numerical arrays are read-only defensive
copies; retained estimators are mutable. The report retains evidence for each fold, including
any fold-specific selection. `validation_kind` identifies nested or ordinary execution;
selection provenance is a separate consideration.

`fold_mse`, `mean_fold_mse`, `std_fold_mse` and `weighted_fold_mse` describe individual
held-out fits. The weighted mean uses validation sizes; standard deviations use `ddof=0`.
`fold_r2` preserves undefined values; aggregate fold $R^2$ is `None` if any fold is undefined.
`RepeatedKFold` supplied as constructor metadata identifies repetition membership. For explicit
splits, pass `repetition_ids` to identify each complete partition. `repetition_mse` gives
observation-weighted MSE per repetition and `repetition_r2` gives mean fold $R^2$ per
repetition (`None` when any constituent fold is undefined). These properties return `None` when
repetition membership is unknown. CV variability describes variation across splits or
repetitions rather than independent-sample confidence intervals. Summary properties raise
`ValueError` if extreme finite fold scores yield nonfinite aggregates; they do not attempt
arbitrary-range arithmetic.

::: pipls.validation.FoldResult
    options:
      show_signature: false

::: pipls.validation.OOFReport
    options:
      show_signature: false
