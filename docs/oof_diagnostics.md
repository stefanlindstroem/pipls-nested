# OOF diagnostics and predictive assessment

Use scikit-learn's `cross_validate()` to evaluate a regression estimator or predictive search.
Every split clones the estimator, fits on its training partition and scores held-out observations.
Out-of-fold (OOF) describes both ordinary and nested CV predictions. For display terminology, see
[Prediction diagnostics](model_inspection.md#prediction-diagnostics).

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

The constructor predicts with the returned fitted estimators without fitting again.
It recomputes canonical metrics independently of native scoring. Responses, predictions and
response scales must be real-valued. Supply the original
row-aligned data and results from the same execution; the constructor cannot verify
how external estimators were trained. For nested results, the fitted regression must retain
the selection recorded by that search fit, including its fit identifier. Independently refitting the selected regression clears
this record and invalidates nested report construction. The optional `cv` supplies repetition
metadata only, never new splits. The fold count must match the configured `RepeatedKFold`
split and repetition counts when membership is inferred. Explicit `repetition_ids`
take precedence. Native Boolean masks must match the original sample count and are
normalized to integer indices. For grouped CV, route groups during native execution and pass
`groups=groups` to the constructor to check outer and inner separation using the same group-label
requirements as [search fitting](path_selection.md#cross-validation-protocols-and-metadata).
Native results temporarily retain all fitted estimators; release `results` when no longer needed.
The report retains only compact
evidence unless `return_estimator=True` is requested.

## Selection and split provenance { #selection-and-split-provenance }

For nested assessment, supply the configured search and independent outer CV protocol as above.
The outer training partition alone determines inner splits, search-wide feasibility, preprocessing,
model selection and refitting. See [Search domain](path_selection.md#search-bounds) for the
distinction between common feasibility and fold-local estimation. Learned preprocessing belongs inside the search estimator template. For inexpensive
assessment of a selected configuration, fit the search and pass its selected regression estimator:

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

A manually accepted configuration can instead be obtained with `search.fit_selected()`.
Passing `search.cv_splits_` explicitly reuses the exact search splits. Supply the original
row-aligned observations when reusing indices; the report cannot verify their identity.
If the configuration was selected on these same data, the resulting CV diagnostics are
selection-conditioned, not independent post-selection assessment. Ordinary CV is appropriate
for independently prescribed configurations. Ordinary CV of the selected regression holds both
structural dimensions fixed, even if a data-dependent local policy determined its original full-input
rank. The rank must be feasible in every new training partition; warnings or errors may occur when it is
not well supported or infeasible. To repeat local rank resolution, evaluate the search instead.
Fold evidence records fitted integer ranks; nested evidence also records the local
`rank_policy_description` from the search selection, not later constructor changes.
See [Path and selection](path_selection.md) for the selection rules.

## Ordered out-of-fold predictions { #ordered-out-of-fold-predictions }

The report preserves observation order, averages repeated held-out predictions, and records their
counts. Covered predictions must be finite; if ordinary accumulation overflows, the report
tries summing contributions divided by their coverage counts, raising `ValueError` if the
averages are still nonfinite. Uncovered rows have count zero and NaN predictions. `has_complete_oof_coverage` indicates
whether all rows were predicted. `pooled_oof_r2` applies scikit-learn's uniform-average R2 to the
averaged predictions on covered rows; it is None for fewer than two covered observations.

## Prediction diagnostics and interpretation { #oof-prediction-diagnostics }

The averaged predictions are useful for plots using
[`prediction_diagnostics()`](model_inspection.md#prediction-diagnostics). Label their provenance
appropriately. Their pooled R2 is not the mean outer-fold R2; averaging repeated predictions can
reduce error relative to individual fits. Use individual fold scores to assess predictive performance. The companion paper calls the
inner model-selection criterion CV-MSE and held-out outer-fold metrics Test-MSE and Test-$R^2$.
Those outer-fold metrics correspond to individual held-out fits, not metrics computed from
averaged repeated OOF predictions. Nested assessment does not guarantee unbiased estimation
for an arbitrary deployment population; interpretation depends on the sampling and CV design.
If outer CV results are used to choose among modeling policies, they become selection evidence;
independent assessment then requires further held-out data or another validation level.

## OOF computation { #oof-computation }

Pass integer, splitter or explicit splits to native `cross_validate`. Use `n_jobs` there for
outer parallelism; avoid parallelizing both levels at full capacity. Native warnings are not
suppressed by Pi-PLS reporting. Use `error_score="raise"` to propagate failed fits.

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
Group separation is checked during report construction if groups are supplied; this does not
prevent native execution from fitting an invalid outer split.

## Result object

Each `FoldResult` contains train/validation indices, individual predictions, training response
scales, realized ranks, standardized MSE and uniform-average R2 (None for singleton validation).
For nested fits it also contains the selected configuration and inner indices mapped to original
row coordinates. The numerical arrays are read-only defensive copies; retained estimators are mutable.
The report requires fold evidence. No single top-level selection is assumed.
`validation_kind` distinguishes nested from ordinary execution, not selection provenance.

`fold_mse`, `mean_fold_mse`, `std_fold_mse` and `weighted_fold_mse` describe individual held-out
fits. The weighted mean uses validation sizes; standard deviations use ddof=0. `fold_r2` preserves
undefined values; aggregate fold R2 is None if any fold is undefined. `RepeatedKFold` supplied as constructor metadata identifies
repetition membership. For explicit splits, pass `repetition_ids` to identify each
complete partition. `repetition_mse` gives observation-weighted MSE per repetition and
`repetition_r2` gives mean fold R2 per repetition (None when any constituent fold is undefined).
Without known membership these properties return None. CV variability is descriptive, not an
independent-sample confidence interval. Summary properties raise `ValueError` if extreme
finite fold scores yield nonfinite aggregates; they do not attempt arbitrary-range arithmetic.

::: pipls.validation.FoldResult
    options:
      show_signature: false

::: pipls.validation.OOFReport
    options:
      show_signature: false
