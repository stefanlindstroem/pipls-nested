# Quick start with Pulp

This tutorial fits a selected Π-PLS model to the package-owned
[Pulp dataset](../datasets.md#pulp-real-data-integration) and produces one
observed-versus-fitted plot. It is the shortest installed-package route from data to a usable final
model.

The workflow is to load the Pulp data, search the candidate models, select by rule and refit on all
observations, and then inspect fitted values.

```mermaid
flowchart TD
    load["Load Pulp data"]
    search["Search candidate models"]
    refit["Select by rule and refit"]
    inspect["Inspect fitted values"]

    load --> search --> refit --> inspect
```

## Load the data

`load_pulp()` returns the predictor matrix, response matrix, labels, and metadata in one dataset
object. Its predictor and response arrays are read-only. Public provenance is available under
`dataset.metadata["provenance"]`:

```python
--8<-- "examples/01_pulp_quick_start.py:load-pulp-data"
```

The dataset contains 46 pulp samples, 14 fiber-description predictors, and eight pulp or handsheet
responses.

## Search, select, and refit

The complete automatic workflow is one chained expression. `fit()` evaluates the cross-validated
path using fit-local EPV by default, applies the configured `MinimumCVMSE()` rule, selecting
the smallest component count within the default machine-scale
tolerance of the minimum mean CV-MSE and fits that fixed model on all observations:

```python
--8<-- "examples/01_pulp_quick_start.py:fit-selected-pulp-model"
```

`best_estimator_` is the fitted `PiPLSRegression`. It owns prediction and fitted-model
inspection.

## Plot all responses on one scale

The eight responses have different units. `prediction_diagnostics()` standardizes each response
using the observed response mean and standard deviation, so all fitted values can share one axis:

```python
--8<-- "examples/01_pulp_quick_start.py:plot-standardized-fitted-values"
```

![Standardized observed versus fitted Pulp responses](../assets/generated/quick_start/observed_vs_fitted.svg)

The diagonal marks exact agreement. The displayed RMSE is the mean of the eight response-wise
standardized fitted RMSE values.

!!! important "Fitted values are not predictive validation"

    These predictions are calculated for the same observations used to fit the final model. The
    figure describes calibration fit. It is not an out-of-fold or external-test assessment.

## Retain the search when evidence matters

Keep the fitted search to assess the automatic procedure or inspect its selection evidence.
For Pulp, explicitly choose EPV with five samples per retained direction:

```python
from sklearn.model_selection import KFold, cross_validate
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import EPVRank

search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=KFold(5))
results = cross_validate(
    search, X, Y, cv=KFold(5, shuffle=True, random_state=1),
    scoring=neg_response_standardized_mse, error_score="raise",
)
mse = -results["test_score"]
search.fit(X, Y)
model = search.best_estimator_
```

Native CV repeats selection inside each outer training partition. For non-nested diagnostics
and scientific reports, see [OOF diagnostics](../oof_diagnostics.md). Neither assessment is
the final-model fitted-value diagnostic.
The first quick-start example above uses the package default EPV(10); this explicit Pulp
configuration uses EPV(5) instead. The [complete Pulp analysis](pulp.md) demonstrates exhaustive
search and manual component selection, followed by repeated nested CV at
the prescribed component count.

## Reproduce this tutorial

The maintained calculation is `examples/01_pulp_quick_start.py`, and the code blocks above are
checked snippets from that file. From a source checkout, `make docs-figures` regenerates the SVG and
`make docs` builds the strict documentation site.
