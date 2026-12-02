# Quick start with Pulp

The purpose of this tutorial is to show how to fit a Π-PLS model with automatic model selection,
calculate fitted responses, and inspect the quality of fit. We use the installed
[Pulp dataset](../datasets.md#pulp-real-data-integration) and the default selection settings.

The complete executable example, `examples/01_pulp_quick_start.py`, includes all the code including plotting functionality.
After [installation](../installation.md), run the following from the repository root:

```bash
python -m pip install ".[examples]"
python examples/01_pulp_quick_start.py
```

The figure is saved to `examples/results/pulp_quick_start.pdf`.

## Assemble the data

```python
--8<-- "examples/01_pulp_quick_start.py:load-pulp-data"
```

The dataset contains 46 pulp samples, 14 fiber-property predictors, and eight responses.
`X` and `Y` contain the measurements in their original physical units. The estimator handles
centering and scaling internally.

## Select and fit a model

```python
--8<-- "examples/01_pulp_quick_start.py:fit-selected-pulp-model"
```

`PiPLSSearchCV` uses an exhaustive search with cross-validation by default to select the
predictor rank and component count. It evaluates every feasible pair of structural dimensions,
selects the rank at each component count, and then selects the component count by CV-MSE.
The search automatically refits the selected model to all observations. `best_estimator_` contains
the fitted `PiPLSRegression` model, which can be used
to predict responses for new observations.

## Inspect the fitted responses

```python
--8<-- "examples/01_pulp_quick_start.py:fitted-response-diagnostics"
```

`Y_fitted` contains the fitted responses in their original physical units.
`diagnostics` is a `PredictionDiagnostics` result containing observed and fitted responses,
standardized values, residuals, and measures of fit quality.

![Standardized observed versus fitted Pulp responses](../assets/generated/quick_start/observed_vs_fitted.svg)

The figure plots `diagnostics.estimated_standardized` against
`diagnostics.observed_standardized`, with a different color and marker for each response
(`data.target_names`). Standardization allows responses with different physical units to be
shown on the same axes. The diagonal marks exact agreement. The title reports the arithmetic
mean of the eight response-wise coefficients of determination (`diagnostics.response_r2`).
Most fitted values follow the diagonal, although the agreement varies among responses.

!!! important "Fit quality is not predictive validation"

    The figure describes the fit to observations used to construct the model. It does not
    establish predictive performance on unseen data.

## Next steps

Continue with [model selection using synthetic data](synthetic.md) to inspect and control
selection, or the [complete Pulp analysis](pulp.md) for predictive assessment and interpretation.
