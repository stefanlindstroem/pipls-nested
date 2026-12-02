# Pulp: a complete Π-PLS workflow

The purpose of this tutorial is to show how to develop a Π-PLS model using real data,
assess predictive performance at a manually selected component count by repeated nested
cross-validation, and interpret the final fitted model. We build on the model-selection workflow of the
[synthetic tutorial](synthetic.md).

The complete executable example is found in `examples/04_pulp_real_data.py`, and
the figures are saved in `examples/results/pulp_post_analysis/`. The repeated
cross-validation makes this example more time-consuming than the first two.

## Assemble the data

```python
import numpy as np

--8<-- "examples/04_pulp_real_data.py:pulp-imports"
```

```python
--8<-- "examples/04_pulp_real_data.py:load-pulp-data"
```

The [Pulp dataset](../datasets.md#pulp-real-data-integration) contains 46 thermomechanical-pulp
samples, 14 fiber-description predictors, and eight responses: Canadian Standard Freeness
(`CSF`) and seven handsheet properties. We aim to relate measured fiber properties to pulp
and paper properties. See the [reference](#reference) for the original study.

## Model selection { #retrieve-selection-evidence }

```python
--8<-- "examples/04_pulp_real_data.py:pulp-exhaustive-search"
```

We use ten repetitions of five-fold CV and exhaustive predictor-rank search, without
refitting. Each point on the component path incorporates the selected predictor rank at
that component count.

For the full set of evaluated pairs and the corresponding CV-MSE values, see
[Search domain](../path_selection.md#search-bounds).

### Select structural dimensions

![Pulp component path](../assets/generated/pulp/component_path.svg)

The figure plots `path.mean_cv_mse` against `path.n_components`, with one population
standard deviation across validation folds (`path.std_cv_mse`). The orange diamond
marks our manual choice, made below. Mean CV-MSE decreases from approximately 0.590 at
one component to 0.381 at two and 0.258 at three. Additional components do not improve
the mean error in this search, so we retain three:

```python
--8<-- "examples/04_pulp_real_data.py:fit-pulp-model"
```

The conditional predictor-rank profile plots `rank_profile.mean_cv_mse` against
`rank_profile.predictor_rank`, with error bars from `rank_profile.std_cv_mse`.
The orange diamond marks `rank_profile.selection`, which retains nine predictor directions.
Although rank selection is automatic, inspecting this profile helps assess the selected rank
and whether a different predictor-rank search method may be warranted.

![Pulp predictor-rank profile at three components](../assets/generated/pulp/predictor_rank_profile.svg)

## Predictive assessment by nested cross-validation

Unlike the synthetic tutorial, we do not have an independent test dataset. Therefore, we use repeated
nested CV to assess predictor-rank selection and regression at the prescribed component count.
The inner search runs separately in each outer training partition to obtain response estimates
for the corresponding held-out observations.

```python
--8<-- "examples/04_pulp_real_data.py:pulp-nested-assessment"
```

The `OOFReport` provides the mean and population standard deviation of standardized CV-MSE
(`report.mean_fold_mse`, `report.std_fold_mse`) and CV-$R^2$
(`report.mean_fold_r2`, `report.std_fold_r2`) over 50 outer folds. The example reports
CV-MSE $0.302 \pm 0.170$ and CV-$R^2$ $0.613 \pm 0.210$; the spread describes
variation among folds.

!!! important "Assessment conditional on the component count"

    The count of three was chosen by inspecting these same data. Nested CV repeats rank
    selection but not the manual choice of component count. Thus this assessment is conditional
    on that choice.
    Independent assessment requires repeating all data-dependent selection within the outer
    training partitions or using an independent test dataset.

## Fit the selected model

```python
--8<-- "examples/04_pulp_real_data.py:pulp-final-refit"
```

`fit_selected()` retains the accepted structural dimensions and fits the regression
coefficients using all 46 observations. `model` is the fitted `PiPLSRegression` estimator;
its predictions on new predictor measurements are returned in the original response units.

## Inspect nested CV estimates { #inspect-nested-cv-predictions }

```python
--8<-- "examples/04_pulp_real_data.py:pulp-oof-inspection-results"
```

Each observation has ten out-of-fold estimates, averaged in original response units in
`report.oof_predictions`. The coverage mask also permits assessment of only those observations
with at least one estimate. For display, both observed and estimated responses are expressed
using the final model's response means and scales. This common coordinate reference does not
change the OOF estimates or training-fold CV scores. The assessment remains conditional on the
component count selected on all data. Scores of the averaged estimates differ from mean
foldwise scores.

### Observed versus estimated responses (nested CV) { #observed-versus-nested-cv-predicted-responses }

![Pulp observed versus estimated responses (nested CV)](../assets/generated/pulp/observed_vs_predicted.svg)

The figure plots `Y_oof_cs` against `Y_cs[covered]`.
The response series differ in how tightly they follow the identity line.

### Residuals versus estimated responses (nested CV) { #residuals-versus-nested-cv-predicted-responses }

![Pulp residuals versus estimated responses (nested CV)](../assets/generated/pulp/residuals_vs_predicted.svg)

The figure plots `Y_cs[covered] - Y_oof_cs` against `Y_oof_cs`. Residuals are observed minus
estimated responses, here expressed on a common standardized scale. Look for systematic curvature or changes in
spread around zero. No dominant global curvature is apparent, but this is a descriptive check.

### Response-wise nested CV $R^2$

![Pulp response-wise nested CV R²](../assets/generated/pulp/oof_response_r2.svg)

The bars show `oof_response_r2` for the eight responses. As in the synthetic
tutorial, examining individual responses reveals differences that their mean can obscure.
The largest scores are for `s` (light-scattering coefficient) and `CSF`. These are scores
of the averaged OOF estimates, not averages of foldwise $R^2$.

## Inspect the final fit { #inspect-the-final-fitted-model }

```python
--8<-- "examples/04_pulp_real_data.py:pulp-final-fit-diagnostics"
```

Unlike the nested CV diagnostics, these calibration diagnostics describe the fit to the observations used
to construct the final model.

![Pulp final-fit standardized observed versus fitted responses](../assets/generated/pulp/final_fit_observed_vs_predicted.svg)

The figure plots `Y_fitted_cs` against `Y_cs`, using the same model coordinates as the OOF figure.
The scatter around the identity line describes calibration agreement.

![Pulp final-fit response-wise R²](../assets/generated/pulp/final_fit_r2.svg)

The bars show `fitted_response_r2`. Compare these fitted scores with the earlier
nested CV scores to see how the assessment changes when the model is evaluated on its training data.

![Pulp final-fit standardized residual distribution](../assets/generated/pulp/final_fit_residual_distribution.svg)

The histogram pools `fitted_residuals` across responses and overlays
a normal density matched to their mean and sample standard deviation. This is merely a descriptive
comparison, as pooling can hide response-specific residual patterns.

## Interpret the fitted model { #interpret-representative-fitted-model-plots }

```python
--8<-- "examples/04_pulp_real_data.py:pulp-fitted-model-inspection-results"
```

The fitted directions and dilations come directly from `model.decomposition_`. The signs of
paired directions are arbitrary; for display we orient each response direction toward positive
tensile index (`TI`), falling back to the largest-magnitude predictor entry when the TI entry
is zero. Apply the same signs to the predictor directions, scores and reconstruction loadings
so the figures use consistent component orientations. The fitted model and its predictions
are unchanged.

### Score-loading biplot

```python
--8<-- "examples/04_pulp_real_data.py:pulp-biplot-coordinates"
```

![Pulp score-loading biplot](../assets/generated/pulp/biplot.svg)

The figure plots `biplot.sample_coordinates` as points and `biplot.predictor_coordinates`
as arrows, for the first two components. The three length descriptors point in similar
directions, while `Shives` contrasts with several curl descriptors.

### Predictor directions

![Pulp predictor directions](../assets/generated/pulp/predictor_directions.svg)

The bars plot the columns of `predictor_directions` ($\mathbf P$), one per selected
component. These orthonormal directions belong to the regression factorization, which are different from the X reconstruction loadings.

### Weighted response directions

![Pulp weighted response directions](../assets/generated/pulp/weighted_response_directions.svg)

The bars plot `weighted_response_directions` ($\mathbf Q\mathbf D$). Column $k$
combines the response direction $Q_{:k}$ with its dilation $D_k$. Interpret each column
alongside the corresponding predictor direction in the preceding figure.

## Next steps

See [Model inspection](../model_inspection.md) for numerical definitions and interpretation,
[Path and selection](../path_selection.md) for alternative selection policies and splitters,
and [OOF diagnostics](../oof_diagnostics.md) for validation protocols and repeated-CV averaging.
The [Examples](../examples.md) page introduces the additional real-data workflows.

## Reference

Stefan B. Lindström, Rita Ferritsius, Johan E. Carlson, Johan Persson, and Fritjof Nilsson,
“Predicting handsheet properties and enhancing refiner control using fiber analyzer data and
latent variable modeling,” *Computers & Chemical Engineering* **199** (2025), 109143,
[doi:10.1016/j.compchemeng.2025.109143](https://doi.org/10.1016/j.compchemeng.2025.109143).
