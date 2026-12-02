# Model selection with synthetic data

The purpose of this tutorial is to show how to inspect cross-validation results, make an informed
choice of structural dimensions, fit the selected Π-PLS model, and assess predictions on independent
test data. We use synthetic data with a known generating structure to aid interpretation.

The complete executable example is found in `examples/02_synthetic_path_selection.py`, and
the three figures are saved in `examples/results/synthetic_tutorial/`.

## Assemble the data

```python
--8<-- "examples/02_synthetic_path_selection.py:synthetic-imports"
```

```python
--8<-- "examples/02_synthetic_path_selection.py:generate-synthetic-data"
```

The generating model contains two shared directions, two predictor-specific directions and one
response-specific direction. Thus two shared modes relate the predictor and response blocks,
and the predictor block contains four structured directions. The 120 training observations are
used for selection and fitting; the remaining 60 are reserved for independent predictive assessment.
Both partitions share the same latent loading matrices, with independent realizations of latent
scores and noise for each observation.

## Perform model search

```python
--8<-- "examples/02_synthetic_path_selection.py:fit-synthetic-search"
```

The search uses reproducible shuffled five-fold cross-validation and the default exhaustive
rank search to select predictor rank at each component count. With `refit=False`, the search computes selection evidence
without fitting a final model. For grouped or ordered data, choose a splitter appropriate to the
sampling design.

## Inspect and select structural dimensions { #retrieve-selection-evidence }

```python
--8<-- "examples/02_synthetic_path_selection.py:inspect-synthetic-component-path"
```

![Synthetic component path](../assets/generated/synthetic/component_path.svg)

The figure plots `path.mean_cv_mse` against `path.n_components`, with error bars given by
`path.std_cv_mse`. These show one standard deviation across validation splits. Each point already incorporates the predictor rank selected for that component count.

Mean CV-MSE decreases substantially from one to two components and changes little at three.
Although the automatic selection (`search.selection_`) retains three components, we choose two
for parsimony, consistent with the known shared structure:

```python
--8<-- "examples/02_synthetic_path_selection.py:choose-synthetic-selection"
```

This is a manual choice based on the evidence, not an automated elbow rule. The `selection` object
records the chosen component count and its associated predictor rank.

### Inspect the conditional predictor-rank profile { #inspect-conditional-predictor-rank-profile }

This step is optional. It is primarily of interest to users who wish to investigate how the predictive performance depends on the retained predictor rank for a given component count.

```python
--8<-- "examples/02_synthetic_path_selection.py:inspect-synthetic-selected-evidence"
```

![Synthetic predictor-rank profile](../assets/generated/synthetic/predictor_rank_profile.svg)

The figure plots `rank_profile.mean_cv_mse` against `rank_profile.predictor_rank`, with error bars
from `rank_profile.std_cv_mse`. The orange diamond marks `rank_profile.selection`, the selected
rank for two components.

The selected rank is five, while the noise-free predictor signal has rank four. See
[Path and selection](../path_selection.md) for alternative selection policies.

## Fit the selected model

```python
--8<-- "examples/02_synthetic_path_selection.py:refit-synthetic-model"
```

`fit_selected()` uses the accepted `selection` to fit the regression model on all training
observations without repeating model selection.

## Assess independent predictions

```python
--8<-- "examples/02_synthetic_path_selection.py:evaluate-synthetic-predictions"
```

![Synthetic observed versus predicted responses on independent test data](../assets/generated/synthetic/observed_vs_predicted.svg)

The figure plots `test_predictions_cs` against `Y_test_cs`, with a different color and marker
for each response. Both arrays use the training model's response centers and scales,
so no preprocessing parameters are estimated from the test set.
The diagonal marks exact agreement. The title reports the arithmetic mean of
`response_r2`, calculated in the original response units (approximately 0.89 in this example).

Unlike the [quick-start](quick_start.md) fit-quality figure, this figure uses observations not
involved in model selection or fitting. It therefore provides independent predictive evidence.

### Response-wise predictive performance

The mean response-wise $R^2$ summarizes predictive performance across all responses. However,
the individual responses need not be predicted equally well. Their coefficients of determination
are available in `response_r2`.

```python
--8<-- "examples/02_synthetic_path_selection.py:inspect-synthetic-response-r2"
```

| Response | $R^2$ |
| --- | ---: |
| `y_000` | 0.864 |
| `y_001` | 0.949 |
| `y_002` | 0.872 |

The second response has the highest $R^2$. Examining response-wise measures alongside their
mean helps identify responses for which the model provides less satisfactory predictions.

## Next steps

Continue with the [complete Pulp analysis](pulp.md) for predictive assessment by nested
cross-validation and interpretation of a fitted model, or consult the
[model-selection reference](../api/path.md) for exact API details.
