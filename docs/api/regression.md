# PiPLSRegression

`PiPLSRegression` fits prescribed integer structural dimensions: the number of paired latent
modes $h$ (`n_components`) and the retained predictor-subspace rank $r_\Pi$ (`predictor_rank`).
Specify both dimensions as keyword arguments. For automatic or CV-based selection, use
[`PiPLSSearchCV`](path.md).

```python
from pipls import PiPLSRegression

model = PiPLSRegression(n_components=3, predictor_rank=9)
```

The predictor rank is bounded by the centered algebraic limit and the numerical rank of
the prepared predictors. The component count is bounded by the predictor rank and response
dimension. Both prescribed dimensions must be feasible; fitting raises an error otherwise.

`predictor_rank_` and `n_components_` are the fitted integer dimensions. The numerical rank
before truncation is available in `decomposition_.predictor_numerical_rank`. The fitted search
attribute `max_predictor_rank_` describes the search-wide feasibility bound. Cloning preserves
both configured integers, including when cloning a model selected by a search. See [Path and
selection](../path_selection.md#epv-policy) for EPV and other search rank policies.

The default `response_subspace="cross_covariance"` is the construction used in the
[peer-reviewed companion publication](../citation.md#companion-paper). The alternative
`"least_squares"` policy is a least-squares/RRR-inspired software extension. Their mathematical
criteria are defined under [Response-subspace selection](../theory.md#response-subspace-selection).
`scale_x` and `scale_y` independently control predictor and response standardization. Both
default to `True`; centering remains part of every fit. See
[Prediction in original units](../theory.md#prediction-in-original-units) for the coefficient and
intercept transformation. `score()` returns the arithmetic mean of the response-wise $R^2$
values, using the scikit-learn convention of 1 for perfectly estimated constant responses
and 0 for other estimates of constant responses when scoring at least two observations.
For a single observation, `score()` returns `NaN` and emits `UndefinedMetricWarning`. See
[search scoring](../path_selection.md#scoring-and-conditioned-path-selection) for the corresponding
search interface.

::: pipls.PiPLSRegression
    options:
      members:
        - fit
        - predict
        - transform
        - fit_transform
        - inverse_transform
        - score
        - get_feature_names_out
        - set_output

## PiPLSDecomposition

A fitted estimator exposes its Π-PLS-specific factorization as the immutable `decomposition_`
result. It contains the orthonormal predictor directions $\mathbf{P}$, dilations $D_k$, orthonormal
response directions $\mathbf{Q}$, and predictor-rank diagnostics. Its
`standardized_regression_map` property returns $\mathbf{P}\mathbf{D}\mathbf{Q}^{\mathsf T}$ in
centered/scaled coordinates. See [Canonical terminology](../theory.md#canonical-terminology) for
the distinction between these directions and reconstruction loadings.

::: pipls.decomposition.PiPLSDecomposition
    options:
      show_signature: false
      members:
        - standardized_regression_map

## PredictorRankSupportWarning

A direct fit emits `PredictorRankSupportWarning` when $n/r_\Pi<3$. The fit retains the
prescribed rank when this warning is issued. Algebraically or numerically infeasible ranks
raise errors. Search-time predictor-rank support policies are defined under [Predictor-rank
policies](../path_selection.md#predictor-rank-policies).

::: pipls.PredictorRankSupportWarning
    options:
      members: false
