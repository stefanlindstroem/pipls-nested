# PiPLSRegression

`PiPLSRegression` fits prescribed integer structural dimensions: the number of paired latent
modes $h$ (`n_components`) and the retained predictor-subspace rank $r_\Pi$ (`predictor_rank`).
Both are required keyword-only parameters. It performs no model selection. Use
[`PiPLSSearchCV`](path.md) for rank policies and CV-based selection.

```python
from pipls import PiPLSRegression

model = PiPLSRegression(n_components=3, predictor_rank=9)
```

The predictor rank must not exceed the centered algebraic limit or the verified numerical
rank of the prepared predictors. The component count must not exceed the predictor rank or
response dimension. Neither dimension is silently adjusted.

`predictor_rank_` and `n_components_` are the fitted integer dimensions. The complete numerical
predictor rank is available in `decomposition_.predictor_numerical_rank`. The search alone
exposes `max_predictor_rank_`, its common feasibility bound. Cloning preserves both configured
integers, including when cloning a model selected by a search. See
[Path and selection](../path_selection.md#epv-policy) for EPV and other search rank policies.

The default `response_subspace="cross_covariance"` is the construction used in the
[peer-reviewed companion publication](../citation.md#companion-paper). The alternative
`"least_squares"` policy is a least-squares/RRR-inspired software extension. Their mathematical
criteria are defined under [Response-subspace selection](../theory.md#response-subspace-selection).
`scale_x` and `scale_y` independently control predictor and response standardization. Both
default to `True`; centering remains part of every fit. See
[Prediction in original units](../theory.md#prediction-in-original-units) for the coefficient and
intercept transformation. `score()` returns uniform-average response-wise $R^2$, unlike the
[default search scorer](../path_selection.md#scoring-and-conditioned-path-selection).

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

A direct fit emits `PredictorRankSupportWarning` when $n/r_\Pi<3$. The warning is diagnostic:
it does not alter the realized rank, while algebraically or numerically infeasible ranks remain
errors. Search-time predictor-rank support policies are defined under
[Predictor-rank policies](../path_selection.md#predictor-rank-policies).

::: pipls.PredictorRankSupportWarning
    options:
      members: false
