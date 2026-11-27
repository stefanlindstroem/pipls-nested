# PiPLSRegression

`PiPLSRegression` fits a prescribed number of paired latent modes $h$ (`n_components`)
with either a fixed or an automatically resolved predictor-subspace rank $r_\Pi$.
It performs no cross-validation. Use [`PiPLSSearchCV`](path.md) for CV-based selection.

```python
from pipls import PiPLSRegression
from pipls.selection import EPVRank, FixedRank

fixed = PiPLSRegression(n_components=3, rank_selection=FixedRank(9))
automatic = PiPLSRegression(n_components=3, rank_selection=EPVRank(5))
```

With no rank rule specified, the direct estimator uses `EPVRank()` (ten observations
per retained direction). This EPV-inspired heuristic controls truncation rather than estimating
the intrinsic predictor rank. In its experiments the companion paper uses $c=5$ for $n\leq60$ and $c=10$ otherwise; the
software default is $c=10$ at every sample size. For a training block of size $n_T$ with $p_T$
transformed predictors,
EPV retains the minimum of $p_T$, $n_T-1$, the verified numerical rank of the preprocessed
predictors, $\lceil n_T/c\rceil$ and any `max_rank` cap. The same predictor
decomposition supplies both the rank evidence and the basis used for regression. The full thin SVD always supplies the complete numerical rank. The
component count is never silently reduced. A fixed rule instead raises if its rank is infeasible.

`predictor_rank_` and `n_components_` are the realized integer dimensions after every successful
fit. The complete numerical predictor rank is available in
`decomposition_.predictor_numerical_rank`. The search estimator alone exposes
`max_predictor_rank_`, its common rank-feasibility bound.
Cloning preserves the configured rule, not the realized dimensions. `CVRank` requires a search and is not valid for direct regression. See [Path and selection](../path_selection.md#epv-policy).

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
