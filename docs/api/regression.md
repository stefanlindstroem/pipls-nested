# PiPLSRegression

`PiPLSRegression` fits a prescribed number of paired latent modes $h$ (`n_components`)
with either a fixed or an automatically resolved predictor-subspace rank $r_\pi$.
It performs no cross-validation. Use [`PiPLSSearchCV`](path.md) for CV-based selection.

```python
from pipls import PiPLSRegression
from pipls.selection import EPVRank, FixedRank

fixed = PiPLSRegression(n_components=3, rank_selection=FixedRank(9))
automatic = PiPLSRegression(n_components=3, rank_selection=EPVRank(5))
```

With no rank rule specified, the direct estimator uses `EPVRank()` (ten samples
per direction). For a training block of size $n_T$ with $p_T$ transformed predictors,
EPV retains the minimum of $p_T$, $n_T-1$, the verified numerical rank of the preprocessed
predictors, $\lceil n_T/c\rceil$ and any `max_predictor_rank` cap. The same predictor
decomposition supplies both the rank evidence and the basis used for regression. With randomized
SVD the verified rank is a lower bound from the retained singular values, not a complete
numerical-rank estimate. The
component count is never silently reduced. A fixed rule instead raises if its rank is infeasible.

`predictor_rank_` and `n_components_` are the realized integer dimensions after every successful
fit. Cloning preserves the configured rule, not the realized dimensions. `CVRank` requires a search and is not valid for direct regression. See [Path and selection](../path_selection.md#epv-policy).

The default `response_subspace="cross_covariance"` is the construction used in the
[peer-reviewed companion publication](../citation.md#companion-paper). The alternative
`"least_squares"` policy is a least-squares/RRR-inspired software extension. Their mathematical
criteria are defined under [Response-subspace selection](../theory.md#response-subspace-selection).
`scale_x` and `scale_y`, when specified, override `scale` independently for predictors and
responses; centering remains part of every fit.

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

A direct fit emits `PredictorRankSupportWarning` when $n/r_\pi<3$. The warning is diagnostic:
it does not alter the realized rank, while algebraically or numerically infeasible ranks remain
errors. Search-time predictor-rank support policies are defined under
[Predictor-rank policies](../path_selection.md#predictor-rank-policies).

::: pipls.PredictorRankSupportWarning
    options:
      members: false
