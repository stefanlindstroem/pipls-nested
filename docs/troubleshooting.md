# Troubleshooting

This page explains common configuration questions, fitting errors, and unexpected results.
Links lead to the relevant reference sections.

## I need to change scaling or response-subspace selection during search

Configure those settings on the `PiPLSRegression` template passed as `estimator=` to
`PiPLSSearchCV`. Search changes only `n_components` and `predictor_rank`; the remaining template
configuration is cloned into every candidate. With `estimator=None`, the ordinary
`PiPLSRegression` defaults apply.

The search holds the configured response-subspace policy fixed. Set
`response_subspace="cross_covariance"` for the formulation in the companion publication, or
`response_subspace="least_squares"` for the software extension. See [Pipelines and fold-local
preprocessing](path_selection.md#pipelines-and-fold-local-preprocessing).

## A component count or predictor rank was not evaluated

Inspect `search.component_path_.n_components` and, for integer-rank candidates,
`search.predictor_rank_profile(h).predictor_rank`. For a data-dependent local policy, inspect
`search.component_path_.split_predictor_ranks` instead; there is no integer-rank profile.
Candidate availability depends on fold-local sample counts and numerical ranks, configured bounds,
and the predictor-rank policy. An explicit
component request must have at least one admissible predictor rank. See
[Search domain](path_selection.md#search-bounds).

## The path search is too slow or uses too much memory

The dominant work is approximately the number of evaluated candidate pairs times the number of
materialized validation splits. Inspect `search.cv_results_["n_components"].size` and
`search.n_splits_` before changing the protocol.

The default exhaustive search can require many fits for a large rank domain. Explicitly
request `RankSearch(search_method="adaptive")` for approximate candidate coverage or
`EPVRank()` for sample-size-based rank determination (via `rank_selection`). Adjust `n_jobs`
to control parallel execution; more workers may increase memory use. Restrict candidates or
repetitions if the resulting change in selection evidence is acceptable. Reuse
one OOF report instead of recomputing it for each downstream output. See [Computational
consequences](path_selection.md#computational-consequences).

## The path search has no admissible candidate

Reduce the requested component count or predictor-rank range, provide more observations, remove
redundant predictors, or review an explicit `RankSearch.max_rank`. For data-dependent local
policies, the search raises the baseline rank to the component count as needed. The hard rank
limit and response dimension bound the component domain. Specialized splitters can reduce the
smallest training-fold size or verified fold rank. See [Cross-validation protocols and
metadata](path_selection.md#cross-validation-protocols-and-metadata).

## `predict()` is unavailable after path selection

With `refit=False`, `PiPLSSearchCV` has no predictive model. Use `refit=True` (the default)
and fit again, or use `search.fit_selected(...)` to fit a manually selected model and call
`predict()` on that model. See the
[`PiPLSSearchCV` reference](api/path.md).

## The CV-MSE minimum, best candidate, and selected model disagree

`BestScore` and `MinimumCVMSE` use different selection criteria on the component path.
`BestScore` follows the configured score. `MinimumCVMSE` applies its component-count tolerance
rule to the component-path CV-MSE values. Predictor-rank tolerance can already have retained a
smaller rank than the exact conditional optimum, and a custom scorer need not have the same
optimum as CV-MSE.

Use `search.predictor_rank_profile(h)` for integer-rank evidence, or inspect realized split ranks
for a data-dependent local policy. Fit the chosen row with
`fit_selected()` and pass that model to native `cross_validate()` with `cv=search.cv_splits_`. See
[Search scoring](path_selection.md#scoring-and-conditioned-path-selection) and
[Adaptive predictor-rank search](path_selection.md#adaptive-predictor-rank-search).

## A grouped splitter reports missing metadata

Pass `groups=` to `PiPLSSearchCV.fit(X, y, groups=...)`. The search handles the CV split
metadata; `PiPLSRegression.fit()` fits the prescribed model directly. See [Cross-validation
protocols and metadata](path_selection.md#cross-validation-protocols-and-metadata).

## Fitting rejects the data or leaves the estimator unfitted

Public fits reject nonfinite inputs, constant columns that make the requested model undefined,
infeasible ranks, and numerical results that cannot be represented as finite `float64`. Exactly
constant columns are centered to zero and assigned unit scales, contributing zero to the
predictor rank. Prediction diagnostics reject constant observed responses. A failed `fit()`
removes partial fitted state and any earlier fitted model. In contrast, a failed
`fit_selected()` leaves the fitted search unchanged. Correct the data or parameters before
retrying.

## Inspection rejects an extreme derived quantity

Inspection helpers reject a derived norm, squared residual, standardized value, or factor
product that cannot be represented as finite `float64`. Rescale the physical units or inspect
the preceding response estimate arrays. A successful inspection returns finite numerical
quantities.

## `PredictorRankSupportWarning` appears

A direct fit warns when the observation count is small relative to the realized predictor
rank. The model retains the prescribed rank. Use a lower prescribed rank, provide more
observations, or use `PiPLSSearchCV` with a more restrictive rank policy.
Explicit algebraically or numerically infeasible ranks remain errors. See
[`PredictorRankSupportWarning`](api/regression.md#pipls.PredictorRankSupportWarning).

## `copy=False` changed an input array

`copy=False` permits in-place centering and scaling of independent writable arrays. Use the default
`copy=True` when input preservation matters. Dtype conversion to `float64` may require a copy
even with `copy=False`. Read-only arrays and overlapping predictor/response storage are copied
internally when mutation would be unsafe.

## An example cannot import Matplotlib

Install the optional example dependencies to run the maintained plotting examples:

```bash
python -m pip install ".[examples]"
```

Examples render immutable inspection results with Matplotlib.
