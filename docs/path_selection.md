# Path and selection

`PiPLSSearchCV` evaluates candidate structural dimensions and organizes the results into a
component path for model selection. The two dimensions are the paired-mode count $h$
(`n_components`) and the retained predictor-subspace dimension $r_\Pi$ (`predictor_rank`,
`predictor_rank_` after fitting). See [Problem setting and structural
dimensions](theory.md#problem-setting-and-two-rank-controls) for their mathematical roles.

By default, the search evaluates every feasible pair of structural dimensions and selects the
predictor rank by CV for each $h$. Examine the component path, select the component count,
and fit the selected model. Alternative rank policies prescribe an integer rank or resolve a rank
from each training partition. For constructor signatures
and fitted attributes, see [`PiPLSSearchCV`](api/path.md).

## Search domain { #search-bounds }

Each candidate configuration must be feasible in every training split used to evaluate it and in
the eventual refit on the search input. For integer ranks, the search domain is the intersection of
these fitting-partition domains.

For training split $j$, let $n_j$ be its number of training observations, let $p_j$ be the
predictor count presented to the terminal `PiPLSRegression` after fold-local preprocessing, and let
$r_j$ be its verified numerical predictor rank after terminal-estimator centering and optional
scaling. Include the eventual refit partition in the corresponding minima:

\begin{equation}
n'=\min_j n_j,
\qquad
p'=\min_j p_j,
\qquad
r'=\min_j r_j.
\end{equation}

Cross-validation partitions the rows. The predictor count $p_j$ can vary when a supported
scikit-learn `Pipeline` uses fold-fitted preprocessing that changes predictor dimensionality,
such as feature selection. For a direct `PiPLSRegression` fit, or for
dimension-preserving preprocessing, we have $p'=p$.

A prescribed integer rank used by the search must be feasible in every fitting partition.
The hard predictor-rank ceiling is therefore

\begin{equation}
r_{\Pi,\mathrm{hard}}
=
\min(p',n'-1,r').
\end{equation}

Centering bounds the predictor rank by $n'-1$. The verified rank
$r'$ also captures any additional numerical rank loss after preprocessing, centering, and optional
scaling.

With `RankSearch(max_rank=None)`, the search uses this hard ceiling
$r_{\Pi,\mathrm{max}} = r_{\Pi,\mathrm{hard}}$. An explicit positive integer
`max_rank=k` adds a user restriction

\begin{equation}
r_{\Pi,\mathrm{max}}
=
\min(r_{\Pi,\mathrm{hard}},k).
\end{equation}

Let $q$ be the number of responses, which is common to all training splits. For the ordinary full
rank domain, the admissible integer pairs are

\begin{equation}
\mathcal{D}
=
\{(h,r_\Pi)\in\mathbb{N}^2:1\le h\le \min(q,r_{\Pi,\mathrm{max}}),\ h\le r_\Pi\le r_{\Pi,\mathrm{max}}\}.
\end{equation}

Increasing $h$ removes all predictor ranks below $h$ from the domain.
The default `RankSearch()` uses every feasible integer $r_\Pi$ in this domain, and
`MinimumCVMSE()` or `BestScore()` uses every feasible integer $h$. Explicit component or predictor-rank
values restrict this domain after the same feasibility checks. Explicit candidate sequences must
contain distinct positive Python or NumPy integers, not booleans. Bounds are checked before
conversion to platform-sized integers.

The Pulp dataset gives a compact example. Its exhaustive search has $q=8$ and
$r_{\Pi,\mathrm{max}}=14$, giving 84 admissible pairs. Each colored cell below is one pair
evaluated under the maintained protocol of ten repetitions of five-fold CV; color gives its actual
mean response-standardized CV-MSE. Gray cells violate $r_\Pi\ge h$.

![Pulp exhaustive search domain](assets/generated/pulp/search_domain.svg)

The search establishes these feasibility bounds before evaluating candidates, using all
training partitions and the complete search input (even with `refit=False`). Each partition
retains its own fitted preprocessing parameters. The inner CV path provides selection evidence
within this common domain. To assess the search procedure by nested CV, the domain is established
again using only the corresponding outer training partition and its inner training partitions.
See [OOF diagnostics](oof_diagnostics.md) for predictive assessment.

## Exhaustive search and selection { #exhaustive-search-and-selection }

With `rank_selection=RankSearch(search_method="exhaustive")`, every pair in $\mathcal{D}$
is evaluated. Under the default scorer, each cell in the Pulp figure therefore contains one mean
response-standardized CV-MSE, denoted $M_{h,r_\Pi}$ below. Lower values are better.

### Response-standardized CV-MSE

For each cross-validation split, divide the response residuals on the validation partition by
the corresponding training-response sample standard deviations (`ddof=1`). Use a unit scale
for constant training responses. The foldwise mean squared error (MSE) is the arithmetic mean
of the squared standardized residuals over all validation observations and responses.

CV-MSE is the arithmetic mean of the foldwise MSE values, giving equal weight to each split
even when validation sizes differ. Response standardization puts the residuals on comparable
scales and is applied independently of the model's `scale_y` setting.

See [OOF diagnostics](oof_diagnostics.md) for size-weighted summaries and
[response assessment](model_inspection.md#response-assessment) for the distinct
model-coordinate transformation used in displays.

### Conditional predictor-rank selection

Predictor rank is selected separately at each component count. With the default negative-MSE
scorer, for fixed $h$, let

\begin{equation}
M_{h,\min}=\min_{r_\Pi:(h,r_\Pi)\in\mathcal{D}} M_{h,r_\Pi}.
\end{equation}

A predictor rank qualifies when its mean CV-MSE satisfies both

\begin{equation}
M_{h,r_\Pi} \le (1+\delta_{\Pi,\mathrm{rel}})M_{h,\min},
\qquad
M_{h,r_\Pi} \le M_{h,\min}+\delta_{\Pi,\mathrm{abs}}.
\end{equation}

The smallest qualifying $r_\Pi$ is retained. Thus the tolerance can trade a small increase in
validation error for a smaller predictor subspace without changing which candidates were evaluated.
`RankSearch(relative_tolerance=None)` resolves to `sqrt(np.finfo(np.float64).eps)`, while an
infinite `absolute_tolerance` disables the absolute cap. With any configured scorer, let
$S_{h,\max}$ be the maximum mean validation score at $h$. The general simultaneous tolerance
criterion is

\begin{equation}
S_{h,r_\Pi}\geq\max\left(
S_{h,\max}-\delta_{\Pi,\mathrm{rel}}|S_{h,\max}|,
S_{h,\max}-\delta_{\Pi,\mathrm{abs}}\right).
\end{equation}

The smallest qualifying rank is retained. Score comparisons at the reference and tolerance
boundary include the implementation's numerical tie handling. The MSE inequalities above are
the negative-MSE special case.

The next figure applies the same rule to the already evaluated Pulp surface. To make the mechanism
visible, it uses a deliberately generous 15% relative predictor-rank tolerance and no absolute cap.
Black circles with white outlines mark the minimum reference rank at each $h$; orange diamonds
mark the smallest qualifying rank. Candidate evaluation is independent of the tolerance, so the
illustration reuses the exhaustive CV results.

![Pulp conditional predictor-rank selection](assets/generated/pulp/conditioned_search_domain.svg)

Write the retained rank as $\hat r_\Pi(h)$. The two-dimensional search has now been reduced to one
retained pair $(h,\hat r_\Pi(h))$ for each component count.

### Component path and component selection

The retained pairs $(h,\hat r_\Pi(h))$ form the *component path*. Define its mean CV-MSE at component count $h$ as
$M_h=M_{h,\hat r_\Pi(h)}$.

The [Complete Pulp analysis](tutorials/pulp.md) tutorial illustrates manual component
selection using these CV-MSE values.

For `MinimumCVMSE` component selection, independently of the configured scorer, let

\begin{equation}
M_{\min}=\min_h M_h.
\end{equation}

A component count qualifies when

\begin{equation}
M_h \le (1+\delta_{\mathrm{rel}})M_{\min},
\qquad
M_h \le M_{\min}+\delta_{\mathrm{abs}}.
\end{equation}

Because the path is ordered by increasing $h$, the first qualifying row is retained,
using the numerical tolerance-boundary comparison.
`relative_tolerance=None` again resolves to `sqrt(np.finfo(np.float64).eps)`, and an infinite
`absolute_tolerance` disables the absolute cap.

For visibility, the Pulp component-path figure below continues the 15% predictor-rank illustration
and then applies a deliberately generous 50% relative component tolerance. The exact path minimum
is at $h=3$, while the smaller $h=2$ model falls inside that illustrative tolerance and is retained.
The labels above the path show the predictor rank already selected conditionally at each $h$.

![Pulp conditioned component-path selection](assets/generated/pulp/conditioned_component_path.svg)

Predictor-rank selection establishes one retained configuration at each $h$. Component
selection then operates on this one-dimensional path.
`BestScore` instead selects the largest configured mean score on that path (preferring the
smaller count in a numerical tie); `FixedComponents` prescribes the count. CV-MSE is retained
even when a different scorer is configured.

## EPV-based predictor-rank selection { #epv-policy }

To use the EPV-inspired heuristic instead of exhaustive rank search, explicitly set
`rank_selection=EPVRank()` (import `EPVRank` from `pipls.selection`). The heuristic
chooses a predictor rank according to the number of available training observations. The parameter `samples_per_rank` ($c$) sets the nominal
observations-per-direction ratio for the baseline rank. For $n$ training observations,
the nominal rank is $\lceil n/c\rceil$ (rounded upward to an integer).

Increasing $c$ reduces or preserves the nominal rank. `EPVRank()` uses $c=10$
for all sample sizes. The parameter must be finite and greater than one. Search fitting emits
`PredictorRankSupportWarning` for valid values below five. The
[companion paper](citation.md#companion-paper) uses $c=5$ for $n\leq60$ and $c=10$ otherwise. The heuristic aims to retain a broad predictor subspace with adequate
sample support; it is a truncation rule rather than an intrinsic-rank estimate.

![Nominal EPV rank for five and ten samples per rank](assets/generated/pulp/epv_nominal_rank.svg)

The baseline rank is limited by the predictor count, the number of training observations
minus one, the verified numerical predictor rank and, if specified, `EPVRank.max_rank`.
Denote this feasible baseline rank by $r_\Pi^{(0)}$.

### Adjustment for the component count

A model with $h$ components requires at least $h$ retained predictor directions. The search
therefore uses the larger of the baseline rank and the component count:

\begin{equation}
r_\Pi(h)=\max\{r_\Pi^{(0)},h\}.
\end{equation}

For example, with a baseline rank of four, the search uses rank four for one to four
components and rank $h$ for larger component counts, provided they are feasible.

![Component-count adjustment of an EPV baseline rank of four](assets/generated/pulp/epv_component_adjustment.svg)

This adjustment is silent, even when the adjusted rank exceeds the EPV recommendation
or `EPVRank.max_rank`. The cap limits the baseline only. The actual observations-per-direction
ratio can be smaller than $c$ because of rounding or this adjustment. The response dimension
and the [hard predictor-rank ceiling](#search-bounds) determine the admissible component counts.
Infeasible component counts and invalid local-policy outputs raise errors.

### EPV within cross-validation

The baseline is computed once per training partition, using its sample count
and prepared predictor matrix. The search also resolves the baseline on the complete
search input for the eventual final fit. This allows a single EPV policy to accommodate
training partitions of different sizes. At each component count, CV evaluates the model
with the locally resolved (and, if necessary, raised) rank, giving one CV-MSE value on the
component path.

```python
from pipls import PiPLSSearchCV
from pipls.selection import EPVRank, MinimumCVMSE

search = PiPLSSearchCV(
    rank_selection=EPVRank(samples_per_rank=5),
    component_selection=MinimumCVMSE(),
    cv=5,
).fit(X, Y)
selection = search.selection_
model = search.best_estimator_
```

For Pulp, with 46 observations and five-fold CV, the training partitions contain 36 or 37
observations. With $c=5$, both sizes give rank eight, while the complete dataset gives rank
ten, assuming numerical feasibility. The eight responses allow at most eight components,
so no component-count adjustment is needed. The figure shows the resulting component path
using ten repetitions of five-fold CV.

![Pulp EPV component path](assets/generated/pulp/epv_search_domain.svg)

`EPVRank` determines the predictor rank through the heuristic, leaving CV to select the
component count. See [local-policy evidence](#local-policy-evidence) for the ranks recorded
by the search.

### Other predictor-rank policies { #predictor-rank-policies }

Choose a rank policy according to how the retained predictor subspace should be determined.

| Policy (`rank_selection`) | How predictor rank is determined |
| --- | --- |
| `RankSearch()` (default) | Select a rank by CV at each component count, evaluating all feasible integer ranks. |
| `EPVRank(samples_per_rank=5)` | Use the training sample count and feasible rank limits. |
| `FixedRank(9)` | Prescribe the same rank for every fitting partition. |
| User-defined callable (`RankPolicy`) | Resolve a baseline rank from the training predictor information. |

The default `RankSearch()` selects the rank using CV evidence without requiring the user
to prescribe a rank or sample-size heuristic. EPV reduces the number of candidate fits
and is an explicit alternative. A prescribed rank is useful when prior knowledge supports a
particular predictor-subspace dimension. To investigate
sensitivity to predictor rank after an EPV search, run a separate `RankSearch` at the
component count of interest and inspect its `predictor_rank_profile(h)`. To restrict the
candidate set, use, for example, `RankSearch(candidates=[4, 6, 8, 10])`. A singleton candidate set
still provides rank-search evidence. Fixed and searched integer ranks must satisfy the
[search domain](#search-bounds) in every partition.

The component policy is chosen separately. `MinimumCVMSE()` is the default;
`MinimumCVMSE(candidates=[1, 2, 3])` restricts automatic component selection, and
`FixedComponents(3)` prescribes the count. Both structural dimensions are configured on
the search, independently of the terminal regression template.

### Fixing a predictor-rank policy { #fixing-a-predictor-rank-policy }

Use `with_fixed_rank(X)` to resolve a rank policy once before cross-validation. For
example, the companion paper determines the EPV rank from the dimensions of the complete
development dataset, using five observations per retained direction for up to 60
observations and ten for larger datasets:

```python
from pipls import PiPLSSearchCV
from pipls.selection import EPVRank

c = 5 if X.shape[0] <= 60 else 10
search = PiPLSSearchCV(
    rank_selection=EPVRank(samples_per_rank=c),
).with_fixed_rank(X)
```

The method returns a new, unfitted search configured with `FixedRank`. All other search
parameters are preserved. All parameters must support cloning: use a CV splitter or a list
of explicit splits rather than a generator. For Pulp, the prescribed rank is ten. To select
the component count and fit the final regression on the development data, use:

```python
search.fit(X, Y)
model = search.best_estimator_
```

`fit()` modifies the search and returns that same object; `with_fixed_rank()` returns a
new configuration. The two calls can also be chained. For [nested CV with a prescribed
rank](oof_diagnostics.md#nested-cv-with-a-prescribed-rank), pass the search itself to
`cross_validate()`. Every inner and outer fit retains the prescribed rank while estimating
its own predictor subspace. The rank bounds the component domain, and numerical
infeasibility in any fitting partition raises an error.

For direct regression, fixed EPV uses only the supplied matrix shape (including the
centered algebraic bound and optional `max_rank` cap). It needs no SVD and does not use
measured predictor or response values. For a standard scikit-learn pipeline, the method
fits a fresh copy of the preprocessing steps to obtain the transformed predictor matrix.
Pass `y` as well if a transformation requires responses. EPV then uses the transformed
shape; a pipeline whose output dimensions depend on measured values can make the rank
itself data-dependent. Pipeline transformations may themselves perform decompositions.
The terminal regression is not fitted, and preprocessing is fitted anew during subsequent CV.

When fixing a spectral policy, the method uses the configured pipeline and terminal
`scale_x` setting automatically. A spectral rank determined on the complete development
dataset makes subsequent CV conditional on that data-dependent choice. Local application
instead repeats rank determination within each training partition. Keep independent test
data outside either procedure. Record the reference dataset and rank policy for reproduction;
the returned configuration stores only the prescribed rank. `RankSearch` requires CV and
cannot be resolved by `with_fixed_rank()`.

### Creating a user-defined rank policy { #custom-local-rank-policies }

A user-defined policy receives the dimensions, singular spectrum and numerical rank of the
prepared training predictor matrix and returns a feasible integer baseline rank. For example,
the following function retains enough numerically supported predictor directions to account
for at least 95% of the energy in that supported spectrum:

```python
import numpy as np
from pipls import PiPLSSearchCV
from pipls.selection import PredictorInfo


def variance_rank(info: PredictorInfo) -> int:
    s = info.singular_values[:info.numerical_rank]
    energy = np.cumsum((s / s[0]) ** 2)
    return int(np.searchsorted(energy, 0.95 * energy[-1]) + 1)


search = PiPLSSearchCV(rank_selection=variance_rank)
```

Local application evaluates the policy once per prepared partition, raising the baseline
to the component count when necessary. To prescribe the rank determined on the supplied
matrix instead, use:

```python
fixed_search = search.with_fixed_rank(X)
```

This evaluates the same criterion using the search's preprocessing configuration. The
[`RankPolicy` interface](api/path.md#custom-local-rank-policies) defines the callable
contract, including valid return values and cloning requirements.

## Adaptive predictor-rank search

Exhaustive search evaluates every admissible predictor rank at each component count.
For a large rank domain, `RankSearch(search_method="adaptive")` can reduce the number of
candidate evaluations by concentrating the search on promising regions of the rank profile.

At a fixed component count, adaptive search proceeds in two stages:

1. Evaluate a sparse, approximately logarithmic set of ranks including both ends of the
   domain. Refine the interval around the best evaluated score, evaluating small intervals
   exhaustively.
2. Locate the smallest evaluated rank that satisfies the predictor-rank tolerances.
   If unevaluated candidates lie between that rank and its lower, nonqualifying evaluated
   neighbor, refine this interval too. If refinement changes the reference rank, refine
   around the new reference before continuing.

The figure compares exhaustive and adaptive search on Pulp at $h=1$, with the same
admissible ranks, default predictor-rank tolerances and ten repetitions of five-fold CV.
Each point is an evaluated rank's mean response-standardized CV-MSE. Both searches select
rank nine in this example. Gaps in the adaptive panel indicate ranks that were not evaluated.

![Pulp exhaustive and adaptive predictor-rank profiles](assets/generated/pulp/adaptive_rank_comparison.svg)

Adaptive search uses the same conditional selection rule as exhaustive search, applied to
its evaluated candidates. A skipped rank might have a better score or be a smaller
qualifying rank, so adaptive coverage does not guarantee the exhaustive selection.
The reduction in evaluations depends on the rank domain, score profile and tolerances.

To use adaptive coverage, change the rank policy to
`RankSearch(search_method="adaptive")`.

Inspect `search.predictor_rank_profile(h)` for the evaluated ranks and their scores at a
particular component count. `search.cv_results_` contains all evaluated candidates, and
`search.search_is_exhaustive_` indicates whether the complete admissible domain was covered.

## Search scoring { #scoring-and-conditioned-path-selection }

The default scorer, `neg_response_standardized_mse` (from `pipls.metrics`), returns the
negative of the response-standardized MSE. Maximizing the mean score is equivalent to
minimizing CV-MSE. The figures above display the positive loss.
Scikit-learn scorer names, scorer callables, and `scoring=None` are also accepted.
Conditional predictor-rank selection uses the configured score; `MinimumCVMSE` component
selection uses CV-MSE. Candidate scores and aggregated CV statistics must be finite.

`PiPLSSearchCV.score(X, y)` uses the fitted configured scorer (negative standardized MSE by
default). `PiPLSRegression.score(X, y)` returns uniform-average response-wise $R^2$.

## Selecting and fitting a model { #final-model-refitting }

After evaluating the candidates, the search applies the component-selection rule to the
component path. The selected row specifies the component count and the corresponding
predictor-rank configuration. A final fit then estimates the regression model using the
complete training dataset.

### Automatic selection and fitting

With the default `refit=True`, `fit()` performs both model selection and the final fit.
For example, the following search selects both structural dimensions by CV:

```python
from pipls import PiPLSSearchCV

search = PiPLSSearchCV(cv=5).fit(X, Y)
selection = search.selection_
model = search.best_estimator_
```

`selection` describes the chosen configuration and its CV evidence. `model` is the fitted
regression estimator (or pipeline, if supplied). Use the model or the fitted search to
estimate responses for new predictors with `predict()`.

### Manual selection and fitting { #search-owned-selection-rules }

Set `refit=False` to examine the component path before fitting the final model. For the same
rank policy, assuming three components were evaluated, a manual selection is:

```python
search = PiPLSSearchCV(cv=5, refit=False).fit(X, Y)

path = search.component_path_
selection = search.select(n_components=3)
profile = search.predictor_rank_profile(selection.n_components)
model = search.fit_selected(X, Y, selection=selection)
```

Inspect the CV-MSE along `path` to choose a component count, and use `profile` to examine
predictor-rank sensitivity at that count. The predictor rank retained by the original search
at the chosen count is part of `selection`. `fit_selected()` fits a fresh model using this
configuration and the supplied training data. See the [synthetic tutorial](tutorials/synthetic.md)
and [Pulp tutorial](tutorials/pulp.md) for worked examples.

`select()` can also apply a different component rule to the evaluated counts, for example
`select(component_selection=MinimumCVMSE(relative_tolerance=0.1))` or
`select(component_selection=BestScore())` (both rules are available from `pipls.selection`).
This reuses the existing component path and requires no additional CV. With no arguments,
`select()` applies the original component rule. Supply either a count or a rule.

Both refit settings retain the automatic selection in `selection_`. Manual selection and
fitting leave the original search results and any automatically refitted model unchanged.
With `refit=False`, use the model returned by `fit_selected()` for `predict()` and `score()`;
the search itself has no fitted regression for these operations. Omitting `selection` in
`fit_selected()` uses the automatic `selection_`.

For a local rank policy such as EPV, the final fit resolves the predictor rank on the full
training partition and applies the component-count adjustment. See
[local-policy evidence](#local-policy-evidence) for the recorded ranks.

## Inspecting search results

The search results represent successive stages of model selection, from all evaluated
candidates to the selected configuration and its final fitted model.

| Result | Contents and use |
| --- | --- |
| `search.cv_results_` | Scores, CV-MSE, split results and timings for every evaluated candidate. |
| `search.component_path_` | One retained configuration per evaluated component count, with its mean CV-MSE and split variation. |
| `search.predictor_rank_profile(h)` | Evaluated integer ranks, scores and conditional selection at component count $h$. Available for fixed or searched integer ranks. |
| `search.selection_` | Configuration chosen by the automatic component rule. |
| `search.select(...)` | Selection retrieved from the existing component path. |
| `search.best_estimator_` | Automatically selected model fitted on the complete search input, available with `refit=True`. |

The component path, rank profile and selection are immutable records. For a chosen
`selection`, inspect `selection.n_components`, `selection.refit_predictor_rank` and
`selection.mean_cv_mse` to obtain the component count, the integer rank resolved on the
original full search input and the corresponding CV-MSE. For a local rank policy, the
ranks used in the individual splits may differ; see [local-policy evidence](#local-policy-evidence).

The scikit-learn-style attributes `best_index_`, `best_params_` and `best_score_` refer to
the automatic selection, even with `refit=False`. They give its candidate index in
`cv_results_`, its integer regression dimensions on the original full input, and its mean
configured CV score. The selected score can differ from the largest candidate score because
selection may favor a smaller model within a tolerance or use a different criterion.
See [Result objects and scoring functions](#result-objects-and-scoring-functions) for the
complete field definitions.

### Split variation

`component_path_.std_cv_mse` is the population standard deviation of the split-specific
response-standardized MSE values. Path and predictor-rank-profile figures show symmetric
$\pm 1$ SD bars to describe split-to-split variation. Selection uses mean scores or mean
CV-MSE; the bars describe variation rather than confidence intervals.

## Reference details

The following sections provide detailed contracts for search execution, stored evidence and refitting.

### Local-policy evidence { #local-policy-evidence }

For a data-dependent local policy, `predictor_rank` in candidate and path evidence is `None`, and
`predictor_rank_policy` is `"local"`. `cv_results_["rank_policy_description"]` describes the
local policy; it is not an executable configuration. `split0_predictor_rank`,
`split1_predictor_rank`, and so on record the actual integer ranks for every candidate.
`component_path_.split_predictor_ranks` is the corresponding read-only row-by-split array.
`cv_results_["refit_predictor_rank"]` and `selection.refit_predictor_rank` report the rank
used for the candidate on the original full search input, including the component-count floor,
even with `refit=False`. `local_refit_rank` in the immutable path and selection records retains
the unadjusted full-input policy result. A subsequent manual refit on different data can realize
a different rank, exposed by the fitted estimator as `predictor_rank_`. A data-dependent local policy has no integer-rank profile to inspect.

### Pipelines and fold-local preprocessing { #pipelines-and-fold-local-preprocessing }

The search estimator may be a direct `PiPLSRegression` or a scikit-learn `Pipeline` whose final
step is `PiPLSRegression`. The complete estimator is cloned and fitted inside every training split,
so learned preprocessing must remain inside the estimator or pipeline. Both `fit()` and
`fit_selected()` validate raw inputs as dense, finite, real numerical data with matching sample
counts and at least two observations before fitting any pipeline steps. Missing predictor values
are rejected even if a pipeline contains an imputer.

For each candidate and training partition, `PiPLSSearchCV` sets the terminal estimator's integer
`n_components` and `predictor_rank`. The rank comes from an explicit candidate or from the
[local policy](api/path.md#custom-local-rank-policies) evaluated during preparation and raised
to the candidate component count if needed. Other estimator settings, including scaling and
response-subspace policy, are retained.

For direct `PiPLSRegression`, the search can reuse the predictor basis already verified on each
training partition. This applies to both exhaustive and adaptive evaluation; component-specific
response construction, fitting and scoring still take place for every evaluated candidate.
Reuse is internal, memory-bounded and confined to each training partition within a single
search fit. For data-dependent local policies using a standard scikit-learn `Pipeline`, the
fitted preprocessing and its training `fit_transform` output are prepared once per partition
and reused by candidates, including the automatic full-data refit. Each fitted candidate owns
its transformers; prediction and scoring use the fitted pipeline. Eligible exact terminal
regressions also reuse the verified basis for inner candidates and automatic refitting within
the retention budget. Manual refitting prepares new data independently; its preparation can
also reuse the verified basis for that fit. Regression subclasses retain their public `fit()`
method. Candidate fit times exclude the shared feasibility preflight; measure the complete
search for end-to-end runtime comparisons.

Explicit integer-rank searches and custom `Pipeline` subclasses retain ordinary pipeline fitting.
For the built-in EPV policy, custom pipeline subclasses must reproduce preprocessing between
preparation and fitting; changed predictor dimensions or numerical rank are rejected. User-defined
spectral policies require a standard `Pipeline` rather than a subclass, because these checks cannot
establish equality of the training spectra. Custom regression subclasses must preserve the inherited
predictor preprocessing contract. The native `Pipeline(memory=...)` option remains available for
user-controlled caching. Prepared local-policy pipeline inputs are temporary
search-local storage; the exact-basis retention budget is not a total memory cap.

### Cross-validation protocols and metadata { #cross-validation-protocols-and-metadata }

`PiPLSSearchCV` accepts scikit-learn-compatible splitters and explicit split iterables, including
grouped, repeated, predefined, and temporal protocols. Integer indices and one-dimensional
Boolean masks of the input sample count are accepted; masks are converted to integer indices.
`groups` is an explicit `fit()` parameter and participates in scikit-learn metadata routing
when routing is enabled and requested.

If group labels are supplied to search fitting, every inner split must separate those groups;
invalid group shapes, missing or nonfinite labels, unhashable or nonscalar labels, and
overlapping training/validation groups are rejected. Use splitters that construct indices
relative to their input for nested CV. Explicit inner split indices
must be valid for each actual input, not for the original full dataset. `cv_splits_` exposes
defensive read-only copies of the exact local training and validation indices.

Foldwise $R^2$ requires at least two validation observations per split.

### Native nested cross-validation

Use a predictive search (`refit=True`, the default) as the estimator in scikit-learn's outer
cross-validation. Each outer fit clones the search and independently selects and refits its
model. For example:

```python
from sklearn.model_selection import KFold, cross_validate
from pipls import PiPLSSearchCV
from pipls.metrics import neg_response_standardized_mse
from pipls.selection import EPVRank

search = PiPLSSearchCV(rank_selection=EPVRank(5), cv=KFold(3))
results = cross_validate(
    search, X, Y, cv=KFold(5),
    scoring=neg_response_standardized_mse,
    return_estimator=True, error_score="raise",
)
```

The scorer uses the response scales of each outer-refitted regression, including when the
search uses a pipeline template. Place learned preprocessing **inside the search's estimator
pipeline**, not before the search, so it is fitted separately in each inner training partition.
The returned searches expose `cv_splits_` relative to their respective outer training subsets.
`cross_val_predict` also works when outer validation indices form a partition of the dataset;
use `cross_validate` for repeated CV scores. For repeated out-of-fold estimates, see [OOF
diagnostics](oof_diagnostics.md).

For grouped nested CV, explicitly route group labels to both levels:

```python
from sklearn import config_context
from sklearn.model_selection import GroupKFold, cross_validate

search = PiPLSSearchCV(cv=GroupKFold(3))
with config_context(enable_metadata_routing=True):
    search.set_fit_request(groups=True)
    results = cross_validate(
        search, X, Y, cv=GroupKFold(5),
        params={"groups": groups}, error_score="raise",
    )
```

With metadata routing disabled, pass `groups=groups` for the outer splitter and
`params={"groups": groups}` for the search fit. Scikit-learn subsets fit metadata to each outer
training partition. The outer splitter must itself enforce the intended group separation.

For inexpensive ordinary CV of the selected configuration, fit the search on the full data
and pass `search.best_estimator_` rather than the search to the validation function. Reuse
`search.cv_splits_` for the original splits. This is selection-conditioned if the same data
informed the selected configuration; it is not independent post-selection assessment. Both structural
dimensions are held fixed. Cross-validate the search itself to repeat local rank resolution and
component selection.


### Selection and refit provenance { #selection-and-refit-provenance }

An alternative component rule supplied to `select()` may restrict selection to a subset of
evaluated counts. When it does, `selection.component_candidates` records that subset.

`cv_results_["params"]` records evaluated candidate configurations. Integer-rank rows contain
both regression integers, with terminal pipeline prefixes when applicable. For a data-dependent
local policy, each row instead contains the component parameter and the search's `rank_selection`
policy. `best_params_` contains the two integer regression parameters for the original full
search input, with pipeline prefixes if applicable, even with `refit=False`.

The search retains unfitted clones of the estimator template and the selection policies used
during CV. `rank_selection_` and `component_selection_` return defensive clones. Changes to
these returned objects, `cv_results_["params"]`, or constructor parameters leave the saved
configuration unchanged. Constructor changes apply to the next search fit, including changes
to `refit`; call `fit()` again to evaluate a new configuration.

`fit_selected()` clones the saved template, sets the selected dimensions and fits the clone.
The returned regression stores the immutable selection as `model.selection_`, or as
`model.steps[-1][1].selection_` for a pipeline. A subsequent regression fit clears this
attribute; cloning omits fitted evidence.

The selection, component path and integer-rank profile share a `search_fit_id` that survives
serialization and changes on each new search fit. Manual refitting requires a selection from
that fit with exact agreement with its evaluated evidence. Numerically identical selections
from separate search fits are therefore distinct.

For a data-dependent local policy, manual refitting resolves the rank on the supplied refit
partition and raises it to the selected component count when needed. The fitted regression
has two integer structural dimensions. The saved configuration preserves the estimator and
policy settings; stochastic preprocessing realizations and the supplied refit data may differ.

### Computational consequences { #computational-consequences }

If $N_{\mathrm{split}}$ validation splits and $N_{\mathrm{pair}}$ candidate pairs are evaluated, the
candidate search performs

\begin{equation}
N_{\mathrm{candidate\ fit}}=N_{\mathrm{pair}}N_{\mathrm{split}}
\end{equation}

fold-local fits, in addition to feasibility probes. Automatic refitting adds one full-data
fit unless disabled; each manual `fit_selected()` adds another full-data fit.
Restricting the component or predictor-rank domain, using adaptive coverage, or changing the number
of validation splits changes the search evidence rather than merely its execution cost.

`n_jobs` controls parallel execution of candidate pairs. More workers can reduce elapsed time but
increase peak memory. See [Troubleshooting](troubleshooting.md#the-path-search-is-too-slow-or-uses-too-much-memory)
for practical controls.

### Result objects and scoring functions

`component_path_`, `select()`, and `predictor_rank_profile()` expose immutable records of the path,
retained selection, and conditional predictor-rank evidence.

::: pipls.component_path.ComponentPath
    options:
      show_signature: false
      members: false

::: pipls.component_path.Selection
    options:
      show_signature: false
      members: false

::: pipls.component_path.PredictorRankProfile
    options:
      show_signature: false
      members: false

::: pipls.component_path.PredictorRankEvidence
    options:
      show_signature: false
      members: false

The positive loss and its scikit-learn-oriented negative scorer use the same fold-local
response-standardized MSE definition used in the exhaustive example.

::: pipls.metrics.response_standardized_mse
    options:
      members: false

::: pipls.metrics.neg_response_standardized_mse
    options:
      members: false
