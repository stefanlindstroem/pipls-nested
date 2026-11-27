# Path and selection

A `PiPLSRegression` fit uses one pair $(h,r_\Pi)$: paired-mode count $h$ (`n_components`) and
retained predictor-subspace dimension $r_\Pi$ (`predictor_rank`, `predictor_rank_` after fitting). Their distinct mathematical roles
are summarized under [Problem setting and structural dimensions](theory.md#problem-setting-and-two-rank-controls).
`PiPLSSearchCV` turns candidate pairs into a component path from which one model can be selected.

The workflow is: choose how $r_\Pi$ is handled, scan $h$, inspect the component path, select $h$,
and refit the retained pair. Predictor rank can be **conditional**, with one $r_\Pi$ selected at
each $h$, **prescribed** by a fixed integer, or determined by a fit-local rank policy. The sections
below first define the feasible pairs, then describe conditional and fixed-rank searches, component selection, and
refitting. For constructor signatures and fitted attributes, see
[`PiPLSSearchCV`](api/path.md).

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

Cross-validation itself changes rows, not predictor columns. The predictor count $p_j$ can vary only
when a supported scikit-learn `Pipeline` contains fold-fitted preprocessing that changes predictor
dimensionality, such as feature selection. For a direct `PiPLSRegression` fit, or for
dimension-preserving preprocessing, we have $p'=p$.

A prescribed integer rank used by the search must be feasible in every fitting partition.
The hard predictor-rank ceiling is therefore

\begin{equation}
r_{\Pi,\mathrm{hard}}
=
\min(p',n'-1,r').
\end{equation}

The term $n'-1$ reflects the loss of one predictor dimension under centering. The verified rank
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

The domain $\mathcal{D}$ is triangular: increasing $h$ removes all predictor ranks below $h$.
`RankSearch()` uses every feasible integer $r_\Pi$ in this domain, and
`MinimumCVMSE()` or `BestScore()` uses every feasible integer $h$. Explicit component or predictor-rank
values restrict this domain after the same feasibility checks. Explicit candidate sequences must
contain distinct positive Python or NumPy integers, not booleans. Bounds are checked before
conversion to platform-sized integers.

The Pulp dataset gives a compact example. Its exhaustive search has $q=8$ and
$r_{\Pi,\mathrm{max}}=14$, giving 84 admissible pairs. Each colored cell below is one pair
evaluated under the maintained protocol of ten repetitions of five-fold CV; color gives its actual
mean response-standardized CV-MSE. Gray cells violate $r_\Pi\ge h$.

![Pulp exhaustive search domain](assets/generated/pulp/search_domain.svg)

These bounds describe feasibility. Selection begins only after the admissible pairs have been
defined. The preflight includes the eventual refit partition, so the common candidate domain can
depend on the complete search input (even with `refit=False`). This does not transfer fitted
preprocessing parameters between partitions. In nested CV, the complete search input is confined
to the outer training partition.

## Exhaustive search and selection { #exhaustive-search-and-selection }

With `rank_selection=RankSearch(search_method="exhaustive")`, every pair in $\mathcal{D}$
is evaluated. Under the default scorer, each cell in the Pulp figure therefore contains one mean
response-standardized CV-MSE, denoted $M_{h,r_\Pi}$ below. Lower values are better.

### Response-standardized CV-MSE

Let $T_j$ and $V_j$ be the training and validation sets of split $j$, and let $s_{jk}$ be the
sample standard deviation (`ddof=1`) of response $k$ on $T_j$, with unit scale for a constant
response. For each candidate, its split loss and mean CV-MSE are

\begin{equation}
M_j=\frac{1}{|V_j|q}\sum_{i\in V_j}\sum_{k=1}^q
\left(\frac{y_{ik}-\widehat y_{ik}}{s_{jk}}\right)^2,
\qquad
M_{\mathrm{CV}}=\frac{1}{K}\sum_{j=1}^{K}M_j,
\end{equation}

where $K$ is the number of splits and predictions and observations are in original response units.
The training response scales are used for scoring independently of `scale_y`. Each split receives
equal weight in the path, even when validation sizes differ. See [OOF diagnostics](oof_diagnostics.md)
for size-weighted summaries and [prediction diagnostics](model_inspection.md#prediction-diagnostics)
for the distinct observed-response scaling used in displays.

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
Open circles mark the minimum reference rank at each $h$; diamonds mark the smallest qualifying rank. This
illustrative tolerance does not require another exhaustive CV run because candidate evaluation is
independent of the tolerance.

![Pulp conditional predictor-rank selection](assets/generated/pulp/conditioned_search_domain.svg)

Write the retained rank as $\hat r_\Pi(h)$. The two-dimensional search has now been reduced to one
retained pair $(h,\hat r_\Pi(h))$ for each component count.

### Component path and component selection

The retained pairs $(h,\hat r_\Pi(h))$ form the *component path*. Define its mean CV-MSE at component count $h$ as
$M_h=M_{h,\hat r_\Pi(h)}$.

These CV-MSE values $M_h$ are used for manual selection of the number of components $h$ in,
*e.g.*, the [Complete Pulp Analysis](tutorials/pulp.md) tutorial.

For `MinimumCVMSE` component selection, independently of the configured scorer, let

\begin{equation}
M_{\min}=\min_h M_h.
\end{equation}

For `MinimumCVMSE`, a component count qualifies when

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

This ordering is central: predictor rank is resolved first at each $h$; component selection then
acts on the resulting one-dimensional path and does not revisit the predictor-rank profiles.
`BestScore` instead selects the largest configured mean score on that path (preferring the
smaller count in a numerical tie); `FixedComponents` prescribes the count. CV-MSE is retained
even when a different scorer is configured.

## Fit-local EPV { #epv-policy }

The default search uses `EPVRank()` with ten samples per retained predictor direction, and
`MinimumCVMSE()` to select the number of components. The search resolves EPV independently on
each prepared training partition, including the eventual refit partition. For a prepared block
of $n_T$ observations and $p_T$ predictors with verified numerical rank $\rho_T$, the
EPV-inspired baseline rank is

\begin{equation}
r_{\Pi,T}^{(0)}=\min\left\{p_T,n_T-1,\rho_T,\left\lceil n_T/c\right\rceil,r_{\mathrm{cap}}\right\}.
\end{equation}

Here $c$ is `samples_per_rank` and the last term is omitted for `max_rank=None`. This is a
truncation heuristic, not an estimator of intrinsic predictor rank. The companion paper uses
$c=5$ for $n\leq60$ and $c=10$ otherwise; the software default is $c=10$ for all sample sizes.

For every data-dependent local policy, let $r_{\Pi,T}^{(0)}$ be its valid returned rank. For a
candidate with $h$ components, the search fits the integer rank

\begin{equation}
r_{\Pi,T}(h)=\max\{h,r_{\Pi,T}^{(0)}\}.
\end{equation}

The automatic component domain is $1\le h\le\min(q,r_{\Pi,\mathrm{hard}})$, independent
of the policy's baseline ranks. Raising a rank to $h$ is silent, including when this exceeds
`EPVRank.max_rank` or the nominal sample-support recommendation. The EPV cap constrains the
baseline, not the final fitted rank. The centered algebraic and verified numerical limits
remain mandatory; invalid policy outputs and genuinely infeasible component counts remain
errors. `FixedRank` and `RankSearch` retain their explicit integer constraints. The policy itself
is still evaluated only once per prepared partition.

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

For Pulp, with 46 observations and five-fold CV, the nominal inner ranks are 8 and the final
refit rank is 10 (assuming numerical feasibility). With eight responses, every admissible
component count is supported by these ranks without raising them.

![Pulp fit-local EPV component path](assets/generated/pulp/epv_search_domain.svg)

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

### User-defined local rank policies { #custom-local-rank-policies }

The search also accepts user-defined spectral policies. See the
[`LocalRankPolicy` interface](api/path.md#custom-local-rank-policies) for the callable contract.

### Other predictor-rank policies { #predictor-rank-policies }

`FixedRank(9)` prescribes one integer rank. `RankSearch()` optimizes over all feasible integer ranks;
`RankSearch(candidates=[4, 6, 8, 10])` restricts the search to those ranks. A singleton `RankSearch`
remains an optimization rule with rank-selection evidence. `FixedComponents(3)` prescribes one
component count, while `MinimumCVMSE(candidates=[1, 2, 3])` restricts automatic component selection.
The search owns both structural dimensions, independently of the terminal regression template.
Omitting the rank policy uses `EPVRank()`; omitting the component policy uses `MinimumCVMSE()`. The search can be evaluated by
native nested CV as described below; see [OOF reporting](oof_diagnostics.md) for repeated
predictions.

## Adaptive search and scoring { #scoring-and-conditioned-path-selection }

The examples above use exhaustive coverage across the set of specified predictor ranks. When the predictor-rank domain is large,
`RankSearch(search_method="adaptive")` can reduce the number of ranks evaluated at each $h$. The admissible
domain and the conditional predictor-rank selection rule are unchanged; only candidate coverage
changes.

For each $h$, adaptive search begins with a sparse deterministic set of predictor ranks and refines
around the best evaluated score. If the lower boundary of the tolerance-qualified region lies
between evaluated ranks, that interval is refined as well. Small remaining intervals are evaluated
exhaustively. Ranks that are never evaluated have no associated CV score and make no contribution
to selection.

`cv_results_` records the candidates actually evaluated, and `search_is_exhaustive_` reports whether
those candidates happened to cover the complete admissible domain. `predictor_rank_profile(h)` and
its reference and retained selections likewise describe the evaluated ranks. Adaptive search
does not guarantee the exhaustive optimum or the smallest tolerance-qualified rank over the
complete admissible domain. Both the reference optimum and tolerance selection are defined
over evaluated candidates only.

The figures use the default scorer, `neg_response_standardized_mse` (a callable from `pipls.metrics`); maximizing it is equivalent
to minimizing the response-standardized CV-MSE shown above. Other scikit-learn scorer names,
scorer callables, and `scoring=None` are also accepted. With another scorer, conditional
predictor-rank selection is performed on that configured-score scale. Nonfinite candidate
scores or aggregated CV statistics are rejected rather than used for selection.

`PiPLSSearchCV.score(X, y)` uses the fitted configured scorer (negative standardized MSE by
default), whereas `PiPLSRegression.score(X, y)` returns uniform-average response-wise $R^2$.
They need not agree even for the same fitted regression.

## Reference details

The sections below collect search configuration, stored evidence, and refitting details. They use the
same domain and selection rules defined above.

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

For a direct `PiPLSRegression`, search
can reuse the predictor basis already verified on each training partition. This applies to both
exhaustive and adaptive evaluation; component-specific response construction, fitting and scoring
still take place for every evaluated candidate. Reuse is internal, bounded in memory and never
crosses training partitions or independent calls to `fit`. For data-dependent local policies using a standard
scikit-learn `Pipeline`, the fitted preprocessing and its training `fit_transform` output are
prepared once per partition and reused by candidates, including the automatic full-data refit.
Each fitted candidate owns its transformers; prediction and scoring use the fitted pipeline.
Eligible exact terminal regressions also reuse the verified basis for inner candidates and
automatic refitting within the retention budget. Manual refitting prepares new data independently;
its preparation can also reuse the verified basis for that fit. Regression subclasses retain
their public `fit()` method. Candidate fit times exclude the shared feasibility
preflight; measure the complete search for end-to-end runtime comparisons.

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
use `cross_validate` for repeated CV scores. Repeated OOF reporting is a separate concern.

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


### Split variation

`component_path_.std_cv_mse` is the population standard deviation of the split-specific
response-standardized MSE values. Maintained path and predictor-rank-profile figures show symmetric
$\pm 1$ SD bars. These bars describe split-to-split variation; they are not confidence intervals and
do not enter selection.

### Search-owned selection rules { #search-owned-selection-rules }

`PiPLSSearchCV.select()` returns one immutable stored component-path row without fitting or mutating
the search. With no arguments it applies the fitted component rule. Use
`select(component_selection=MinimumCVMSE(...))` for tolerance selection or
`select(component_selection=BestScore())` for the configured-score optimum. Alternatively,
`select(n_components=3)` retrieves an evaluated count directly. Supply only one argument.
Explicit rule candidates must be evaluated counts; an explicit subset is retained in
`selection.component_candidates`. No additional CV is performed. In every case, the predictor-rank configuration is the one already retained
conditionally at that $h$.

### Final-model refitting and provenance { #final-model-refitting }

By default `fit()` selects using the configured component rule and retains `selection_`,
`best_index_`, `best_params_`, `best_score_`, and the refitted `best_estimator_`. The selected
score need not be the largest raw candidate score when a tolerance or different selection
criterion is used. `cv_results_["params"]` records evaluated candidate configurations. Integer-rank
rows contain the two regression integers (with terminal pipeline prefixes when applicable). Rows
for data-dependent local policies contain the component parameter and the search-owned
`rank_selection` policy instead; these rows are not a parameter dictionary for a regression
estimator. `best_params_` always contains the two integer regression parameters for the original
full input, including with `refit=False`. Set `refit=False` to retain selection evidence without a final model. `predict()` and `score()`
are then unavailable. Changing constructor parameters after fitting configures the next search;
it does not change the predictive availability or fitted model of the completed search. Manual
fitting does not replace the automatic selection or estimator.

`fit_selected()` fits exactly one stored component-path row on the supplied full data. Pass an
existing `selection`; with none, the stored automatic `selection_` is used. The search retains
private unfitted clones of the estimator or pipeline template and the selection policies used
during CV. The fitted attributes `rank_selection_` and `component_selection_` return defensive
clones; modifying them or `cv_results_["params"]` does not change the saved configuration.
It clones that saved template, inserts the selected configuration, fits the clone, and attaches the
immutable selection to the fitted `PiPLSRegression`: `model.selection_` for direct regression,
or `model.steps[-1][1].selection_` for a pipeline. The pipeline itself has no `selection_`.
A subsequent fit of the regression clears its selection; cloning does not copy fitted evidence.
A search-fit identifier (`search_fit_id`) accompanies the selection, path and integer-rank profile.
It survives serialization but changes on every new search fit. Manual refitting requires both the
same fit identifier and exact agreement with the evaluated selection evidence; numerically
identical selections from separate fits are not interchangeable.
For a data-dependent local policy the search resolves the rank on the supplied refit partition, not from a
validation fold or the original full-input rank, and raises it to the selected component count if
needed. The returned model has two prescribed integers. Later changes to constructor
parameters, including nested pipeline parameters, do not change this saved configuration. To evaluate a new
configuration, call `fit()` again before selecting and refitting. This preserves the configuration,
not a particular stochastic preprocessing realization or the identity of the supplied refit data.

The returned estimator owns the fitted model. The search object retains the candidate and selection
evidence and is not mutated by `fit_selected()`.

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
