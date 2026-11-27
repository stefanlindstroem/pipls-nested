# Decision 0166: compositional selection and nested validation

## Status

Accepted architecture; implementation scope completed in N12, pending maintainer acceptance
and full distribution qualification. Source, tests and served reference describe current behavior.
The historical increments below record the migration rather than additional API requirements.

[Decision 0167](0167-native-validation-and-report-construction.md) defines the accepted
N17–N20 target for native outer CV execution and report construction. Existing reporting
interfaces remain operational until the corresponding migration increment.

N22 of [Decision 0168](0168-reference-implementation-cleanup.md) supersedes the
post-search string-rule and direct-refit selection arguments. Exact selection handoff remains.

## Context

The current search produces a conditioned component path and an immutable selection, then
refits or reports OOF predictions for that selection. Same-search OOF is useful for exploration
but is not independent post-selection assessment. The companion paper (Agrawal et al.,
Computers and Chemical Engineering 216, 109913, doi:10.1016/j.compchemeng.2026.109913,
Sections 4.3--4.4) distinguishes inner CV diagnostics, repeated nested predictive assessment,
and final-model interpretation. The target API should make these operations composable using
scikit-learn conventions, with an inexpensive ordinary CV alternative and fit-local EPV.

## Decision

### Selection configuration and ownership

Introduce lightweight parameterized objects in `pipls.selection`, using scikit-learn
`BaseEstimator` parameter conventions. Constructors store configuration unchanged; validate on
use, support cloning and nested `get_params`/`set_params`, and retain no fitted data or evidence.
No general strategy registry, plugin protocol or optimizer hierarchy is required.

| Rule | Configuration and meaning |
|---|---|
| `FixedRank(rank)` | Positive integer, strictly prescribed in every fit |
| `EPVRank(samples_per_rank=10, max_predictor_rank=None)` | Fit-local automatic rank, optionally capped |
| `CVRank(...)` | Integer candidate domain, optional cap, exhaustive/adaptive search and rank tolerances |
| `FixedComponents(n_components)` | One prescribed component count |
| `MinimumCVMSE(...)` | Component candidate domain and CV-MSE tolerances |
| `BestScore(...)` | Component candidate domain; maximize configured score |

Automatic component rules default to all feasible counts. Preserve the existing numerical-only
default tolerance (relative None resolves to sqrt(float64 epsilon), absolute infinity disables
the absolute cap) for both rank and component selection. Explicit sequences must be nonempty and valid. `CVRank()` searches the full feasible
integer domain by default; retain existing adaptive/exhaustive algorithms and tolerance
semantics ([0007](0007-predictor-rank-search-policies.md),
[0148](0148-predictor-rank-tolerance-selection.md), [0154](0154-full-domain-predictor-rank-selection.md)).
Component selection uses the conditioned path, not a second optimization of predictor rank.
Retain deterministic tie handling and the formulas of [0146](0146-cv-mse-tolerance-selection.md)
and 0148; rank tolerances use configured-score units, component MSE tolerances use MSE units.
Use exhaustive rank search by default, as in the current implementation. Candidate-domain
argument names should be resolved in N02/N05 consistently with these contracts, not duplicated
across constructors.

`PiPLSRegression` owns a prescribed `n_components` and a fit-capable `rank_selection`.
Its default rank rule is EPV with coefficient 10. It performs no CV; `CVRank` is invalid there.
`PiPLSSearchCV` owns CV, scoring, parallelism, refit and selection configuration. Its target
constructor has `estimator=None`, `rank_selection=None`, `component_selection=None`, `cv=5`,
`scoring` defaulting to negative response-standardized MSE, `refit=True`, and `n_jobs=None`.
Omitted rank rule inherits the terminal regression template's rule, or the default EPV rule;
explicit search rule overrides the template on a clone. Omitted component rule means
`MinimumCVMSE()` regardless of template component count. No mutable rule instance is a constructor
default. Preserve preprocessing and response-subspace configuration of supported pipelines.
Remove replaced scalar strategy controls rather than maintaining permanent aliases.

### Fit-local rank resolution and feasibility

For the current training partition T, after fitted preprocessing and internal centering/scaling,
let n_T be sample count, p_T predictor count and rho_T verified numerical predictor rank under
the existing numerical tolerance. EPV resolves

    r_T = min(p_T, n_T - 1, rho_T, ceil(n_T / c), optional explicit cap)

with finite c > 1 and a positive integer cap if supplied. This is an EPV-inspired heuristic, not
an estimate of intrinsic rank. Apply it independently in each inner fit, outer refit and final
full-data fit. Do not derive the rank once from the search input and freeze it across inner folds.
An explicit integer rank does not shrink automatically. Preserve existing support warnings and
hard feasibility checks. Reuse predictor decompositions where possible.

Every candidate must satisfy 1 <= h <= min(q, r_T) and existing response-side feasibility
constraints on all relevant fitting partitions, including the subsequent full search-input refit.
Automatic domains exclude infeasible candidates; explicitly requested infeasible candidates raise
an informative error. Do not increase EPV rank or reduce h to rescue a candidate. Resolve rank
and domain feasibility using the training data available to the current search, never outer test
observations. Inner search feasibility may depend on all its input training folds; it is search
configuration evidence, not an independent validation statistic.

### Search and evidence

A candidate describes an estimator configuration, not necessarily a constant realized rank.
A fixed or CV integer candidate has a fixed rank; an EPV candidate retains the same EPV policy
across fits while its realized integer rank may change. Reuse one candidate evaluator and cache;
do not create a separate EPV search engine. Cache identity distinguishes candidate configurations
within the search and is never shared across unrelated fitting partitions.

`predictor_rank_` and `n_components_` describe the fitted regression model, not the candidate
policy. `cv_results_` and immutable selection/path evidence distinguish configuration from
fold-local realized ranks; record integer ranks for every candidate fit. An EPV component-path
row must not claim a single integer rank when its scores combine differing ranks. Conditional
rank profiles represent actual rank sweeps, not invented EPV sweeps. Preserve immutable evidence,
row alignment and exact selection handoff. Retain the original configured rule in evidence even
when a selected CV rank is converted to a fixed rule for refitting.

`PiPLSSearchCV.fit` selects automatically and refits when `refit=True`. Expose `best_estimator_`,
`best_params_`, `best_index_`, `selection_`, and selected mean configured score `best_score_`.
The selected candidate need not maximize the raw score if a parsimony or MSE rule applies.
`best_params_` represents configuration, not fitted integer realizations. Preserve EPV in the
refitted estimator; convert a CV-selected rank to `FixedRank` and retain the selected component
count. Clone the template without mutation. `predict` delegates to the refitted estimator;
`score` uses configured scoring. With `refit=False`, search evidence and selection remain
available but predictive methods are unavailable. Fit failures and repeated fits must not leave
stale fitted state. Manual `select` remains available; use `fit_selected` for explicit handoff,
sharing automatic refit internals. Retain a private unfitted clone of the evaluated template for
subsequent manual refitting. Constructor changes configure a future fit, while predictions,
reconstruction and OOF rank evidence describe the existing fitted state. This preserves the
configuration, not stochastic realizations or data identity. Remove the old `refit()` method to
free the constructor name.
Callable refit is deferred. Support the existing scorer and pipeline contracts, including
response scales reached through `best_estimator_`.

### Validation through composition

Native `sklearn.model_selection.cross_validate` and partition-only `cross_val_predict` must work
with the predictive search estimator. Nesting is CV of a search estimator: every outer training
partition clones the search, creates inner splits relative to that partition, selects, refits,
and predicts its held-out rows. Neither outer test X nor y may influence fitted preprocessing,
search domains, selection or model coefficients. Group labels must be sliced and routed at both
levels; document and test supported scikit-learn metadata-routing patterns and versions.
Explicit outer splits are supported; explicit inner splits must be valid relative to every
actual search input, never silently mapped from full-data indices. Prefer reusable splitters
or integer CV specifications for inner CV. Preserve exact read-only `cv_splits_`.

One standalone `pipls.validation.oof_report(estimator, X, y, *, cv=..., ...)` supports regression
estimators, predictive search estimators and supported pipelines. Clone independently per split.
Passing a search performs nested selection; passing its `best_estimator_` performs ordinary CV
of the selected configuration, retaining EPV resolution if applicable. Passing
`cv=search.cv_splits_` reproduces the original splits explicitly. If the configuration came from
the same data, the latter assessment is selection-conditioned; the function cannot infer
whether a fixed configuration was prescribed independently. No separate non-nested function,
boolean nesting mode or specialized nested estimator is needed. Remove search-owned OOF after
migration. Reuse public scikit-learn execution where practical; use one shared fold executor
otherwise, not a second model-selection engine. Retain parallel configuration; examples should
avoid oversubscription by parallelizing one level at a time.

### Primary fold evidence and statistical reporting

Retain per-split train/test indices, held-out predictions in original response units, training
response scales, selected configuration, realized ranks and scores. For search estimators retain
inner split provenance with explicit local-to-outer index mapping. Full fitted estimators and
complete inner search evidence are optional. Results remain immutable and validated.

For fold k with validation set V_k, q responses and training-derived scales s_kj, standardized
MSE is the sum of squared (y_ij - prediction_ij)/s_kj over held-out entries divided by q*|V_k|.
Use the canonical existing scale and constant-response handling in `metrics.py`. Report equally
weighted fold mean and descriptive population SD (ddof=0), plus observation-weighted MSE using
|V_k| weights. Distinguish ordinary scikit-learn uniform-average R2 from the existing pooled
multivariate diagnostic R2; preserve and label the latter's definition. Singleton validation
fold R2 is undefined, not zero; disclose undefined results and do not silently treat them as
valid scores. Repetition-level statistics require known repetition membership, not guessed
blocks of arbitrary splits. CV SD is descriptive, not an independent-sample confidence interval.

Derive observation-ordered OOF means and counts from individual prediction events. Identify
incomplete coverage; never impute missing predictions. Repeated averaged predictions are useful
for plots but are not the primary estimate of single-model predictive error. Report selected
component counts and realized rank distributions (including modal frequency where useful).
Selection and assessment are separate: adapting the procedure after outer evaluation requires
further independent assessment for post-selection claims.

### Documentation and scope

Maintain the lean served-reference ownership of [0164](0164-lean-reference-architecture.md).
The path page owns selection rules/evidence; the OOF page owns assessment and diagnostics.
Introduce nested assessment and the inexpensive alternative at the first predictive-assessment
workflow, not in every example. Keep the final operating model for interpretation separate from
assessment of the prespecified automatic procedure. Use Pulp as canonical example, with EPV c=5,
minimum mean inner CV-MSE and repeated five-fold inner and outer CV (ten repetitions each for
the paper-style protocol). The paper uses c=5 for n<=60 and c=10 otherwise; the package default
is a constant 10, not that piecewise policy. Exact reproduction of published numerical metrics
requires verifying original split seeds, rank resolution and aggregation; do not claim it from
methodological alignment alone. Measure spectral-example runtime before choosing repetitions.
Keep independent-test synthetic workflows and component-path comparisons appropriately labeled.
Paper-specific reproduction remains downstream per [0024](0024-package-product-repository-boundary.md).

No changes to the mathematical core, regression norms, probabilistic assessment, dependencies,
new splitters, arbitrary user-defined selection protocols or legacy compatibility aliases.

## N02 implementation increment

The six configuration objects are available in `pipls.selection`. They store constructor
arguments unchanged and validate configuration through an internal `_validate()` method at
use time. The common automatic-domain parameter is `candidates="all"` or an explicit sequence
of distinct positive integers. `CVRank` and `MinimumCVMSE` share the existing tolerance
validators; their raw configuration is not replaced by resolved numerical defaults.
N02 does not integrate these objects into regression or search constructors. Data-dependent
feasibility, rank resolution, selection operations and user-facing workflow documentation
remain assigned to the corresponding later patches.

## N03 implementation increment

Direct `PiPLSRegression` accepts `rank_selection=FixedRank(...)` or `EPVRank(...)`, with
`None` resolving to default EPV when no scalar rank is supplied. Fitted `predictor_rank_` and
`n_components_` are integers. The predictor decomposition is reused for EPV resolution and
regression; Decision 0008 now requires full-spectrum numerical rank verification.
Explicit infeasible ranks and component counts raise, and direct fits retain the existing
realized samples-per-rank warning. The old integer `predictor_rank` parameter is a temporary
migration input, mutually exclusive with an explicit rule. The current search rejects explicit
rule-bearing templates rather than silently replacing their rules. N04--N05 integrate the
rules into search and remove the transitional scalar configuration. Search-local EPV remains
unchanged until that migration.


## N05 implementation increment

Rule objects now own search configuration. `rank_selection=None` inherits the terminal rule,
which defaults to `EPVRank()`, while `component_selection=None` resolves to `MinimumCVMSE()`.
Explicit search rank rules override only a cloned template. `CVRank` always carries optimization
evidence, including a singleton candidate domain. The old search-local EPV and scalar search
controls, and the transitional direct-regression scalar rank, are removed. Candidate fitting and
refitting retain EPV as a rule or use `FixedRank` for integer candidates. `select()` and `refit()`
with no selection arguments use the configured component rule; explicit manual selection remains
available. Automatic fitting and prediction of the search object are deferred to N06.

## N04 implementation increment

The candidate evaluator/cache now distinguishes integer rank configurations from a fit-local EPV
configuration, represented internally by `(h, None)` for a search with one inherited EPV rule.
Every candidate fit records its realized integer predictor rank. The `cv_results_` split rank
columns remain one-dimensional; component paths and integer-rank profiles contain defensive
read-only row-by-split arrays, and individual selections contain tuples. Fit-local EPV records
`None` for the configured integer rank and the immutable `(samples_per_rank, max_predictor_rank)`
parameters; it has no integer-rank profile. Selected EPV configuration is retained during explicit
refitting and same-search OOF. The nominal EPV rank calculation is shared between preflight and
regression, with the refit partition included in feasibility checks.

As the bridge to N05, an explicit `EPVRank` estimator template now uses the fit-local path with
the existing search rank controls left at their defaults. Conflicting legacy rank controls are
rejected. Old integer-rank search and `predictor_rank_values="epv"` remain available; N05 removes
search-local EPV, integrates the full rank/component rule interface and resolves rule inheritance
and overriding. No automatic search refitting or nested assessment is introduced by N04.

## N06 implementation increment

`fit()` now selects automatically, retaining the selected row and conventional `best_*`
configuration and score attributes; `refit=True` additionally fits and retains the predictive
estimator. `fit_selected()` replaces the old manual `refit()` method and is also used for
automatic fitting. It does not modify the fitted search when called manually. `refit=False`
keeps selection evidence but disables predictive methods. Candidate parameter dictionaries
in `cv_results_` use the template parameter names, including pipeline prefixes. Search
scoring delegates to the configured scorer on the selected estimator. N07 qualifies native
composition, scorer unwrapping and group routing.

## N07 implementation increment

Native `cross_validate` and partition-based `cross_val_predict` compose with the predictive
search for fixed, EPV and optimized rank rules. Response-standardized scoring resolves fitted
search and pipeline wrappers to the terminal regression. Public `cv_splits_` returns defensive
read-only local split copies. Grouped nested validation uses explicit scikit-learn fit metadata
requests (or explicit fit parameters with routing disabled); supplied inner group labels must
be separated in all splits. Explicit inner indices remain local to the actual search input.
Learned preprocessing belongs inside the search template for inner isolation. The existing
minimum/latest dependency CI jobs exercise the native-composition tests. Repeated OOF report
construction remains N08–N09 work.

## N08 implementation increment

The existing same-search report now retains primary `PiPLSFoldResult` records in split order.
A shared private fold executor clones the configured estimator once per split, retaining original
response-unit predictions, training scales, realized rank, EPV parameters and canonical MSE/R2.
Singleton R2 is `None`. For predictive searches, selected rows and inner indices mapped through the
outer training indices are retained. Optional fitted estimator retention is implemented privately;
these fitted objects are mutable, unlike the numerical evidence. Group labels are subset for
inner search; learned preprocessing belongs inside the search template. Existing ordered OOF
means and counts derive from one aggregation routine. The old report constructor temporarily
allows absent fold evidence for manually constructed results; all computed reports include it.
N09 introduces the public standalone function, derived fold/repetition statistics and the final
report contract, and removes the search-owned entry point. N08 does not alter the search criterion
or implement an alternative selection algorithm.

### N09 implementation increment

The standalone `pipls.validation.oof_report` replaces the search-owned method. Regression and
search estimators share the N08 fold executor. The report requires fold evidence and validates
its averaged predictions and counts against that evidence; selection belongs to individual
nested folds, not to the report as a whole. Explicit repetition IDs and known `RepeatedKFold`
partitions enable repetition metrics. Undefined fold R2 propagates to aggregate fold R2.
Preprocessing outside a search is rejected to avoid inner validation contamination. Existing
examples retain their selection-conditioned interpretation until N11–N12.

## N10 qualification increment

`tests/api/test_nested_qualification.py` independently enumerates small admissible candidate
sets using direct regression fits, including explicitly computed EPV integer ranks on
full-numerical-rank synthetic data. It checks candidate losses, selected configurations,
outer predictions and metrics without using the search selection helpers as an oracle.
Fixed-split perturbations of held-out X and y verify outer isolation for all three rank
rules. A supervised transformer audits every fit, including feasibility preflight and
refitting, against the permitted inner-training or outer-training partitions. Temporal
splits check ordered containment and partial coverage. Repeated nested reporting checks
serial/parallel equivalence, pooled R2, serialization and optional estimator retention.
Existing grouped, repetition and singleton tests complement these checks.

A descriptive serial benchmark (Python 3.13.5, scikit-learn 1.8.0, one BLAS thread) used
seed 1010, 120 observations, 24 normal predictors, four responses generated by a normal
linear coefficient matrix plus independent normal noise, EPV(10), three inner folds and
five outer folds repeated twice (seed 10). With `return_estimator=False` versus `True`,
wall times were 0.682 versus 0.693 seconds, Python tracemalloc peaks 327805 versus 489946
bytes, and serialized report sizes 51818 versus 191078 bytes. Mean fold MSE was identical
(0.5985217339410721). These single-run measurements are descriptive, not performance
thresholds; tracemalloc does not measure complete native or worker-process memory.
No runtime API or numerical implementation change is required by these tests. N11–N12
remain responsible for example migration and final release qualification.

## N11 implementation increment

Pulp now uses EPV(5), automatic minimum-CV-MSE component selection and repeated five-fold
inner and outer CV (ten repetitions each, seeds 0 and 1). The final full-data search and
selection-conditioned OOF are separate from nested assessment. Nested averaged predictions
have a dedicated inspection provenance label. The documentation renderer uses the same
protocol for tutorial figures; exhaustive CVRank figures remain separate illustrations of
rank optimization on the path-selection page. No exact publication reproduction is claimed.
The quick start retains the package default and introduces both assessment alternatives.

## N12 implementation increment

Sugarcane uses fit-local EPV(5) and automatic minimum-CV-MSE component selection; Tobacco
retains adaptive CVRank and its separate 20% rank and component tolerances. Both evaluate the
complete procedure with one shuffled five-fold outer partition (seed 1) and five-fold inner
partition (seed 0). Their figures use nested predictions and final full-data latent structure;
selection-conditioned MSE is reported separately. Example 02 retains its independent test
partition; example 03 retains shared-split component-path diagnostics without final fitting.
No additional production selection or validation engine is introduced. Full release acceptance
requires the checks below; exact reproduction of the companion paper is outside this migration.

## N13 showcase revision

The N11 Pulp presentation is superseded: the default showcase uses exhaustive CVRank search,
manual component selection and selection-conditioned CV diagnostics. The optional commented
nested block uses FixedComponents at the manually prescribed count and repeats rank selection
within outer training partitions. This does not independently validate a count chosen using all
observations. Separate EPV and tolerance illustrations remain on the path-selection page.
The validation engine and default estimator policies are unchanged.

## N16 showcase simplification

The N13 dual-assessment presentation is superseded. Pulp executes only nested assessment,
using FixedComponents at the manually prescribed count and repeating exhaustive rank selection
inside outer training partitions. The conditional interpretation of the manual choice is unchanged.
Sugarcane and Tobacco instead demonstrate inexpensive selection-conditioned CV diagnostics on
stored search splits, with no outer search. The validation API and estimator policies are unchanged.

## Migration and acceptance

Every implementation increment includes focused tests and applicable current-behavior documentation.
Temporary internal adapters may keep intermediate patches coherent but must be removed by N12.
Use the milestone consolidation policy in [CONTRIBUTING.md](../../CONTRIBUTING.md).

| Milestone | Patch | Scope and acceptance |
|---|---|---|
| I | N01 | Record target contracts and migration; registry valid, no runtime change. |
| II | N02 | Lightweight rule objects; parameter validation, cloning, nested parameter access and serialization. |
| II | N03 | Direct fit-local EPV and fixed rules; numerical equivalence for fixed ranks, decomposition reuse, local rank tests. |
| II | N04 | Candidate and evidence redesign; per-fold rank realization, preprocessing-aware feasibility including refit partition, unchanged integer search. |
| III | N05 | Integrate rule-owned search configuration, conditioned selection and EPV defaults; remove search-local EPV and obsolete controls. |
| III | N06 | Automatic/manual refit consolidation and predictive search; best attributes, scoring, fitted-state and failure tests. |
| III | N07 | Native sklearn composition, scorer unwrapping, pipelines, group routing, exact splits and supported-version checks. |
| IV | N08 | Primary immutable fold evidence and canonical aggregation, optional estimator retention. |
| IV | N09 | Standalone repeated/partial OOF, shared nested and ordinary execution; remove obsolete search-owned OOF. |
| IV | N10 | Leakage, reference loops, metric and coverage qualification; runtime, memory and parallelism checks. |
| V | N11 | Quick start and Pulp tutorial; nested versus inexpensive OOF and separate final-model interpretation. |
| V | N12 | Remaining examples, documentation, removal of adapters, API and duplication audit, full distribution qualification and decision closure. |

Milestone II requires fixed-rank numerical equivalence and EPV tests with differing training
sizes and ranks. Milestone III requires native nested CV without a custom outer function.
Milestone IV requires fixed-split perturbation tests: changing outer test y changes only scores,
not corresponding selected configuration or predictions; changing outer test X cannot change
the fitted model or selection but may change predictions. Verify inner containment, supervised
preprocessing isolation, group and temporal protocols, repeated counts, partial coverage,
serialization, serial/parallel equivalence and independent metric calculations. Compare equivalent
small candidate domains with independent reference loops or GridSearchCV. Milestone V requires
applicable `make check`, `make examples`, `make docs`, `make build`, `make dist-check` and
`make docs-dist`, plus static-figure checks when affected. Audit source/test/documentation size
and duplication without treating line count as a correctness criterion.

## Relationship to existing decisions

During migration, current implemented contracts remain in force until their owning patch changes
behavior. This target supersedes the evidence-only search, integer-only direct rank configuration,
search-local EPV and search-owned OOF lifecycle portions of decisions
[0039](0039-fixed-estimator-path-search-boundary.md),
[0143](0143-model-selection-provenance-and-oof-reporting.md),
[0154](0154-full-domain-predictor-rank-selection.md) and
[0165](0165-selection-evidence-and-oof-diagnostic-boundary.md) upon implementation.
It relocates configuration ownership in 0146 and 0148 without changing their tolerance formulas.
Retain numerical feasibility, immutable evidence, diagnostic interpretation, documentation
ownership and repository boundaries wherever unaffected. Update or retire superseded records
explicitly under [0147](0147-decision-lifecycle-and-maintainer-context.md) as the migration lands.
