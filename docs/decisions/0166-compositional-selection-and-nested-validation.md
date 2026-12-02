# Decision 0166: compositional selection and nested validation

## Status

Accepted and implemented. The fixed-complexity regression and extensible search architecture
is the current contract. Native outer validation is owned by
[0167](0167-native-validation-and-report-construction.md); preparation and numerical reuse are
owned by [0168](0168-reference-implementation-cleanup.md).

## Context

The companion paper ([citation](../citation.md#companion-paper), Sections 4.3–4.4) distinguishes
inner CV diagnostics, repeated nested predictive assessment and final-model interpretation.
Separate model selection from fitting prescribed structural dimensions, and allow spectral
rank policies without modifying the regression core. Same-data CV is not independent
post-selection assessment.

## Decision

### Public configuration and ownership

`PiPLSRegression` requires keyword-only positive integers `n_components` and `predictor_rank`.
It fits the prescribed structural dimensions $h$ and $r_\Pi$, as in Algorithm 1 of the companion
paper. It does not accept `rank_selection`, select or clip the prescribed rank, or perform CV.
Retain the existing preprocessing, response-subspace, copy, scoring and fitted-attribute contracts.
Invalid or infeasible dimensions raise; independent fitting clears selection provenance.

`PiPLSSearchCV` owns rank and component selection, scoring, CV and refitting. Its rank-selection
argument accepts `RankPolicy | RankSearch | None`. Omission or `None` resolves to `RankSearch()`
with exhaustive coverage of all feasible integer ranks, independently of the template. EPV requires
an explicit `EPVRank(...)` policy. Omitted component selection resolves to `MinimumCVMSE()`.
Both structural dimensions of the cloned terminal regression template are overridden for candidate fitting and refitting;
retain its other settings and supported pipeline preprocessing. No mutable constructor defaults.

The search defaults to `cv=5`, `refit=True`, `n_jobs=None` and the public
`neg_response_standardized_mse` scorer; `scoring=None` uses estimator scoring. `predict` delegates
to the refitted estimator, while `score` uses the configured scorer. Predictive methods require
refitting. `refit` is Boolean; callable refit is outside the supported contract.

The public types in `pipls.selection` are:

| Type | Responsibility |
|---|---|
| `PredictorInfo` | Read-only spectral information from one prepared training partition |
| `RankPolicy` | Structural callable protocol, `__call__(info: PredictorInfo, /) -> int` |
| `FixedRank(rank)` | Constant local policy; no clipping |
| `EPVRank(samples_per_rank=10.0, max_rank=None)` | EPV-inspired local policy |
| `RankSearch(...)` | CV search over explicit integer ranks |

The component rules are `FixedComponents`, `MinimumCVMSE` and `BestScore`. Automatic
component domains default to all feasible counts. Explicit candidate sequences must be nonempty
and valid. Component selection operates on the conditioned path; tolerance formulas and numerical
tie handling belong to [0146](0146-cv-mse-tolerance-selection.md) and
[0148](0148-predictor-rank-tolerance-selection.md). Built-in parameterized policies retain scikit-learn
`BaseEstimator` conventions for cloning and nested parameter management. Custom local policies
need not inherit from it; nested parameter access is available when they implement the corresponding
scikit-learn parameter interface. `RankPolicy` replaces the former `LocalRankPolicy` name
and remains a structural callable protocol. No compulsory inheritance, strategy registry,
extra built-in rank estimators, or compatibility aliases.

There are three principal workflows: direct fixed-complexity regression; component search under
one local rank policy; and joint component/rank search (exhaustive or adaptive). `FixedComponents`
with `RankSearch` restricts the latter to a prescribed component count. Retain the conditioned
path, candidate domains, score and tolerance formulas, tie handling and adaptive coverage semantics.

### Local policy information and feasibility

`PredictorInfo` is a frozen record with `n_samples`, `n_features`, `singular_values` (one-dimensional
float64 array, descending, full thin SVD spectrum) and `numerical_rank` (verified with the existing
full-spectrum tolerance). Defensively protect the singular values from mutation; freezing the record
alone is insufficient. Information describes the exact predictor matrix after fitted pipeline
preprocessing and the terminal regression's centering and optional scaling. Do not expose raw X,
y, validation observations, or candidate h to the policy. The interface supports spectral
policies, not arbitrary predictor-matrix or supervised rank estimators.

Local policies are configuration objects, not fitted models. They must be deterministic for the
same information and configuration, must not mutate their inputs or configuration during evaluation,
and must be independently cloneable and serializable for the supported workflows. A callable with
mutable external state that defeats cloning or determinism is outside this contract. Validate the
returned rank as a positive integer (not a boolean or a floating-point value), bounded by
`min(n_features, n_samples - 1, numerical_rank)`. Zero or infeasible ranks raise an informative
partition-specific error; the search must not silently repair them. `EPVRank` itself implements
its existing heuristic and numerical clipping:

    r_T0 = min(p_T, n_T - 1, rho_T, ceil(n_T / c), optional max_rank)

Preserve the EPV parameter restrictions and support-warning policy, and the regression's existing
fixed-rank support warning. The EPV formula is a truncation heuristic, not an intrinsic-rank
estimator. A policy may explicitly implement its own clipping before returning a rank.

Resolve local ranks independently in each inner training partition and the full search-input
refit partition, including with `refit=False`. For a data-dependent local policy, use
`max(h, r_T0)` in each candidate and refit, where `r_T0` is the valid returned rank. This
adjustment is silent and can exceed the EPV heuristic cap. The common component ceiling is the
minimum of the response dimension and the hard predictor-rank ceiling across fitting partitions,
not the minimum of the policy returns. Automatic component domains exclude genuinely infeasible
counts; explicit infeasible counts raise. Never replace fold-local ranks with their minimum or
reuse the full-input rank across the inner folds. `FixedRank` remains prescribed. For
`RankSearch`, retain the intersection of hard rank feasibility across fitting partitions and the
existing explicit candidate/cap constraints. Neither path may use outer-test observations. The
common domain is a property of the complete search input, not an independent fold statistic.

Reuse the singular spectrum already obtained during feasibility assessment; do not introduce an
extra SVD just for policy evaluation. Resolve a local policy once per prepared partition wherever
practical. Each candidate must use the baseline rank resolved on the same predictor representation
used in its fit, with the component-count floor applied. For pipelines, retain a consistent fitted preprocessing realization or establish equivalent
reproducibility, including supervised and stochastic transforms; a second unrelated random fit is
not sufficient. Preserve native pipeline prediction, custom scoring and regression-subclass fitting
semantics. Preserve bounded, partition-local exact decomposition reuse and no cross-fit learned
cache (see [0168](0168-reference-implementation-cleanup.md)). Avoid a generic pipeline-caching
framework; see that decision for the supported pipeline and subclass boundary.

### Fixed application of a rank policy

`PiPLSSearchCV.with_fixed_rank(X, y=None)` returns an unfitted clone of the search with
its predictor-information policy resolved once and replaced by `FixedRank`. Retain the
other configuration parameters. An existing `FixedRank` is retained; `RankSearch` (also
the default) raises because rank selection requires CV. For built-in EPV, use the nominal
dimensional rule with the optional cap, without numerical clipping or a predictor SVD.
For other callable policies, reuse the verified spectrum and partition-rank validation.
Use the configured terminal scaling and fit cloned standard pipeline preprocessing on
private copies of supplied inputs, accepting responses when needed. Do not retain that
fitted preprocessing. The standard pipeline boundary applies to this operation; pipeline
subclasses are unsupported. Subsequent CV and refitting use the ordinary prescribed-rank
contract, with no component-count floor or silent clipping. The returned policy carries no
additional provenance. Document the distinction between shape-only EPV and data-dependent
fixed selection in [Path and selection](../path_selection.md#fixing-a-predictor-rank-policy).

### Search evidence, selection and refitting

`select(*, n_components=None, component_selection=None)` operates only on stored rows,
without fitting, rescoring or mutation. At most one argument may be supplied. Omission uses
the fitted component rule; explicit subsets must consist of evaluated counts.
`predictor_rank_profile(h)` applies only to actual integer-rank search evidence. Preserve
read-only exact `cv_splits_` and the original indexable inputs at splitter invocation; group
routing and split validity are defined in [Path and selection](../path_selection.md).

Separate the private executable policy configuration from public immutable scientific evidence.
The fitted search retains independent unfitted clones of the evaluated policies and template;
public fitted configuration and later constructor/parameter changes must not alter subsequent
`select` or `fit_selected` behavior. Evidence records the policy kind/description, evaluated
component counts, scores, integer split ranks and full-input rank as appropriate.
`local_refit_rank` records the unadjusted full-input policy result; realized split and refit ranks
include the component-count floor. Preserve fixed
integer rank evidence for explicit candidates, and distinguish local-policy evidence from rank
optimization evidence (even if all realized ranks coincide). Do not invent a rank sweep for a
local policy. Policy descriptions are informational and are never used to reconstruct policies.

Use an immutable search-fit identifier, shared by its selection/path evidence, to distinguish
separate fits; retain it through serialization. A new fit obtains a new identifier. Require exact
compatibility with evaluated evidence as well as matching origin for manual selection handoff;
identity alone is insufficient. Do not place mutable executable policies in frozen result records
or use arbitrary callable equality as evidence of configuration identity. Preserve defensive array
storage and equality of selection records after serialization. The identifier is a lifecycle guard,
not proof of training-data identity or a security credential. No generic policy serialization
framework is required.

`cv_results_` describes evaluated configurations and realized split ranks. A varying local-policy
row must not imply that a constant rank was evaluated in every fold. `best_index_` and `best_score_`
refer to the selected evaluated row; `best_params_` describes the fixed full-input regression
configuration (including pipeline parameter prefixes), even with `refit=False`. It need not equal
the local-policy candidate's parameter record. An automatic refit must agree with the full-input
configuration recorded in `best_params_`. `best_estimator_` exists only after automatic refit.

`fit_selected(X, y, *, selection=None)` retains its exact-selection handoff and fits a fresh clone,
without changing the search or its automatic best estimator. Local policies are re-evaluated on
newly supplied training data using the stored policy configuration; `FixedRank` thus retains its
integer, while EPV and other data-dependent local policies may resolve different ranks, raised
silently to the selected component count when needed. A rank selected by `RankSearch` remains
fixed. Invalid policy returns and genuinely infeasible ranks or counts raise rather than
triggering a new search or changing the selected component count. Automatic refitting may reuse the consistent full-input
preparation; manual refitting validates its raw inputs against the same contract as search fitting
(dense, finite, real numerical data with aligned sample counts) before preparing its supplied
data independently. Manual input validation does not update the
fitted search's input metadata. Both refitting routes produce regression estimators (or supported
pipelines) configured with two integers. The fitted terminal regression retains the exact
selection record separately from its realized fitted dimensions. Failed fits and repeated fits retain the existing
transactional fitted-state contract.

Native ordinary CV of the selected regression holds both structural dimensions fixed; native
CV of the search repeats rank-policy resolution and component selection within each outer training
partition.
[Decision 0167](0167-native-validation-and-report-construction.md) governs evidence extraction:
no refitting, consistent nested provenance, and no proof of data identity. Ordinary fold evidence
reports fitted integer dimensions; nested evidence also reports the selection procedure and mapped
inner splits. Scoring, aggregation, grouping, coverage and statistical interpretation belong to
Decision 0167.

## Scope and qualification

Preserve the fixed-parameter mathematics, both response-subspace policies, exhaustive/adaptive
coverage and the independent mathematical and leakage tests. No new built-in rank estimators,
compatibility aliases or general strategy infrastructure. Paper-specific reproduction belongs
downstream under [0024](0024-package-product-repository-boundary.md). See
[0165](0165-selection-evidence-and-oof-diagnostic-boundary.md) for instructional ownership.

Use the validation and milestone-consolidation policy in [CONTRIBUTING.md](../../CONTRIBUTING.md).
Release acceptance requires the applicable repository, documentation, example, installed-artifact
and minimum/latest dependency checks; report blocked checks. Completed migration records and
historical qualification measurements are available in Git history, not current API requirements.
