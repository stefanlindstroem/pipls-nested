# Decision 0167: native validation and report construction

## Status

Accepted target architecture; N20 implementation and local qualification increment complete.
Final maintainer acceptance and remaining qualification are pending. This decision supersedes only the outer execution ownership in
[0166](0166-compositional-selection-and-nested-validation.md); its selection, fit-local rank,
scientific evidence and statistical contracts remain in force.

## Context

PiPLSSearchCV already supports native scikit-learn validation. Before N19, `oof_report` also
implemented outer cloning, splitting, fitting and joblib dispatch in `_cv_engine.py`. This
concealed standard estimator composition in examples and duplicated execution responsibilities.
Scikit-learn's public `cross_validate` supports fitted estimators and exact split indices on the
minimum supported scikit-learn 1.4 stack. `cross_val_predict` alone is insufficient for repeated
or partial validation. No dependency-bound change is required.

## Decision

### Execution and reporting boundary

Scikit-learn owns outer splitting, cloning, fitting, scoring, metadata routing and parallelism.
PiPLSSearchCV retains inner candidate evaluation, conditioned selection, feasibility checks,
rank policies, search caches and refitting. Do not replace the search with GridSearchCV or
change the inner algorithms. Pi-PLS owns scientific evidence extraction and aggregation.

The public constructor implemented in N18 is illustrated below:

```python
from sklearn.model_selection import cross_validate
from pipls.metrics import neg_response_standardized_mse
from pipls.validation import PiPLSOOFReport

results = cross_validate(
    estimator, X, Y, cv=cv,
    scoring=neg_response_standardized_mse,
    return_estimator=True, return_indices=True, error_score="raise",
)
report = PiPLSOOFReport.from_cv_results(results, X, Y, cv=cv)
```

The constructor accepts the native result mapping, original row-aligned X and y, and keyword-only
`cv=None`, `groups=None`, `repetition_ids=None`, `return_estimator=False`. The `cv` argument is
optional repetition metadata only; it never generates or replays splits. The constructor must not
fit, clone, select, call a splitter or dispatch fitting jobs. It predicts held-out rows using the
returned fitted estimators, computes canonical metrics and constructs the existing immutable
fold/report objects. It does not mutate the supplied result mapping or fitted estimators. It may
retain references to mutable estimators only when explicitly requested. No new report class,
validation wrapper, generic plugin, or public execution alias is required.

Use native `test_score` for direct inspection when the canonical scorer was supplied. Recompute
report MSE from held-out predictions and training scales irrespective of the scorer used in
native execution; do not infer the meaning of arbitrary score keys or require a score key.
Repeated prediction is acceptable; repeated fitting is not. Use the canonical scorer explicitly
in examples (including singleton validation cases where default R2 scoring is inappropriate).

### Evidence integrity and scientific scope

Require native `estimator` and `indices` entries with aligned, nonempty sequences of estimators,
training indices and test indices. Reject malformed, missing or inconsistent evidence, failed or
unfitted estimators, unsupported estimator types, nonpredictive searches, and mixtures of nested
and ordinary folds. Validate index type, bounds, uniqueness, nonempty partitions, disjointness,
X/y row alignment, prediction shape and finite numerical evidence. Use existing validation
helpers where appropriate, without calling a splitter. Preserve row indexing semantics for
supported array-like and pandas inputs. Fail clearly rather than silently omit folds.

Supported fitted objects are direct PiPLSRegression, pipelines ending in PiPLSRegression,
and predictive PiPLSSearchCV (whose template may be a regression pipeline). Reject a pipeline
wrapping a search: learned preprocessing must be fitted inside the inner search. Unwrap the
fitted search and regression only to extract evidence; predict through the complete fitted
estimator. Retain the actual integer ranks, EPV configuration, inner selection and inner splits
mapped from training-local indices to original rows. Validate containment and bounds before
mapping. Require the terminal fitted regression to retain a selection record equal to the
search selection; independent refitting clears that record. Preserve the current immutable
defensive arrays and serialization contracts.

If `groups` is supplied, require one label per original row and check group disjointness for
outer and mapped inner splits. Group metadata is routed during native execution, not by the
constructor. Document routing-disabled and routing-enabled patterns for grouped nested CV,
including explicit fit requests and `params` as appropriate on supported versions. Native CV
may already have fitted invalid splits before report construction rejects them; users must
choose valid splitters. The report cannot prove the provenance of externally supplied fitted
objects, indices or row ordering. Require matching original data and native results and document
this trust boundary. Do not claim independently verified absence of leakage from evidence alone.

Preserve all fold metrics, weighted and unweighted means, descriptive population SD, singleton
undefined R2, pooled R2 of averaged predictions, coverage counts and NaN for uncovered rows,
and known repetition statistics as specified in Decision 0166. Explicit repetition IDs take
precedence. Infer repetition membership only for the exact supported RepeatedKFold type when
supplied as metadata, with a positive repetition count and an exact match to `get_n_splits()`;
validate each claimed repetition as a complete partition. Do not guess membership from arbitrary split order.
The caller is responsible for supplying repetition metadata from the actual execution.

Nested versus ordinary remains an operation descriptor, not a claim of independent selection.
Pulp repeats rank selection at the manually prescribed component count; a count chosen after
examining the complete data is not independently assessed. Sugarcane and Tobacco reuse the
selected regression configuration and exact stored splits; those diagnostics are selection-
conditioned. Preserve N16's single-assessment workflow and established graphical terminology.

### Removal and efficiency

N18 adds the constructor and shares evidence extraction with the old executor for the transition.
N19 migrates all maintained callers, tests, served references and examples to native execution;
remove `oof_report`, `_evaluate_validation_folds` and the outer fitting wrapper after migration.
Retain inner candidate execution and its warning policy, shared split validation and report
aggregation. Native outer warning behavior is not suppressed by a new wrapper. Do not remove
joblib if still needed by inner search. Do not use private sklearn execution APIs.

Native results retain all fitted estimators until discarded. Report construction defaults to
compact evidence, not estimator retention; document `del results` when no longer needed.
This does not guarantee lower peak memory or runtime than the old streaming extraction path.
Use one parallel level at a time in examples. Benchmark execution plus reporting, not just
constructor time; no duplicate fits or timing-based pass/fail thresholds.

## Migration and acceptance

| Patch | Scope and acceptance |
|---|---|
| N17 | Record target architecture and migration; no runtime or served API changes. |
| N18 | Constructor and shared extraction; old/new equivalence on identical splits, malformed-evidence checks, no-fit tests and preservation of fold/report contracts. |
| N19 | Migrate callers and documentation to native cross_validate; remove outer executor and obsolete public entry point, without permanent aliases. |
| N20 | Final qualification and cleanup, real-data runtime/memory measurements, minimum/latest dependency checks and release acceptance. |

N18–N20 must preserve the N10 independent reference and leakage-perturbation tests, covering
all three rank strategies, pipelines including supervised preprocessing, grouped routing in
both modes, repeated and unequal folds, temporal/partial coverage, singleton validation,
serialization and serial/parallel agreement. Check that splitters are not invoked by the
constructor and no model is refitted, including with stochastic splitters and explicit indices.
Validate failed native fits and missing or incompatible evidence. Compare native canonical
scores against report MSE and verify per-fold predictions, ranks, selection and scales, not
only aggregate scores. Include supported minimum and latest sklearn execution; do not infer
minimum-version qualification from latest-version tests.

Measure Pulp, Sugarcane and Tobacco under unchanged selection and split protocols with matched
thread counts and seeds. Record fitting/scoring and report-construction wall times, total wall
time, peak memory (distinguish process/native/worker coverage), serialized intermediate and
compact report sizes, and numerical agreement. Use the pre-migration baseline for comparison;
record any unavailable measurements. Preserve the compact-report default. No claim of equal
peak memory or faster runtime without evidence. If measurements show material regression,
review it with the maintainer before acceptance rather than adding a second execution API.

Use the validation and milestone policy in [CONTRIBUTING.md](../../CONTRIBUTING.md).
Final acceptance includes `make check`, `make examples`, `make docs`, `make build`,
`make dist-check` and `make docs-dist`; report any blocked checks. Consolidate N18–N20 after
acceptance, retaining N17 as the specification checkpoint. No changes to the mathematical
core, selection policies, dependency bounds or example scientific protocols are planned.

## N20 qualification increment

Fold extraction now belongs to `validation.py`; the inner candidate engine no longer imports
report objects. No numerical, selection, or public-interface changes are required. Additional
regression tests cover positional pandas indexing with stochastic splitters, partial native
fit failure, and explicit repetition membership. The existing independent numerical and
leakage tests remain in the suite.

A serial comparison used the N18 snapshot (recorded commit
`7dc07a12a7cf4521d3b841fad2020ad0f4b29441`) and the N19 snapshot (recorded commit
`3f7f3c35df20bbbc1cab4edbb30f87fb9b6e7c04`). Python 3.13.5, NumPy 2.3.5,
scikit-learn 1.8.0 and joblib 1.5.3 were used. All BLAS/OpenMP thread limits and both
CV job counts were one. Pulp used exhaustive rank search at three prescribed components,
5-fold/10-repeat inner and outer protocols (seeds 0 and 1). Sugarcane used EPV(5), default
component selection and the same five shuffled search folds (seed 0) for ordinary validation.
Tobacco used the full pre-migration adaptive search (20% rank and component tolerances,
full SVD, seed 0), which selected nine components and rank 35. Both timed Tobacco
validation runs used that selected configuration and the exact five stored splits,
without rerunning the full-data search. Spectral full-data search setup is excluded from
validation wall times. No folds were dropped.

| Dataset | Old total (s) | Native fit/score (s) | Extract (s) | Native total (s) |
|---|---:|---:|---:|---:|
| Pulp | 30.770 | 44.560 | 0.276 | 44.836 |
| Sugarcane | 0.040 | 0.052 | 0.004 | 0.056 |
| Tobacco | 0.299 | 0.266 | 0.007 | 0.273 |

| Dataset | Old peak RSS (KiB) | Native peak RSS (KiB) | Native result (bytes) | Compact report (bytes, both) |
|---|---:|---:|---:|---:|
| Pulp | 159184 | 178624 | 2470976 | 966871 |
| Sugarcane | 163948 | 164148 | 987176 | 7700 |
| Tobacco | 229108 | 229268 | 2285282 | 90484 |

Process high-water RSS includes imports, full-data search setup and native intermediate
serialization where applicable; it is not incremental validation memory or worker-process
memory. Intermediate sizes are measured with default Python pickle. The old combined execution
and extraction phases are not separately timed. These single observations were collected
while other qualification jobs were running; wall-time differences are confounded by contention
and cannot establish a performance regression or improvement. Report MSE agrees exactly
with the previous report on all three datasets (0.3021891831806194, 0.08307629695523626
and 0.11601792323057905), as do
individual held-out predictions, response scales, selected ranks, component counts, selections
and exact outer/inner indices. The native intermediate is larger than the compact report;
retain the compact default and release native results after extraction. Do not introduce
another execution API to optimize this trade-off.

On the final patched tree, all 658 tests passed on scikit-learn 1.8.0. All four documentation
figure generators and examples 01–05 completed. The separate native Tobacco full-data
search and the complete Tobacco example were not completed within the local qualification
budget; the conditional validation comparison above does not replace those checks.
The minimum-dependency runtime was not tested; Ruff, mypy, MkDocs and build are unavailable
in this environment. Full lint/type checking, strict docs build, complete examples and
built-distribution qualification require maintainer verification. N20 delivers the final
planned code and qualification increment, not release acceptance.
