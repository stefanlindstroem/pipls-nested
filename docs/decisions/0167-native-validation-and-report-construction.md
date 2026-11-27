# Decision 0167: native validation and report construction

## Status

Accepted and implemented. [0166](0166-compositional-selection-and-nested-validation.md) owns
selection and refitting; this decision owns outer execution and evidence extraction.

## Context

Native scikit-learn validation already provides splitting, cloning, fitting, scoring and
parallelism, including returned estimators and indices on the minimum supported stack.
`cross_val_predict` alone cannot represent repeated or partial validation. A separate Pi-PLS
outer executor is unnecessary.

## Decision

### Execution and reporting boundary

Scikit-learn owns outer splitting, cloning, fitting, scoring, metadata routing and parallelism.
PiPLSSearchCV retains inner candidate evaluation, conditioned selection, feasibility checks,
rank policies, search caches and refitting. Do not replace the search with GridSearchCV or
change the inner algorithms. Pi-PLS owns scientific evidence extraction and aggregation.

The public constructor is used after native execution:

```python
from sklearn.model_selection import cross_validate
from pipls.metrics import neg_response_standardized_mse
from pipls.validation import OOFReport

results = cross_validate(
    estimator, X, Y, cv=cv,
    scoring=neg_response_standardized_mse,
    return_estimator=True, return_indices=True, error_score="raise",
)
report = OOFReport.from_cv_results(results, X, Y, cv=cv)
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
estimator. Retain the actual integer ranks, local policy description, inner selection and inner splits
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

Preserve the metric and aggregation contracts in [OOF diagnostics](../oof_diagnostics.md):
training-scale MSE, uniform-average R2, weighted and unweighted fold means, descriptive
population SD, singleton undefined R2, pooled R2 of averaged predictions, coverage counts and
NaN for uncovered rows, and known repetition statistics. Repeated prediction averages are not
individual-fit performance estimates; SD is not an independent-sample confidence interval.
Explicit repetition IDs take precedence. Infer repetition membership only for the exact supported RepeatedKFold type when
supplied as metadata, with a positive repetition count and an exact match to `get_n_splits()`;
validate each claimed repetition as a complete partition. Do not guess membership from arbitrary
split order.
The caller is responsible for supplying repetition metadata from the actual execution.

Nested versus ordinary remains an operation descriptor, not a claim of independent selection.
Pulp repeats rank selection at the manually prescribed component count; a count chosen after
examining the complete data is not independently assessed. Sugarcane and Tobacco reuse the
selected regression configuration and exact stored splits; those diagnostics are selection-
conditioned. Preserve the single-assessment workflow and established graphical terminology.

### Execution economy and qualification

Do not reintroduce the removed outer executor or use private sklearn execution APIs. Retain
inner candidate execution, its warning policy, shared split validation and report aggregation.
Native outer warnings remain visible. Native results retain fitted estimators until discarded;
report construction defaults to compact evidence, and examples release the native result when
no longer needed. Use one parallel level at a time. Do not claim lower peak memory or faster
runtime without measurement.

Preserve independent reference and outer-test perturbation tests, inner containment, supervised
preprocessing isolation, grouped routing, repeated/unequal/temporal splits, partial coverage,
singletons, serialization, parallel agreement and invalid-evidence rejection. No splitter
invocation or model refitting is permitted during extraction. Historical execution comparisons
remain in Git. Release qualification follows [CONTRIBUTING.md](../../CONTRIBUTING.md).
