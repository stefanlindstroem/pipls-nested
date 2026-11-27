# Decision 0143: model-selection provenance and OOF reporting

## Status

Accepted and implemented. The current selection and refitting interface is defined by
[0166](0166-compositional-selection-and-nested-validation.md); native OOF evidence extraction
is defined by [0167](0167-native-validation-and-report-construction.md). This record retains
the exact-selection handoff rationale and fitted-model lifecycle contract.

## Context

Path evaluation, final fitting and predictive assessment are distinct operations. Resolving
selection independently at each step can silently fit one configuration and report another.
Retaining the accepted selection and materialized splits makes their relationship explicit.

## Decision

`select()` looks up an immutable `Selection` from evaluated evidence without fitting or
mutating the search. Component-count and conditional-rank tolerances retain their independent
provenance under [0146](0146-cv-mse-tolerance-selection.md) and
[0148](0148-predictor-rank-tolerance-selection.md). The originating search-fit identifier
and exact evidence must agree for a manual selection handoff.

`fit_selected(X, y, *, selection=None)` returns only a fitted regression or pipeline, using
an existing compatible selection or the stored automatic selection. It does not replace the
search's automatic selection or best estimator. The fitted terminal regression retains the
exact selection record (not necessarily the same realized rank for a local policy refitted on
new data). Attach provenance only after fitting succeeds. A subsequent independent fit clears
it, and cloning does not copy fitted provenance. A pipeline's terminal regression, rather than
the outer pipeline, owns the record:

```python
model.selection_                 # direct regression
model.steps[-1][1].selection_    # pipeline
```

Ordinary CV of this regression holds its integer complexity fixed. Reusing `search.cv_splits_`
with the original row-aligned data preserves the exact split protocol, but cannot make a
same-data selection independent. Nested CV of the search repeats the selection procedure.
Use `OOFReport.from_cv_results()` for extraction after native execution; no second selection or
refitting occurs in the report constructor. See [0167](0167-native-validation-and-report-construction.md)
for report contents and nested provenance checks and [0165](0165-selection-evidence-and-oof-diagnostic-boundary.md)
for the selection/diagnosis boundary.
