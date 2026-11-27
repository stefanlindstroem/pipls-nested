# Decision 0165: selection evidence and OOF diagnostic boundary

## Status

Accepted and implemented. This decision owns the methodological and documentation boundary.
The executable selection and reporting contracts are defined by
[0166](0166-compositional-selection-and-nested-validation.md) and
[0167](0167-native-validation-and-report-construction.md).

## Decision

### Complete selection before assessment

The component path is the primary component-count selection evidence. Inspect the conditional
predictor-rank profile when a `RankSearch` decision needs review. Complete manual review and
revision before predictive assessment, accepting one immutable `Selection`. Automatic selection
and refitting are also supported.

The documented workflow does not use response-wise OOF diagnostics, residual patterns or
observation-level OOF behavior as an additional ordinary selection rule. If such results prompt
retuning of structural dimensions or changes to preprocessing, candidate domains or validation
strategy, they become further selection evidence. Independent predictive claims must account for
that adaptivity using a suitable outer design or untouched external data. Poor diagnostic results
may justify reconsidering the modeling assumptions rather than casually retuning the same path.

Same-data ordinary CV of the selected fixed-complexity regression remains selection-conditioned.
Nested CV evaluates the procedure actually repeated in the outer training partitions. When a
component count is chosen manually from the complete data, nested rank selection at that count
does not independently assess the component-count choice. Keep final-model interpretation distinct
from assessment; neither OOF extraction nor plotting fits a new model.

### Instructional workflows

The synthetic tutorial teaches inspection, optional revision, manual selection and external-test
prediction. Pulp teaches exhaustive rank search, manual component choice, optional rank-profile
review, nested rank assessment conditional on that choice and final-model interpretation.
Sugarcane and Tobacco illustrate the inexpensive fixed-complexity CV alternative. Keep the
scientific configurations in the maintained executable examples; no new customization-oriented
example is required. The review-and-revise loop precedes predictive assessment.

### Documentation ownership

Decision 0164 remains canonical for the lean, flat, lookup-oriented Reference, early generated API
documentation, tutorial ownership of worked workflows, synthetic-generator explanation and figure,
and strict served-documentation boundary. This decision separates selection and diagnostic reference responsibilities.

The flat Reference navigation is maintained in `mkdocs.yml`.

**Path and selection** owns rank-policy, search-domain, component-path, scoring, split and
selection evidence and tolerance semantics. **OOF diagnostics** owns native validation composition,
`OOFReport`, split reuse, ordering, coverage, repeated prediction averaging, metrics and the
interpretation boundary. The pages cross-link instead of duplicating contracts. The API reference
owns the user-defined local spectral policy interface.

Strict `make docs` and `make docs-dist` builds own served-page, link, anchor, generated-API and
asset integration. Ordinary pytest protects executable behavior rather than freezing navigation
or literal tutorial wording.
