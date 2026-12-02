# Decision 0154: full-domain predictor-rank selection and explicit EPV policy

## Status

Accepted and implemented. This decision owns the distinction between hard feasibility, the
EPV heuristic and integer candidate coverage. [0166](0166-compositional-selection-and-nested-validation.md)
owns the current policy configuration, fit-local resolution and refitting interface.

## Context

A statistical sample-support heuristic formerly capped all predictor-rank searches. This excluded
otherwise feasible integer candidates. Separate hard numerical feasibility from an explicit local
rank policy and from the computational coverage strategy.

## Decision

Determine the common hard integer-rank domain from the centered algebraic bounds and verified
numerical ranks in all materialized training partitions and the full-input refit partition,
including transformed feature counts. The formula is defined in
[Mathematics](../maintainers/mathematics.md#path-selection-boundary). `RankSearch(max_rank=None)`
adds no heuristic cap; an explicit positive integer `max_rank` restricts the domain further.
Explicit candidate sequences must satisfy the common feasibility contract. For each component
count $h$, only ranks at least $h$ are admissible.

`RankSearch()` is the default search policy and uses exhaustive coverage of the complete
admissible integer domain.
Adaptive coverage is an explicit approximation to candidate coverage under
[0007](0007-predictor-rank-search-policies.md). The predictor-rank tolerance selects the smallest
qualifying evaluated rank under [0148](0148-predictor-rank-tolerance-selection.md), before component
selection under [0146](0146-cv-mse-tolerance-selection.md). Even a singleton `RankSearch` domain
retains optimization evidence. `FixedRank` instead prescribes an integer without optimization.

Explicitly requested `EPVRank` implements the local sample-size heuristic, independently of
the search-wide integer domain. Its baseline formula, component-count floor, validation and common hard component ceiling are
defined in Decision 0166.
The coefficient defaults to 10; the companion paper used 5 for its smaller datasets and 10
otherwise. No intrinsic-rank estimation claim is made. The low-support warning is defined by
[0009](0009-public-parameter-validation.md). EPV never caps an
integer-rank search and carries no rank-optimization tolerance evidence. Other data-dependent
local policies follow the same evidence boundary. The former maximum-rank sentinel and scalar
policy controls are not supported.

## Consequences

Hard feasibility is mandatory; statistical rank determination is a separate modeling choice.
Integer rank search and local policy resolution use the same fixed-complexity numerical core.
Full-sample EPV rank determination is available through `with_fixed_rank()`, as specified
in [0166](0166-compositional-selection-and-nested-validation.md). The former scalar
policy interfaces remain superseded; historical implementation and qualification records
remain available in Git.
