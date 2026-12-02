# Numerical contracts

## Linear algebra and rank

- Use thin SVDs and avoid forming a predictor covariance matrix when `p >> n`.
- Use `numpy.linalg.eigh` only for explicitly symmetrized matrices.
- Do not form explicit inverses. Use solves, least squares, SVDs, or documented pseudoinverses.
- The fixed core classifies predictor singular values with
  `tau_X = max(n, p) * eps64 * s_1`; requested predictor rank above the verified numerical rank
  raises `ValueError`.
- Repeated or nearly repeated singular values identify subspaces, not stable signed basis columns.
  Compare projectors, principal angles, singular values, regression maps, or predictions.
- Explicit invalid dimensions are errors and are never silently clamped. Search-owned local policies
  resolve their rank within the verified training-local feasibility bounds in Decision 0166;
  the search never reduces a prescribed component count.

## Private response-subspace factorization

The fixed numerical core now supports two exact response-subspace constructions under Decision
0155. The public estimator exposes both through `response_subspace`, defaulting to
`"cross_covariance"`.

For `response_subspace="cross_covariance"`, the core forms `Z.T @ Y` and obtains the response basis
from its exact thin NumPy SVD. This is the peer-reviewed companion-publication construction and the
pre-Decision-0155 numerical compatibility reference.

For `response_subspace="least_squares"`, the core obtains an orthonormal basis of `col(Z)` by exact
reduced NumPy QR, projects the responses as `Q_Z.T @ Y`, and obtains the response basis from an exact
thin NumPy SVD of that projected response matrix. The implementation does not form
`Z.T @ Z`, does not invert or pseudoinvert a Gram matrix, and introduces no independent numerical-rank
tolerance. This least-squares/RRR-inspired construction is a software extension and is not part of
the peer-reviewed companion publication.

The full thin predictor SVD supplies the complete numerical rank. Predictor-rank verification
remains the single rank-feasibility contract for `Z`; the response-subspace helpers do not add a
second rank threshold.

Under Decision 0168, exact predictor decomposition from feasibility preflight may be reused by
exact regression candidates on the same prepared training partition. The full singular spectrum,
verified numerical rank and tolerance are preserved; the basis is sliced at the candidate's
realized rank. The response basis, regression map and final coupling remain candidate-specific.
Data-dependent local policies using standard pipelines retain the fitted preprocessing and its training output;
regression subclasses retain public fitting. See Decision 0168 for the preparation boundary.
Basis retention, including the eligible refit partition, is bounded, temporary and never shared
across partitions or independent fits.

## Estimator preprocessing and finite behavior

Every regression fit learns predictor and response means from its own training observations. Both blocks
are always centered. `scale_x` and `scale_y` independently control scaling for each block.
In regression preprocessing, `X_cs` and `y_cs` denote the centered, optionally scaled blocks.
Enabled scaling uses safe sample standard deviations with `ddof=1`; disabled scaling stores a unit
scale vector for that block. Search candidates learn these quantities independently inside each
training fold, and `fit_selected()` learns them again from the supplied full training data.

Public fits are transactional. A failed fit, including automatic refitting, removes old and
partial fitted state. A failed manual `fit_selected()` leaves the fitted search unchanged
because manual fitting operates on a fresh clone.

Finite float64 inputs must either produce finite public fitted/output arrays or raise a clear
exception. Range-safe fallbacks are allowed only where ordinary finite calculations overflow or a
nonconstant column underflows to zero scale. Public fixed fitting rejects magnitudes that would
make the core predictor-response product unrepresentable.

Exactly constant columns are centered using their common stored float64 value, yielding exact
zeros before scaling or numerical-rank verification. Regression and training-response scoring
use unit scales for these columns. No tolerance-based constant classification is introduced.

`copy=False` may reuse independent writable float64 arrays, but dtype conversion, read-only
inputs and overlapping predictor and response storage must be copied when needed for correctness.

## Search feasibility and candidate evaluation

The search materializes one split set and verifies predictor feasibility in every transformed
training fold and in the eventual refit partition. With:

- `p_min`: minimum transformed feature count across fitting partitions;
- `n_train_min`: minimum materialized training-fold size;
- `r_num_min`: minimum verified numerical rank across fitting partitions;

the hard predictor-rank ceiling is

```text
min(p_min, n_train_min - 1, r_num_min)
```

An explicit positive integer `RankSearch.max_rank` adds a user restriction by taking the minimum with
that hard ceiling. `max_rank=None` adds no statistical or heuristic cap.

The default search policy `RankSearch()` exhaustively evaluates every admissible pair in the
complete feasible integer domain; adaptive coverage may evaluate a deterministic subset. `FixedRank` prescribes
one integer rank. Only `RankSearch` carries predictor-rank optimization evidence, including for a
singleton candidate list.

The explicit opt-in policy `EPVRank()` resolves rank per training partition, with
`samples_per_rank=10.0`. Values below 5 remain legal (above 1) and emit
`PredictorRankSupportWarning`. The per-fit formula is defined in
[Path and selection](../path_selection.md#epv-policy). Preflight resolves the local policy
from the prepared spectrum; candidate fitting uses the larger of the valid returned rank and
$h$. The common hard rank bound limits the component domain. The adjustment itself is silent,
including above the EPV heuristic cap; existing parameter warnings remain unchanged. The candidate cache uses `(h, None)`
for data-dependent local policies within that search; integer candidates use `(h, r)`. The evaluator records actual fitted
ranks for both. `with_fixed_rank()` resolves a policy before CV and returns an unfitted clone
with `FixedRank`, as specified in [Decision 0166](../decisions/0166-compositional-selection-and-nested-validation.md).
Fixed EPV uses prepared dimensions without a predictor SVD. See the [public evidence contract](../path_selection.md#local-policy-evidence).

Candidate configurations satisfy `1 <= n_components <= min(n_targets, predictor_rank_)` in each
fit. Fold-local preprocessing, scoring, and warning suppression must not leak validation data.
The component-count domain is resolved after the active predictor-rank policy so
automatic component rules cannot request a component count above a feasible rank.

Decision 0148 preserves private score comparison for exact-reference identification,
`rank_test_score`, and adaptive refinement. Its accepted final retained-rank rule uses separate
public tolerances. For fixed component count $h$ and exact reference score $S_{h,\max}$, evaluated
rank $r$ qualifies when both

\begin{equation}
S_{hr}
\geq
S_{h,\max}
-
\delta_{\mathrm{rel},r}
\left|S_{h,\max}\right|
\end{equation}

and

\begin{equation}
S_{hr}
\geq
S_{h,\max}
-
\delta_{\mathrm{abs},r}.
\end{equation}

The smallest evaluated qualifying rank is retained. Under exhaustive coverage the reference is over
the complete declared admissible rank domain, so this is also the smallest admissible qualifying
rank. Under adaptive coverage, first refine around the exact evaluated score optimum. If the smallest
evaluated qualifying rank and its immediately lower failing evaluated neighbor bracket unevaluated
admissible ranks, refine that tolerance boundary by deterministic midpoint bisection as a second
adaptive phase. Both phases use one shared private exhaustive-switch threshold of five admissible
ranks. If tolerance-boundary evaluation changes the exact evaluated reference rank, complete
exact-reference refinement around the new reference before resolving the tolerance boundary again.
Adaptive candidate coverage may
therefore depend on the public predictor-rank tolerances.

## Response-standardized MSE

For each response, residuals are divided by the sample standard deviation learned from the
candidate's training responses. The scalar loss is the uniform mean over observations and response
columns. Constant response columns use the package's safe training-scale contract.

Path CV-MSE statistics give every materialized validation split equal weight, including repeated CV
and unequal validation-set lengths:

```text
mean_cv_mse = np.mean(split_cv_mse)
std_cv_mse  = np.std(split_cv_mse, ddof=0)
```

A one-split path therefore has `std_cv_mse == 0`. `std_cv_mse` is descriptive population SD across
splits; no standard error is derived or exposed.

## Selection tolerances

Predictor-rank and component-count tolerances are separate stages. Predictor-rank tolerances are
configured on `RankSearch` and act in configured-score units within each component count.
Component-count tolerances are configured by `MinimumCVMSE` and act on the conditioned path
(or an explicitly selected subset of evaluated counts) in CV-MSE units. `fit_selected()` accepts
only a resolved selection, or defaults to the stored `selection_`.

Let `M_min` be the exact minimum stored path mean. For a resolved nonnegative relative tolerance
`delta_rel` and nonnegative absolute tolerance `delta_abs`:

```text
T_rel = (1 + delta_rel) * M_min
T_abs = M_min + delta_abs
T     = min(T_rel, T_abs)
```

The selected row is the smallest stored component count with `mean_cv_mse <= T`. Both caps must
hold, exact boundary equality is eligible, and a zero minimum keeps the relative cap at zero.

`relative_tolerance=None` resolves to `sqrt(np.finfo(np.float64).eps)`. Relative tolerance must be
finite and nonnegative. Absolute tolerance may also be positive infinity, which disables that cap;
NaN, negative values, and negative infinity are invalid. Tolerances apply only to
`MinimumCVMSE`.

The component-count selection retains an unruled exact-minimum path row, resolved tolerances, and
a derived effective threshold. Under Decision 0148, that reference row retains its own independent
predictor-rank evidence. Direct component lookup and `BestScore` have no component-count tolerance
provenance but still carry predictor-rank evidence for optimized policies. All provenance must remain
exactly reproducible for full-data-refit compatibility validation.

## OOF reporting

Native `cross_validate()` clones the estimator per split;
`OOFReport.from_cv_results()` extracts evidence without refitting. Predictive searches repeat
selection within each training partition; regression configurations do not. Passing the selected
model and `cv=search.cv_splits_` explicitly reuses the original splits with fixed component count
and predictor rank. Local rank policies are resolved again only when evaluating the search. See
[OOF diagnostics](../oof_diagnostics.md) for the canonical report and metric contracts.
Covered rows are finite; uncovered rows are NaN with zero count. Foldwise R2 is None for singleton
folds; ordinary inner-search R2 scoring rejects singleton validation splits.

## Immutable public results

Array-valued public result records defensively copy arrays, make them read-only, and restore that
storage contract during pickle reconstruction. Positive counts/ranks, admissible component/rank
pairs, finite scores, nonnegative MSE/SD, aligned shapes, and OOF coverage are producer-owned
invariants enforced by the estimator, search, or inspection computation rather than duplicated by
arbitrary result-dataclass construction.

Inspection helpers must return finite derived arrays or raise `ValueError`. Display-factor sign
changes must preserve `P D Q.T`; balanced biplot scaling must preserve the selected `T P.T`
reconstruction. Observation diagnostics use the supplied training-score reference and squared
row norms of the supplied reconstruction errors; see
[Decision 0042](../decisions/0042-model-inspection-and-post-analysis.md). Maintained response
and predictor residual assessments use fitted-model coordinates.

## Numerical review

Every numerical change must state its comparison tolerance and add at least one boundary-case test.
When behavior should not change, compare before/after arrays or scalar results directly rather than
relying only on the test suite.
