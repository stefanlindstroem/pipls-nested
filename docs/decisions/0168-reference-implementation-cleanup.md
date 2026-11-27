# Decision 0168: reference implementation cleanup

## Status

N21–N26 implementation complete; final maintainer acceptance and release qualification pending.
N26 integrates the previously delivered N20 and N23 changes absent from the final N25 snapshot.
See [0167](0167-native-validation-and-report-construction.md) for native-validation qualification.

## Scope and preservation contract

Prefer familiar public scikit-learn interfaces, explicit scientific operations, and fewer
implementation branches. Retain the mathematical construction, both response-subspace policies,
fixed/EPV/CV rank rules, exhaustive/adaptive search, manual and tolerance-based component
selection, native nested and ordinary validation, repeated/partial evidence, grouped and temporal
splits, pipelines, independent scaling, inspection, numerical safeguards and immutable evidence.
Randomized predictor SVD was the only identified capability eligible for removal after measurement;
it has subsequently been removed under revised [Decision 0008](0008-predictor-svd-policy.md).
No new dependencies or compatibility aliases are planned.

## N24 instructional simplification (implemented)

The three tutorial renderers execute their corresponding numbered scripts with SVG output,
then build provenance manifests from the same completed analysis. The Pulp renderer reuses the
exhaustive domain and nested evidence for the additional tolerance and residual illustrations;
only the distinct EPV illustration requires its own search. The numbered showcase presents the
modeling workflow first and produces nine representative charts. Extended calibration charts
remain in the tutorial. Sugarcane and Tobacco place their existing modeling entry points before
local plotting helpers; the Home comparison retains its separate comparison purpose. No public
API, selection policy, validation protocol, or installed plotting layer changes. Earlier
milestone acceptance remains a separate requirement.

## N25 computational reuse (implemented)

Reuse only verified exact predictor bases from feasibility preflight for the unmodified direct
`PiPLSRegression` class. A candidate receives the appropriate prefix of the same training
partition's basis and the full-spectrum numerical rank and tolerance. Predictor and response
preprocessing, response-basis construction, regression, coupling and scoring remain individual
candidate operations. Both adaptive and exhaustive batches use the same local basis evidence;
candidate coverage, ordering, scores and selection contracts are unchanged. The final full-data
refit remains independent. Retain only useful basis columns in read-only storage, with a private
64 MiB aggregate retained-basis budget per search in the parent process; folds that exceed the
remaining budget fit normally. This is not a whole-process or worker-memory cap. No learned
cache is stored on the estimator or shared across splits or fit calls.

At N25, retain Decision [0008](0008-predictor-svd-policy.md), including `svd_solver`, `random_state`,
automatic solver thresholds and solver/rank diagnostics. Explicit randomized SVD and mixed
exact/randomized auto domains take the ordinary candidate path; so do pipelines and regression
subclasses. This preserves stochastic preprocessing and approximation semantics. In an
instrumented three-fold, two-candidate pipeline, native `Pipeline(memory=...)` reduced
transformer fits from 10 to 7; preflight still fits each partition. No custom preprocessing
cache is justified or introduced.

### N25 measurements

Compare the supplied pre-N25 tree with the implementation using NumPy/scikit-learn, one CV job
and one BLAS/OpenMP thread. Count calls to predictor decomposition, including feasibility and
final refit, not response-side SVDs. Times for Pulp exhaustive and Sugarcane are medians of three
runs per implementation; repeated nested Pulp and Tobacco are single matched runs. Peak RSS
is a whole-process high-water mark (MiB), not a measurement of cache or worker memory alone.
Tobacco baseline execution overlapped a short focused test run, so its timing is descriptive.

| Workload | Full predictor decompositions before / after | Wall time before / after (s) | Peak RSS before / after (MiB) |
|---|---:|---:|---:|
| Pulp exhaustive, 5-fold × 10, manual refit | 4252 / 52 | 3.49 / 3.29 | 155.3 / 153.7 |
| Pulp nested, 5-fold × 10 inner and outer, h=3 | 32600 / 2600 | 24.58 / 22.33 | 159.2 / 159.4 |
| Sugarcane EPV(5), 5-fold | 27 / 7 | 0.139 / 0.072 | 160.3 / 161.3 |
| Tobacco adaptive, 5-fold, two 20% tolerances | 1632 / 7 | 86.86 / 17.64 | 223.8 / 223.8 |

Pulp uses seeds 0/1 for inner/outer repeated splitters; the spectral examples use shuffled
five-fold splits with seed 0. The measured search candidate losses and final predictions agree
exactly on all three maintained datasets. Nested Pulp's compared outer fold MSE/rank/component
records and averaged predictions agree exactly (mean nested fold MSE 0.3021891832).
The full Pulp and Tobacco selections remain (h, rank) = (3, 9) and (9, 35); Sugarcane selects
h=4 with the EPV policy. Timing is descriptive, not a guaranteed performance ratio.

A dense synthetic 900-by-1200 predictor matrix (standard normal, seed 20261125), three responses
and fixed rank 10 demonstrates why randomized SVD remains useful: median direct-fit wall time
including prediction was 0.373 s for full and 0.056 s for randomized SVD in the baseline
(three runs each). Their predictions need not coincide because the retained bases are different.
The optimized exact search does not eliminate this advantage for isolated large low-rank fits.

The focused reuse tests compare independent fits and disabled-reuse references for both
response-subspace policies, all rank rules, rank deficiency, repeated spectra, EPV clipping,
custom scoring, pandas, copy=False, native pipeline caching, solver fallbacks, memory-budget
fallback, parallelism and independent search fits. No public API or dependency changes.
Full release acceptance and minimum/latest dependency qualification remain outstanding;
see the N26 integration and qualification record below.

## N21–N26 sequence

- N21: preserve original indexable X and y at splitter invocation; validated arrays remain the
  numerical boundary. Use the public negative standardized MSE callable as default scoring,
  retaining the existing fast path without duplicate prediction. Remove the package-only scorer
  string, retain sklearn scorer names and None. Qualify general search estimator behavior with
  scoring="r2" and separately verify the default score, whose sign is deliberately different.
- N22: consolidate `select(*, n_components=None, component_selection=None)` and
  `fit_selected(X, y, *, selection=None)`. Preserve automatic selection and explicit provenance;
  no additional CV during post-search selection, no silent evaluation of missing adaptive
  candidates, no overlapping string/tolerance interface. Migrate maintained callers and tests.
- N23: consolidate genuinely equivalent partition checks, estimator resolution, numerical
  primitives and immutable array handling. Preserve distinct scientific policies for constant
  columns and overflow, and avoid generic superclass/framework abstractions.
- N24: one principal purpose per example; keep Pulp exhaustive/manual/nested, Sugarcane EPV and
  Tobacco adaptive/non-nested. Put modeling first, reduce redundant figures, reuse representative
  example figures in tutorial rendering where possible. Preserve visible Matplotlib and
  [0083](0083-data-first-rendering-policy.md), provenance labels and MSE axis policy.
- N25: benchmark exact and randomized SVD on maintained and large synthetic workloads, including
  preprocessing counts, SVD counts, controlled repeated wall times and peak memory. Prefer
  exact-only if justified; explicitly supersede [0008](0008-predictor-svd-policy.md) if removed.
  Reuse exact predictor decompositions only within a fitting partition, preserve candidate-specific
  response construction and coupling. Investigate native pipeline caching before custom caching;
  retain generic fitting when equivalence cannot be justified. No persistent or cross-fold learned
  state; preserve adaptive candidate semantics and full-data refit feasibility. Compare predictions,
  subspaces, regression maps, selections and degeneracies against independent fits. Accept reuse
  only with measured benefit and justified numerical tolerances.
- N26: final audit of public API, source/test/example size, duplication and scientific preservation.
  Run full checks, examples, documentation, builds and installed/source distribution checks and
  minimum/latest supported dependencies. Record limitations rather than claiming blocked checks.

Consolidate N21–N23, retain N24 as its own milestone, and consolidate N25–N26 after acceptance,
following the clean snapshot and milestone policy in [CONTRIBUTING.md](../../CONTRIBUTING.md).

N22 uses explicit rule objects for post-search selection, with no fitting. Explicit candidate
subsets are validated against the evaluated path and retained as immutable component-candidate
provenance; an omitted refit selection uses the stored automatic selection.

## N23 internal consolidation

Observation-index validation and immutable storage now share the existing private result
validation module. Search and report extraction share partition/group separation checks;
report-specific containment and repetition requirements remain local. Terminal pipeline
resolution is shared by search, candidate evaluation and report extraction without broadening
the supported search template types. The scoring protocol remains structural.

Range-normalized column means share one calculation; regression/scoring still use ordinary
means with overflow fallback and inspection still always uses normalized means. Sample-scale
calculations deliberately remain separate: scoring uses sample standard deviation and unit
constant-column scales, while inspection uses deviations about the supplied centers and its
own finite-value policy. No cache, new public interface, or solver-policy change is introduced.


## N26 integration and final audit

The supplied clean N25 snapshot records commit `5d660a994314b564b8f9c154b8e8861e2e823476`.
It includes the N25 shape-typing correction but does not include the N20 fold-extraction
relocation or the N23 shared internal primitives. Integrate those previously delivered changes
here, preserving the N25 predictor-decomposition reuse path and the existing public interface.
The original combined catch-up patch overlaps the current candidate engine and this decision;
its remaining changes apply directly. Resolve those overlaps without reverting N25. Restore all
16 previously delivered N20/N23 qualification cases. No additional scientific capabilities,
solver policy, dependencies, or compatibility aliases are introduced by N26.

### Size audit

Use physical Python line counts (including comments, docstrings and blanks) in the same scopes
as the N21 planning review. The review baseline counts are historical; the final counts below
are measured from the integrated N26 tree. The comparison includes the entire cleanup sequence,
not just this patch.

| Scope | Review baseline | Integrated N26 | Change |
|---|---:|---:|---:|
| Production package (19 modules) | 6396 | 6385 | -11 |
| Python tests | 9666 | 10146 | +480 |
| Six numbered examples | 2136 | 1941 | -195 |
| Four tutorial renderers | 1632 | 1051 | -581 |
| Total | 19830 | 19523 | -307 |

The primary reductions are in the instructional layer and redundant execution/selection
interfaces. Additional scientific and numerical qualification accounts for increased test code.
N26 retained the specialized inner search engine and both SVD solver policies. The latter
choice is superseded by revised Decision 0008. The outer execution
API and the obsolete string-based selection and refitting resolution machinery are absent.
Native validation remains the execution owner; report construction is evidence processing.
The default standardized MSE scorer is a public callable, and the general search estimator
checks use R² without changing the scientific scoring default.

### Acceptance boundary

The final implementation is a release candidate, not a completed release qualification.
On the supplied N25 tree the maintainer reported 680 tests, Ruff and mypy passing. That
result does not qualify the additional N20/N23 integration. The integrated tree passed all
696 tests locally (Python 3.13.5, NumPy 2.3.5, scikit-learn 1.8.0, joblib 1.5.3), including
independent fits, leakage and estimator composition, native evidence extraction, numerical
boundary cases, and N25 reuse and fallback tests. The decision registry and Python 3.10
syntax/100-character line checks passed. Runtime compatibility with the minimum dependency
stack and the explicit latest-compatible CI job are not established by this local run.
See the qualification record below for remaining release gates. Do not tag or consolidate
unrelated history until the maintainer has reviewed the integration and run those gates.

| Qualification target | N26 local outcome |
|---|---|
| `make check` | Registry and all 696 tests passed; Ruff unavailable; mypy separately unavailable |
| `make examples` | All six maintained examples passed |
| `make docs` | All four figure generators passed; strict MkDocs build blocked by missing MkDocs |
| `make build` | Blocked by missing build module |
| `make dist-check` | Blocked by missing build module |
| `make docs-dist` | Blocked by missing build module |
| Minimum and latest dependency environments | Not run; existing CI jobs retained |

The actual maintained examples retain the Pulp manual selection (h=3, rank=9), nested
CV-MSE 0.302 (SD 0.170), Sugarcane EPV selection (h=4, refit rank=12), ordinary CV-MSE
0.083, and Tobacco adaptive selection (h=9, rank=35), ordinary CV-MSE 0.116, to the
reported precision. These are checks of the integrated workflow, not new controlled timing
benchmarks. N25's measured computational benefits remain historical evidence; its solver
retention decision is superseded by revised Decision 0008. Committed static diagrams are unchanged and need not be regenerated.
