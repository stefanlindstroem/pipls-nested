# Decision 0168: reference implementation cleanup

## Status

Accepted and implemented. This record owns the current numerical-reuse and pipeline preparation
boundary, not completed migration plans or historical performance reports.

## Scope

Retain the scientific model, both response-subspace policies, local and cross-validated rank
policies, exhaustive/adaptive coverage, explicit selection and native validation. Prefer focused
numerical helpers and public scikit-learn interfaces over parallel execution paths or generic
framework abstractions. Predictor decomposition uses full thin SVD under
[0008](0008-predictor-svd-policy.md); randomized/automatic solver policies are not supported.

## Partition-local computational reuse

Feasibility preflight verifies each training partition and the full-input refit partition.
Retain the complete singular spectrum, numerical rank and tolerance. The candidate basis is a
prefix of that partition's verified basis, sliced at its prescribed or locally resolved rank.
Response preprocessing, response-subspace construction, regression, final coupling and scoring
remain candidate-specific. Adaptive and exhaustive batches share partition-local evidence.

For the exact direct `PiPLSRegression` class, retain useful basis columns in read-only storage,
subject to a private 64 MiB aggregate retained-basis budget in the parent process per search.
Reuse the full-input basis for immediate automatic refit when eligible and within the same
budget. Manual refits prepare the supplied training data independently and may reuse only that
preparation. If the basis exceeds the remaining budget, fit without basis reuse. Do not retain
learned caches on the fitted search or share them across partitions or independent fits.

## Pipeline preparation

For data-dependent local policies and standard sklearn `Pipeline` instances, fit preprocessing
through native pipeline machinery, retaining its fitted realization and actual `fit_transform`
training output (which may differ from prediction-time `transform`). Rank determination and
candidate fitting must use that same representation, including supervised and stochastic
transformers. Candidates own their fitted preprocessing independently. Eligible exact terminal
regressions may reuse the verified basis under the same budget. Preserve native prediction,
scoring and pipeline caching behavior. Regression subclasses use public `fit()` and must
preserve the inherited predictor preprocessing contract.

Explicit integer-rank pipeline candidates retain ordinary fitting. Custom `Pipeline` subclasses
retain their public fit path: built-in EPV checks predictor dimensions and verified numerical rank
against preflight, but do not establish equality of spectra. Reject user-defined local spectral
policies for custom pipeline subclasses rather than bypass their fitting methods or assume that
independent preprocessing fits yield equal spectra. Do not add a generic pipeline cache.

Prepared inputs, fitted transformers and spectral vectors occupy temporary memory beyond the
retained-basis budget. Worker memory and candidate workspace are also outside it. The budget is
not a total memory limit; no prepared inputs remain as fitted search state.

## Instructional and internal economy

The three tutorial renderers execute their corresponding numbered scripts with SVG output,
then build provenance manifests from the same completed analysis. The Pulp renderer reuses the
exhaustive domain and nested evidence for the additional tolerance and residual illustrations;
only the distinct EPV illustration requires its own search. The numbered showcase presents the
modeling workflow first and produces nine representative charts. Extended calibration charts
remain in the tutorial. Sugarcane and Tobacco place their existing modeling entry points before
local plotting helpers; the Home comparison retains its separate comparison purpose. These renderers do not introduce a separate installed plotting layer.

Share equivalent observation-index, partition and group validation, terminal estimator resolution,
and immutable array helpers. Preserve distinct scientific policies for constant columns, finite
arithmetic and scales in regression, scoring and inspection; see
[the numerical contracts](../maintainers/numerical_contracts.md). The scoring protocol is
structural. Do not consolidate scientifically different calculations merely to reduce code size.

## Qualification

Compare reused and independent fits, cache-budget fallback, both response-subspace policies,
rank deficiency, repeated spectra, custom scoring, pipeline/subclass behavior, parallelism and
independent search fits. Check preprocessing and SVD counts independently of candidate count for
eligible cases. Compare fitted maps, predictions, scores and selections, not only timings.
Historical solver and search benchmarks, migration records and earlier qualification results
remain available in Git history. They are not evidence of current release qualification.
Use [CONTRIBUTING.md](../../CONTRIBUTING.md) for applicable checks and milestone acceptance.
