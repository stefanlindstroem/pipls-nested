# Pi-PLS theory reference

## Purpose and authority

The [published companion paper](../citation.md#companion-paper) defines the cross-covariance
construction. The least-squares response-subspace policy is a software extension under
[Decision 0155](../decisions/0155-response-subspace-selection-policies.md). The public [theory overview](../theory.md)
explains both constructions, their notation, original-unit prediction, nominal model size and
relationships to classical methods. [Mathematics](mathematics.md) owns normative equations and
invariants; [numerical contracts](numerical_contracts.md) owns numerical implementation rules.
This non-served reference retains additional theoretical interpretation and limiting cases.
Surface conflicts among the paper, accepted decisions, documentation and implemented behavior
for maintainer resolution; see the [maintainer index](index.md).

## Residual geometry

In centered, optionally scaled coordinates, let
$\mathbf{E}''=\mathbf{Y}\mathbf{C}-\mathbf{Z}\mathbf{W}$ be the reduced least-squares residual.
Rotating with the orthogonal right singular vectors $\mathbf{N}$ of $\mathbf{W}$ gives

$$
\mathbf{E}_\Pi=\mathbf{E}''\mathbf{N},\qquad
\|\mathbf{E}_\Pi\|_{\mathrm{F}}=\|\mathbf{E}''\|_{\mathrm{F}}.
$$

The residual covariance is transformed by orthogonal similarity, preserving its eigenvalues.
Diagonal latent coupling is a property of the regression map, not a claim that score columns or
residual columns are statistically independent or that their covariance is diagonal.

## Interpretation of the structural dimensions

$r_\Pi$ controls how much predictor-side variation is retained before response information is
used. It is a regularization and subspace-retention parameter.

- If $r_\Pi$ is too small, predictive directions may be irreversibly removed.
- Once all predictive directions are retained, additional predictor directions may have little
  effect because response-subspace selection and the reduced regression can give them negligible
  contribution to the fitted map.
- This creates an important asymmetry: under-specification can destroy signal, whereas moderate
  over-specification may mainly increase computation or variance.

The paper reports an empirical sharp-decrease-then-plateau pattern in CV error as $r_\Pi$
increases. This pattern motivates practical truncation heuristics and adaptive search, but it is not a
proof that every dataset has a unimodal or perfectly flat CV curve.

The nominal parameter dimension $(r_\Pi+q-h)h$ is conditional on the fixed retained basis.
The $ph$ entries of $\mathbf{P}=\boldsymbol{\Pi}\mathbf{M}$ are not independently free.
Neither this dimension nor $h$ measures the statistical degrees of freedom consumed by
predictor-subspace estimation and model selection.

## Limiting cases and identifiability

The two response-subspace policies agree in their fitted map when $q=1$ or $h=q\le r_\Pi$.
The least-squares policy cannot increase training residual norm for the same $(h,r_\Pi)$,
apart from numerical tolerance, but this does not guarantee better held-out predictions.
With no predictor truncation and all estimable response directions retained, the fitted map
agrees with the minimum-norm OLS map in the core coordinates. If predictors are rank deficient,
minimum norm is coordinate-dependent: mapping a scaled fit back to original units need not
produce the original-coordinate minimum-norm coefficient matrix, though fitted responses agree.

Individual singular vectors are not generally identifiable mathematical objects.

- Every singular-vector pair is sign-indeterminate.
- Repeated singular values permit arbitrary orthogonal rotations within the corresponding
  invariant subspace. If a truncation cuts a repeated singular-value block, even the selected
  subspace need not be unique.
- Nearly repeated singular values can make individual columns numerically unstable even when the
  subspace and regression map are stable.
- A zero dilation value makes its associated paired directions irrelevant to prediction and
  generally non-identifiable.

Consequently, scientific and regression tests should compare invariant quantities where they
are uniquely determined, for example:

- projection matrices such as $\mathbf{P}\mathbf{P}^{\mathsf T}$;
- principal angles between subspaces;
- ordered singular or dilation values;
- the regression map $\mathbf{B}_{\mathrm{cs}}$;
- fitted values and predictions;
- reconstruction identities.

Tests should not require raw singular-vector columns to match a fixed sign or basis orientation.
At a nonunique truncation boundary, compare admissibility and objective values rather than
requiring a particular subspace or fitted map.

## Selection and scope boundaries

The fixed-parameter construction does not specify a rank-selection algorithm. A predictor-rank
heuristic is not an estimator of the intrinsic signal rank; reserve the latter for a specified
signal model (for example synthetic truth). See [Path and selection](../path_selection.md) and
[Decision 0166](../decisions/0166-compositional-selection-and-nested-validation.md) for the
search-owned policy and validation contracts. The synthetic-data generating model is defined in
[Datasets and generators](../api/datasets.md#synthetic-generator) and
[Decision 0119](../decisions/0119-manuscript-latent-geometry-generator.md).

Nonlinear kernels, sparsity penalties, missing-data algorithms, probabilistic inference,
uncertainty intervals and causal interpretation are outside this theory contract and require
separate scientific decisions.
