# Mathematical contract

This file is the concise normative mathematical contract for implementation. Source code and
tests must be kept consistent with it. See the [public theory overview](../theory.md) for the derivation and
[theory reference](theory.md) for additional interpretation and limiting cases.

## Core notation

Mathematical statements use uppercase $X$ and $Y$ for predictor and response matrices. Python
estimator signatures retain scikit-learn's `X` and `y` convention, including when `y` is a
two-dimensional multivariate response matrix. The programming name does not change the
mathematical object.

Complete matrices are bold. Use `\mathbf` for Latin matrix symbols and `\boldsymbol` for Greek
matrix symbols that must render in bold. Descriptive, role, block, method, and extremum subscripts
are upright with `\mathrm`, for example $d_{\mathrm{p}}$,
$\boldsymbol{\Lambda}_{\mathrm{s}}$, $\mathbf{L}_{\mathrm{sp}}$,
$\mathbf{U}_{\mathrm{X}}$, and $h_{\mathrm{max}}$. Mathematical indices and dimensions remain
italic, for example $D_k$, $D_{kk}$, $P_{:k}$, $s_i$, $r_\Pi$, and $\mathbf{I}_p$.

| Quantity | Shape | Meaning |
|---|---:|---|
| $\mathbf{X}_{\mathrm{cs}}$ | $(n,p)$ | centered, optionally scaled predictors |
| $\mathbf{Y}_{\mathrm{cs}}$ | $(n,q)$ | centered, optionally scaled responses |
| $\boldsymbol{\Pi}$ | $(p,r_\Pi)$ | retained predictor basis from the leading right singular vectors of $\mathbf{X}_{\mathrm{cs}}$ |
| $\mathbf{Z}$ | $(n,r_\Pi)$ | retained predictor scores, $\mathbf{Z}=\mathbf{X}_{\mathrm{cs}}\boldsymbol{\Pi}$ |
| $\mathbf{C}$ | $(q,h)$ | orthonormal response basis selected by the configured response-subspace policy |
| $\mathbf{W}$ | $(r_\Pi,h)$ | least-squares map from $\mathbf{Z}$ to $\mathbf{Y}_{\mathrm{cs}}\mathbf{C}$ |
| $\mathbf{M}$ | $(r_\Pi,h)$ | left singular vectors of $\mathbf{W}$ |
| $\mathbf{D}$ | $(h,h)$ | nonnegative diagonal dilation matrix |
| $\mathbf{N}$ | $(h,h)$ | right singular vectors of $\mathbf{W}$ |
| $\mathbf{P}$ | $(p,h)$ | orthonormal predictor directions, $\mathbf{P}=\boldsymbol{\Pi}\mathbf{M}$ |
| $\mathbf{Q}$ | $(q,h)$ | orthonormal response directions, $\mathbf{Q}=\mathbf{C}\mathbf{N}$ |

Admissibility requires

\begin{equation}
1\le h\le\min(r_\Pi,q),
\qquad
r_\Pi\le\min(n-1,p).
\end{equation}

## Terminology and orientation

$\boldsymbol{\Pi}$ is the retained predictor basis and
$\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}$ is the retained-subspace projector. The columns of
$\mathbf{P}$ and $\mathbf{Q}$ are orthonormal predictor and response directions. The projectors
onto their final spans are $\mathbf{P}\mathbf{P}^{\mathsf T}$ and
$\mathbf{Q}\mathbf{Q}^{\mathsf T}$; neither $\mathbf{P}$ nor $\mathbf{Q}$ is itself a
projection matrix.

For each $k$, $D_k=D_{kk}$ is the dilation of paired latent mode
$(P_{:k},D_k,Q_{:k})$. The matrices $\mathbf{X}_{\mathrm{cs}}\mathbf{P}$ and
$\mathbf{Y}_{\mathrm{cs}}\mathbf{Q}$ contain predictor and response scores. Public
`n_components` counts the $h$ paired latent modes, while fitted `predictor_rank_` denotes the realized retained
predictor-subspace dimension $r_\Pi$.

The package's weighted response directions have response-by-mode orientation
$\mathbf{Q}\mathbf{D}$, and

\begin{equation}
\mathbf{D}\mathbf{Q}^{\mathsf T}
=
(\mathbf{Q}\mathbf{D})^{\mathsf T}.
\end{equation}

The public decomposition fields are `predictor_directions` and `response_directions`. The standard
PLS-style fitted attributes remain `x_rotations_` and `y_rotations_`. Predictor and response
directions are not the estimator's separate least-squares reconstruction loadings.

The private core additionally requires $r_\Pi$ not to exceed the numerical rank of the supplied
predictor matrix. For thin-SVD singular values $s_i$, numerical rank is determined by
$s_i>\tau_{\mathrm{X}}$, where

\begin{equation}
\tau_{\mathrm{X}}=\max(n,p)\,\epsilon_{64}\,s_1.
\end{equation}

## Fixed-parameter construction

For the thin SVD

\begin{equation}
\mathbf{X}_{\mathrm{cs}}
=\mathbf{U}_{\mathrm{X}}\mathbf{S}_{\mathrm{X}}\mathbf{V}_{\mathrm{X}}^{\mathsf T},
\end{equation}

retain the first $r_\Pi$ right singular vectors in $\boldsymbol{\Pi}$. The retained-subspace projector
and predictor decomposition are

\begin{equation}
\boldsymbol{\Pi}^{\mathsf T}\boldsymbol{\Pi}=\mathbf{I}_{r_\Pi},
\end{equation}

\begin{equation}
\mathbf{X}_{\mathrm{cs}}
=
\mathbf{X}_{\mathrm{cs}}\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}
+
\mathbf{X}_{\mathrm{cs}}
(\mathbf{I}_p-\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}).
\end{equation}

Set

\begin{equation}
\mathbf{Z}=\mathbf{X}_{\mathrm{cs}}\boldsymbol{\Pi}.
\end{equation}

The configured `response_subspace` policy selects an orthonormal response basis satisfying

\begin{equation}
\mathbf{C}^{\mathsf T}\mathbf{C}=\mathbf{I}_h.
\end{equation}

For the default peer-reviewed policy, `"cross_covariance"`, the response basis solves

\begin{equation}
\max_{\mathbf{C}^{\mathsf T}\mathbf{C}=\mathbf{I}_h}
\left\|
\mathbf{Z}^{\mathsf T}\mathbf{Y}_{\mathrm{cs}}\mathbf{C}
\right\|_{\mathrm{F}}^2.
\end{equation}

One optimum is formed by the leading $h$ right singular vectors of
$\mathbf{Z}^{\mathsf T}\mathbf{Y}_{\mathrm{cs}}$.

For the software-only `"least_squares"` policy, which is not part of the peer-reviewed companion
publication, choose $\mathbf{C}$ and $\mathbf{W}$ jointly by

\begin{equation}
(\mathbf{C}_{\mathrm{LS}},\mathbf{W}_{\mathrm{LS}})
=
\arg\min_{\substack{\mathbf{C}^{\mathsf T}\mathbf{C}=\mathbf{I}_h\\
\mathbf{W}\in\mathbb{R}^{r_\Pi\times h}}}
\left\|
\mathbf{Y}_{\mathrm{cs}}-\mathbf{Z}\mathbf{W}\mathbf{C}^{\mathsf T}
\right\|_{\mathrm{F}}^2.
\end{equation}

With $\mathbf{P}_{\mathbf{Z}}=\mathbf{Z}\mathbf{Z}^{+}$, eliminating $\mathbf{W}$ gives

\begin{equation}
\mathbf{C}_{\mathrm{LS}}
=
\arg\max_{\mathbf{C}^{\mathsf T}\mathbf{C}=\mathbf{I}_h}
\operatorname{tr}\left[
\mathbf{C}^{\mathsf T}\mathbf{Y}_{\mathrm{cs}}^{\mathsf T}
\mathbf{P}_{\mathbf{Z}}\mathbf{Y}_{\mathrm{cs}}\mathbf{C}
\right].
\end{equation}

This is the rank-$h$ reduced-rank-regression response subspace for regression of
$\mathbf{Y}_{\mathrm{cs}}$ on the retained predictor coordinates $\mathbf{Z}$. For fixed
$(h,r_\Pi)$, its training residual cannot exceed that of the cross-covariance policy, apart from
numerical tolerance. The two policies have the same fitted regression map when $q=1$ and when the
complete response space is retained with $h=q\le r_\Pi$.

Solve

\begin{equation}
\mathbf{Z}\mathbf{W}
\approx
\mathbf{Y}_{\mathrm{cs}}\mathbf{C}
\end{equation}

by minimum-norm least squares, then factor

\begin{equation}
\mathbf{W}=\mathbf{M}\mathbf{D}\mathbf{N}^{\mathsf T},
\qquad
\mathbf{D}=\operatorname{diag}(D_1,\ldots,D_h),
\qquad
D_1\ge\cdots\ge D_h\ge0.
\end{equation}

Define

\begin{equation}
\mathbf{P}=\boldsymbol{\Pi}\mathbf{M},
\qquad
\mathbf{Q}=\mathbf{C}\mathbf{N}.
\end{equation}

The resulting invariants are

\begin{equation}
\mathbf{P}^{\mathsf T}\mathbf{P}=\mathbf{I}_h,
\qquad
\mathbf{Q}^{\mathsf T}\mathbf{Q}=\mathbf{I}_h,
\end{equation}

and the diagonal latent relation is

\begin{equation}
\mathbf{Y}_{\mathrm{cs}}\mathbf{Q}
=
\mathbf{X}_{\mathrm{cs}}\mathbf{P}\mathbf{D}
+
\mathbf{E}_\Pi.
\end{equation}

The centered/scaled regression map is

\begin{equation}
\mathbf{B}_{\mathrm{cs}}
=
\mathbf{P}\mathbf{D}\mathbf{Q}^{\mathsf T}
=
\boldsymbol{\Pi}\mathbf{W}\mathbf{C}^{\mathsf T}.
\end{equation}

Fitted values must agree under both factorizations:

\begin{equation}
\mathbf{X}_{\mathrm{cs}}\mathbf{B}_{\mathrm{cs}}
=
\mathbf{Z}\mathbf{W}\mathbf{C}^{\mathsf T}.
\end{equation}

After $\boldsymbol{\Pi}$ is fixed, the generic rank-$h$ map has nominal parameter dimension

\begin{equation}
(r_\Pi+q-h)h.
\end{equation}

This count is based on $\mathbf{M}$, $\mathbf{D}$, and $\mathbf{Q}$; the entries of
$\mathbf{P}=\boldsymbol{\Pi}\mathbf{M}$ are not independently free. The actual map rank is at most $h$; equality requires positive retained
dilations. This dimension is not a statistical effective degrees-of-freedom estimate.

Repeated or nearly repeated singular values identify invariant subspaces, not intrinsically
numbered basis vectors. Tests must compare projection matrices, principal angles, singular values,
regression maps, or predictions rather than raw basis columns.

## Path-selection boundary

For path selection, let $r_{\mathrm{num,min}}$ be the minimum predictor rank verified after
pipeline preprocessing and terminal-estimator centering/scaling over the training folds and refit
partition. The hard/default integer path
ceiling is

\begin{equation}
r_{\Pi,\mathrm{hard}}
=
\min\left[
 p_{\mathrm{min}},
 n_{\mathrm{train,min}}-1,
 r_{\mathrm{num,min}}
\right].
\end{equation}

With `max_rank=None`, `RankSearch()` uses this complete hard-feasible domain by default. For an
explicit integer $r_{\mathrm{user}}$, the effective search ceiling is

\begin{equation}
r_{\Pi,\mathrm{max}}
=
\min\left[r_{\Pi,\mathrm{hard}},r_{\mathrm{user}}\right].
\end{equation}

Otherwise $r_{\Pi,\mathrm{max}}=r_{\Pi,\mathrm{hard}}$.

The default `EPVRank` policy resolves predictor rank independently in each fitting partition,
using the sample count and verified numerical rank of that partition, with an optional user cap.
See the [rank formula](../path_selection.md#epv-policy). For data-dependent local policies,
$r_\Pi^{(j)}(h)=\max(h,r_{\Pi,0}^{(j)})$, where $r_{\Pi,0}^{(j)}$ is the valid local
policy result. The component ceiling is $\min(q,r_{\Pi,\mathrm{hard}})$; the local
heuristic cap constrains only the baseline.
`RankSearch` instead evaluates integer-rank candidates over the admissible triangular surface, and
`FixedRank` prescribes a single integer rank. EPV does not cap integer-rank optimization.
