# Π-PLS theory overview

Π-PLS is a multivariate linear regression method that represents the fitted relation through
paired predictor–response modes. Its construction comprises three stages: a rank-controlled
predictor projection, response-subspace selection and diagonalization of the reduced regression
map.

## Scientific source and package scope

The default cross-covariance construction follows Section 3 of the
[companion article](citation.md#companion-paper) by Agrawal, Nilsson and Lindström (2027).
The package also provides a least-squares response-subspace construction as a software extension.
Centering, optional scaling, numerical-rank checks, model selection and predictive assessment
support the use of both constructions in regression workflows.

## Problem setting and structural dimensions {#problem-setting-and-two-rank-controls}

Let $n$ be the number of observations, $p$ the number of predictors and $q$ the number of
responses. Following the [workflow](workflow.md), the measured matrices $\mathbf{X}_\mathrm{u}$
and $\mathbf{Y}_\mathrm{u}$ are column-centered and optionally scaled to obtain
$\mathbf{X}\in\mathbb{R}^{n\times p}$ and $\mathbf{Y}\in\mathbb{R}^{n\times q}$, respectively.
Multivariate linear regression seeks a coefficient matrix $\mathbf{B}\in\mathbb{R}^{p\times q}$
such that

\begin{equation}
\mathbf{Y}=\mathbf{X}\mathbf{B}+\mathbf{E}.
\end{equation}

Here, $\mathbf{E}$ is the residual matrix. Π-PLS has two structural dimensions:

- the predictor rank $r_\Pi$, which controls the dimension of the retained predictor subspace;
- the component count $h$, which controls the number of paired predictor-response modes.

The admissible dimensions satisfy

\begin{equation}
1\leq h\leq\min(r_\Pi,q),
\qquad
r_\Pi\leq\min(n-1,p).
\end{equation}

The estimator further limits $r_\Pi$ to the verified numerical rank of $\mathbf{X}$.

## Canonical terminology {#canonical-terminology}

The package uses the following terms for the fixed Π-PLS construction:

| Object or public name | Canonical meaning |
|---|---|
| $\boldsymbol{\Pi}$ | retained predictor basis |
| $\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}$ | retained-subspace projector |
| $\mathbf{Z}$ | predictor scores in the reduced subspace |
| $\boldsymbol{\Sigma}_{\mathrm{ZY}}$ | predictor–response cross-product matrix |
| $\mathbf{C}$ | reduced response basis |
| $\mathbf{W}$ | latent-space regression coefficient matrix |
| $\mathbf{P}$ | orthonormal predictor directions |
| $\mathbf{Q}$ | orthonormal response directions |
| $\mathbf{D}$ | diagonal dilation matrix |
| $D_k=D_{kk}$ | dilation of paired latent mode $k$ |
| $\mathbf{X}\mathbf{P}$ | predictor scores |
| $\mathbf{Y}\mathbf{Q}$ | response scores |
| $(\mathbf{P}_{:k},D_k,\mathbf{Q}_{:k})$ | paired latent mode $k$ |
| `predictor_rank` | prescribed retained predictor-subspace dimension $r_\Pi$ |
| `predictor_rank_` | realized retained predictor-subspace dimension $r_\Pi$ |
| `rank_selection` | search rule configuring the retained predictor-subspace dimension |
| `n_components` | number of paired latent modes $h$ |

`PiPLSDecomposition` exposes $\mathbf{P}$ and $\mathbf{Q}$ as `predictor_directions` and
`response_directions`; the estimator exposes them as `x_rotations_` and `y_rotations_`.

## 1. Rank-controlled predictor projection {#rank-controlled-predictor-projection}

Take a singular value decomposition

\begin{equation}
\mathbf{X}=\mathbf{U}_{\mathrm{X}}\mathbf{S}_{\mathrm{X}}\mathbf{V}_{\mathrm{X}}^{\mathsf T}
\end{equation}

and retain the leading $r_\Pi$ right singular vectors:

\begin{equation}
\boldsymbol{\Pi}=\mathbf{V}_{\mathrm{X}}(:,1:r_\Pi)\in\mathbb{R}^{p\times r_\Pi},
\qquad
\boldsymbol{\Pi}^{\mathsf T}\boldsymbol{\Pi}=\mathbf{I}_{r_\Pi}.
\end{equation}

The matrix $\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}$ is the orthogonal projector onto the retained
predictor subspace, so

\begin{equation}
\mathbf{X}=\mathbf{X}\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}+\mathbf{X}(\mathbf{I}_p-\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}).
\end{equation}

The first term, $\mathbf{X}\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T}$, is the rank-$r_\Pi$ predictor
approximation. The second term is orthogonal to the retained subspace and contributes a
truncation residual. Substituting this decomposition into the regression relation gives

\begin{equation}
\mathbf{Y}=\mathbf{Z}\boldsymbol{\Pi}^{\mathsf T}\mathbf{B}+\mathbf{E}',
\qquad
\mathbf{E}'=\mathbf{E}+\mathbf{X}(\mathbf{I}_p-\boldsymbol{\Pi}\boldsymbol{\Pi}^{\mathsf T})\mathbf{B},
\end{equation}

where $\mathbf{Z}=\mathbf{X}\boldsymbol{\Pi}\in\mathbb{R}^{n\times r_\Pi}$ contains the retained predictor scores.

## 2. Response projection and latent regression {#response-subspace-selection}

For the retained predictor scores $\mathbf{Z}$, choose an orthonormal response basis
$\mathbf{C}\in\mathbb{R}^{q\times h}$. The package offers two selection criteria, followed in
both cases by the same least-squares coupling and diagonalization.

### 2.1 Cross-covariance selection

The published construction is the package default (`response_subspace="cross_covariance"`).
Define the predictor–response cross-product matrix

\begin{equation}
\boldsymbol{\Sigma}_{\mathrm{ZY}}=\mathbf{Z}^{\mathsf T}\mathbf{Y}\in\mathbb{R}^{r_\Pi\times q}.
\end{equation}

For prescribed $h$, the response basis is chosen by

\begin{equation}
\mathbf{C}_{\mathrm{cov}}
=
\arg\max_{\mathbf{C}^{\mathsf T}\mathbf{C}=\mathbf{I}_h}
\left\|\boldsymbol{\Sigma}_{\mathrm{ZY}}\mathbf{C}\right\|_{\mathrm{F}}^2,
\end{equation}

and its solution is obtained through an SVD as

\begin{equation}
\mathbf{C}_{\mathrm{cov}}=\mathbf{V}_{\mathrm{cov}}(:,1:h),\qquad \boldsymbol{\Sigma}_{\mathrm{ZY}}=\mathbf{U}_{\mathrm{cov}}\mathbf{S}_{\mathrm{cov}}\mathbf{V}_{\mathrm{cov}}^{\mathsf T}.
\end{equation}

The selected subspace maximizes the retained squared cross-covariance with $\mathbf{Z}$,
up to the common covariance normalization factor. Repeated singular values allow alternative
orthonormal bases; a tie at the truncation boundary also allows alternative maximizing subspaces.

### 2.2 Least-squares selection

The software extension `response_subspace="least_squares"` chooses the response subspace
jointly with a regression map of rank at most $h$ by solving

\begin{equation}
(\mathbf{C}_{\mathrm{LS}},\mathbf{W}_{\mathrm{LS}})
=
\arg\min_{\substack{\mathbf{C}^{\mathsf T}\mathbf{C}=\mathbf{I}_h\\
\mathbf{W}\in\mathbb{R}^{r_\Pi\times h}}}
\left\|\mathbf{Y}-\mathbf{Z}\mathbf{W}\mathbf{C}^{\mathsf T}\right\|_{\mathrm{F}}^2.
\end{equation}

For fixed $\mathbf{C}$, the minimizing map is

\begin{equation}
\mathbf{W}=\mathbf{Z}^{+}\mathbf{Y}\mathbf{C}.
\end{equation}

Let $\mathbf{P}_{\mathbf{Z}}=\mathbf{Z}\mathbf{Z}^{+}$ be the orthogonal projector onto the retained
predictor-score column space. Eliminating $\mathbf{W}$ gives the equivalent response-subspace problem

\begin{equation}
\mathbf{C}_{\mathrm{LS}}
=
\arg\max_{\mathbf{C}^{\mathsf T}\mathbf{C}=\mathbf{I}_h}
\operatorname{tr}\!\left(
\mathbf{C}^{\mathsf T}
\mathbf{Y}^{\mathsf T}
\mathbf{P}_{\mathbf{Z}}
\mathbf{Y}
\mathbf{C}
\right).
\end{equation}

For fixed $(h,r_\Pi)$, this reduced-rank regression criterion minimizes the training residual
Frobenius norm over maps of rank at most $h$ from $\mathbf{Z}$ to $\mathbf{Y}$.

With a reduced QR factorization

\begin{equation}
\mathbf{Z}=\mathbf{Q}_{\mathbf{Z}}\mathbf{R}_{\mathbf{Z}},
\qquad
\mathbf{Q}_{\mathbf{Z}}^{\mathsf T}\mathbf{Q}_{\mathbf{Z}}=\mathbf{I}_{r_\Pi},
\end{equation}

we have $\mathbf{P}_{\mathbf{Z}} = \mathbf{Q}_{\mathbf{Z}}\mathbf{Q}_{\mathbf{Z}}^{\mathsf T}$, and therefore

\begin{equation}
\mathbf{Y}^{\mathsf T}\mathbf{P}_{\mathbf{Z}}\mathbf{Y}
=
(\mathbf{Q}_{\mathbf{Z}}^{\mathsf T}\mathbf{Y})^{\mathsf T}
(\mathbf{Q}_{\mathbf{Z}}^{\mathsf T}\mathbf{Y}).
\end{equation}

The columns of $\mathbf{C}_{\mathrm{LS}}$ are thus the leading right singular directions of
$\mathbf{Q}_{\mathbf{Z}}^{\mathsf T}\mathbf{Y}$.

### 2.3 Least-squares coupling in the selected response subspace {#3-least-squares-coupling-in-the-selected-response-subspace}

Under either response-subspace policy, project the response matrix onto the selected basis and fit

\begin{equation}
\mathbf{Y}\mathbf{C}=\mathbf{Z}\mathbf{W}+\mathbf{E}'',
\end{equation}

where $\mathbf{W}\in\mathbb{R}^{r_\Pi\times h}$. The minimum-norm least-squares solution is

\begin{equation}
\mathbf{W}=\mathbf{Z}^{+}\mathbf{Y}\mathbf{C}.
\end{equation}

Before diagonalization, the regression map in the centered and optionally scaled coordinates is

\begin{equation}
\mathbf{B}_{\mathrm{cs}}=\boldsymbol{\Pi}\mathbf{W}\mathbf{C}^{\mathsf T},
\end{equation}

and the fitted responses are

\begin{equation}
\widehat{\mathbf{Y}}=\mathbf{X}\mathbf{B}_{\mathrm{cs}}=\mathbf{Z}\mathbf{W}\mathbf{C}^{\mathsf T}.
\end{equation}

The implementation computes this solution with a least-squares solver.

## 3. Diagonal latent coupling {#diagonal-latent-coupling}

Take the economy-size singular value decomposition

\begin{equation}
\mathbf{W}=\mathbf{M}\mathbf{D}\mathbf{N}^{\mathsf T},
\end{equation}

where $\mathbf{M}\in\mathbb{R}^{r_\Pi\times h}$ and
$\mathbf{N}\in\mathbb{R}^{h\times h}$ have orthonormal columns,
and

\begin{equation}
\mathbf{D}=\operatorname{diag}(D_1,\ldots,D_h),
\qquad
D_1\geq D_2\geq\cdots\geq D_h\geq0.
\end{equation}

Define

\begin{equation}
\mathbf{P}=\boldsymbol{\Pi}\mathbf{M}\in\mathbb{R}^{p\times h},
\qquad
\mathbf{Q}=\mathbf{C}\mathbf{N}\in\mathbb{R}^{q\times h},
\end{equation}

where $\mathbf{P}^{\mathsf T}\mathbf{P}=\mathbf{I}_h$ and $\mathbf{Q}^{\mathsf T}\mathbf{Q}=\mathbf{I}_h$,
and the reduced regression relation becomes

\begin{equation}
\mathbf{Y}\mathbf{Q}=\mathbf{X}\mathbf{P}\mathbf{D}+\mathbf{E}_\Pi,
\qquad
\mathbf{E}_\Pi=\mathbf{E}''\mathbf{N}.
\end{equation}

The orthogonal rotation preserves the residual Frobenius norm and covariance eigenvalues.
The residual covariance matrix is expressed in the rotated response coordinates and generally changes.

In the fitted relation, predictor score vector $\mathbf{X}P_{:k}$ maps to response mode $k$
with dilation $D_k$. Each paired mode can thus be interpreted separately; the observed response
scores $\mathbf{Y}Q_{:k}$ also contain residual variation.

The equivalent regression-map factorizations are

\begin{equation}
\boxed{
\mathbf{B}_{\mathrm{cs}}
=\mathbf{P}\mathbf{D}\mathbf{Q}^{\mathsf T}
=\boldsymbol{\Pi}\mathbf{W}\mathbf{C}^{\mathsf T}
}.
\end{equation}

For new predictors in the same core coordinates $\mathbf{X}_{\mathrm{new}}$,

\begin{equation}
\widehat{\mathbf{Y}}_{\mathrm{new}}=\mathbf{X}_{\mathrm{new}}\mathbf{P}\mathbf{D}\mathbf{Q}^{\mathsf T}.
\end{equation}

## Prediction in original units {#prediction-in-original-units}

Let $\mathbf{X}_\mathrm{u}$ and $\mathbf{Y}_\mathrm{u}$ denote the measured predictor and response
matrices, and let $\boldsymbol{\mu}_{\mathrm{X}}$ and $\boldsymbol{\mu}_{\mathrm{Y}}$ be row vectors
of training means. The scale vectors $\mathbf{s}_{\mathrm{X}}$ and $\mathbf{s}_{\mathrm{Y}}$
contain training sample standard deviations when scaling is enabled, with unit scales for constant
columns. Disabling scaling gives unit scales for the entire corresponding block. For example,

\begin{equation}
\mathbf{X}=(\mathbf{X}_\mathrm{u}-\mathbf{1}\boldsymbol{\mu}_{\mathrm{X}})
\operatorname{diag}(\mathbf{s}_{\mathrm{X}})^{-1}.
\end{equation}

The response transformation is analogous. The equivalent original-unit regression coefficients
and intercept are

\begin{equation}
\mathbf{B}_\mathrm{u}=
\operatorname{diag}(\mathbf{s}_{\mathrm{X}})^{-1}
\mathbf{B}_{\mathrm{cs}}\operatorname{diag}(\mathbf{s}_{\mathrm{Y}}),
\qquad
\mathbf{b}_0=\boldsymbol{\mu}_{\mathrm{Y}}-\boldsymbol{\mu}_{\mathrm{X}}\mathbf{B}_\mathrm{u}.
\end{equation}

For new predictors in original units, prediction is therefore

\begin{equation}
\widehat{\mathbf{Y}}_{\mathrm{u,new}}=
\mathbf{X}_{\mathrm{u,new}}\mathbf{B}_\mathrm{u}+\mathbf{1}\mathbf{b}_0.
\end{equation}

| Mathematical quantity | Fitted `PiPLSRegression` attribute |
|---|---|
| $\mathbf{B}_{\mathrm{cs}}$ | `decomposition_.standardized_regression_map` |
| $\mathbf{B}_\mathrm{u}^{\mathsf T}$ | `coef_` |
| $\mathbf{b}_0$ (stored as a vector) | `intercept_` |
| $\mathbf{P}$ and $\mathbf{Q}$ | `x_rotations_` and `y_rotations_` |
| Diagonal of $\mathbf{D}$ | `decomposition_.dilation` |
| Training means | `x_mean_`, `y_mean_` |
| Fitted scales | `x_scale_`, `y_scale_` |

These attributes refer to the coordinates presented to the regression estimator, after any
preceding pipeline transformations. See the [estimator reference](api/regression.md).

## Why the method is called panoramic {#why-the-method-is-panoramic}

Π-PLS allows the retained predictor subspace to be broader than the final paired latent space
($r_\Pi>h$). It derives all $h$ modes from the same undeflated predictor scores
$\mathbf{Z}=\mathbf{X}\boldsymbol{\Pi}$ through matrix decompositions. The full retained subspace
remains available during response selection and regression, giving the method its panoramic view.

## Structural dimensions and model size {#interpretation-of-the-ranks}

The predictor rank $r_\Pi$ determines which predictor variation is available to the regression.
A sufficiently broad predictor subspace helps retain response-relevant variation. Once predictor
directions are discarded, increasing $h$ cannot recover them. The subsequent response projection
and least-squares coupling determine how strongly the retained directions contribute to the fitted
relation.

The component count $h$ determines the number of paired modes and bounds the rank of the fitted
map: $\operatorname{rank}(\mathbf{B}_{\mathrm{cs}})=\operatorname{rank}(\mathbf{D})\leq h$,
with equality when all retained dilations are positive. The retained predictor rank and the number
of responses bound the admissible component count.

After $\boldsymbol{\Pi}$ has been fixed, the fitted representation is described by $\mathbf{M}$,
$\mathbf{D}$, and $\mathbf{Q}$. These contain $r_\Pi h$, $h$, and $qh$ entries. The orthonormality
constraints on $\mathbf{M}$ and $\mathbf{Q}$ each remove $h(h+1)/2$ degrees of freedom. The resulting
nominal parameter dimension is

\begin{equation}
\boxed{(r_\Pi+q-h)h}.
\end{equation}

This counts the parameters of a generic rank-$h$ regression map conditional on the retained basis.
Statistical effective degrees of freedom for the full fitting and selection procedure are a separate
quantity.

## Relationships to established methods {#relationships-to-established-methods}

### Ordinary least squares

If the retained predictor basis spans the estimable predictor row space and all estimable
response directions are retained, the fitted responses coincide with the ordinary least-squares
fit in the core coordinates (Remark 3.1 of the companion paper).

### Canonical correlation analysis {#canonical-correlation-analysis}

CCA constructs paired predictor and response variates by maximizing correlation after within-block
whitening. Π-PLS shares the diagonal pairing structure. It selects an intermediate response
subspace by unwhitened cross-covariance or least squares, then obtains the paired directions by
diagonalizing the latent regression map.

### Reduced-rank regression {#reduced-rank-regression}

Both Π-PLS and reduced-rank regression produce low-rank coefficient structures. Reduced-rank
regression obtains the best rank-$h$ approximation of the OLS fit under its least-squares
criterion. With `response_subspace="least_squares"`, Π-PLS applies exactly that reduced-rank
principle after first fixing the retained predictor representation $\mathbf{Z}$, and then
diagonalizes the resulting reduced map into one-to-one paired modes. With the default
`"cross_covariance"` policy, the response subspace is instead selected by the
[peer-reviewed cross-covariance criterion](citation.md#companion-paper) before the common
least-squares coupling and diagonalization stages.

### PLS and PLS-SVD {#pls-and-pls-svd}

Standard multicomponent PLS commonly uses successive covariance-guided component extraction
and deflation. Π-PLS uses a fixed retained predictor subspace and derives its paired modes by
diagonalizing the reduced least-squares map.

PLS-SVD derives both sets of directions directly from predictor–response cross-covariance.
The default Π-PLS construction uses $\mathbf{Z}^{\mathsf T}\mathbf{Y}$ to select the intermediate
response subspace after predictor projection. The final directions $\mathbf{P}$ and $\mathbf{Q}$
then follow from the SVD of the latent regression map $\mathbf{W}$.

## Selection, validation, and synthetic-data boundaries {#selection-validation-and-synthetic-data-boundaries}

The equations above define a model for prescribed $(h,r_\Pi)$ and a chosen response-subspace
criterion. `PiPLSSearchCV` evaluates candidate structural dimensions with preprocessing fitted
within each training fold, using response-standardized CV-MSE by default. Compare the two
response-subspace criteria using separate searches on identical CV splits. See
[Path and selection](path_selection.md) and [OOF diagnostics](oof_diagnostics.md) for model selection
and predictive assessment, and the [Pulp tutorial](tutorials/pulp.md#retrieve-selection-evidence)
for a practical workflow.

`make_synthetic_data()` implements the Gaussian latent data-generating model in Section 4.1 of the
companion article. See [Datasets and generators](api/datasets.md#synthetic-generator) for the
generator and [Reference datasets](datasets.md) for packaged data.
