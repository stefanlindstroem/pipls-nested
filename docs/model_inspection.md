# Model inspection

`pipls.inspection` provides numerical results for interpreting fitted models and assessing
response estimates. Results are immutable defensive copies for caller-controlled visualization.
`pipls_display_factors()` is specific to Π-PLS. Latent structure, biplot coordinates, and
observation diagnostics also accept compatible fitted PLS estimators; prediction diagnostics
operate on response arrays. Inspection requires real-valued numerical inputs. Finite real
inputs either produce finite float64 inspection quantities or raise `ValueError` when a
requested derived quantity is not representable.

The [Pulp tutorial](tutorials/pulp.md#interpret-representative-fitted-model-plots) shows maintained
plots built from these results.

## Π-PLS factors

A fitted `PiPLSRegression` represents its centered and scaled regression map as

\begin{equation}
\mathbf{B}_{\mathrm{cs}}=\mathbf{P}\mathbf{D}\mathbf{Q}^{\mathsf T}.
\end{equation}

`pipls_display_factors()` returns copied factors with deterministic display signs. Applying the same
sign to paired columns of $\mathbf{P}$ and $\mathbf{Q}$ leaves the regression map unchanged. The
default convention makes the first largest-magnitude predictor entry nonnegative; a selected
response can instead anchor the orientation. These sign choices affect display orientation
only; the fitted regression map is invariant. Physical effects require separate evidence.

### Predictor directions { #predictor-directions }

Columns of `predictor_directions` are orthonormal predictor directions $\mathbf{P}$ in the
regression factorization. For predictor reconstruction loadings, use `latent_structure()`. See
[Canonical terminology](theory.md#canonical-terminology) for the distinction.

### Dilation { #dilation }

Each nonnegative value $D_k=D_{kk}$ scales paired latent mode $k$ and should be interpreted together
with the matching columns of $\mathbf{P}$ and $\mathbf{Q}$.

### Response directions { #response-directions }

Columns of `response_directions` are orthonormal response directions $\mathbf{Q}$ before dilation. Use explicit
response labels when comparing them.

### Weighted response directions { #weighted-response-directions }

`weighted_response_directions` combines response-side orientation and mode strength; column $k$ is
$D_kQ_{:k}$.

Theory: [Diagonal latent coupling](theory.md#diagonal-latent-coupling).

::: pipls.inspection.PiPLSDisplayFactors
    options:
      show_signature: false
      members:
        - n_components

::: pipls.inspection.pipls_display_factors
    options:
      members: false

## Latent structure

`latent_structure()` copies fitted X scores, X loadings, Y loadings, and original-unit coefficients
in their original fitted representation. These quantities describe the supplied fitted model.

### Scores { #scores }

Columns of `x_scores` locate observations in fitted latent coordinates. Proximity describes
similarity in the displayed score coordinates. Statistical identification of groups, confidence
regions, or outliers requires additional analysis.

### X loadings { #x-loadings }

Columns of `x_loadings` describe predictor reconstruction from scores. Component signs may
reverse without changing the model. See [Canonical
terminology](theory.md#canonical-terminology) for the distinction between reconstruction
loadings and Π-PLS directions.

### Y loadings { #y-loadings }

Columns of `y_loadings` describe responses in the fitted latent representation. With response
scaling, they refer to the standardized fitted representation rather than original-unit responses.

### Regression coefficients { #regression-coefficients }

Rows of `coefficients` contain the original-unit regression coefficients for each response, in
the estimator’s response-by-predictor orientation. Raw magnitudes are not directly
comparable across variables with different units, and correlated predictors may share coefficient
weight.

::: pipls.inspection.LatentStructure
    options:
      show_signature: false
      members:
        - n_components

::: pipls.inspection.latent_structure
    options:
      members: false

## Biplot coordinates { #score-loading-biplot }

`biplot_coordinates()` balances two score and X-loading columns while preserving their two-component
reconstruction. Supply exactly two distinct zero-based component indices, each with nonzero
score and X-loading norms. For component $k$,

\begin{equation}
a_k=\sqrt{\frac{\lVert p_k\rVert_2}{\lVert t_k\rVert_2}},\qquad
\widetilde t_k=a_kt_k,\qquad
\widetilde p_k=\frac{p_k}{a_k}.
\end{equation}

Plot `sample_coordinates` for observations and vectors from the origin to `predictor_coordinates`
for predictors. Similar arrow directions indicate similar loading patterns in the displayed plane;
Causal interpretation and variable importance require separate evidence.

::: pipls.inspection.BiplotCoordinates
    options:
      show_signature: false
      members: false

::: pipls.inspection.biplot_coordinates
    options:
      members: false

## Prediction diagnostics

`prediction_diagnostics()` takes observed responses and model-based estimates explicitly and
requires a provenance label. The result stores them as `observed` and `estimated`
in original units, with `residual` equal to observed minus estimated. Standardization uses
centers and sample standard deviations calculated from the observed responses. Constant observed
response columns raise `ValueError`, since their standardized values and $R^2$ are undefined.
Selection-conditioned CV estimates remain descriptive post-selection diagnostics rather than an
independent estimate of future performance.

### Observed responses versus model outputs { #observed-versus-predicted }

Use `observed_standardized` and `estimated_standardized` with an identity reference, identical
axis limits and equal scaling. Use concise titles identifying the assessment and the following
provenance-aware axis labels:

| Display title | Output axis (before any standardization qualifier) | `prediction_kind` |
| --- | --- | --- |
| Observed versus fitted responses | Fitted response | `"fitted"` |
| Fixed-model CV assessment | Estimated response | `"fixed_oof"` |
| Selection-conditioned CV assessment | Estimated response | `"selection_conditioned_oof"` |
| Nested CV assessment (qualify any fixed data-selected choices) | Estimated response | `"nested_oof"` |
| Observed versus predicted responses (independent test) | Predicted response | `"external"` |

An estimated response is any model-based response value. A fitted response uses an observation
from the model's training data; an independent-test prediction excludes it from both fitting and
selection. OOF (out-of-fold) means exclusion from the corresponding fold fit, not necessarily from
selection. Nested CV only assesses selection steps repeated within outer training partitions.
Explain any selection conditioning and repeated-OOF averaging in the accompanying text. The API
provenance identifiers describe the supplied estimates; they do not certify independence.

### Residuals versus model outputs { #residuals-versus-predicted }

Plot `residual_standardized` against `estimated_standardized` with a zero-residual reference.
Use the same provenance-specific output-axis labels as above. Patterns can reveal systematic
residual structure. Formal uncertainty tests require additional analysis.

### Standardized RMSE { #standardized-rmse }

`standardized_rmse` compares response-wise residual magnitude with the observed spread of each
response. The path-selection loss instead averages fold MSE values based on training-fold response
scales, so the two quantities generally differ.

### Response-wise coefficient of determination { #response-r2 }

For response $j$,

\begin{equation}
R_j^2=1-\frac{\sum_i (y_{ij}-\hat y_{ij})^2}{\sum_i (y_{ij}-\bar y_j)^2}.
\end{equation}

Interpret $R_j^2$ according to `prediction_kind` and the assessment design. Fitted values
describe calibration fit; CV and independent-test values describe performance under their
respective validation protocols.

::: pipls.inspection.PredictionKind
    options:
      members: false

::: pipls.inspection.PredictionDiagnostics
    options:
      show_signature: false
      members: false

::: pipls.inspection.prediction_diagnostics
    options:
      members: false

## Observation diagnostics { #observation-diagnostics }

`observation_diagnostics()` returns two quantities for each observation:

- `score_distance`: squared Mahalanobis distance from the fitted training-score center, using
  the Moore–Penrose pseudoinverse of the training-score covariance matrix.
- `x_reconstruction_residual`: squared Euclidean norm of the difference between the supplied
  predictors and their reconstruction through `inverse_transform(transform(X))`. This is measured
  in the estimator input coordinates and depends on the scales of the supplied predictors.

Large values indicate observations that are distant in fitted score space, poorly reconstructed
in predictor space, or both. The returned distances are descriptive quantities. Theoretical
limits, outlier classification, and contribution analysis are outside this interface.

::: pipls.inspection.ObservationDiagnostics
    options:
      show_signature: false
      members: false

::: pipls.inspection.observation_diagnostics
    options:
      members: false

## Interpretation and rendering boundary

Fitted factors, scores, loadings, coefficients, biplots, and observation diagnostics describe one
fitted model. Prediction diagnostics describe the response estimates according to their stated
provenance.
Uncertainty intervals, causal interpretation, variable selection, and independent
post-selection assessment require additional methods and appropriate study designs.

Use the numerical results to compose and save figures with your preferred plotting library.
Predictor and response names may come from ordinary Python sequences or data-frame column
labels. For spectral plots, use the supplied physical coordinate in its existing order. Apply
any required spectral preprocessing explicitly.