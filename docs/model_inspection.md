# Model inspection

`pipls.inspection` provides numerical results for interpreting fitted latent-variable models.
Results are immutable defensive copies for caller-controlled visualization.
`pipls_display_factors()` is specific to Π-PLS. Latent structure, biplot coordinates, and
observation diagnostics also accept compatible fitted PLS estimators. Inspection requires
real-valued numerical inputs. Finite real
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

## Response assessment

Obtain fitted responses or independent-test predictions through `model.predict(X)` and
out-of-fold estimates through [`OOFReport.oof_predictions`](oof_diagnostics.md#ordered-out-of-fold-predictions).
Use the observed and estimated response arrays directly. For a fitted `PiPLSRegression`,
express both arrays in the same model coordinates using the fitted response centers and scales:

```python
from sklearn.metrics import r2_score

Y_estimated = model.predict(X)
Y_cs = (Y - model.y_mean_) / model.y_scale_
Y_estimated_cs = (Y_estimated - model.y_mean_) / model.y_scale_
residuals = Y_cs - Y_estimated_cs
response_r2 = r2_score(Y, Y_estimated, multioutput="raw_values")
```

Use the model fitted on the training data as the reference for independent-test responses.
With `scale_y=False`, the unit scales give centered rather than standardized responses.
Constant training responses also have unit scales. Use separate response plots if unscaled
responses have incompatible physical units. Keep single-response arrays consistently one- or
two-dimensional; check that the aligned plotting coordinates are finite.

For aggregated OOF estimates, average in original response coordinates first, then use a common
reference for display, such as the final fitted development-data model. If no such model is
available, original response units are sufficient. Exclude uncovered observations using
`report.oof_prediction_counts > 0`. Using the final model as a display reference does not change
the provenance of the OOF estimates or the training-fold response scales used in CV-MSE.

### Observed responses versus model outputs { #observed-versus-predicted }

Plot the aligned observed and estimated arrays with an identity reference, identical axis
limits and equal scaling. Use concise titles identifying the assessment and the following
provenance-aware axis labels:

| Display title | Output axis (before any coordinate qualifier) |
| --- | --- |
| Observed versus fitted responses | Fitted response |
| Fixed-model CV assessment | Estimated response |
| Selection-conditioned CV assessment | Estimated response |
| Nested CV assessment (qualify any fixed data-selected choices) | Estimated response |
| Observed versus predicted responses (independent test) | Predicted response |

An estimated response is any model-based response value. A fitted response uses an observation
from the model's training data; an independent-test prediction excludes it from both fitting and
selection. OOF (out-of-fold) means exclusion from the corresponding fold fit, not necessarily from
selection. Nested CV only assesses selection steps repeated within outer training partitions.
Explain any selection conditioning and repeated-OOF averaging in the accompanying text.

### Residuals versus model outputs { #residuals-versus-predicted }

Plot `residuals` against `Y_estimated_cs` with a zero-residual reference.
Use the same provenance-specific output-axis labels as above. Patterns can reveal systematic
residual structure. Formal uncertainty tests require additional analysis.

### Response-wise coefficient of determination { #response-r2 }

For response $j$,

\begin{equation}
R_j^2=1-\frac{\sum_i (y_{ij}-\hat y_{ij})^2}{\sum_i (y_{ij}-\bar y_j)^2}.
\end{equation}

Compute response-wise $R^2$ with `sklearn.metrics.r2_score(..., multioutput="raw_values")`.
For constant assessed responses, its default finite-score convention gives 1 for perfect estimates
and 0 otherwise. With fewer than two observations, $R^2$ is undefined; do not report a finite score.
Conventional metrics follow scikit-learn's numerical behavior. Interpret $R_j^2$ according to the
assessment design: fitted values describe calibration fit, while CV and independent-test values
describe performance under their respective validation protocols.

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
fitted model. Response assessment describes the estimates according to their stated provenance.
Uncertainty intervals, causal interpretation, variable selection, and independent
post-selection assessment require additional methods and appropriate study designs.

Use the numerical results to compose and save figures with your preferred plotting library.
Predictor and response names may come from ordinary Python sequences or data-frame column
labels. For spectral plots, use the supplied physical coordinate in its existing order. Apply
any required spectral preprocessing explicitly.