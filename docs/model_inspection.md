# Model inspection

`pipls.inspection` provides numerical results for interpreting fitted latent-variable models.
Results are immutable defensive copies for caller-controlled visualization.
Biplot coordinates accept score and loading arrays; observation diagnostics accept
score and reconstruction-error arrays. Inspection requires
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

Use the fitted decomposition directly:

```python
decomposition = model.decomposition_
P = decomposition.predictor_directions
d = decomposition.dilation
Q = decomposition.response_directions
QD = Q * d
```

The factor arrays are read-only. For display, the analyst may choose paired component signs.
For example, orient each component so its first largest-magnitude predictor entry is nonnegative:

```python
import numpy as np

pivots = np.argmax(np.abs(P), axis=0)
signs = np.where(P[pivots, np.arange(d.size)] < 0.0, -1.0, 1.0)
P_display = P * signs
Q_display = Q * signs
QD_display = Q_display * d
```

Applying the same sign to paired columns of $\mathbf{P}$ and $\mathbf{Q}$ leaves the
regression map unchanged. A selected response can instead anchor the orientation, as in the
[Pulp tutorial](tutorials/pulp.md#interpret-representative-fitted-model-plots). Apply the
same signs to score and loading columns when interpreting the same components across figures.
Physical effects require separate evidence.

### Predictor directions { #predictor-directions }

Columns of `predictor_directions` are orthonormal predictor directions $\mathbf{P}$ in the
regression factorization. For predictor reconstruction loadings, use `model.x_loadings_`. See
[Canonical terminology](theory.md#canonical-terminology) for the distinction.

### Dilation { #dilation }

Each nonnegative value $D_k=D_{kk}$ scales paired latent mode $k$ and should be interpreted together
with the matching columns of $\mathbf{P}$ and $\mathbf{Q}$.

### Response directions { #response-directions }

Columns of `response_directions` are orthonormal response directions $\mathbf{Q}$ before dilation. Use explicit
response labels when comparing them.

### Weighted response directions { #weighted-response-directions }

`Q * d` combines response-side orientation and mode strength; column $k$ is
$D_kQ_{:k}$.

Theory: [Diagonal latent coupling](theory.md#diagonal-latent-coupling).

## Latent structure

Use the public fitted attributes of `PiPLSRegression` or `PLSRegression` directly. These
quantities describe the fitted model in its original representation. Copy an array before
modifying it. No intermediate inspection record is needed.

### Scores { #scores }

Columns of `model.x_scores_` locate observations in fitted latent coordinates. Proximity describes
similarity in the displayed score coordinates. Statistical identification of groups, confidence
regions, or outliers requires additional analysis.

### X loadings { #x-loadings }

Columns of `model.x_loadings_` describe predictor reconstruction from scores. Component signs may
reverse without changing the model. See [Canonical
terminology](theory.md#canonical-terminology) for the distinction between reconstruction
loadings and Π-PLS directions.

### Y loadings { #y-loadings }

Columns of `model.y_loadings_` describe responses in the fitted latent representation. With response
scaling, they refer to the standardized fitted representation rather than original-unit responses.

### Regression coefficients { #regression-coefficients }

Rows of `model.coef_` contain the original-unit regression coefficients for each response, in
the estimator’s response-by-predictor orientation. Raw magnitudes are not directly
comparable across variables with different units, and correlated predictors may share coefficient
weight.

## Biplot coordinates { #score-loading-biplot }

`biplot_coordinates()` balances two score and X-loading columns while preserving their two-component
reconstruction. Pass matching score and X-loading matrices directly, with exactly two distinct
zero-based component indices, each with nonzero score and X-loading norms.

```python
from pipls.inspection import biplot_coordinates

biplot = biplot_coordinates(model.x_scores_, model.x_loadings_, components=(0, 1))
```

For component $k$,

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
- `x_reconstruction_residual`: squared Euclidean norm of each supplied predictor reconstruction
  error. Its metric is determined by the coordinates of the supplied errors.

For a fitted Π-PLS model, use its centered and optionally scaled predictor coordinates. For
calibration observations:

```python
from pipls.inspection import observation_diagnostics

X_cs = (X - model.x_mean_) / model.x_scale_
T = model.x_scores_
X_residuals = X_cs - T @ model.x_loadings_.T
observations = observation_diagnostics(T, X_residuals, training_scores=T)
```

This evaluates the squared prediction error (SPE, or Q statistic) in the model's predictor
coordinates. If `scale_x=False`, the fitted scales are one. For independent observations,
use `model.transform(X_test)` for the assessed scores and the training model's predictor
centers, scales and loadings to calculate the reconstruction errors. Keep `model.x_scores_`
as the training-score reference. The same array interface supports other latent-variable
methods, provided the scores use the training basis and the residuals use the intended
predictor coordinates. No estimator-specific preprocessing is performed by the helper.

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