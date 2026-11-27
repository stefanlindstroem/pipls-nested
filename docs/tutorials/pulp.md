# Pulp: a complete Π-PLS workflow

This showcase develops a parsimonious Π-PLS model through exhaustive search, manual
component selection, nested CV assessment at the prescribed count, and interpretation of the
final fitted model.

```mermaid
flowchart TD
    data["Load Pulp data"]
    search["Fit exhaustive search"]
    path["Inspect component path"]
    select["Choose component count and create selection"]
    review["Inspect selected path and predictor-rank profile"]
    nested["Nested CV assessment at chosen component count"]
    refit["Refit the same selection"]
    interpretation["Final-model interpretation"]

    data --> search --> path --> select --> review --> nested --> refit --> interpretation
    review -. "revise" .-> select
```

## Setup

Install the example dependencies before running the analysis from a source checkout:

```bash
python -m pip install ".[examples]"
```

The example imports the estimators, repeated cross-validation, numerical inspection functions,
Matplotlib, and a response-$R^2$ plot-limit helper, then defines the output location and validation splitter:

```python
--8<-- "examples/04_pulp_real_data.py:pulp-tutorial-setup"
```

## The data and modeling question

The package-owned dataset contains 46 thermomechanical-pulp samples, 14 fiber-description
predictors, and eight responses comprising Canadian Standard Freeness and seven handsheet
properties. `load_pulp()` reads the installed resources without network access. The matrices are
adapted from supplementary material associated with Lindström et al. (2025). See the
[dataset description](../datasets.md#pulp-real-data-integration) and the [reference](#reference) for
provenance.

Predictor labels retain the source notation: `L` is contour length, `W` is width, `C` is curl, and `F` is fibrillation. The suffixes `arith`, `lw`, and `llw` denote
arithmetic, length-weighted, and length-length-weighted means. The response labels are `CSF`
(Canadian Standard Freeness), `Density`, `TI` (tensile index), `Elongation` (strain at break), `TEA` (tensile
energy absorption), `TSI` (tensile stiffness index), `Tear index`, and `s` (light-scattering
coefficient).

The distinction between $h$ and $r_\Pi$ is summarized in
[Interpretation of the ranks](../theory.md#interpretation-of-the-ranks).

## Load the data

The named loader returns immutable matrices together with scientific predictor and response labels:

```python
--8<-- "examples/04_pulp_real_data.py:load-pulp-data"
```

The resulting arrays have shapes `(46, 14)` and `(46, 8)`. The same loader works from a source
checkout, wheel, or source distribution and applies no preprocessing.

## Explore model complexity { #retrieve-selection-evidence }

Evaluate all feasible predictor ranks and component counts with ten repetitions of five-fold
CV. For each component count the search retains the best predictor rank under its default
rank tolerance. The search records an automatic selection but does not refit it.

```python
--8<-- "examples/04_pulp_real_data.py:pulp-exhaustive-search"
```

![Pulp exhaustive search domain](../assets/generated/pulp/search_domain.svg)

The script prints the conditioned component path before the manual choice. Its rendering
section produces the corresponding figure from the same numerical evidence:

```python
--8<-- "examples/04_pulp_real_data.py:define-pulp-component-path-plotter"
```

```python
--8<-- "examples/04_pulp_real_data.py:plot-pulp-component-path"
```

![Pulp component path before manual selection](../assets/generated/pulp/component_path.svg)

## Choose a parsimonious model

The mean standardized CV-MSE decreases from approximately 0.590 at one component to
0.381 at two and 0.258 at three. Additional components do not improve the mean error in
this search. We choose three components manually; the conditioned predictor rank is nine.

```python
--8<-- "examples/04_pulp_real_data.py:fit-pulp-model"
```

```python
--8<-- "examples/04_pulp_real_data.py:plot-pulp-selected-component-path"
```

![Pulp selected component path](../assets/generated/pulp/selected_component_path.svg)

![Pulp predictor-rank profile at three components](../assets/generated/pulp/predictor_rank_profile.svg)

The orange diamond marks the selected configuration. Error bars are population standard
deviations across validation folds, not confidence intervals. The rank profile shows the
conditional rank choice at the manually selected count. See
[Path and selection](../path_selection.md) for the selection contract.

## Nested CV assessment

```python
--8<-- "examples/04_pulp_real_data.py:pulp-nested-assessment"
```

The assessment keeps the manually prescribed component count fixed and independently
optimizes predictor rank in each outer training partition. It reports standardized CV-MSE and
CV-R² from `OOFReport` over 50 outer folds, with population standard deviations. It does not repeat
human component selection. Each observation receives ten outer predictions, averaged for
diagnostic plotting. Metrics of those averages differ from mean individual-fold scores.
If the count was chosen by inspecting these same data, the
nested result remains conditional on that choice; for independent assessment of the fixed-count
procedure the count must be specified independently of the assessed data. An independent test
set is another option for assessing the completed exploratory model. Do not tune the count
using outer scores and then report those same scores as independent predictive evidence.
The component path and rank profile still show ordinary inner CV-MSE, not nested error.
The assessment does not claim exact reproduction of the companion paper's automatic procedure.

For cheaper non-nested, selection-conditioned diagnostics, see Example 05 in
[Examples](../examples.md).

## Inspect nested CV predictions

```python
--8<-- "examples/04_pulp_real_data.py:pulp-oof-inspection-results"
```

### Observed versus nested CV-predicted responses

```python
--8<-- "examples/04_pulp_real_data.py:render-pulp-observed-vs-predicted"
```

![Pulp observed versus nested CV-predicted responses](../assets/generated/pulp/observed_vs_predicted.svg)

The response series differ in how tightly they follow the identity line. The figure shows all eight
responses.

See [Observed responses versus model outputs](../model_inspection.md#observed-versus-predicted).

### Residuals versus nested CV-predicted responses

This additional documentation illustration uses the same nested predictions as the showcase.
The snippet is an excerpt from the documentation renderer, not a standalone plotting script.

```python
--8<-- "tools/render_pulp_tutorial.py:render-pulp-residuals-vs-predicted"
```

![Pulp residuals versus nested CV-predicted responses](../assets/generated/pulp/residuals_vs_predicted.svg)

No dominant global curvature is apparent across the displayed responses. The zero line is
descriptive; it does not establish a formal variance model or calibration claim.

See [Residuals versus model outputs](../model_inspection.md#residuals-versus-predicted).

### Response-wise nested CV *R*²

```python
--8<-- "examples/04_pulp_real_data.py:render-pulp-oof-response-r2"
```

![Pulp response-wise nested CV R²](../assets/generated/pulp/oof_response_r2.svg)

Response-wise $R^2$ summarizes how closely the averaged nested CV predictions reproduce each observed
response. Values near 1 indicate strong agreement, $R^2=0$ corresponds to the observed-mean
reference, and negative values indicate prediction poorer than that reference. The values are not
averages of foldwise $R^2$ values.

See [Response-wise coefficient of determination](../model_inspection.md#response-r2).


## Inspect the refitted selection

Fit the selected model on all 46 development observations:

```python
--8<-- "examples/04_pulp_real_data.py:pulp-final-refit"
```

The model uses all 46 development observations. Reuse it for calibration and
latent-structure inspection.

The manual refit stores the immutable selection as `model.selection_`. The returned
[`PiPLSRegression`](../api/regression.md#pipls.PiPLSRegression) supplies predictions and fitted-model
inspection.

## Compute immutable fitted-model results

The fitted estimator is converted to numerical result objects before the fitted-model figures are
rendered:

```python
--8<-- "examples/04_pulp_real_data.py:pulp-fitted-model-inspection-results"
```

| Result | Question answered |
|---|---|
| `LatentStructure` | How are samples and variables represented by the fitted PLS-family model? |
| `PiPLSDisplayFactors` | What are the Π-PLS-specific $\mathbf{P}$, $\mathbf{D}$, $\mathbf{Q}$, and $\mathbf{Q}\mathbf{D}$ factors? |

Each paired latent mode has an arbitrary overall sign: reversing the matching columns of
$\mathbf{P}$ and $\mathbf{Q}$ leaves the fitted regression map unchanged. For a deterministic display,
this tutorial orients each mode toward positive tensile index (`TI`) using
`response_names.index("TI")`; the paired predictor direction receives the same orientation.

At this point the fitted-model quantities are complete; the following figures render these public
result objects. The full catalogue is in [Model inspection](../model_inspection.md).

## Interpret representative fitted-model plots

The representative fitted-model figures show the PLS-family latent structure and the Π-PLS-specific pairing of
predictor and response directions. Interpret relative patterns within and across paired components,
not individual plotted entries as standalone effects.

### Standard PLS-family latent structure

#### Score-loading biplot

`biplot_coordinates()` supplies the balanced numerical coordinates. Matplotlib draws sample points
and predictor arrows directly from these arrays:

```python
--8<-- "examples/04_pulp_real_data.py:render-pulp-biplot"
```

![Pulp score-loading biplot](../assets/generated/pulp/biplot.svg)

Matplotlib places predictor labels at the arrow endpoints with a small graphical offset. The
reusable Π-PLS numerical interface is `biplot_coordinates()`.

The three length descriptors point in closely similar directions in the displayed plane, while
`Shives` contrasts with several C descriptors. These are loading-pattern relationships under the
chosen biplot scaling, not regression coefficients or formal variable importance.

See [Score-loading biplot](../model_inspection.md#score-loading-biplot) and
[`biplot_coordinates()`](../model_inspection.md#pipls.inspection.biplot_coordinates).

### Π-PLS-specific factorization

#### Predictor directions

The grouped bars are constructed directly from `factors.predictor_directions`:

```python
--8<-- "examples/04_pulp_real_data.py:render-pulp-predictor-directions"
```

![Pulp predictor directions](../assets/generated/pulp/predictor_directions.svg)

Compare the relative entries within each paired mode, using the TI-positive display convention.

The columns of $\mathbf{P}$ and $\mathbf{Q}$ are paired orthonormal predictor and response directions,
and $\mathbf{D}$ scales each pair in $\mathbf{P}\mathbf{D}\mathbf{Q}^{\mathsf T}$. Predictor directions
are distinct from ordinary X loadings. The figure shows the three selected paired modes; predictor
rank 9 does not create nine plotted modes. See
[Predictor directions](../model_inspection.md#predictor-directions) and
[Diagonal latent coupling](../theory.md#diagonal-latent-coupling).

#### Weighted response directions

The grouped bars are constructed directly from `factors.weighted_response_directions`:

```python
--8<-- "examples/04_pulp_real_data.py:render-pulp-weighted-response-directions"
```

![Pulp weighted response directions](../assets/generated/pulp/weighted_response_directions.svg)

Because column $k$ of $\mathbf{Q}\mathbf{D}$ is $D_kQ_{:k}$, it combines each
response direction with the dilation of its paired latent mode and shows direction and strength.

For the separate quantities, see [Dilation](../model_inspection.md#dilation),
[Response directions](../model_inspection.md#response-directions), and
[Weighted response directions](../model_inspection.md#weighted-response-directions).

## Extended inspection of the final fitted model {#inspect-the-final-fitted-model}

These calibration illustrations are generated for the documentation, not by the default
numbered showcase. The nested CV diagnostics above describe held-out predictions from models with independently
selected predictor ranks and the prescribed component count.
After refitting, the question changes: how closely does the single final model fitted to all 46
development observations represent those same observations? All diagnostics in this section are
therefore **training-fit diagnostics**, not held-out or external predictive evidence.

Compute prediction diagnostics from the fitted values while preserving that provenance explicitly:

```python
--8<-- "tools/render_pulp_tutorial.py:pulp-final-fit-diagnostics"
```

### Standardized observed versus fitted responses

Each response is centered and scaled by its observed sample standard deviation, so all eight Pulp
responses can share one coordinate system. The identity line represents exact agreement between
standardized observed and fitted values.

![Pulp final-fit standardized observed versus fitted responses](../assets/generated/pulp/final_fit_observed_vs_predicted.svg)

The common scale makes relative scatter around the identity line comparable across responses even
though their original physical units differ. See
[Observed responses versus model outputs](../model_inspection.md#observed-versus-predicted).

### Response-wise fitted *R*²

The coefficient of determination is calculated separately for each response from the final fitted
values:

\begin{equation}
R_j^2 = 1 -
\frac{\sum_i (y_{ij}-\hat y_{ij})^2}
     {\sum_i (y_{ij}-\bar y_j)^2}.
\end{equation}

![Pulp final-fit response-wise R²](../assets/generated/pulp/final_fit_r2.svg)

The figure reports the fitted $R^2$ for each response. See [Response-wise coefficient of determination](../model_inspection.md#response-r2).

### Standardized residual distribution

Pooling response-standardized residuals gives one compact view of the final-fit residual distribution.
The overlaid normal density is matched to the pooled residual mean and sample standard deviation.

![Pulp final-fit standardized residual distribution](../assets/generated/pulp/final_fit_residual_distribution.svg)

The reference curve is descriptive rather than a normality test. Pooling also compresses
response-specific structure into one distribution, so response-level residual plots remain the
appropriate follow-up when a particular response needs closer diagnosis.

## Reproduce this tutorial

The analysis and selection snippets are maintained in `examples/04_pulp_real_data.py`. The
exhaustive search and nested assessment form the showcase workflow; run the complete example
from the repository root:

```bash
python examples/04_pulp_real_data.py
```

The documentation renderer `tools/render_pulp_tutorial.py` executes the same numbered example
once, producing the representative figures as SVG rather than PDF. It reuses the returned
analysis results for the extended residual and calibration illustrations and the tolerance
illustrations in [Path and selection](../path_selection.md). Only the distinct EPV illustration
requires an additional search. Run `make docs-figures` to regenerate the figures. See
[Documentation reproducibility](../reproducibility.md#documentation-reproducibility) for the strict
build and source-distribution checks.

## Next steps

- Use [Model inspection](../model_inspection.md) for inspection quantities, exact API contracts,
  and interpretation boundaries.
- Use [Path and selection](../path_selection.md) for nondefault bounds, policies, pipelines, scorer
  behavior, grouped or temporal splitters, selection rules, and refitting contracts.
- Use [OOF diagnostics](../oof_diagnostics.md) for stored-split reuse, OOF coverage, repeated-CV
  averaging, and selection-conditioned interpretation.
- Use [Examples](../examples.md) for Sugarcane, Tobacco, and the ordinary-PLS path comparison.
- Use the [`PiPLSSearchCV` reference](../api/path.md#pipls.PiPLSSearchCV) for the search-estimator
  signature; [Model inspection](../model_inspection.md) embeds the inspection API beside each quantity.

## Reference

Stefan B. Lindström, Rita Ferritsius, Johan E. Carlson, Johan Persson, and Fritjof Nilsson,
“Predicting handsheet properties and enhancing refiner control using fiber analyzer data and
latent variable modeling,” *Computers & Chemical Engineering* **199** (2025), 109143,
[doi:10.1016/j.compchemeng.2025.109143](https://doi.org/10.1016/j.compchemeng.2025.109143).
