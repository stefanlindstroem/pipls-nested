# The Π-PLS workflow

## From measurements to regression

In multivariate regression, we relate a set of predictors to a set of responses. For example,
we may use measurements of pulp fiber properties to predict the strength, density, and other
properties of paper. The variables can have different physical units and numerical scales.

Assemble the measurements into a predictor matrix $\mathbf{X}_\mathrm{u}$ and a response matrix
$\mathbf{Y}_\mathrm{u}$, where the subscript $\mathrm{u}$ denotes original physical units.
Each row represents one observation, and each column represents one variable. The rows of the
two matrices must correspond to the same observations. Supply these matrices directly to the package.

The estimator centers each variable and, by default, scales it by its training standard
deviation. Following the notation of the companion paper, let $\mathbf{X}$ and $\mathbf{Y}$
denote the centered (and optionally scaled) predictor and response matrices. The regression
relates them through $\mathbf{Y}=\mathbf{X}\mathbf{B}+\mathbf{E}$, where $\mathbf{B}$ contains
the regression coefficients and $\mathbf{E}$ the residuals.

## Structural dimensions

Π-PLS reduces the data in two stages:

- **Predictor rank $r_\Pi$:** the number of retained predictor directions. This controls how much
  of the variation in the predictor data is available to the regression.
- **Component count $h$:** the number of paired predictor–response modes used to describe the
  regression relationship. It cannot exceed the retained predictor rank or the number of
  response variables.

These dimensions can be prescribed with [`PiPLSRegression`](api/regression.md) or selected
using [`PiPLSSearchCV`](api/path.md). By default, the search evaluates every feasible pair
of structural dimensions using response-standardized cross-validation mean squared error
(CV-MSE). It selects a predictor rank at each component count and then selects the component
count. To use the sample-size-based EPV heuristic instead, explicitly pass
`rank_selection=EPVRank()`. See [Path and selection](path_selection.md) for the available policies.

## From data assembly to prediction and interpretation

The following diagram shows the main stages of a Π-PLS analysis.

```mermaid
---
config:
  markdownAutoWrap: false
---
flowchart TD
    data["`**Data assembly**
    Assemble predictor and response matrices
    in their physical units`"]

    data --> selection["`**Model selection**
    Determine structural dimensions
    using the rank policy and CV`"]

    selection --> diagnostics["`**Predictive assessment and diagnostics**
    Assess error on held-out data`"]

    diagnostics --> fit["`**Final fit**
    Fit the selected model to all development data`"]

    fit --> prediction["`**Prediction**
    Predict responses for new observations
    in physical units`"]

    fit --> interpretation["`**Interpretation**
    Examine latent structure and predictor–response relationships`"]
```

Use diagnostic plots of held-out predictions and residuals to assess the suitability of the
modeling procedure. When dimensions are selected by cross-validation, use nested cross-validation
or an independent test set for independent predictive assessment. In nested CV, repeat the
data-dependent selection steps within each outer training partition. Centering and scaling statistics
are learned separately within each fit; do not center or scale the full dataset before
cross-validation. See [OOF diagnostics](oof_diagnostics.md) for details.

Select the structural dimensions on all development data and fit the final model to those data.
`PiPLSSearchCV` performs this refit automatically by default. The fitted model predicts responses
in their original physical units. Its latent scores, loadings, and paired directions can also be
examined to interpret the relationship between predictors and responses.

## Tutorials

After [installing the package](installation.md), follow these tutorials or choose the one that
matches your task.

| Tutorial | Purpose |
|---|---|
| [1. Quick start with Pulp](tutorials/quick_start.md) | Fit a model automatically and inspect fitted responses. |
| [2. Inspect and select with synthetic data](tutorials/synthetic.md) | Examine the component path and predictor-rank profile, choose and refit a model, and predict test data. |
| [3. Complete Pulp analysis](tutorials/pulp.md) | Assess predictive performance and interpret the fitted model using real data. |
