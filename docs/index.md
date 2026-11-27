# Π-PLS documentation

`pipls` is a Python package for the multivariate linear regression model panoramic partial least squares (Π-PLS), where Π stands for the Greek πανοραμικός (“panoramic”).
Use [`PiPLSRegression`](api/regression.md) to fit prescribed component count $h$ and predictor rank
$r_\Pi$. Use [`PiPLSSearchCV`](api/path.md) to select the component count under a local rank policy
or to search both dimensions $(h,r_\Pi)$ with `RankSearch`. The component count can also be prescribed during
rank search. The fitted regression supports the familiar PLS-family analysis workflow: prediction,
latent scores and loadings, regression coefficients, and residual diagnostics, together with the
Π-PLS-specific paired-direction factorization.

## Why use Π-PLS?

In the [companion paper](citation.md#companion-paper), Π-PLS often achieved competitive
prediction with fewer components than ordinary PLS. It was not uniformly the lowest-error
estimator, and the empirical results need not generalize to every dataset.

**Fewer shared components can be sufficient.** For many datasets, including the
[Pulp](datasets.md#pulp-real-data-integration) and
[Tobacco](datasets.md#tobacco-spectral-integration) datasets available through this package, Π-PLS
reaches a low cross-validated prediction-error region with fewer shared components than ordinary
PLS, as seen in the following figure:

<div class="grid" markdown>
![Pulp component-path comparison between Π-PLS and ordinary PLS](assets/generated/home/pulp_component_parsimony.svg)

![Tobacco component-path comparison between Π-PLS and ordinary PLS](assets/generated/home/tobacco_component_parsimony.svg)
</div>

Both panels use the same seeded five-fold validation splits for Π-PLS and ordinary PLS, and the error bars show the split-to-split standard deviation. 

**Π-PLS gives a one-to-one relation between predictor and response directions.** The Π-PLS method differs from ordinary PLS in how it constructs the latent regression map. Π-PLS
represents that map through [paired latent modes](theory.md#diagonal-latent-coupling). Each retained
mode contains one orthonormal predictor direction, one orthonormal response direction, and one
nonnegative dilation. This structure adds method-specific interpretation without replacing the
standard PLS-family analysis workflow.

## Installation

From a source checkout, install the runtime package in a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

Install the plotting dependencies used by the examples and tutorials with
`python -m pip install ".[examples]"`. Contributor setup is documented in the repository root
`CONTRIBUTING.md`; supported Python and dependency ranges are listed in the
[compatibility policy](compatibility.md).

## Leakage-safe modeling and validation

Cross-validation fits learned preprocessing inside each training fold. Candidate selection,
selection-conditioned CV diagnostics, final full-data refitting, and independent
post-selection assessment are kept distinct: use nested cross-validation or an independent test set
when an independent performance estimate is required. See [Path and selection](path_selection.md)
and [OOF diagnostics](oof_diagnostics.md) for the complete contracts.

## Quick start with Pulp dataset

The installed package contains the multivariate
[Pulp dataset](datasets.md#pulp-real-data-integration), for which a Π-PLS multivariate regression
model is created in one line of code:

```python
from pipls import PiPLSSearchCV
from pipls.datasets import load_pulp

X, Y = load_pulp(return_X_y=True)
model = PiPLSSearchCV().fit(X, Y).best_estimator_
Y_fitted = model.predict(X)
```

This is a compact calibration-fit demonstration: `Y_fitted` comes from
the same observations used to fit the final model. Study the complete [quick start tutorial](tutorials/quick_start.md) with prediction diagnostics.

## Choose a tutorial

After the quick start, [Inspect and select with synthetic data](tutorials/synthetic.md) introduces
the complete selection contract in a small deterministic problem: inspect the component
path before making a manual choice, choose a paired-mode count and create one selection, inspect
the selected path and conditional predictor rank, refit that exact row, and predict an independent
test set.

Continue with [Pulp: a complete Π-PLS workflow](tutorials/pulp.md) for real-data loading,
exhaustive search, manual component selection, nested CV assessment, separate final-model fitting, and representative interpretation of standard PLS-family plots and Π-PLS-specific plots.

