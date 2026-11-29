# Π-PLS documentation

`pipls` is a Python package for panoramic partial least squares (Π-PLS), a method for
multivariate linear regression. It is designed for problems in which several responses are
predicted from a set of potentially correlated predictors, as in process monitoring, material
characterization, and spectroscopy. It is compatible with scikit-learn.

Like ordinary partial least squares (PLS), Π-PLS uses latent variables: linear combinations of
measured variables that summarize the relationships in the data. The method aims to provide
parsimonious regression models that are useful for both prediction and interpretation.

## Why use Π-PLS?

**Fewer components can be sufficient.** In the [companion paper](citation.md#companion-paper),
Π-PLS often achieved competitive prediction with fewer components than ordinary PLS. The figures
below illustrate this behavior for two datasets included in the package:

<div class="grid" markdown>
![Pulp component-path comparison between Π-PLS and ordinary PLS](assets/generated/home/pulp_component_parsimony.svg)

![Tobacco component-path comparison between Π-PLS and ordinary PLS](assets/generated/home/tobacco_component_parsimony.svg)
</div>

Both methods use the same seeded five-fold validation splits. Π-PLS uses `RankSearch` to
select the predictor rank at each component count (exhaustive for Pulp, adaptive for Tobacco).
Ordinary PLS is evaluated over the same component-count range as Π-PLS: 1–8 for Pulp and
1–13 for Tobacco. These comparisons show CV-MSE at equal component counts; ordinary PLS
can also use more components when feasible. Error bars show the split-to-split standard deviation.

These results are dataset-dependent; Π-PLS is not uniformly the lowest-error estimator.

**Predictor and response directions are paired.** Each latent mode connects one direction in
predictor space to one direction in response space, with a single factor describing the strength
of the coupling. This makes the regression relationship easier to interpret. The package also
provides familiar PLS analysis tools, including scores, loadings, and residual diagnostics.

## Getting started

Read [The Π-PLS workflow](workflow.md) for an overview of the steps from measured data to a
fitted model and a guide to the tutorials. The [installation guide](installation.md) explains
how to set up the package, and the [quick start](tutorials/quick_start.md) demonstrates model fitting
and inspection of fitted responses using the included Pulp dataset.

For the mathematical formulation, see [Theory](theory.md).
