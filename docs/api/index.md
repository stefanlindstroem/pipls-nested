# API reference

This section describes the estimators, numerical result objects, and supporting functions in
`pipls`. API signatures and detailed descriptions are generated from the public docstrings.
For worked modeling procedures, see the [tutorials](../tutorials/quick_start.md).

## Estimators

- [`PiPLSRegression`](regression.md) fits a model with a prescribed component count and predictor rank.
- [`PiPLSSearchCV`](path.md) evaluates candidate structural dimensions by cross-validation and supports automatic or
  manual selection and refitting.

For Π-PLS, `n_components` specifies the number of paired latent modes $h$, while `predictor_rank_`
records the fitted predictor-subspace dimension $r_\Pi$. Their separate roles are defined under
[Structural dimensions and model size](../theory.md#interpretation-of-the-ranks).

## Results and supporting APIs

- [Path and selection](../path_selection.md) defines component paths, predictor-rank evidence,
  scoring, CV metadata, selections, and exact selection/refit rules.
- [OOF diagnostics](../oof_diagnostics.md) describes split reuse, ordered out-of-fold estimates,
  repeated-validation coverage, and the `OOFReport` contract.
- [Model inspection](../model_inspection.md) describes fitted latent quantities, Π-PLS display
  factors, biplot coordinates, observation diagnostics, and direct response assessment.
- [Datasets and generators](datasets.md) documents packaged datasets, the validated dataset record,
  and the synthetic generator.
- [Reference datasets](../datasets.md) describes the packaged datasets and their provenance.
- [Troubleshooting](../troubleshooting.md) covers warnings, validation failures, lifecycle errors,
  numerical failures, copying behavior, and unexpectedly expensive searches.

Mathematical sections use $\mathbf{X}$ and $\mathbf{Y}$. Python follows the scikit-learn convention
`fit(X, y)`, where `y` may be either one-dimensional or a two-dimensional multivariate response
matrix.

The API returns numerical results for further analysis and visualization. The
[examples](../examples.md) illustrate how to plot these results with Matplotlib.
