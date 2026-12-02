# Π-PLS: A compact and interpretable model with paired latent directions

[![Tests](https://github.com/stefanlindstroem/pipls-nested/actions/workflows/tests.yml/badge.svg)](https://github.com/stefanlindstroem/pipls-nested/actions/workflows/tests.yml)
[![Documentation](https://github.com/stefanlindstroem/pipls-nested/actions/workflows/documentation.yml/badge.svg)](https://github.com/stefanlindstroem/pipls-nested/actions/workflows/documentation.yml)
[![Python ≥3.10](https://img.shields.io/badge/Python-%E2%89%A53.10-3776AB?logo=python&logoColor=white)](docs/compatibility.md)
[![License: BSD 3-Clause](https://img.shields.io/badge/License-BSD%203--Clause-4C1.svg)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-article-109913.svg)](https://doi.org/10.1016/j.compchemeng.2026.109913)

## Overview

**Panoramic partial least squares (Π-PLS)** is a data-driven multivariate regression method for
predicting multiple responses from correlated, potentially high-dimensional predictors. It is
particularly suited to process data, where it can support both property prediction and
interpretation of predictor–response relationships. `pipls` provides a scikit-learn-style Python
implementation for model selection, prediction, and interpretation.

In the synthetic experiments and real-world datasets examined in the companion paper, Π-PLS
often achieved competitive prediction with fewer components than standard PLS. It was not
uniformly the lowest-error estimator. Each latent mode links one predictor direction to
one response direction through a non-negative coupling strength, supporting both prediction and
direct, mode-wise interpretation.

![PiPLS fitted geometry: predictor variables combine into predictor directions, each predictor direction is paired one-to-one with a response direction through a scalar dilation, and the response directions combine into estimated responses.](docs/assets/figures/pipls_model_overview.svg)

## Why Π-PLS?

- **Prediction and interpretation in one structure.** In centered, optionally scaled coordinates,
  the factorization
  $\widehat{\mathbf{Y}}=\mathbf{X}\mathbf{P}\mathbf{D}\mathbf{Q}^{\top}$ provides both the
  prediction model and the basis for examining predictor directions, response directions, mode
  strengths, and regression coefficients.
- **Compact representation.** Π-PLS expresses the predictive relationship through a smaller set
  of paired latent modes.
- **Direct mode-wise interpretation.** Each latent mode links one predictor direction to one
  response direction through a non-negative coupling strength, making the fitted relationship easy
  to inspect mode by mode.

## How it works

1. **Retain a predictor panorama.** An SVD of the predictor matrix $\mathbf{X}$ defines a
   rank-controlled predictor basis $\boldsymbol{\Pi}$ and the corresponding retained scores
   $\mathbf{Z}=\mathbf{X}\boldsymbol{\Pi}$, where $r_\Pi$ controls the dimension of the retained
   predictor representation.
2. **Identify the response-linked latent relation.** The default construction identifies an
   $h$-dimensional response subspace from the cross-covariance between $\mathbf{Z}$ and
   $\mathbf{Y}$, then estimates the reduced regression map by least squares.
3. **Form paired latent modes.** Diagonalizing that map produces orthonormal predictor directions
   $\mathbf{P}$, orthonormal response directions $\mathbf{Q}$, and the non-negative diagonal
   coupling matrix $\mathbf{D}$.

The two structural dimensions satisfy $h \leq r_\Pi$, where $r_\Pi$ governs the breadth of the retained
predictor representation, while $h$ is the component count, i.e., the size of the final paired
model. The [theory overview](docs/theory.md) gives the complete derivation.

`PiPLSRegression` fits prescribed values of both dimensions. By default, `PiPLSSearchCV`
selects both dimensions by cross-validation over the full feasible integer domain.
Alternative rank policies, including the sample-size-based `EPVRank`, must be requested
explicitly. The search also supports rank search at a prescribed component count.

## Documentation

Development of the `pipls` package continues in `pipls-nested` from version 0.2.0.
The original [repository](https://github.com/stefanlindstroem/pipls) retains the earlier
implementation associated with the companion article.

The [rendered documentation](https://stefanlindstroem.github.io/pipls-nested/) covers installation,
model selection, validation, prediction, interpretation, theory, and the public API. New users can
begin with the installation guide and quick-start tutorial, then move to the complete examples and
reference material.

- [Installation](docs/installation.md) — create an isolated environment and install the package.
- [Quick start](docs/tutorials/quick_start.md) — move from an included dataset to a fitted model and
  prediction diagnostics.
- [Tutorials and examples](docs/examples.md) — follow complete workflows for model selection,
  validation, and interpretation.
- [Theory](docs/theory.md) — study the mathematical construction and paired latent modes.
- [API reference](docs/api/index.md) — inspect the public estimator, search, dataset, and result
  interfaces.

## Contributing and development

We welcome contributions and feedback. Before submitting a substantial change, please
[open an issue](https://github.com/stefanlindstroem/pipls-nested/issues) or
[start a discussion](https://github.com/stefanlindstroem/pipls-nested/discussions) so that the
proposal can be reviewed and coordinated. Pull requests should link to the corresponding issue or
discussion.

Π-PLS is developed using a structured, human-guided workflow with LLM assistance. Human maintainers
retain responsibility for scientific and software decisions, and all LLM-assisted changes are
reviewed and validated before inclusion. See [CONTRIBUTING.md](CONTRIBUTING.md) for contributor
guidance; coding assistants working in a Git checkout should begin with
[`AGENTS.md`](https://github.com/stefanlindstroem/pipls-nested/blob/main/AGENTS.md).

## Citation and license

If you use Π-PLS, please cite the companion article as described in the
[citation guide](docs/citation.md);
[`CITATION.cff`](CITATION.cff) provides the same citation in
machine-readable form. Π-PLS is distributed under the [BSD 3-Clause License](LICENSE). Included
reference datasets retain their own licensing and attribution terms.
