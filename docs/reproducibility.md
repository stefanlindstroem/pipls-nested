# Reproducibility

Π-PLS separates software reproducibility from model-fitting reproducibility. The repository provides
commands for validating the source tree, installed distributions, examples, and documentation; the
modeling API exposes the settings needed to repeat a fitted analysis. Repository-maintenance details
are kept in the root `CONTRIBUTING.md`.

## Software and distribution checks

A clean source checkout should support:

```bash
python -m pip install ".[dev]"
make check
make examples
make build
make dist-check
```

`make check` validates the numerical and API contracts. `make examples` runs the maintained
application workflows. `make build` creates the wheel and source distribution, while
`make dist-check` installs each built artifact in a clean environment and exercises the installed
package outside the repository checkout.

The executable real-data examples require the dedicated example dependencies when they are not
already installed through the development extra:

```bash
python -m pip install ".[examples]"
make examples
```

Synthetic generators expose explicit random-state controls. The
package-owned reference-data loaders require no optional dataframe dependency.

## Documentation reproducibility

Install the documentation dependencies and build or preview the site from a checkout:

```bash
python -m pip install ".[docs]"
make docs
```

Alternatively, use `make docs-serve` to preview the site or `make docs-figures` to regenerate only
the figures. Both site targets already regenerate the figures.

The Home comparison and maintained tutorial figures are generated from repository calculations
rather than committed image binaries. Their manifests record the inputs and selections needed to
check the generated assets, together with artifact hashes. Generated directories are ignored by
Git and removed by `make clean`.

For the stronger distribution check, run:

```bash
make docs-dist
```

This rebuilds the strict documentation site from a clean source distribution and verifies that the
inputs needed to regenerate the documented figures are included. Detailed maintainer workflows for
figure generation, packaging, and release validation are documented in `CONTRIBUTING.md`.

## Model-fitting reproducibility

Pi-PLS regression uses the full thin SVD without a random seed. Seed stochastic CV splitters
and pipeline transformers separately; the synthetic generator retains its integer-seed contract.

Centering and optional scaling are integral to `PiPLSRegression.fit`. The Boolean parameters
`scale_x` and `scale_y` independently control predictor and response scaling; both default to `True`.
`PiPLSSearchCV` clones the complete fixed estimator or supported pipeline inside every training fold,
so each candidate regression learns its fitted parameters only from that fold. The common search
domain is established from all training partitions and the complete search input; see
[Search domain](path_selection.md#search-bounds). A subsequent
`search.fit_selected(X, Y, ...)` call fits the selected component count on the complete supplied
training set. It retains a selected integer predictor rank or resolves the saved local rank policy
again, including the component-count adjustment. Different training data can therefore yield a
different rank under a local policy. Centering and any enabled estimator or pipeline scaling are
learned again from the supplied training data. Learned scaling must not be fitted globally before CV.

Record `response_subspace` as part of every model-fitting protocol. The package default
[`"cross_covariance"` response-subspace construction](theory.md#response-subspace-selection) is the
construction used in the [peer-reviewed companion publication](citation.md#companion-paper);
`"least_squares"` is a software extension outside that publication. `PiPLSSearchCV` clones this
setting unchanged and does not search over it automatically. When comparing the two policies,
materialize one validation protocol and reuse the same split indices for both searches so that
differences are not confounded with resampling variation. Record the policy together with scaling,
rank-search policy, component-selection rule, and random seeds.

The quick-start example uses the package defaults: exhaustive rank search and unshuffled
five-fold CV. To reproduce an analysis that uses EPV, explicitly specify `rank_selection=EPVRank(...)`
and record its parameters. To reproduce the companion paper's rank convention, resolve
EPV before CV with [`with_fixed_rank()`](path_selection.md#fixing-a-predictor-rank-policy).
Record the reference dataset dimensions, policy parameters and resulting prescribed rank.
The other maintained
examples using a single five-fold partition use `KFold(n_splits=5, shuffle=True, random_state=0)`.
The complete Pulp workflow uses ten seeded repetitions of five-fold CV at both selection and
assessment levels. Every stochastic maintained CV protocol has an explicit seed.

## Synthetic validation

`pipls.datasets` provides a deterministic latent-structure generator with known shared,
predictor-specific, and response-specific components. The
[Datasets and generators API](api/datasets.md#synthetic-generator) defines the Gaussian latent
distribution and seeded generator contract.

Scientific comparison studies, large simulation grids, paper-only comparators, and manuscript
figure or table orchestration remain downstream assets that pin a released package version. The
package test suite protects maintained numerical and API contracts directly.

## Reference datasets

[Pulp](datasets.md#pulp-real-data-integration),
[Sugarcane](datasets.md#sugarcane-spectral-integration), and
[Tobacco](datasets.md#tobacco-spectral-integration) are canonical package resources under
`src/pipls/_data/<dataset>/` and are included in built distributions. Their named loaders return the
packaged matrices without learned preprocessing.

The [dataset documentation](datasets.md) gives the original-source citation, licensing, adaptation,
dimensions, and raw-resource layout for each dataset. Package-resource tests verify the distributed
resources and canonical numeric arrays; metadata supports provenance and review but is not required
when users supply their own `X` and `Y`.

## Scope of reproducibility

The repository validates the installable package, its documented datasets, and its maintained
examples. Application-specific studies may add their own simulations, comparators, tables, and
figures without changing the package reproducibility contract.
