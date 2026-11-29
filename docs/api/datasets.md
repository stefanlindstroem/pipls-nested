# Datasets and generators

`pipls.datasets` provides three packaged real-data loaders, a validated dataset record, and a
deterministic synthetic generator. For your own data, pass arrays or data frames directly
to `fit(X, y)`.

## Packaged datasets

The package includes Pulp, Sugarcane, and Tobacco as installed resources. The loaders read the
packaged matrices directly, without network access or preprocessing. [Reference
datasets](../datasets.md) describes their provenance, licensing, adaptation, and dimensions.

::: pipls.datasets.load_pulp
    options:
      members: false

::: pipls.datasets.load_sugarcane
    options:
      members: false

::: pipls.datasets.load_tobacco
    options:
      members: false

## Synthetic generator

The generator distinguishes three latent roles. Its data model for the raw, uncentered and
unscaled matrices $\mathbf{X}_\mathrm{u}$ and $\mathbf{Y}_\mathrm{u}$ is

\begin{equation}
\mathbf{X}_\mathrm{u}
=
\boldsymbol{\Lambda}_{\mathrm{p}}\mathbf{L}_{\mathrm{p}}
+
\boldsymbol{\Lambda}_{\mathrm{s}}\mathbf{L}_{\mathrm{sp}}
+
\boldsymbol{\varepsilon}_{\mathrm{X}},
\qquad
\mathbf{Y}_\mathrm{u}
=
\boldsymbol{\Lambda}_{\mathrm{s}}\mathbf{L}_{\mathrm{sr}}
+
\boldsymbol{\Lambda}_{\mathrm{r}}\mathbf{L}_{\mathrm{r}}
+
\boldsymbol{\varepsilon}_{\mathrm{Y}}.
\end{equation}

Predictor-specific directions contribute to the predictor block, shared directions contribute to
both blocks, and response-specific directions contribute to the response block. Independent noise
is added to both blocks.

![Latent roles in the synthetic generator: predictor-specific variation contributes only to the raw predictor matrix, shared variation contributes to both raw matrices, and response-specific variation contributes only to the raw response matrix.](../assets/figures/latent_geometry_generator.svg){ style="width: 100%; height: auto;" }

`n_predictor_specific`, `n_shared`, and `n_response_specific` set the three latent dimensions.
Every latent-score and loading entry is an independent standard-normal draw. Predictor and
response noise entries are independent Gaussian draws with the requested standard deviations.
The generator returns the raw sums in the equation above, preserving the sampled scores,
loadings, and noise magnitudes without additional transformations.

`make_synthetic_data()` returns the generated `X` and `Y` arrays. A fixed `random_state` and
identical arguments reproduce the same arrays for a given package implementation. The internal
random draw order may change between implementations. The [synthetic
tutorial](../tutorials/synthetic.md) shows a worked train/test analysis using an explicit row
split.

::: pipls.datasets.make_synthetic_data
    options:
      members: false

## Dataset container

::: pipls.datasets.PiPLSDataset
    options:
      members:
        - n_samples
        - n_features
        - n_targets
