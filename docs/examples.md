# Examples

The six numbered examples illustrate automatic and manual model selection, method comparison,
and complete real-data analyses. Each script provides an executable workflow with its numerical
settings, results and figures. Choose an example according to the task you wish to perform.

For the underlying API, see the [path-selection reference](api/path.md). For the packaged real
datasets and their provenance, see the [dataset guide](datasets.md).

## Choose an example

1. **`01_pulp_quick_start.py` — automatic model selection.** Select and fit a model using the
   default settings, and inspect fitted responses on [Pulp](datasets.md#pulp-real-data-integration).
   See the [quick-start tutorial](tutorials/quick_start.md).

2. **`02_synthetic_path_selection.py` — manual model selection.** Examine the component path,
   choose the component count, and inspect the conditional predictor-rank profile. Fit the selected
   model and assess its predictions on independent test data. See the
   [synthetic tutorial](tutorials/synthetic.md).

3. **`03_pls_path_comparison.py` — method comparison.** Compare the component paths of the two Π-PLS
   response-subspace policies and ordinary PLS using the same cross-validation splits. See
   [Compare response-subspace policies](#compare-response-subspace-policies).

4. **`04_pulp_real_data.py` — complete real-data analysis.** Use exhaustive predictor-rank search,
   choose a parsimonious component count, assess predictive performance by conditional nested CV,
   and interpret the final model. The [Pulp tutorial](tutorials/pulp.md) follows this example,
   which generates all its figures.

5. **`05_sugarcane_real_data.py` — spectral regression with an EPV rank policy.** Select the predictor
   rank using an explicit fit-local `EPVRank` policy and the component count using CV-MSE. Inspect selection-conditioned CV
   diagnostics at the selected dimensions and interpret the retained predictor directions on
   [Sugarcane](datasets.md#sugarcane-spectral-integration). See the
   [EPV policy](path_selection.md#epv-policy) and the distinct roles of
   [predictor rank and component count](theory.md#interpretation-of-the-ranks).

6. **`06_tobacco_real_data.py` — spectral regression with CV-based rank selection.** Use separate
   20% relative tolerances for predictor-rank and component selection to favor smaller structural
   dimensions within the respective CV-MSE thresholds. Inspect selection-conditioned CV diagnostics
   and interpret the final model on [Tobacco](datasets.md#tobacco-spectral-integration). See
   [component selection](path_selection.md#search-owned-selection-rules).

## Compare response-subspace policies {#compare-response-subspace-policies}

Example 03 compares the default `"cross_covariance"` Π-PLS policy, the `"least_squares"` software
extension, and ordinary PLS while holding the validation splits fixed. It uses the three packaged
real datasets and one deliberately difficult synthetic case. Both Π-PLS constructions use
`RankSearch` to select the predictor rank at each component count (exhaustive for Pulp and
the synthetic case, adaptive for Sugarcane and Tobacco). Ordinary PLS is evaluated at the same
component counts as Π-PLS, allowing a comparison of CV-MSE at equal component counts.

The two Π-PLS constructions are described under
[Response-subspace selection](theory.md#response-subspace-selection). Cross-covariance is the
construction in the [companion paper](citation.md#companion-paper); least squares is a software
extension.

## Complete real-data analyses {#complete-real-data-analyses}

Pulp uses repeated nested CV to assess predictor-rank selection at the prescribed component count.
Sugarcane and Tobacco reuse their shuffled five-fold search partitions for selection-conditioned
CV diagnostics. All three examples interpret the final model fitted to the entire dataset.
The spectral plots use increasing wavelength for Sugarcane and decreasing wavenumber for Tobacco.
Dataset sources, licenses and preparation are documented in the [dataset guide](datasets.md).

## Run the examples

From the repository root:

```bash
python -m pip install ".[examples]"
python examples/01_pulp_quick_start.py
```

Generated files are written below `examples/results/`. The documentation figures for the quick-start,
synthetic and Pulp tutorials are generated from the corresponding executable examples. Run all six
examples with:

```bash
make examples
```

Use `make check` for package qualification and `make examples` for the application workflows.

Component paths and selection-conditioned CV reports provide evidence for model development.
Nested CV reports assess the selection steps repeated within each outer training partition.
Independent predictive assessment requires all data-dependent choices to be made without the
assessed observations. The Pulp assessment is conditional on the component count chosen using
all observations. Applications with grouped, temporal, or otherwise structured data should supply
an appropriate splitter. See [Path and selection](path_selection.md) for search and selection
contracts and [OOF diagnostics](oof_diagnostics.md) for nested and selection-conditioned CV reporting.
