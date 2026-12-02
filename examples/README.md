# Examples

For ordinary use, Π-PLS follows the familiar PLS component-selection workflow: scan
`n_components` by cross-validation and inspect CV-MSE against that count. The resulting
table or curve is the component path. Π-PLS resolves its retained predictor rank conditionally for
each component count, so most workflows can treat `n_components` as the main structural dimension.
A clear elbow or plateau can motivate a component count; when no clear elbow is present, explicit
relative tolerances provide a transparent parsimony policy. Example 06 demonstrates separate 20%
predictor-rank and component-count tolerances. See the
[component-path discussion](../docs/path_selection.md#search-owned-selection-rules) and the
[served example catalogue](../docs/examples.md). For the
mathematical construction, see `docs/theory.md`.

The examples are arranged by user task. Each numbered script is self-contained: it explains its
data, purpose, and printed or written results without
assuming familiarity with a publication. Start with the package-owned Pulp quick start, then move
to synthetic data, explicit comparison, or the complete real-data workflows. The complete
workflows are intentionally more extensive than ordinary estimator use. Read their modeling
sections first; the longer Matplotlib rendering sections follow.

## Start here

- `01_pulp_quick_start.py`: the shortest installed-data workflow. It loads Pulp through
  `load_pulp()`, evaluates the full feasible integer domain with the default exhaustive search,
  applies the minimum-CV-MSE rule through
  automatic refitting, and combines all standardized observed and fitted responses in one plot. The plotted
  values describe full-data calibration fit, not OOF validation.
- `02_synthetic_path_selection.py`: the short manual-selection workflow. It generates independent
  synthetic train/test data, evaluates and first inspects the unselected component path, chooses a
  component count and creates one selection, inspects the conditional predictor-rank profile,
  refits that selection, and writes three PDF figures including
  independent-test response assessment.

Run the quick start with:

```bash
python -m pip install -e ".[examples]"
PYTHONPATH=src MPLBACKEND=Agg python examples/01_pulp_quick_start.py
```

The script writes `examples/results/pulp_quick_start.pdf`. The package loader provides the
matrices and documentary labels, while the plot uses observed and fitted responses in
model coordinates.

Example 01 intentionally uses the default `cv=5` to keep the first complete search and refit simple. Maintained analytical examples that use one ordinary five-fold regression partition
construct `KFold(n_splits=5, shuffle=True, random_state=0)` explicitly. Example 04 instead uses
`RepeatedKFold(n_splits=5, n_repeats=10, random_state=0)` for the complete Pulp analysis. The fixed
seed makes these analyses reproducible while preventing row order from defining the folds.

## Explicit comparison

- `03_pls_path_comparison.py`: the explicit PLS-family component-path comparison for Pulp,
  Sugarcane, Tobacco, and one deterministic near-saturated synthetic stress case. Each case
  materializes one shuffled five-fold protocol and reuses those exact splits for separate Π-PLS
  searches with `response_subspace="cross_covariance"` and `response_subspace="least_squares"`,
  plus ordinary PLS. Pulp and the synthetic case use exhaustive predictor-rank coverage; the
  higher-dimensional Sugarcane and Tobacco searches request adaptive coverage explicitly.
  Cross-covariance is the peer-reviewed Π-PLS default, whereas least squares is an RRR-inspired
  software extension outside the peer-reviewed publication. The workflow fits no final model.
  Run only the exploratory synthetic branch with
  `python examples/03_pls_path_comparison.py --dataset synthetic_stress`.

Grouped and temporal validation require application-specific sampling semantics and remain in
`docs/path_selection.md#cross-validation-protocols-and-metadata`.

## Complete Pi-PLS reference workflows

- `04_pulp_real_data.py`: showcase exhaustive predictor-rank search, manual component
  selection, nested CV diagnostics, and full-data model interpretation.
  Nested assessment fixes the prescribed component count and repeats rank
  selection within each outer training partition. Factors use TI-positive orientation.
- `05_sugarcane_real_data.py`: explicit fit-local `EPVRank(5)`, automatic minimum-CV-MSE component
  selection, selection-conditioned CV, and wavelength-aware interpretation.
- `06_tobacco_real_data.py`: adaptive `RankSearch` with full predictor SVD and separate 20%
  rank and component tolerances, with selection-conditioned CV diagnostics. The full-data search supplies the rank and component threshold
  figures, spectral interpretation, response pagination and observation diagnostics.

Both spectral examples use one shuffled five-fold partition (seed 0) and reuse the stored
search splits for inexpensive, selection-conditioned CV diagnostics. These diagnostics are not
independent post-selection assessments. Examples 04–06 express observed and OOF responses
in the final fitted model's coordinates for display; foldwise CV-MSE retains its training-fold
response weighting. See the [EPV policy](../docs/path_selection.md#epv-policy)
and [selection rules](../docs/path_selection.md#search-owned-selection-rules).
Examples 04–06 use the fitted decomposition directly and apply consistent paired signs to
factor, score and loading displays without modifying the model. Pulp anchors to positive TI;
the spectral examples anchor to the first largest-magnitude predictor entry.
Sugarcane writes `component_path.pdf`, `pipls_factors.pdf`, `latent_structure.pdf`,
`coefficients.pdf`, and `prediction_diagnostics.pdf`. Tobacco writes those five figures plus
`predictor_rank_profile.pdf`. Pulp writes twelve single-chart PDFs in `examples/results/pulp_post_analysis/`:
`search_domain.pdf`, `component_path.pdf`, `predictor_rank_profile.pdf`,
`observed_vs_predicted.pdf`, `residuals_vs_predicted.pdf`, `oof_response_r2.pdf`,
`final_fit_observed_vs_predicted.pdf`, `final_fit_r2.pdf`, `final_fit_residual_distribution.pdf`,
`biplot.pdf`, `predictor_directions.pdf`, and `weighted_response_directions.pdf`.
The search-domain figure is shown in [Path and selection](../docs/path_selection.md#search-bounds);
the other eleven figures are shown in the [Pulp tutorial](../docs/tutorials/pulp.md). For Tobacco,
`prediction_diagnostics.pdf` and `coefficients.pdf` each contain three source-order response pages.
`make examples` runs every numbered example in filename order, including the slower real-data
workflows and the four-case three-way PLS-family comparison. It remains separate from `make check`.

## Example support module

The Π-PLS-versus-PLS comparison workflow imports one implementation helper from
`examples/_support/`:

- `pls_component_path.py`: immutable ordinary-PLS path evaluation for example 03.

Example 03 owns the Matplotlib comparison figures directly. Pulp, Sugarcane, Tobacco, and the
synthetic stress case import no comparison helper. Examples 04--06 share only the example-local
`metric_plotting.py` y-limit contract for response-wise $R^2$ bars; their plot composition remains
caller-owned. Reusable numerical inspection belongs in `pipls.inspection`; every maintained figure
is rendered directly from immutable arrays with ordinary Matplotlib, including Pulp biplot
predictor-arrow annotations.

## Real-data workflow contract

Pulp, Sugarcane, and Tobacco are package-owned, and every maintained consumer uses the
corresponding named loader:

```python
data = load_sugarcane()
X, Y = data.X, data.Y
wavelengths = np.asarray(data.feature_names, dtype=np.float64)
response_names = list(data.target_names)
```

The Tobacco workflow uses the same pattern for its decreasing wavenumber axis. Users whose arrays do
not carry labels can supply equivalent coordinates and names from a schema, laboratory information
system, or other domain metadata. The package inspection API does not invent scientific variable
names.

Example 03 keeps both Π-PLS response-policy paths and the ordinary-PLS path in memory and creates
three overlaid comparison paths per dataset. It does not select a final model or estimate
post-selection performance. Example 02 instead uses an independent test partition after manual
selection on the training data alone.

Pulp is the canonical exploratory tutorial workflow. It uses exhaustive search, manual component
selection, repeated nested CV and final refitting, with ten repeated five-fold inner and outer
partitions. Nested assessment repeats only predictor-rank selection at the manually prescribed
count and does not remove bias from a count chosen using the full dataset.

The spectral examples instead fit a final model with `search.fit(X, Y)` and use
native `cross_validate(search.best_estimator_, X, Y, cv=search.cv_splits_, ...)` for selection-conditioned
CV diagnostics. Both examples hold the selected component count and final integer predictor
rank fixed during this assessment. Sugarcane resolves EPV ranks within the original search and
its full-data refit. See [OOF diagnostics](../docs/oof_diagnostics.md).

Full-data factor, score, loading, and coefficient figures are interpretive. Response estimate and
residual figures retain explicit provenance. Numbered examples render their figures directly from in-memory
analysis results. Sugarcane derives its strictly increasing wavelength
coordinate from `data.feature_names`. Tobacco derives its decreasing wavenumber coordinate and all
thirteen source-order response names from the same immutable dataset result. Generated files under
`examples/results/` are ignored by Git.

## Output directories

`examples/results/`, the synthetic-tutorial and PLS-path-comparison directories, and the Pulp,
Sugarcane, and Tobacco post-analysis subdirectories are tracked with placeholder files and shipped
in the source distribution. The examples therefore write directly to known destinations and do not
contain directory-creation code. Generated PDF files remain ignored, and `make clean` removes them
while preserving the tracked directory structure.
