# Decision 0146: CV-MSE tolerance selection and split-SD reporting

## Status

Accepted and implemented. The active API uses tolerance-based minimum-CV-MSE selection and
descriptive split SD.

[Decision 0166](0166-compositional-selection-and-nested-validation.md) defines current policy
configuration and selection/refitting interfaces. This decision retains the tolerance contract.

## Context

Before this transition, the component-path API supported a fold-based SE rule. It derived a
standard error from the population standard deviation of the realized split losses and used the
minimum-CV-MSE row plus one such standard error as a component-count threshold. This is a familiar
heuristic for one ordinary cross-validation partition, but its uncertainty interpretation becomes
increasingly weak when a splitter materializes repeated folds. For example, repeated five-fold CV
with ten repetitions produces 50 correlated validation results rather than 50 independent
replicates. Treating the split count as independent evidence can make the threshold artificially
narrow.

The package must support several operating modes without making the API depend on how many
repetitions happen to be available. It also needs a computationally transparent route: repetitions
should improve the stability of mean candidate performance and OOF predictions, while selection
should not require a fragile estimate of the standard error of correlated CV results.

The existing `minimum_cv_mse` rule already provides the appropriate basis. The missing capability is
an explicit user-controlled tolerance that trades a bounded increase in observed mean CV-MSE for a
smaller component count. Split-to-split variability remains useful in plots, but it should be
reported descriptively as a standard deviation rather than used as an inferential selection
threshold.

## Decision

### Aggregate every materialized validation split equally

For component-path row $h$, let $M_{jh}$ denote the response-standardized validation MSE on
materialized split $j$, for $j=1,\ldots,J$. The path statistics are

\begin{equation}
M_h
=
\frac{1}{J}
\sum_{j=1}^{J} M_{jh}
\end{equation}

and

\begin{equation}
S_h
=
\sqrt{
\frac{1}{J}
\sum_{j=1}^{J}
\left(M_{jh}-M_h\right)^2
}.
\end{equation}

Thus `mean_cv_mse` is the arithmetic mean over all materialized split losses and `std_cv_mse` is
the population standard deviation over those same losses (`ddof=0`). When repeated $K$-fold CV is
used, all $K R$ split losses enter these quantities equally.

The SD is descriptive. Maintained figures label it as:

> Mean CV-MSE ± SD across validation splits.

It is not a standard error, confidence interval, or model-selection threshold.

### Select by minimum CV-MSE with two tolerances

Let

\begin{equation}
M_{\min}=\min_h M_h.
\end{equation}

A component-path row qualifies only when both conditions hold:

\begin{equation}
M_h \leq \left(1+\delta_{\mathrm{rel}}\right)M_{\min}
\end{equation}

and

\begin{equation}
M_h \leq M_{\min}+\delta_{\mathrm{abs}}.
\end{equation}

Equivalently, the effective threshold is

\begin{equation}
T
=
\min\left[
\left(1+\delta_{\mathrm{rel}}\right)M_{\min},
M_{\min}+\delta_{\mathrm{abs}}
\right].
\end{equation}

The rule selects the smallest evaluated component count satisfying `mean_cv_mse <= T`. The selected
row retains its associated integer-rank or local-policy evidence. Decision 0148 defines
how optimized ranks are tolerance-conditioned before this component path is formed. The path remains
ordered by ascending component count, so the first qualifying row is the selected row.

The tolerances are parameters of `MinimumCVMSE`, used as the search component-selection rule
or supplied to `select(component_selection=...)` on an evaluated path. Pass the resulting
`Selection` to `fit_selected()`; refitting does not accept separate tolerance arguments.

`relative_tolerance=None` resolves to

```python
sqrt(np.finfo(np.float64).eps)
```

which is approximately $1.49\times10^{-8}$. This default treats floating-point-scale differences as
numerically equivalent without introducing substantive parsimony. A user requests a meaningful
tradeoff explicitly, for example `relative_tolerance=0.10`.

`absolute_tolerance=np.inf` disables the absolute cap by default. A finite absolute tolerance may be
supplied when the user wants both a relative and an absolute restriction. Maintained examples need
not demonstrate the absolute option; public documentation must state its semantics.

Relative tolerance must be finite and nonnegative. Absolute tolerance must be nonnegative and may
be positive infinity. NaN and negative infinity are invalid. Nondefault tolerance requests apply
only to `MinimumCVMSE`.

### Retain complete selection provenance

A tolerance-based minimum-CV-MSE selection retains:

```python
selection.relative_tolerance
selection.absolute_tolerance
selection.reference_minimum
selection.cv_mse_threshold
```

The stored tolerance values are the resolved numeric values. `reference_minimum` is the exact
minimum-CV-MSE path row used to form the threshold and must not contain nested component-count
tolerance provenance. Under Decision 0148 it retains independent predictor-rank evidence when the
path policy is optimized. `cv_mse_threshold` is derived from the reference minimum and the two
component-count tolerances; it is not stored as independent state.

Manual component-count selections and `BestScore` selections do not carry tolerance
provenance.

### Keep the one-standard-error surface retired

The public and private one-standard-error surface is removed:

```text
rule="one_standard_error"
cv_mse_standard_error
one_standard_error_threshold
_select_one_standard_error()
```

No compatibility alias is retained. Historical decisions and changelog entries may keep
historically accurate wording.

### Repeated CV and assessment

All repeated inner splits contribute equally to path means and population SD. Repetition does
not justify an independent-sample standard error. Native outer assessment and report
aggregation belong to [0167](0167-native-validation-and-report-construction.md); maintained
workflow ownership belongs to [0165](0165-selection-evidence-and-oof-diagnostic-boundary.md).

## Consequences

Selection is defined by observed mean predictive error plus explicit user tolerances rather than an
uncertain SE heuristic. The same API works for one fold partition, repeated CV, and compatible
custom split iterables. SD error bars remain useful descriptive evidence without implying
independent resamples. The default remains practically minimum-CV-MSE selection, while users can
request transparent parsimony through relative tolerance and optionally impose an absolute cap.
