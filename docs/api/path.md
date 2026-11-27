# PiPLSSearchCV

Use `PiPLSSearchCV` when either of the two Π-PLS rank controls is to be selected from data. The
search evaluates
admissible candidate configurations by cross-validation: `n_components` is the paired
latent-mode count $h$, and predictor rank is either an integer dimension or a fit-local EPV rule.
Use [`PiPLSRegression`](regression.md) when no CV-based selection is required.

`fit()` evaluates the search, selects a conditioned path row, and by default refits it on
the complete input. `best_estimator_` retains that model; `predict()` delegates to it and
`score()` uses the configured scorer. Set `refit=False` for evidence-only fitting.
`select()` inspects an immutable row, `fit_selected()` fits a fresh model without changing
the search. Native `cross_validate()` evaluates either estimator; `PiPLSOOFReport.from_cv_results()`
constructs scientific diagnostics.

Candidate-estimator settings such as scaling, response-subspace policy, solver choice, and random
state belong to the supplied `PiPLSRegression` estimator or terminal pipeline step. Search replaces
`n_components` and the applicable predictor-rank configuration on cloned candidates. An explicit search rank rule overrides the terminal estimator rule on a clone. With no search rule, the estimator rule is inherited. With `estimator=None`, fit-local `EPVRank()` is the default. The default component rule is `MinimumCVMSE()`.

Exact search-domain, predictor-rank-policy, scoring, validation, selection, provenance, and
computational contracts are defined in [Path and selection](../path_selection.md). Exact stored-split
reuse and OOF reporting contracts are defined in [OOF diagnostics](../oof_diagnostics.md).
Worked model-selection procedures belong to the [tutorials](../tutorials/synthetic.md) and
[examples](../examples.md).

::: pipls.PiPLSSearchCV
    options:
      members:
        - fit
        - select
        - fit_selected
        - predict
        - score
        - predictor_rank_profile

## Selection rules

Configuration-only objects; strategy-specific parameters belong to the corresponding rule.

::: pipls.selection.FixedRank
    options:
      members: false

::: pipls.selection.EPVRank
    options:
      members: false

::: pipls.selection.CVRank
    options:
      members: false

::: pipls.selection.FixedComponents
    options:
      members: false

::: pipls.selection.MinimumCVMSE
    options:
      members: false

::: pipls.selection.BestScore
    options:
      members: false
