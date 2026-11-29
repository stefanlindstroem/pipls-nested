"""Inspect a component path, select one pair, and fit synthetic Π-PLS."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# --8<-- [start:synthetic-imports]
from sklearn.model_selection import KFold

from pipls import PiPLSSearchCV
from pipls.component_path import ComponentPath, PredictorRankProfile
from pipls.datasets import make_synthetic_data
from pipls.inspection import PredictionDiagnostics, prediction_diagnostics
from pipls.selection import RankSearch

# --8<-- [end:synthetic-imports]

# --8<-- [start:generate-synthetic-data]
X, Y = make_synthetic_data(
    n_samples=180,
    n_features=8,
    n_targets=3,
    n_shared=2,
    n_predictor_specific=2,
    n_response_specific=1,
    noise=(0.2, 0.25),
    random_state=0,
)
X_train, X_test = X[:120], X[120:]
Y_train, Y_test = Y[:120], Y[120:]
# --8<-- [end:generate-synthetic-data]

# --8<-- [start:fit-synthetic-search]
cv = KFold(n_splits=5, shuffle=True, random_state=0)
search = PiPLSSearchCV(cv=cv, rank_selection=RankSearch(), refit=False).fit(X_train, Y_train)
# --8<-- [end:fit-synthetic-search]

# --8<-- [start:inspect-synthetic-component-path]
path = search.component_path_
# --8<-- [end:inspect-synthetic-component-path]

# --8<-- [start:choose-synthetic-selection]
selection = search.select(n_components=2)
# --8<-- [end:choose-synthetic-selection]

# --8<-- [start:inspect-synthetic-selected-evidence]
rank_profile = search.predictor_rank_profile(selection.n_components)
# --8<-- [end:inspect-synthetic-selected-evidence]

# --8<-- [start:refit-synthetic-model]
model = search.fit_selected(
    X_train,
    Y_train,
    selection=selection,
)
# --8<-- [end:refit-synthetic-model]

# --8<-- [start:evaluate-synthetic-predictions]
test_predictions = model.predict(X_test)
diagnostics = prediction_diagnostics(
    Y_test,
    test_predictions,
    prediction_kind="external",
)
# --8<-- [end:evaluate-synthetic-predictions]


def plot_component_path(path: ComponentPath) -> Figure:
    """Plot validation error against component count."""
    figure, axis = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
    axis.errorbar(
        path.n_components,
        path.mean_cv_mse,
        yerr=path.std_cv_mse,
        fmt="o-",
        color="tab:blue",
        ecolor="0.55",
        capsize=4,
    )
    axis.set_xlabel("Number of components")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_title(r"Synthetic $\Pi$-PLS component path")
    axis.set_xticks(path.n_components)
    upper = float(np.max(path.mean_cv_mse + path.std_cv_mse))
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    return figure


def plot_predictor_rank_profile(profile: PredictorRankProfile) -> Figure:
    """Plot conditional validation error and the selected predictor rank."""
    figure, axis = plt.subplots(figsize=(7.0, 4.5), layout="constrained")
    axis.errorbar(
        profile.predictor_rank,
        profile.mean_cv_mse,
        yerr=profile.std_cv_mse,
        fmt="o-",
        color="tab:blue",
        ecolor="0.55",
        capsize=4,
    )
    axis.scatter(
        [profile.selection.predictor_rank],
        [profile.selection.mean_cv_mse],
        marker="D",
        color="tab:orange",
        s=70,
        label=f"Selected rank: {profile.selection.predictor_rank}",
        zorder=3,
    )
    axis.set_xlabel("Predictor rank")
    axis.set_ylabel("Standardized CV-MSE (±1 SD)")
    axis.set_title(
        rf"Synthetic $\Pi$-PLS predictor-rank profile at "
        f"{profile.n_components} components"
    )
    axis.set_xticks(profile.predictor_rank)
    upper = float(np.max(profile.mean_cv_mse + profile.std_cv_mse))
    axis.set_ylim(0.0, max(1.0, 1.05 * upper))
    axis.set_axisbelow(True)
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    return figure


def plot_predicted_responses(
    diagnostics: PredictionDiagnostics,
) -> Figure:
    """Plot standardized observed and independently predicted responses."""
    observed = diagnostics.observed_standardized
    predicted = diagnostics.estimated_standardized
    lower = min(float(observed.min()), float(predicted.min()))
    upper = max(float(observed.max()), float(predicted.max()))
    margin = 0.05 * (upper - lower) if upper > lower else 1.0
    limits = (lower - margin, upper + margin)

    figure, axis = plt.subplots(figsize=(7.2, 5.4), layout="constrained")
    axis.plot(limits, limits, "--", color="0.5", linewidth=1.0, zorder=1)
    markers = ("o", "s", "^")
    colors = plt.get_cmap("tab10")
    for response in range(observed.shape[1]):
        axis.scatter(
            observed[:, response],
            predicted[:, response],
            label=f"y_{response:03d}",
            color=colors(response),
            marker=markers[response],
            s=30,
            alpha=0.8,
            linewidths=0.4,
            edgecolors="white",
            zorder=2,
        )
    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("Observed response (standardized)")
    axis.set_ylabel("Predicted response (standardized)")
    axis.set_title(
        "Observed versus predicted responses (independent test)"
        "\n"
        rf"Mean response-wise $R^2$ = {diagnostics.response_r2.mean():.2f}"
    )
    axis.set_axisbelow(True)
    axis.grid(alpha=0.2)
    axis.legend(title="Response", loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return figure


figures = {
    "component_path": plot_component_path(path),
    "predictor_rank_profile": plot_predictor_rank_profile(rank_profile),
    "observed_vs_predicted": plot_predicted_responses(diagnostics),
}

# The documentation renderer can override only the output location and format.
ANALYSIS_DIR = globals().get(
    "ANALYSIS_DIR", Path(__file__).resolve().parent / "results" / "synthetic_tutorial"
)
FIGURE_SUFFIX = globals().get("FIGURE_SUFFIX", ".pdf")
ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
metadata = {"Creator": "Pi-PLS repository", "Date": None} if FIGURE_SUFFIX == ".svg" else None
for name, figure in figures.items():
    figure.savefig(ANALYSIS_DIR / f"{name}{FIGURE_SUFFIX}", metadata=metadata)
    plt.close(figure)

print("Synthetic Π-PLS path-selection example")
print(f"Training data: X{X_train.shape}, Y{Y_train.shape}")
print(f"Independent test data: X{X_test.shape}, Y{Y_test.shape}")
print("Known latent structure: 2 shared and 2 predictor-specific directions")
print(
    "Selected fixed model: "
    f"n_components={selection.n_components}, "
    f"predictor_rank={selection.predictor_rank}"
)
print(f"External-test R^2: {model.score(X_test, Y_test):.3f}")
print("Response-wise external-test R^2:")
# --8<-- [start:inspect-synthetic-response-r2]
print(diagnostics.response_r2)
# --8<-- [end:inspect-synthetic-response-r2]
print(f"Wrote figures to {ANALYSIS_DIR}")
