"""Fit Π-PLS on the package-owned Pulp data and plot fitted responses."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

# --8<-- [start:load-pulp-data]
from sklearn.metrics import r2_score

from pipls import PiPLSSearchCV
from pipls.datasets import load_pulp

data = load_pulp()
X, Y = data.X, data.Y
# --8<-- [end:load-pulp-data]

# --8<-- [start:fit-selected-pulp-model]
search = PiPLSSearchCV().fit(X, Y)
model = search.best_estimator_
# --8<-- [end:fit-selected-pulp-model]

# --8<-- [start:fitted-response-diagnostics]
Y_fitted = model.predict(X)
Y_cs = (Y - model.y_mean_) / model.y_scale_
Y_fitted_cs = (Y_fitted - model.y_mean_) / model.y_scale_
response_r2 = r2_score(Y, Y_fitted, multioutput="raw_values")
# --8<-- [end:fitted-response-diagnostics]


def plot_fitted_responses(
    observed: np.ndarray,
    fitted: np.ndarray,
    response_r2: np.ndarray,
    response_names: tuple[str, ...],
) -> Figure:
    """Plot observed and fitted Pulp responses in model coordinates."""
    lower = min(float(observed.min()), float(fitted.min()))
    upper = max(float(observed.max()), float(fitted.max()))
    margin = 0.05 * (upper - lower) if upper > lower else 1.0
    limits = (lower - margin, upper + margin)

    figure, axis = plt.subplots(figsize=(7.2, 5.4), layout="constrained")
    axis.plot(limits, limits, "--", color="0.5", linewidth=1.0, zorder=1)
    markers = ("o", "s", "^", "D", "v", "P", "X", "<")
    colors = plt.get_cmap("tab10")
    for response, name in enumerate(response_names):
        axis.scatter(
            observed[:, response],
            fitted[:, response],
            label=name,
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
    axis.set_xlabel("Observed response (model coordinates)")
    axis.set_ylabel("Fitted response (model coordinates)")
    axis.set_title(
        rf"Observed versus fitted responses: Pulp $\Pi$-PLS"
        "\n"
        rf"Mean response-wise $R^2$ = {response_r2.mean():.2f}"
    )
    axis.set_axisbelow(True)
    axis.grid(alpha=0.2)
    axis.legend(title="Response", loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    return figure


figure = plot_fitted_responses(Y_cs, Y_fitted_cs, response_r2, data.target_names)

# The documentation renderer supplies an SVG path; ordinary runs produce PDF.
output_path = globals().get(
    "OUTPUT_PATH", Path(__file__).resolve().parent / "results" / "pulp_quick_start.pdf"
)
output_path.parent.mkdir(parents=True, exist_ok=True)
metadata = {"Creator": "Pi-PLS repository", "Date": None} if output_path.suffix == ".svg" else None
figure.savefig(output_path, metadata=metadata)
plt.close(figure)

print(
    "Selected model: "
    f"n_components={model.n_components}, predictor_rank={model.predictor_rank_}"
)
print(f"Mean response-wise fitted R^2: {response_r2.mean():.3f}")
print(f"Wrote figure to {output_path}")
