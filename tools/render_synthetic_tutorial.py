"""Generate deterministic figures for the synthetic entry tutorial."""

from __future__ import annotations

import argparse
import hashlib
import json
import runpy
import shutil
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPOSITORY_ROOT / "src"
path_entry = str(SRC_DIR)
if path_entry not in sys.path:
    sys.path.insert(0, path_entry)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "pipls-synthetic-tutorial"
DEFAULT_OUTPUT_DIR = (
    REPOSITORY_ROOT / "docs" / "assets" / "generated" / "synthetic"
)
FIGURE_FILENAMES = (
    "component_path.svg",
    "selected_component_path.svg",
    "predictor_rank_profile.svg",
    "observed_vs_predicted.svg",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_synthetic_tutorial_assets(output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Generate the four synthetic tutorial figures and return the manifest path."""

    output_dir = output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    example = runpy.run_path(
        str(REPOSITORY_ROOT / "examples" / "02_synthetic_path_selection.py"),
        init_globals={"ANALYSIS_DIR": output_dir, "FIGURE_SUFFIX": ".svg"},
    )
    X, Y = example["X"], example["Y"]
    X_train, X_test = example["X_train"], example["X_test"]
    Y_test = example["Y_test"]
    search = example["search"]
    path = example["path"]
    selection = example["selection"]
    rank_profile = example["rank_profile"]
    model = example["model"]
    diagnostics = example["diagnostics"]

    manifest = {
        "schema_version": 1,
        "generator": {
            "name": "make_synthetic_data",
            "random_state": 0,
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "n_targets": Y.shape[1],
            "n_shared": 2,
            "n_predictor_specific": 2,
            "n_response_specific": 1,
        },
        "split": {
            "n_train": X_train.shape[0],
            "n_test": X_test.shape[0],
        },
        "analysis": {
            "chosen_n_components": selection.n_components,
            "chosen_predictor_rank": selection.predictor_rank,
            "search_method": search.rank_selection_.search_method,
            "search_is_exhaustive": search.search_is_exhaustive_,
            "max_predictor_rank": search.max_predictor_rank_,
            "evaluated_component_counts": path.n_components.tolist(),
            "evaluated_predictor_ranks": rank_profile.predictor_rank.tolist(),
            "prediction_kind": diagnostics.prediction_kind,
            "external_test_r2": model.score(X_test, Y_test),
        },
        "figures": [
            {"filename": filename, "sha256": _sha256(output_dir / filename)}
            for filename in FIGURE_FILENAMES
        ],
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory receiving the generated SVG files and manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = render_synthetic_tutorial_assets(args.output_dir)
    print(f"Wrote synthetic tutorial figures to {manifest.parent}")


if __name__ == "__main__":
    main()
