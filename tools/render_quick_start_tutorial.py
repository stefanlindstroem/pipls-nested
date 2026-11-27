"""Generate the deterministic fitted-value figure for the Pulp quick start."""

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
matplotlib.rcParams["svg.hashsalt"] = "pipls-quick-start-tutorial"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "docs" / "assets" / "generated" / "quick_start"
FIGURE_FILENAMES = ("observed_vs_fitted.svg",)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def render_quick_start_tutorial_assets(output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Generate the quick-start figure and return the semantic manifest path."""

    output_dir = output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    figure_path = output_dir / FIGURE_FILENAMES[0]
    example = runpy.run_path(
        str(REPOSITORY_ROOT / "examples" / "01_pulp_quick_start.py"),
        init_globals={"OUTPUT_PATH": figure_path},
    )
    data = example["data"]
    search = example["search"]
    model = example["model"]
    diagnostics = example["diagnostics"]
    mean_standardized_rmse = example["mean_standardized_rmse"]

    manifest = {
        "schema_version": 1,
        "dataset": {
            "id": data.metadata["dataset"]["id"],
            "version": data.metadata["dataset"]["version"],
        },
        "analysis": {
            "selected_n_components": model.n_components,
            "selected_predictor_rank": model.predictor_rank_,
            "rank_selection": type(search.rank_selection_).__name__,
            "search_is_exhaustive": search.search_is_exhaustive_,
            "max_predictor_rank": search.max_predictor_rank_,
            "prediction_kind": diagnostics.prediction_kind,
            "mean_standardized_rmse": mean_standardized_rmse,
        },
        "figures": [
            {
                "filename": figure_path.name,
                "sha256": _sha256(figure_path),
            }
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
        help="Directory receiving the generated SVG and manifest.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    manifest = render_quick_start_tutorial_assets(args.output_dir)
    print(f"Wrote quick-start tutorial figure to {manifest.parent}")


if __name__ == "__main__":
    main()
