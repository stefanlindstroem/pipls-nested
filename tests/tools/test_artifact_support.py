from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

import pytest

from tools._artifact_support import (
    clean_subprocess_environment,
    safe_extract_sdist,
    single_artifact,
    source_distribution_environment,
)


def _write_tar(archive_path: Path, members: dict[str, bytes]) -> None:
    with tarfile.open(archive_path, mode="w:gz") as archive:
        for name, content in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))


def test_clean_subprocess_environment_removes_python_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PYTHONHOME", "/tmp/python-home")
    monkeypatch.setenv("PYTHONPATH", "/tmp/python-path")
    monkeypatch.setenv("PIP_CACHE_DIR", "/tmp/pip-cache")

    environment = clean_subprocess_environment()

    assert "PYTHONHOME" not in environment
    assert "PYTHONPATH" not in environment
    assert environment["OMP_NUM_THREADS"] == "1"
    assert environment["OPENBLAS_NUM_THREADS"] == "1"
    assert environment["PIP_CACHE_DIR"] == "/tmp/pip-cache"


def test_source_distribution_environment_uses_extracted_source(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("PYTHONPATH", "/tmp/development-checkout")
    source = tmp_path / "pipls-1.2.3"

    environment = source_distribution_environment(source)

    assert environment["PYTHONPATH"] == str(source / "src")
    assert environment["PYTHONPATH"] != "/tmp/development-checkout"


def test_single_artifact_requires_exactly_one_match(tmp_path: Path) -> None:
    artifact = tmp_path / "pipls-1.2.3.tar.gz"
    artifact.touch()

    assert single_artifact(tmp_path, "*.tar.gz", "source distribution") == artifact

    (tmp_path / "pipls-0.0.1.tar.gz").touch()
    with pytest.raises(RuntimeError, match="Expected one source distribution"):
        single_artifact(tmp_path, "*.tar.gz", "source distribution")


def test_safe_extract_sdist_returns_the_single_root(tmp_path: Path) -> None:
    artifact = tmp_path / "pipls.tar.gz"
    _write_tar(
        artifact,
        {
            "pipls-1.2.3/README.md": b"Pi-PLS\n",
            "pipls-1.2.3/src/pipls/__init__.py": b"",
        },
    )

    source = safe_extract_sdist(artifact, tmp_path / "extracted")

    assert source == tmp_path / "extracted" / "pipls-1.2.3"
    assert (source / "README.md").is_file()
    assert (source / "src" / "pipls" / "__init__.py").is_file()


def test_safe_extract_sdist_rejects_path_traversal(tmp_path: Path) -> None:
    artifact = tmp_path / "pipls.tar.gz"
    _write_tar(artifact, {"pipls-1.2.3/../../escaped.txt": b"bad"})

    with pytest.raises(RuntimeError, match="Unsafe source-distribution member"):
        safe_extract_sdist(artifact, tmp_path / "extracted")


def test_safe_extract_sdist_rejects_special_entries(tmp_path: Path) -> None:
    for member_type in (tarfile.FIFOTYPE, tarfile.CHRTYPE, tarfile.BLKTYPE):
        artifact = tmp_path / "pipls.tar.gz"
        with tarfile.open(artifact, mode="w:gz") as archive:
            info = tarfile.TarInfo("pipls-1.2.3/special")
            info.type = member_type
            archive.addfile(info)

        destination = tmp_path / f"extracted-{member_type.decode()}"
        with pytest.raises(RuntimeError, match="Unsupported source-distribution member type"):
            safe_extract_sdist(artifact, destination)
        assert not (destination / info.name).exists()


def test_documentation_artifact_completeness(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "tools"))
    from check_sdist_docs import _validate_generated_manifests, _validate_static_figures

    svg_data = b'<svg xmlns="http://www.w3.org/2000/svg"/>'
    generated = tmp_path / "docs" / "assets" / "generated"
    record = {"filename": "figure.svg", "sha256": hashlib.sha256(svg_data).hexdigest()}
    for group in ("home", "pulp", "quick_start", "synthetic"):
        directory = generated / group
        directory.mkdir(parents=True)
        (directory / "figure.svg").write_bytes(svg_data)
        (directory / "manifest.json").write_text(
            json.dumps({"figures": [record]}),
            encoding="utf-8",
        )
    _validate_generated_manifests(generated)
    for manifest in generated.glob("*/manifest.json"):
        content = manifest.read_bytes()
        manifest.unlink()
        with pytest.raises(RuntimeError, match="Missing documentation figure manifest"):
            _validate_generated_manifests(generated)
        manifest.write_bytes(content)

    svg_dir = tmp_path / "docs" / "assets" / "figures"
    tex_dir = tmp_path / "tools" / "figures"
    svg_dir.mkdir(parents=True)
    tex_dir.mkdir(parents=True)
    for name in ("latent_geometry_generator", "pipls_model_overview"):
        (svg_dir / f"{name}.svg").write_bytes(svg_data)
        (tex_dir / f"{name}.tex").touch()
    _validate_static_figures(tmp_path)
    for path in (*svg_dir.glob("*.svg"), *tex_dir.glob("*.tex")):
        content = path.read_bytes()
        path.unlink()
        with pytest.raises(RuntimeError, match="Missing .*standalone documentation figure"):
            _validate_static_figures(tmp_path)
        path.write_bytes(content)
