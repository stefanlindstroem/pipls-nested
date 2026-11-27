from __future__ import annotations

import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from tools.create_snapshot import _package_version, create_snapshot


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    source = Path(__file__).resolve().parents[1]
    (root / "tools").mkdir(parents=True)
    shutil.copy2(source / "tools" / "create_snapshot.py", root / "tools")
    shutil.copy2(source / ".gitignore", root)
    (root / "README.md").touch()
    # The snapshot must not execute package initialization.
    (root / "src" / "pipls").mkdir(parents=True)
    (root / "src" / "pipls" / "__init__.py").write_text(
        'raise RuntimeError("Package import is not required")\n__version__ = "1.0"\n'
    )
    for relative in ("examples/results", "examples/results/pulp_post_analysis"):
        directory = root / relative
        directory.mkdir(parents=True, exist_ok=True)
        (directory / ".gitkeep").touch()
    _git(root, "init", "--quiet")
    _git(root, "config", "user.email", "snapshot@example.invalid")
    _git(root, "config", "user.name", "Snapshot Test")
    _git(root, "add", "-A")
    _git(root, "commit", "--quiet", "-m", "Create snapshot fixture")
    return root


def _create_artifacts(root: Path, paths: tuple[str, ...]) -> None:
    for relative in paths:
        artifact = root / relative
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.touch()


def test_snapshot_archives_committed_tree_but_not_ignored_outputs(repository, tmp_path):
    ignored = (
        ".pytest_cache/state",
        "__pycache__/module.cpython-310.pyc",
        "docs/assets/generated/tutorial.svg",
        "site/index.html",
        "build/lib/pipls.py",
        "examples/results/pulp_post_analysis/generated.pdf",
    )
    _create_artifacts(repository, ignored)
    archive = tmp_path / "snapshot.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(repository / "README.md", arcname="previous_snapshot")
    assert _package_version(repository) == "1.0"
    completed = subprocess.run(
        [sys.executable, "-S", str(repository / "tools" / "create_snapshot.py"), str(archive)],
        cwd=repository, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr
    with tarfile.open(archive, "r:gz") as handle:
        names = {member.name for member in handle.getmembers()}
    assert {
        "README.md", "SNAPSHOT_INFO", "examples/results/.gitkeep",
        "examples/results/pulp_post_analysis/.gitkeep",
    } <= names
    assert not any(name.startswith(f"{repository.name}/") for name in names)
    assert set(ignored).isdisjoint(names)
    assert "previous_snapshot" not in names


@pytest.mark.parametrize("state", ["modified", "staged", "untracked"])
def test_snapshot_refuses_dirty_worktrees(repository, tmp_path, monkeypatch, state):
    monkeypatch.chdir(repository)
    if state == "untracked":
        (repository / "notes.txt").touch()
    else:
        (repository / "README.md").write_text("modified\n")
        if state == "staged":
            _git(repository, "add", "README.md")
    archive = tmp_path / "snapshot.tar.gz"
    with pytest.raises(RuntimeError, match="dirty worktree"):
        create_snapshot(str(archive))
    assert not archive.exists()


def test_snapshot_reports_all_tracked_generated_artifacts(repository, tmp_path, monkeypatch):
    # One committed fixture exercises every prohibited path category in one call.
    paths = (
        "__pycache__/module.cpython-310.pyc",
        ".pytest_cache/state",
        ".mypy_cache/state.json",
        ".ruff_cache/state",
        ".coverage",
        "coverage.xml",
        "htmlcov/index.html",
        "build/lib/pipls.py",
        "dist/pipls-0.1.0.whl",
        "src/pipls.egg-info/PKG-INFO",
        "docs/_build/index.html",
        "docs/assets/generated/tutorial.svg",
        "site/index.html",
        "examples/results/generated.pdf",
    )
    _create_artifacts(repository, paths)
    _git(repository, "add", "-f", *paths)
    _git(repository, "commit", "--quiet", "-m", "Commit prohibited artifacts")
    monkeypatch.chdir(repository)
    archive = tmp_path / "snapshot.tar.gz"
    with pytest.raises(RuntimeError, match="tracked cache or generated artifacts") as error:
        create_snapshot(str(archive))
    for relative in paths:
        assert relative in str(error.value)
    assert not archive.exists()


def test_snapshot_refuses_tracked_output(repository, monkeypatch):
    monkeypatch.chdir(repository)
    with pytest.raises(RuntimeError, match="overwrite a tracked repository file"):
        create_snapshot("README.md")
    _git(repository, "diff", "--exit-code", "HEAD")


def test_clean_preserves_virtual_environment(repository):
    if shutil.which("make") is None:
        pytest.skip("make is required for repository cleanup")
    shutil.copy2(Path(__file__).resolve().parents[1] / "Makefile", repository)
    removed = (
        "__pycache__/module.pyc",
        "src/pipls/__pycache__/module.pyc",
        "src/pipls.egg-info/PKG-INFO",
        "examples/results/generated.pdf",
    )
    retained = (
        ".venv/lib/site-packages/dependency.egg-info/PKG-INFO",
        "venv/lib/site-packages/dependency/__pycache__/module.pyc",
        "examples/results/.gitkeep",
    )
    _create_artifacts(repository, removed + retained)
    subprocess.run(["make", "clean"], cwd=repository, check=True, capture_output=True)
    assert all(not (repository / path).exists() for path in removed)
    assert all((repository / path).is_file() for path in retained)
