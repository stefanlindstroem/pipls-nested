from pathlib import Path

import pytest

from tools.configure_pages_docs import _pages_site_url, write_pages_config


def test_pages_site_urls() -> None:
    assert _pages_site_url("openai/pipls") == "https://openai.github.io/pipls/"
    assert _pages_site_url("openai/openai.github.io") == "https://openai.github.io/"


def test_configure_pages_docs_creates_overlay(tmp_path: Path) -> None:
    source = tmp_path / "mkdocs.yml"
    source.touch()
    output = tmp_path / "pages.yml"
    write_pages_config(
        source=source, output=output, repository="openai/pipls",
        server_url="https://github.com", branch="trunk",
    )
    assert output.is_file()


@pytest.mark.parametrize(
    ("repository", "server_url", "branch"),
    [
        ("invalid", "https://github.com", "main"),
        ("openai/pipls", "http://github.com", "main"),
        ("openai/pipls", "https://github.com", ""),
    ],
)
def test_configure_pages_docs_rejects_invalid_inputs(tmp_path, repository, server_url, branch):
    source = tmp_path / "mkdocs.yml"
    source.touch()
    output = tmp_path / "pages.yml"
    with pytest.raises(ValueError):
        write_pages_config(
            source=source, output=output, repository=repository,
            server_url=server_url, branch=branch,
        )
    assert not output.exists()
