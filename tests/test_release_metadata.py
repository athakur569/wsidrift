"""The version is the same in every place a release records it, so a release cannot ship two different numbers."""

import json
import re
from pathlib import Path

import pytest

import wsidrift

ROOT = Path(__file__).resolve().parents[1]
FILES = ("pyproject.toml", "CITATION.cff", ".zenodo.json", "CHANGELOG.md")
pytestmark = pytest.mark.skipif(not all((ROOT / f).exists() for f in FILES),
                                reason="release metadata is in the repository, not in the source archive")


def test_one_version_everywhere():
    pyproject = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.M).group(1)
    citation = re.search(r"^version: (\S+)", (ROOT / "CITATION.cff").read_text(), re.M).group(1)
    zenodo = json.loads((ROOT / ".zenodo.json").read_text())["version"]
    assert pyproject == citation == zenodo == wsidrift.__version__


def test_the_changelog_names_this_version():
    assert f"## {wsidrift.__version__}" in (ROOT / "CHANGELOG.md").read_text()
