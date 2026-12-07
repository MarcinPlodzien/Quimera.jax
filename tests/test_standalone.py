"""Package metadata and runtime independence from sibling simulators."""
import ast
import re
from pathlib import Path

import quimerajax

ROOT = Path(__file__).resolve().parents[1]


def test_own_version_agrees_everywhere():
    pyproject = re.search(r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE).group(1)
    changelog = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(), re.MULTILINE).group(1)
    citation = re.search(r'^version: "([^"]+)"', (ROOT / "CITATION.cff").read_text(), re.MULTILINE).group(1)
    assert quimerajax.__version__ == pyproject == changelog == citation


def test_no_sibling_imports_or_install_requirements():
    siblings = ("qrakenjax", "cerberjax", "smoqjax")
    for path in (ROOT / "src").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                assert all(name.name.split(".")[0] not in siblings for name in node.names), path
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] not in siblings, path
    for path in (ROOT / "pyproject.toml", ROOT / ".github/workflows/tests.yml"):
        assert not any(name in path.read_text().lower() for name in siblings)
