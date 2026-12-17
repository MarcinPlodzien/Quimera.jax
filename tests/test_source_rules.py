"""Mechanical checks of the source rules of Quimera.jax (README, section Design rules).

1. No default arguments: no function or lambda in src/ declares a default value, so that no call depends on a hidden
   choice (AST scan of positional, keyword-only and lambda defaults).
2. ASCII only in the code, the tests, the examples and the Markdown documents (no typographic dashes or non-ASCII
   names; LaTeX math is ASCII). pyproject.toml is metadata and not scanned.
3. No attribution of the code or of its fixes to the tools used to write or review it (the words are assembled from
   pieces below, so that this file does not match itself).
Dtype literals are checked separately in test_dtype_literals.py.
"""
import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_FOLDERS = ("src", "tests", "examples", "verification")


def get_python_files(folders) -> list[Path]:
    return [path for folder in folders if (ROOT / folder).is_dir() for path in sorted((ROOT / folder).rglob("*.py"))]


def get_text_files() -> list[Path]:
    markdown = sorted(ROOT.glob("*.md")) + (sorted((ROOT / "docs").rglob("*.md")) if (ROOT / "docs").is_dir() else [])
    return get_python_files(CODE_FOLDERS) + markdown + sorted((ROOT / ".github").rglob("*.yml"))


def test_no_function_in_src_has_default_arguments():
    hits = []
    for path in get_python_files(("src",)):
        for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                arguments = node.args
                if arguments.defaults or any(default is not None for default in arguments.kw_defaults):
                    hits.append(f"{path.relative_to(ROOT)}:{node.lineno}: {getattr(node, 'name', 'lambda')}")
    assert not hits, "default arguments (every argument must be given by the caller):\n" + "\n".join(hits)


def test_text_is_ascii():
    hits = []
    for path in get_text_files():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            characters = sorted({character for character in line if ord(character) > 127})
            if characters:
                hits.append(f"{path.relative_to(ROOT)}:{number}: {''.join(characters)!r}")
    assert not hits, "non-ASCII characters (write -, ->, <=, Schroedinger, ...):\n" + "\n".join(hits)


def test_no_tool_attributions():
    words = ["co" + "dex", "cla" + "ude", r"\bl" + r"lm\b", "indepen" + "dent review", r"\bag" + r"ents?\b",
             "/tmp/" + "cla" + "ude"]
    pattern = re.compile("|".join(words), re.IGNORECASE)
    hits = [f"{path.relative_to(ROOT)}:{number}: {line.strip()[:100]}" for path in get_text_files()
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
            if pattern.search(line)]
    assert not hits, "attributions to tools (state the finding plainly instead):\n" + "\n".join(hits)
