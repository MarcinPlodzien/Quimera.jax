"""Scan for floating-point dtype literals outside the Quimera configuration."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("src", "tests", "examples", "verification")
EXEMPT = {ROOT / "src/quimerajax/configuration.py"}
DTYPE_ATTRIBUTES = {"float16", "float32", "float64", "float128", "longdouble", "double", "single", "float_",
                    "complex64", "complex128", "complex256", "complex_", "cdouble", "csingle", "clongdouble"}
MODULE_NAMES = {"np", "jnp", "numpy"}
BUILTIN_DTYPE_NAMES = {"complex", "float"}


def is_dtype_literal(node) -> bool:
    if isinstance(node, ast.Name) and node.id in BUILTIN_DTYPE_NAMES:
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value in DTYPE_ATTRIBUTES or node.value in BUILTIN_DTYPE_NAMES
    return False


def get_hits(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(), filename=str(path))
    hits = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and node.attr in DTYPE_ATTRIBUTES and isinstance(node.value, ast.Name)
                and node.value.id in MODULE_NAMES):
            hits.append(f"{path.relative_to(ROOT)}:{node.lineno}: {node.value.id}.{node.attr}")
        if isinstance(node, ast.keyword) and node.arg == "dtype" and is_dtype_literal(node.value):
            hits.append(f"{path.relative_to(ROOT)}:{node.value.lineno}: dtype={ast.unparse(node.value)}")
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "astype"
                and node.args and is_dtype_literal(node.args[0])):
            hits.append(f"{path.relative_to(ROOT)}:{node.lineno}: .astype({ast.unparse(node.args[0])})")
    return hits


def get_scanned_files() -> list[Path]:
    return [path for folder in FOLDERS if (ROOT / folder).is_dir() for path in sorted((ROOT / folder).rglob("*.py"))
            if path not in EXEMPT]


def test_the_scan_finds_every_kind_of_literal(tmp_path):
    """The scanner itself, on a file with one literal of each kind and the same words in a docstring and comment."""
    sample = tmp_path / "sample.py"
    sample.write_text('"""np.complex128 and dtype=complex in a docstring are not hits."""\n'
                      "import numpy as np\nimport jax.numpy as jnp\n"
                      "a = np.zeros(2, dtype=complex)   # dtype=float in a comment is not a hit\n"
                      "b = jnp.ones(2, dtype=jnp.float32)\n"
                      "c = a.astype(float)\n"
                      "d = np.eye(2, dtype='complex64')\n")
    original_root = globals()["ROOT"]
    globals()["ROOT"] = tmp_path
    try:
        hits = get_hits(sample)
    finally:
        globals()["ROOT"] = original_root
    assert len(hits) == 4, hits     # dtype=complex, jnp.float32, .astype(float), dtype='complex64'


def test_configuration_is_the_only_place_where_dtypes_are_written():
    files = get_scanned_files()
    assert any(path.name == "type_checks.py" for path in files) and any(path.parent.name == "tests" for path in files)
    hits = [hit for path in files for hit in get_hits(path)]
    assert not hits, "dtype literals (use configuration.COMPLEX_DTYPE / REAL_DTYPE):\n" + \
        "\n".join(hits)
