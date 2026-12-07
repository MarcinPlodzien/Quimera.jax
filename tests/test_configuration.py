"""Test precision selection and locking in fresh Python processes."""
import os
import subprocess
import sys

import pytest


def run_python(code: str, environment_update: dict) -> subprocess.CompletedProcess:
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("QUIMERAJAX_", "QRAKENJAX_"))}
    environment.update({"JAX_PLATFORMS": "cpu", **environment_update})
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=environment, timeout=300)


def test_import_without_choice_raises_and_names_the_quimerajax_variables():
    result = run_python("import quimerajax.type_checks", {})
    assert result.returncode != 0 and "needs an explicit choice of precision and device" in result.stderr
    assert "QUIMERAJAX_PRECISION" in result.stderr


def test_import_without_choice_of_device_raises():
    result = run_python("import quimerajax.type_checks", {"QUIMERAJAX_PRECISION": "double"})
    assert result.returncode != 0 and "explicit choice of device" in result.stderr


def test_package_and_configuration_import_without_choice():
    result = run_python("import quimerajax, quimerajax.configuration as c; print(c.get_precision(), c.COMPLEX_DTYPE)",
                        {})
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["None", "None"]


CHECK_DTYPES = """
import jax.numpy as jnp, quimerajax.configuration as own
import quimerajax.type_checks
print(own.get_precision(), jnp.dtype(own.COMPLEX_DTYPE).name, jnp.dtype(own.REAL_DTYPE).name,
      jnp.dtype(jnp.zeros(1, dtype=own.COMPLEX_DTYPE).dtype).name, own.get_numerical_tolerance())
"""


@pytest.mark.parametrize("precision, expected", [("double", ["double", "complex128", "float64", "complex128", "1e-09"]),
                                                 ("single", ["single", "complex64", "float32", "complex64", "0.0001"])])
def test_own_environment_selects_dtypes(precision, expected):
    result = run_python(CHECK_DTYPES, {"QUIMERAJAX_PRECISION": precision, "QUIMERAJAX_DEVICE": "cpu"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == expected


def test_setters_select_dtypes():
    code = ("import quimerajax.configuration as own\nown.set_precision('single')\nown.set_device('cpu')\n"
            + CHECK_DTYPES)
    result = run_python(code, {})
    assert result.returncode == 0, result.stderr
    assert result.stdout.split()[:2] == ["single", "complex64"]


def test_sibling_settings_do_not_configure_quimera():
    result = run_python("import quimerajax.type_checks", {"QRAKENJAX_PRECISION": "double", "QRAKENJAX_DEVICE": "cpu"})
    assert result.returncode != 0 and "explicit choice of precision and device" in result.stderr
    result = run_python(CHECK_DTYPES, {"QUIMERAJAX_PRECISION": "double", "QUIMERAJAX_DEVICE": "cpu",
                                        "QRAKENJAX_PRECISION": "single", "QRAKENJAX_DEVICE": "gpu"})
    assert result.returncode == 0 and result.stdout.startswith("double complex128"), result.stderr


def test_switch_of_precision_after_a_physics_import_is_refused():
    code = ("import quimerajax.type_checks, quimerajax.configuration as c\n"
            "try:\n    c.set_precision('single')\nexcept RuntimeError as error:\n    print('refused', error)\n")
    result = run_python(code, {"QUIMERAJAX_PRECISION": "double", "QUIMERAJAX_DEVICE": "cpu"})
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("refused") and "quimerajax.type_checks" in result.stdout


@pytest.mark.parametrize("call", ["set_precision('quadruple')", "set_device('tpu')"])
def test_inadmissible_choices_raise_value_error(call):
    result = run_python(f"import quimerajax.configuration as c\nc.{call}", {})
    assert result.returncode != 0 and "ValueError" in result.stderr


def test_configuration_description_names_package_version():
    from quimerajax import configuration
    description = configuration.get_configuration_description()
    import quimerajax
    assert description["quimerajax_version"] == quimerajax.__version__
    assert description["precision"] == configuration.get_precision()
