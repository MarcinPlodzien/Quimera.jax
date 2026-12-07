"""Array, scalar, site-dimension and cutoff checks for Quimera."""
from __future__ import annotations

import operator

import jax
import jax.numpy as jnp
import numpy as np

from . import configuration

configuration.check_explicit_configuration(__name__)   # precision and device must be chosen explicitly
from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # the only source of dtypes

Array = jax.Array

_CONCRETENESS_ERRORS = (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError,
                        jax.errors.TracerBoolConversionError)


def get_required_complex_dtype():
    """The dtype every state and operator must have: jnp.complex128 in double, jnp.complex64 in single precision."""
    return jnp.dtype(COMPLEX_DTYPE)


def check_complex_array(array, name: str) -> Array:
    """Return `array` as a JAX array after checking that it is a complex array of the configured dtype.

    Parameters
    ----------
    array : a JAX or numpy array (lists and Python scalars are refused, because their dtype is not complex)
    name : the argument name used in the error message

    Raises
    ------
    TypeError if `array` has no dtype or a dtype other than get_required_complex_dtype(); the message names the
    argument and both dtypes, and how to convert explicitly.
    ValueError (concrete values only) if it contains NaN or infinity.
    """
    required = get_required_complex_dtype()
    dtype = getattr(array, "dtype", None)
    if dtype is None or jnp.dtype(dtype) != required:
        received = "no dtype (a list or a Python scalar)" if dtype is None else f"dtype {jnp.dtype(dtype)}"
        raise TypeError(f"{name} must be a complex array of dtype {required} (quantum states and operators are always "
                        f"complex, also with vanishing imaginary parts); got {received}. Convert explicitly with "
                        f"jnp.asarray({name}, dtype=quimerajax.configuration.COMPLEX_DTYPE).")
    array = jnp.asarray(array)
    check_finite_if_concrete(array, name)
    return array


@jax.jit
def _all_finite(array):
    return jnp.all(jnp.isfinite(array))


def check_finite_if_concrete(array, name: str) -> None:
    """Check concrete values. A device array transfers only the reduced boolean to the host."""
    if isinstance(array, jax.core.Tracer):
        return
    finite = _all_finite(array) if isinstance(array, jax.Array) else np.all(np.isfinite(array))
    if not isinstance(finite, jax.core.Tracer) and not bool(finite):
        raise ValueError(f"{name} contains NaN or infinity")


def check_rate_if_concrete(value, name: str) -> None:
    """ValueError unless a concrete value is real and non-negative; nothing for traced values."""
    try:
        number = np.asarray(value)
    except _CONCRETENESS_ERRORS:
        return
    if np.iscomplexobj(number) and np.any(np.imag(number) != 0.0):
        raise ValueError(f"{name} must be real, got {value!r}")
    if np.any(np.real(number) < 0.0):
        raise ValueError(f"{name} must be non-negative, got {value!r}")


def get_integer_label(value, name: str) -> int:
    """A site, connection or level label as a Python int: Python and NumPy integers (also 0-d integer arrays) are
    accepted; floats (0.75 or 1.0), booleans, strings and other objects raise ValueError naming the label. int(0.75)
    would silently give 0 (bug of 2026-12-05)."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got the boolean {value!r}")
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {value!r} of type {type(value).__name__}") from None


MINIMUM_QUDIT_DIMENSION: int = 2
"""A qudit has at least two levels; a one-level site carries no information and is refused."""

MINIMUM_N_MAX: int = 0
"""A mode keeps at least its vacuum; cutoff 0 (vacuum only, a = 0) is the qudit register without the mode."""


def _get_integer_at_least(value, minimum: int, name: str, meaning: str) -> int:
    """`value` as a Python int; ValueError naming `name` unless it is an integer (not a float or a boolean) >= minimum.

    Parameters
    ----------
    value : the number to check
    minimum : the smallest admissible value
    name : the argument name used in the error message
    meaning : what the number is, for the error message (for example "the cutoff of a mode")
    """
    number = get_integer_label(value, name)          # refuses 3.0, True, "3" with a ValueError that names `name`
    if number < minimum:
        raise ValueError(f"{name} is {meaning} and must be at least {minimum}, got {number}")
    return number


def get_qudit_dimension(value, name: str) -> int:
    """The dimension d of a qudit site as a Python int.

    Parameters
    ----------
    value : a Python or NumPy integer, d >= 2
    name : the argument name used in the error message

    Raises ValueError for a float, a boolean, a non-number, or d < 2.
    """
    return _get_integer_at_least(value, MINIMUM_QUDIT_DIMENSION, name, "the dimension of a qudit")


def get_n_max(value, name: str) -> int:
    """The cutoff of a bosonic mode (the largest occupation kept) as a Python int.

    Parameters
    ----------
    value : a Python or NumPy integer, n_max >= 0
    name : the argument name used in the error message

    Raises ValueError for a float, a boolean, a non-number, or a negative cutoff (cutoff 0, the vacuum only, is
    admitted; see the module docstring). The mode then has n_max + 1 Fock levels, see get_number_of_fock_levels.
    """
    return _get_integer_at_least(value, MINIMUM_N_MAX, name, "the cutoff of a mode (the largest occupation kept)")


def get_number_of_fock_levels(n_max, name: str) -> int:
    """n_max + 1, the local dimension of a mode with this cutoff (levels |0>, ..., |n_max>), after the checks of
    get_n_max.

    Parameters
    ----------
    n_max : a Python or NumPy integer, n_max >= 0
    name : the argument name used in the error message
    """
    return get_n_max(n_max, name) + 1


def _check_numeric_scalar(value, name: str) -> None:
    """Check the original dtype before JAX has an opportunity to convert the input."""
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a number, got the boolean {value!r}")
    dtype = getattr(value, "dtype", None)
    if dtype is None:
        if isinstance(value, (int, float, complex)):
            return
        raise TypeError(f"{name} must be a number or a 0-d array, got {value!r}")
    dtype = jnp.dtype(dtype)
    admissible = {jnp.dtype(COMPLEX_DTYPE), jnp.dtype(REAL_DTYPE)}
    if dtype not in admissible and not jnp.issubdtype(dtype, jnp.integer):
        raise TypeError(f"{name} has dtype {dtype}, but the configuration uses {jnp.dtype(REAL_DTYPE)} and "
                        f"{jnp.dtype(COMPLEX_DTYPE)}; convert it explicitly (no silent change of precision)")
    if jnp.ndim(value) != 0:
        raise ValueError(f"{name} must be a scalar, got shape {jnp.shape(value)}")


def check_real_scalar(value, name: str) -> None:
    """Validate a finite real scalar, preserving host values used to construct static time grids."""
    _check_numeric_scalar(value, name)
    if jnp.iscomplexobj(value):
        raise ValueError(f"{name} must be real, got {value!r}")
    check_finite_if_concrete(value, name)


def get_complex_scalar(value, name: str):
    """A scalar coefficient or amplitude (a coupling g, a displacement alpha, a squeezing z) as a 0-d array of the
    configured complex dtype.

    Parameters
    ----------
    value : a Python int, float or complex, or a 0-d NumPy or JAX array (concrete or traced) whose dtype is the
            configured real or complex dtype (or an integer dtype)
    name : the argument name used in the error message

    Scalars are not quantum states, so a real number is accepted and widened to complex, which loses nothing. What is
    refused is a conversion that changes precision without being asked: a float32 or complex64 array in double
    precision (or float64 / complex128 in single precision) raises TypeError, as do booleans and non-numbers; an
    array with more than zero dimensions raises ValueError.
    """
    _check_numeric_scalar(value, name)
    return jnp.asarray(value, dtype=COMPLEX_DTYPE)
