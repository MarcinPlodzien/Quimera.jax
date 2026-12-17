"""Local angular-momentum matrices in descending magnetic quantum number."""
from __future__ import annotations

import functools
import jax
import jax.numpy as jnp
import numpy as np
from . import configuration
from .configuration import COMPLEX_DTYPE

configuration.check_explicit_configuration(__name__)


Array = jax.Array


_AXES = ("x", "y", "z", "+", "-")


def _check_dimension(dimension: int) -> int:
    """Return `dimension` as a Python int, or raise ValueError unless it is an integer >= 2 (static, not traced)."""
    if isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer)) or dimension < 2:
        raise ValueError(f"dimension must be a Python integer >= 2, got {dimension!r}")
    return int(dimension)


def get_magnetic_quantum_numbers(dimension: int) -> tuple[float, ...]:
    """Magnetic quantum numbers m of the vector indices 0, 1, ..., d - 1: (+F, F - 1, ..., -F), as floats.

    Parameters
    ----------
    dimension : int >= 2
    """
    dimension = _check_dimension(dimension)
    spin = (dimension - 1) / 2
    return tuple(spin - index for index in range(dimension))


def _read_only(array: np.ndarray) -> np.ndarray:
    """Mark a cached numpy array read-only, so that no caller can change the cache by accident."""
    array.setflags(write=False)
    return array


@functools.lru_cache(maxsize=None)
def _get_spin_operator_numpy(dimension: int, axis: str) -> np.ndarray:
    """Spin operator (complex128, read-only) for axis in "x", "y", "z", "+", "-" (module header)."""
    spin = (dimension - 1) / 2
    m_values = np.array(get_magnetic_quantum_numbers(dimension))
    raising = np.zeros((dimension, dimension), dtype=COMPLEX_DTYPE)
    for index in range(1, dimension):
        # F_+ maps |m> (index k) to |m+1> (index k - 1): element [k - 1, k]
        m = m_values[index]
        raising[index - 1, index] = np.sqrt(spin * (spin + 1) - m * (m + 1))
    lowering = raising.conj().T
    operators = {"x": (raising + lowering) / 2, "y": (raising - lowering) / 2j,
                 "z": np.diag(m_values).astype(COMPLEX_DTYPE), "+": raising, "-": lowering}
    return _read_only(operators[axis])


def _to_jax(array: np.ndarray) -> Array:
    """Convert a cached numpy array to a JAX array of the current complex dtype."""
    return jnp.asarray(array, dtype=COMPLEX_DTYPE)


def get_spin_operator(dimension: int, axis: str) -> Array:
    """Spin operator F_x, F_y, F_z, F_+ or F_- of spin F = (d - 1)/2, shape (d, d) (module header).

    Parameters
    ----------
    dimension : int >= 2 (static)
    axis : "x", "y", "z", "+" or "-"

    Returns
    -------
    array (d, d) in the basis (|m=+F>, ..., |m=-F>)
    """
    if axis not in _AXES:
        raise ValueError(f"axis must be one of {_AXES}, got {axis!r}")
    return _to_jax(_get_spin_operator_numpy(_check_dimension(dimension), axis))
