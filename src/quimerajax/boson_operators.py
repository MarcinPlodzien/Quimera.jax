"""
quimerajax.boson_operators
==========================

Operators of one bosonic mode truncated at a cutoff, and of two modes, as complex matrices of the configured dtype.

The truncated mode
------------------
A mode with cutoff n_max keeps the Fock levels |0>, ..., |n_max>; index n of a vector is the occupation n. Every
operator is the (n_max + 1) x (n_max + 1) matrix of the infinite-mode operator restricted to these levels:

    a |n> = sqrt(n) |n - 1>            a^dagger |n> = sqrt(n + 1) |n + 1>  (and a^dagger |n_max> = 0 here)
    n = a^dagger a = diag(0, 1, ..., n_max)
    x = (a + a^dagger) / sqrt(2)       p = -i (a - a^dagger) / sqrt(2)       (the convention of QuTiP)
    parity = (-1)^n = diag(1, -1, 1, ...)

Products of operators of the same mode are products of these truncated matrices in the written order. This is not
the truncation of the product: a a^dagger computed here is diag(1, ..., n_max, 0), whose last entry would be n_max + 1
without truncation (type_checks explains the commutator). quimerajax never reorders a product (no implicit normal
ordering): what is written is what is computed, and the difference matters only at the top level, which the
truncation diagnostics watch.

Labels
------
Hamiltonians are written with labels, which say which operator is meant without building it:

    BOSON_LABELS = ("a", "adag", "n", "x", "p", "parity", "identity")

A product on one mode is a tuple of labels in the written order, for example ("adag", "adag", "a", "a") for the Kerr
term a^dagger a^dagger a a = n (n - 1). get_operator_of_labels turns a label or a tuple into the matrix.

Bands: why labels pay off
-------------------------
Every labelled operator has very few non-zero diagonals. Diagonal k holds the entries O[i, i + k]:

    a        one diagonal,  k = +1, values sqrt(1), sqrt(2), ..., sqrt(n_max)
    adag     one diagonal,  k = -1, values sqrt(1), ..., sqrt(n_max)
    n        one diagonal,  k =  0, values 0, 1, ..., n_max
    x, p     two diagonals, k = +1 and -1
    a a      one diagonal,  k = +2                    (a product of one-diagonal operators has one diagonal)

Applying a one-diagonal operator to a state tensor along the mode axis is a shift of that axis times a vector of
values, one pass over the state, instead of a matrix product with n_max + 1 terms per amplitude:

    (O psi)[..., i, ...] = values[i] * psi[..., i + k, ...]        (zero where i + k is outside 0 .. n_max)

get_diagonals returns this description, [(k, values), ...], for any matrix; hybrid_register uses it for the banded
action. A dense operator such as a displacement has all 2 n_max + 1 diagonals and goes through the general
contraction instead.

Contents
--------
BOSON_LABELS
get_annihilation_operator(n_max), get_creation_operator(n_max), get_number_operator(n_max),
get_position_operator(n_max), get_momentum_operator(n_max), get_parity_operator(n_max), get_identity(n_max)
get_operator_of_labels(labels, n_max)        a label, or a tuple of labels multiplied in the written order
get_kerr_operator(n_max)                     a^dagger a^dagger a a = n (n - 1)
get_displacement_operator(alpha, n_max)      exp(alpha a^dagger - conj(alpha) a) of the truncated generator (QuTiP)
get_squeezing_operator(z, n_max)             exp((conj(z) a a - z a^dagger a^dagger) / 2) of the truncated generator
get_beam_splitter_generator(n_max_1, n_max_2)        a^dagger b + a b^dagger on two modes (first mode first)
get_two_mode_squeezing_generator(n_max_1, n_max_2)   a^dagger b^dagger + a b
get_cross_kerr_operator(n_max_1, n_max_2)            n_a n_b
get_diagonals(matrix)                         [(k, values), ...] of the non-zero diagonals of a square matrix
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sparse

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import matrix_exponential   # noqa: E402
from . import type_checks   # noqa: E402
from .configuration import COMPLEX_DTYPE   # noqa: E402
from .configuration import DTYPES_OF_PRECISION   # noqa: E402

# The numpy matrices are built once in double precision and converted to COMPLEX_DTYPE at every call, so that a run in
# single precision rounds the exact values once instead of accumulating rounding in the products of labels.
_BUILD_DTYPE = DTYPES_OF_PRECISION["double"][0]

Array = jax.Array

BOSON_LABELS: tuple[str, ...] = ("a", "adag", "n", "x", "p", "parity", "identity")
"""Labels of the single-mode operators (module docstring)."""


@functools.lru_cache(maxsize=256)
def _sparse_label(label, n_max):
    dimension = n_max + 1
    levels = np.arange(dimension)
    if label in ("n", "parity", "identity"):
        diagonal = levels if label == "n" else ((-1.0)**levels if label == "parity" else np.ones(dimension))
        return sparse.diags(diagonal, format="csr", dtype=_BUILD_DTYPE)
    if n_max == 0:
        return sparse.csr_matrix((1, 1), dtype=_BUILD_DTYPE)
    ladder = np.sqrt(levels[1:])
    if label in ("a", "adag"):
        return sparse.diags(ladder, 1 if label == "a" else -1, format="csr", dtype=_BUILD_DTYPE)
    upper = ladder * ((-1j if label == "p" else 1.0) / np.sqrt(2.0))
    return sparse.diags((upper, upper.conj()), (1, -1), format="csr", dtype=_BUILD_DTYPE)


@functools.lru_cache(maxsize=256)
def _sparse_product(labels, n_max):
    product = _sparse_label(labels[0], n_max)
    for label in labels[1:]:
        product = product @ _sparse_label(label, n_max)
    return product


def _check_label(label) -> str:
    if not isinstance(label, str) or label not in BOSON_LABELS:
        raise ValueError(f"a boson label must be one of {BOSON_LABELS}, got {label!r}")
    return label


def _get_labels(labels) -> tuple[str, ...]:
    """A label or a non-empty tuple/list of labels, as a tuple of checked labels."""
    if isinstance(labels, str):
        return (_check_label(labels),)
    if isinstance(labels, (tuple, list)) and labels:
        return tuple(_check_label(label) for label in labels)
    raise ValueError(f"boson operator must be a label from {BOSON_LABELS} or a non-empty tuple of labels, got "
                     f"{labels!r}")


def get_operator_of_labels(labels, n_max) -> Array:
    """The matrix of a label, or of a product of labels in the written order, on one mode.

    Parameters
    ----------
    labels : one of BOSON_LABELS, or a non-empty tuple of them; ("adag", "a") is a^dagger a, multiplied as truncated
             matrices from left to right as written
    n_max : integer >= 0

    Returns
    -------
    complex array (n_max + 1, n_max + 1) of the configured dtype
    """
    n_max = type_checks.get_n_max(n_max, "n_max")
    product = _sparse_product(_get_labels(labels), n_max)
    return jnp.asarray(product.toarray(), dtype=COMPLEX_DTYPE)


def get_annihilation_operator(n_max) -> Array:
    """a, with sqrt(n) on the first upper diagonal: a |n> = sqrt(n) |n - 1>."""
    return get_operator_of_labels("a", n_max)


def get_creation_operator(n_max) -> Array:
    """a^dagger, with sqrt(n + 1) on the first lower diagonal; a^dagger |n_max> = 0 in the truncated space."""
    return get_operator_of_labels("adag", n_max)


def get_number_operator(n_max) -> Array:
    """n = a^dagger a = diag(0, 1, ..., n_max) (exact in the truncated space)."""
    return get_operator_of_labels("n", n_max)


def get_position_operator(n_max) -> Array:
    """x = (a + a^dagger) / sqrt(2)."""
    return get_operator_of_labels("x", n_max)


def get_momentum_operator(n_max) -> Array:
    """p = -i (a - a^dagger) / sqrt(2)."""
    return get_operator_of_labels("p", n_max)


def get_parity_operator(n_max) -> Array:
    """(-1)^n = diag(1, -1, 1, ...)."""
    return get_operator_of_labels("parity", n_max)


def get_identity(n_max) -> Array:
    """The identity of n_max + 1 levels."""
    return get_operator_of_labels("identity", n_max)


def get_kerr_operator(n_max) -> Array:
    """a^dagger a^dagger a a = n (n - 1) = diag(0, 0, 2, 6, ...), exact in the truncated space (the a's act first)."""
    return get_operator_of_labels(("adag", "adag", "a", "a"), n_max)


def get_displacement_operator(alpha, n_max) -> Array:
    """D(alpha) = exp(alpha a^dagger - conj(alpha) a), the exponential of the truncated generator (as qutip.displace).

    Parameters
    ----------
    alpha : complex scalar (may be traced, so D can be differentiated with respect to alpha)
    n_max : integer >= 0

    Note: this is unitary in the truncated space, but it is not the truncation of the infinite-mode D(alpha); the
    two agree on states far below the cutoff (|alpha|^2 + a few sqrt(|alpha|^2) << n_max).
    """
    n_max = type_checks.get_n_max(n_max, "n_max")
    alpha = type_checks.get_complex_scalar(alpha, "alpha")
    annihilation = get_annihilation_operator(n_max)
    generator = alpha * annihilation.conj().T - jnp.conj(alpha) * annihilation
    return matrix_exponential.expm(generator, 20)


def get_squeezing_operator(z, n_max) -> Array:
    """S(z) = exp((conj(z) a a - z a^dagger a^dagger) / 2), the exponential of the truncated generator (as
    qutip.squeeze).

    Parameters
    ----------
    z : complex scalar r e^{i theta} (may be traced)
    n_max : integer >= 0
    """
    n_max = type_checks.get_n_max(n_max, "n_max")
    z = type_checks.get_complex_scalar(z, "z")
    annihilation = get_annihilation_operator(n_max)
    creation = annihilation.conj().T
    generator = 0.5 * (jnp.conj(z) * annihilation @ annihilation - z * creation @ creation)
    return matrix_exponential.expm(generator, 20)


def _two_mode(first_labels, second_labels, n_max_1, n_max_2) -> Array:
    return jnp.kron(get_operator_of_labels(first_labels, n_max_1), get_operator_of_labels(second_labels, n_max_2))


def get_beam_splitter_generator(n_max_1, n_max_2) -> Array:
    """a^dagger b + a b^dagger on two modes, shape ((c1 + 1)(c2 + 1),) * 2, the first mode is the more significant
    index. exp(-i theta G) is a beam splitter of mixing angle theta."""
    return _two_mode("adag", "a", n_max_1, n_max_2) + _two_mode("a", "adag", n_max_1, n_max_2)


def get_two_mode_squeezing_generator(n_max_1, n_max_2) -> Array:
    """a^dagger b^dagger + a b on two modes (first mode first)."""
    return _two_mode("adag", "adag", n_max_1, n_max_2) + _two_mode("a", "a", n_max_1, n_max_2)


def get_cross_kerr_operator(n_max_1, n_max_2) -> Array:
    """n_a n_b on two modes (first mode first)."""
    return _two_mode("n", "n", n_max_1, n_max_2)


def get_diagonals(matrix) -> list:
    """The non-zero diagonals of a concrete square matrix, [(k, values), ...], values[j] = matrix[j + max(0, -k),
    j + max(0, k)] (numpy.diagonal).

    Parameters
    ----------
    matrix : concrete square array (numpy or JAX)

    Returns
    -------
    list of (k, values) with k an int from -(D - 1) to D - 1 in increasing order, and values a numpy array of length
    D - |k|. Diagonals that are exactly zero are left out, so the matrix
    equals sum over the list of diag(values, k).
    """
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"matrix must be square, got shape {values.shape}")
    dimension = values.shape[0]
    return [(offset, np.diagonal(values, offset).copy()) for offset in range(-(dimension - 1), dimension)
            if np.any(np.diagonal(values, offset) != 0)]
