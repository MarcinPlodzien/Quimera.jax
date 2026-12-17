"""Matrix-free contractions and Hamiltonian assembly on the active register axes."""
from __future__ import annotations

import itertools
from typing import Sequence
import jax
import jax.numpy as jnp
import numpy as np
from . import type_checks
from . import configuration
from .configuration import COMPLEX_DTYPE

configuration.check_explicit_configuration(__name__)


Array = jax.Array


def check_local_dimensions(local_dimensions: Sequence[int]) -> tuple[int, ...]:
    """Validate a register description and return it as a tuple of Python ints.

    Parameters
    ----------
    local_dimensions : non-empty sequence of integers d_q >= 2 (Python or numpy integers, not traced arrays,
        not booleans), e.g. (2, 3, 2, 3)

    Returns
    -------
    tuple of Python ints, hashable, so that it can be a static argument of jax.jit

    Raises ValueError for anything else (an empty sequence, a dimension < 2, a float, a bool, a string or a scalar).
    """
    if isinstance(local_dimensions, (str, bytes)):
        raise ValueError(f"local_dimensions must be a sequence of integers >= 2, got {local_dimensions!r}")
    try:
        dimensions = tuple(local_dimensions)
    except TypeError as error:
        raise ValueError(f"local_dimensions must be a sequence of integers >= 2, got {local_dimensions!r}") from error
    if not dimensions or any(isinstance(dimension, bool) or not isinstance(dimension, (int, np.integer))
                             or dimension < 2 for dimension in dimensions):
        raise ValueError(f"local_dimensions must be a non-empty sequence of integers >= 2, got {local_dimensions!r}")
    return tuple(int(dimension) for dimension in dimensions)


def _check_sites(sites: Sequence[int], number_of_sites: int) -> tuple[int, ...]:
    """Return `sites` as a tuple of Python ints, or raise ValueError unless they are non-empty, distinct and in
    0..N-1. The order is kept: it is the Kronecker order of the operator (module header, eq. (3))."""
    sites = tuple(type_checks.get_integer_label(site, f"site {site!r}") for site in sites)
    if not sites or len(set(sites)) != len(sites) or any(not 0 <= site < number_of_sites for site in sites):
        raise ValueError(f"sites must be distinct integers in 0..{number_of_sites - 1}, got {sites}")
    return sites


def _get_safe_norm(vector: Array) -> Array:
    """Euclidean norm with a finite derivative also at the zero vector (where the derivative of sqrt is infinite and
    jnp.linalg.norm gives NaN gradients): the double-where pattern evaluates the square root only on positive values.
    Used for Krylov residuals, which vanish exactly for eigenstates and stationary states."""
    squared = jnp.sum(jnp.real(vector * jnp.conj(vector)))
    positive = squared > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, squared, 1.0)), 0.0)


def _get_operator_tensor(operator: Array, site_dimensions: tuple[int, ...], dtype) -> Array:
    """Reshape a square (D_A, D_A) operator, with optional leading axes (e.g. a Kraus index), to the tensor
    (..., d_1, ..., d_k, d_1, ..., d_k): output indices first, then input indices, each of the dimension of its site.
    ValueError unless the matrix size equals D_A = d_1 ... d_k."""
    operator = type_checks.check_complex_array(operator, "operator")
    expected = int(np.prod(site_dimensions))
    if operator.ndim < 2 or operator.shape[-2:] != (expected, expected):
        raise ValueError(f"an operator on sites of dimensions {site_dimensions} must have shape "
                         f"({expected}, {expected}), got {operator.shape}")
    return operator.reshape(operator.shape[:-2] + site_dimensions + site_dimensions)


def _contract_with_axes(tensor: Array, operator: Array, axes: tuple[int, ...]) -> Array:
    """Contract an operator with the given axes of a tensor, eq. (4): T'[.., a, ..] = sum_b O[a, b] T[.., b, ..].

    The einsum uses integer labels: the tensor's axes are 0..n-1, the new output indices of the targets are
    n..n+k-1, the operator tensor carries (new labels)(old labels of the target axes), and the output equals the
    tensor's labels with the target labels replaced by the new ones. Example, n = 3, axes (2, 0): operator labels
    [3, 4, 2, 0], tensor [0, 1, 2], output [4, 1, 3]. The axes need not be adjacent or ascending."""
    number_of_axes = tensor.ndim
    site_dimensions = tuple(tensor.shape[axis] for axis in axes)
    operator_tensor = _get_operator_tensor(operator, site_dimensions, tensor.dtype)
    input_labels = list(range(number_of_axes))
    new_labels = list(range(number_of_axes, number_of_axes + len(axes)))
    output_labels = input_labels.copy()
    for label, axis in zip(new_labels, axes):
        output_labels[axis] = label
    return jnp.einsum(operator_tensor, new_labels + [input_labels[axis] for axis in axes], tensor, input_labels,
                      output_labels)


def get_full_matrix_of_operator_on_sites(operator: Array, sites: Sequence[int],
                                         local_dimensions: Sequence[int]) -> Array:
    """The (D, D) matrix of an operator acting on the listed sites of a register, identity on all other sites.

    Mathematics: <s| O_full |s'> = O[s_{q_1}..s_{q_k}, s'_{q_1}..s'_{q_k}] if s_r = s'_r for every site r not in
    the list, and 0 otherwise; for ascending adjacent sites this is 1 (x) ... (x) O (x) ... (x) 1.

    Parameters
    ----------
    operator : (D_A, D_A), first listed site most significant (eq. (3))
    sites : distinct static ints, any order
    local_dimensions : the register (static)

    Returns
    -------
    (D, D) matrix, rows and columns in the order (1). Memory D^2 entries: 1.7e6 for the semi-ladder (2, 3) * 4
    (D = 1296), 2.6e8 (4 GB) for (2, 5) * 4 (D = 10^4); a reference for small registers.

    Implementation: the Kronecker product O (x) I_rest, whose tensor factors are ordered (listed sites, remaining
    sites ascending), reshaped to 2N axes, which are permuted to the site order 0..N-1 (rows and columns alike).
    """
    local_dimensions = check_local_dimensions(local_dimensions)
    number_of_sites = len(local_dimensions)
    sites = list(_check_sites(sites, number_of_sites))
    remaining_sites = [site for site in range(number_of_sites) if site not in sites]
    complex_dtype = COMPLEX_DTYPE
    site_dimensions = tuple(local_dimensions[site] for site in sites)
    operator = _get_operator_tensor(operator, site_dimensions, complex_dtype)
    operator = operator.reshape(int(np.prod(site_dimensions)), int(np.prod(site_dimensions)))
    remaining_dimension = int(np.prod([local_dimensions[site] for site in remaining_sites]))
    kronecker = jnp.kron(operator, jnp.eye(remaining_dimension, dtype=complex_dtype))
    factor_order = sites + remaining_sites                              # site carried by each tensor factor
    factor_dimensions = tuple(local_dimensions[site] for site in factor_order)
    position_of_site = [int(axis) for axis in np.argsort(factor_order)]  # factor axis that holds site q
    permutation = position_of_site + [number_of_sites + axis for axis in position_of_site]
    total_dimension = int(np.prod(local_dimensions))
    return jnp.transpose(kronecker.reshape(factor_dimensions + factor_dimensions),
                         permutation).reshape(total_dimension, total_dimension)


def get_full_matrix_of_terms(hamiltonian_terms, local_dimensions: Sequence[int]) -> Array:
    """The (D, D) matrix H = sum_t c_t (O_t on sites_t) of a list of terms, eq. (9).

    Parameters
    ----------
    hamiltonian_terms : [(sites, operator, coefficient), ...] (fused or not)
    local_dimensions : the register (static)

    Returns
    -------
    (D, D) matrix; memory D^2 entries. A reference for tests and for exact diagonalisation of small registers.

    Implementation: the sum of get_full_matrix_of_operator_on_sites over the terms, each times its coefficient.
    """
    local_dimensions = check_local_dimensions(local_dimensions)
    total_dimension = int(np.prod(local_dimensions))
    matrix = jnp.zeros((total_dimension, total_dimension), dtype=COMPLEX_DTYPE)
    for sites, operator, coefficient in hamiltonian_terms:
        matrix = matrix + coefficient * get_full_matrix_of_operator_on_sites(operator, sites, local_dimensions)
    return matrix


def _contract(tensor: Array, operator: Array, axes: tuple[int, ...]) -> Array:
    """O applied to the listed axes: _contract_blocked for strictly ascending axes (the fast path, this module),
    _contract_with_axes for any other order (one einsum on all axes). Both give the same result to rounding."""
    if all(second > first for first, second in zip(axes, axes[1:])):
        return _contract_blocked(tensor, operator, axes)
    return _contract_with_axes(tensor, operator, axes)


ELEMENTWISE_MAXIMUM_DIMENSION: int = 16


def _contract_blocked(tensor: Array, operator: Array, axes: tuple[int, ...]) -> Array:
    """Same result as _contract_with_axes for strictly ascending axes, computed with fewer passes over memory.

    Why (blocked contraction): one einsum on all N axes of the state is computed by XLA as
    transpose -> small matrix product -> transpose back, i.e. two scattered copies of the whole state for an inner
    product of size D_A (4 for two qubits). The cost of the action is the memory traffic, not the arithmetic.

    Step 1, merge untouched axes (a free reshape, no data moves). For a term on axes 1 and 3 of five:

        tensor [ s0 | s1 | s2 | s3 | s4 ]   ->   blocked [ L , d1 , M , d3 , R ]     L = d0, M = d2, R = d4
                 L    t1   M    t2   R

        in general (L, d_1, M_1, d_2, ..., d_k, R): 2k + 1 axes, however many sites the register has

    Step 2, for D_A <= ELEMENTWISE_MAXIMUM_DIMENSION write the product out as a sum over input levels b of a column
    of the operator times a slice of the state (one site of dimension 2 shown):

        out[:, a, :] = O[a, 0] * blocked[:, 0, :] + O[a, 1] * blocked[:, 1, :]

        code: out = O[:, 0][None, :, None] * blocked[:, 0:1, :] + O[:, 1][None, :, None] * blocked[:, 1:2, :]

    Only element-wise products and sums of slices: XLA fuses them into one loop that reads the state once and writes
    the result once, without transposes. For k sites the sum runs over the D_A = d_1 ... d_k input levels, each column
    broadcast along all k target axes. Larger operators (D_A > ELEMENTWISE_MAXIMUM_DIMENSION) use one einsum on the
    blocked tensor, where the matrix product is large enough to be efficient.

    Parameters
    ----------
    tensor : state or density tensor (any number of axes)
    operator : (D_A, D_A), first listed axis most significant (eq. (3))
    axes : strictly ascending axes of the tensor that the operator acts on; ValueError otherwise

    Returns
    -------
    tensor of the same shape and dtype
    """
    if any(second <= first for first, second in zip(axes, axes[1:])):
        raise ValueError(f"_contract_blocked needs strictly ascending axes, got {axes}")
    shape = tensor.shape
    blocked_shape, target_axes, previous = [], [], 0
    for axis in axes:
        blocked_shape.append(int(np.prod(shape[previous:axis], dtype=int)))
        target_axes.append(len(blocked_shape))
        blocked_shape.append(shape[axis])
        previous = axis + 1
    blocked_shape.append(int(np.prod(shape[previous:], dtype=int)))
    site_dimensions = tuple(shape[axis] for axis in axes)
    blocked = tensor.reshape(blocked_shape)
    if int(np.prod(site_dimensions)) > ELEMENTWISE_MAXIMUM_DIMENSION:
        return _contract_with_axes(blocked, operator, tuple(target_axes)).reshape(shape)
    operator_tensor = _get_operator_tensor(operator, site_dimensions, tensor.dtype)
    coefficient_shape = [1] * len(blocked_shape)
    for axis, dimension in zip(target_axes, site_dimensions):
        coefficient_shape[axis] = dimension
    result = None
    for levels in itertools.product(*[range(dimension) for dimension in site_dimensions]):
        index = [slice(None)] * len(blocked_shape)
        for axis, level in zip(target_axes, levels):
            index[axis] = slice(level, level + 1)
        column = operator_tensor[(Ellipsis,) + levels].reshape(coefficient_shape)
        term = column * blocked[tuple(index)]
        result = term if result is None else result + term
    return result.reshape(shape)
