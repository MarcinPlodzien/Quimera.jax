"""
quimerajax.hybrid_register
==========================

Hamiltonians of hybrid registers written with typed local factors, their translation into terms of the active register, and
the action H psi, either through the general contraction of the active register or through a banded path for bosonic factors.

Writing a Hamiltonian
---------------------
A term is a coefficient times a product of local factors, at most one factor per site:

    term = (factors, coefficient)          factors = ((site, factor), (site, factor), ...)

    site    : an index of the register or the name of a site
    factor  : on a boson site, a label of boson_operators.BOSON_LABELS, or a tuple of them (a product in the written
              order: ("adag", "adag", "a", "a") is a^dagger a^dagger a a);
              on a qudit site, a label of QUDIT_LABELS (spin operators of the active register), or a tuple of them;
              on any site, a complex matrix of the site's dimension (a displacement, a Gell-Mann matrix, a projector)

Example, two qubits on a cavity with the Jaynes-Cummings coupling and a Kerr term:

    register = make_register([qudit(2, "q0"), boson(10, "c"), qudit(2, "q1")])
    H = [((("c", "n"),), omega),
         ((("c", "adag"), ("q0", "F-")), g), ((("c", "a"), ("q0", "F+")), g),       a^dag S^-_0 + a S^+_0
         ((("c", "adag"), ("q1", "F-")), g), ((("c", "a"), ("q1", "F+")), g),
         ((("c", ("adag", "adag", "a", "a")),), kerr / 2)]

A boson label on a qudit site, or a qudit label on a boson site, is a TypeError: the register is typed, and the
factor must belong to its site. For a qubit, F+- = sigma^+- and F_a = sigma_a / 2.

Translation into active-axis terms
---------------------------------
The contraction kernels take terms (sites, operator, coefficient) on a register of local dimensions >= 2. get_engine_terms
builds each local factor matrix, removes the n_max-0 bosons (registers explains why), and forms the Kronecker
product of the remaining factors in ascending site order:

    user term   ((c, "adag"), (q0, "F-")),  g          register (q0: 2, c: 11, q1: 2)
    engine term  sites (0, 1), operator  F-  (x)  a^dagger  (22 x 22), coefficient g     (q0 before c: ascending)

A factor on a n_max-0 boson is a 1 x 1 matrix: a, a^dagger, n, x, p give 0, so the whole term drops out (the mode is
frozen in its vacuum); identity and parity give 1, and the term stays with the factor removed. A term whose factors
all sit on n_max-0 bosons is a constant c * <0|...|0>; it is kept as that constant times the identity on the first
engine site, so the energy is unchanged.

Three representations of the same Hamiltonian
---------------------------------------------
    matrix-free      apply_hamiltonian: H psi from the local factors, never forming H; memory of a few states.
                     This is what the dynamics uses (and why large registers fit in memory).
    sparse matrix    get_sparse_matrix: H as a SciPy CSR matrix, built by Kronecker products of the local factors
                     with identities, independently of the active register. Memory about (number of non-zeros) x 16 bytes;
                     useful for SciPy eigensolvers and expm_multiply, and as a check of the matrix-free action.
    dense matrix     get_full_matrix: H as a full array, D^2 x 16 bytes; only for small registers and tests.

All three are built from the same engine terms, and the tests check that they agree to rounding.

Two ways to compute H psi (method, explicit)
--------------------------------------------
"general": the engine terms through quimerajax._tensor.apply_hamiltonian (matrix-free). A term on a mode of cutoff
n_max and a qubit is one dense (2 (n_max + 1))-dimensional operator: for n_max = 20 that is 42 multiplications per
amplitude.

"banded": a bosonic factor given by labels has one to three non-zero diagonals (boson_operators.get_diagonals). Its
action along the mode axis is a shift of the axis times a vector, one pass over the state:

    diagonal k = +1 of a (values sqrt(1) .. sqrt(n_max)):

    psi   along the mode axis   [ p0   p1   p2   ...  p_nmax ]
    shift by k = +1             [ p1   p2   p3   ...  p_nmax   0 ]       slice from k, pad with zeros at the end
    times values                [ 1*p1  sqrt2*p2  ...  sqrt(nmax)*p_nmax  0 ]   = (a psi)

Factors on different sites commute, so a term is applied factor by factor: every banded boson factor by shifts, then
all remaining factors (qudits and dense boson matrices) together as one small dense operator by the fast contraction
in Quimera. For one Jaynes-Cummings term the work per amplitude falls from 2 (n_max + 1) to about
2 + 2: one shift and a 2 x 2 qubit factor. Irregular sparse factors use coordinate gathers and segment sums. Explicit dense matrices use the dense contraction. Both methods give the same numbers to rounding (tests/test_hybrid_register.py).

Measured (2026-12-06, 2 CPU cores, double precision, one application of H, both compiled): a chain of qubits with
Ising XX bonds and fields, each qubit coupled to one cavity by Jaynes-Cummings terms, cavity n and Kerr terms.

    qubits  cutoff    states     general    banded    ratio
       8      10       2,816     0.84 ms   0.42 ms    2.0
       8      40      10,496     4.4 ms    1.8 ms     2.5
      12      10      45,056      31 ms     14 ms     2.1
      12      40     167,936     107 ms     68 ms     1.6
      14      30     507,904     396 ms    196 ms     2.0

The gain is a factor of about 2, not the ratio of operation counts, because the qubit-only terms (fields and bonds)
cost the same in both methods and because every term still reads and writes the whole state once: at these sizes the
action is limited by memory traffic, and the banded path saves arithmetic,
not passes. Script: benchmarks/benchmark_banded_action.py.

The banded action is compiled once per structure of the Hamiltonian (sites, labels, diagonal offsets, matrix shapes);
the values (coefficients, matrices, diagonal values) are arguments of the compiled program, so changing a coupling
does not recompile.

Contents
--------
QUDIT_LABELS                       ("Fx", "Fy", "Fz", "F+", "F-", "identity")
ACTION_METHODS                     ("general", "banded")
BANDED_MAXIMUM_DIAGONALS           3
get_local_factor_matrix(register, site, factor)     the matrix of one factor on one site (type checked)
get_engine_terms(terms, register)  [(engine sites, operator, coefficient), ...] for the active axes
get_full_matrix(terms, register)   dense matrix of H on the user register (a reference, small registers only)
get_sparse_matrix(terms, register) scipy.sparse CSR matrix of H on the user register (larger references, SciPy
                                   solvers, comparisons with QuTiP)
apply_hamiltonian(state, terms, register, is_density_tensor, method)   H psi, or H rho on the ket axes
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import _tensor as multi_qudit, _spin as spin_operators   # noqa: E402

from . import boson_operators, registers, states, type_checks   # noqa: E402
from .configuration import COMPLEX_DTYPE   # noqa: E402

Array = jax.Array

QUDIT_LABELS: tuple[str, ...] = ("Fx", "Fy", "Fz", "F+", "F-", "identity")
"""Labels of qudit factors: spin operators F_x, F_y, F_z, F_+, F_- of the active register (spin S = (d - 1)/2), identity."""

ACTION_METHODS: tuple[str, ...] = ("general", "banded")
"""How apply_hamiltonian computes H psi (module docstring)."""

BANDED_MAXIMUM_DIAGONALS: int = 3
"""A boson factor given by labels with at most this many non-zero diagonals is applied by shifts in the banded method;
more diagonals (x^3, a dense matrix) go into the dense part of the term."""

_QUDIT_AXIS_OF_LABEL = {"Fx": "x", "Fy": "y", "Fz": "z", "F+": "+", "F-": "-"}


# ---------------------------------------------------------------------------------------------- local factors
def _is_label_factor(factor) -> bool:
    return isinstance(factor, str) or (isinstance(factor, (tuple, list)) and len(factor) > 0
                                       and all(isinstance(label, str) for label in factor))


def _get_qudit_label_matrix(labels, dimension: int) -> Array:
    labels = (labels,) if isinstance(labels, str) else tuple(labels)
    product = None
    for label in labels:
        if label not in QUDIT_LABELS:
            raise ValueError(f"a qudit label must be one of {QUDIT_LABELS}, got {label!r}")
        matrix = (jnp.eye(dimension, dtype=COMPLEX_DTYPE) if label == "identity"
                  else spin_operators.get_spin_operator(dimension, _QUDIT_AXIS_OF_LABEL[label]))
        product = matrix if product is None else product @ matrix
    return product


def _checked_sparse(factor, site):
    matrix = factor.tocsr()
    if matrix.dtype != np.dtype(COMPLEX_DTYPE):
        raise TypeError(f"sparse factor on {site.name!r} must have dtype {np.dtype(COMPLEX_DTYPE)}")
    if matrix.shape != (site.local_dimension, site.local_dimension):
        raise ValueError(f"sparse factor on {site.name!r} has the wrong shape {matrix.shape}")
    type_checks.check_finite_if_concrete(matrix.data, "sparse factor data")
    return matrix


def get_local_factor_matrix(register, site, factor) -> Array:
    """The matrix of one local factor on one site of the register, after the type checks.

    Parameters
    ----------
    register : a tuple from registers.make_register
    site : index or name of the site
    factor : a label or tuple of labels of the site's type, or a complex matrix of the site's local dimension

    Returns
    -------
    complex array (d, d), d the local dimension of the site (1 for a n_max-0 boson)

    Raises
    ------
    TypeError for a label of the other site type (a boson label on a qudit, a qudit label on a boson), and for a
    matrix that is not complex of the configured dtype.
    ValueError for an unknown label or a matrix of the wrong shape.
    """
    site_object = registers.get_site(register, site)
    dimension = site_object.local_dimension
    if scipy.sparse.issparse(factor):
        return jnp.asarray(_checked_sparse(factor, site_object).toarray(), dtype=COMPLEX_DTYPE)
    if _is_label_factor(factor):
        labels = (factor,) if isinstance(factor, str) else tuple(factor)
        boson_labels = [label for label in labels if label in boson_operators.BOSON_LABELS and label != "identity"]
        qudit_labels = [label for label in labels if label in QUDIT_LABELS and label != "identity"]
        if site_object.site_type == "qudit":
            if boson_labels:
                raise TypeError(f"boson operator {boson_labels} on the qudit site {site_object.name!r}: the register "
                                "is typed, and a, adag, n, x, p, parity belong to boson sites")
            return jnp.asarray(_get_qudit_label_matrix(labels, dimension), dtype=COMPLEX_DTYPE)
        if qudit_labels:
            raise TypeError(f"qudit operator {qudit_labels} on the boson site {site_object.name!r}: the register is "
                            "typed, and spin operators belong to qudit sites")
        return boson_operators.get_operator_of_labels(labels, site_object.n_max)
    matrix = type_checks.check_complex_array(factor, f"factor on site {site_object.name!r}")
    if matrix.shape != (dimension, dimension):
        raise ValueError(f"a matrix factor on site {site_object.name!r} must have shape ({dimension}, {dimension}), "
                         f"got {matrix.shape}")
    return matrix


def _get_checked_term(term, register):
    """((user site index, factor), ...) sorted by site, and the coefficient, after the structural checks."""
    if not isinstance(term, (tuple, list)) or len(term) != 2:
        raise ValueError(f"a term must be (factors, coefficient), got {term!r}")
    factors, coefficient = term
    coefficient = type_checks.get_complex_scalar(coefficient, "the coefficient of a term")
    if not isinstance(factors, (tuple, list)) or not factors:
        raise ValueError(f"the factors of a term must be a non-empty tuple of (site, factor), got {factors!r}")
    indexed = []
    for entry in factors:
        if not isinstance(entry, (tuple, list)) or len(entry) != 2:
            raise ValueError(f"a factor must be (site, factor), got {entry!r}")
        site, factor = entry
        index = site if not isinstance(site, str) else registers.get_site_index(register, site)
        registers.get_site(register, index)
        indexed.append((type_checks.get_integer_label(index, "site"), factor))
    sites = [index for index, _ in indexed]
    if len(set(sites)) != len(sites):
        raise ValueError(f"a term has at most one factor per site (write a product on one site as a tuple of labels), "
                         f"got sites {sites}")
    return tuple(sorted(indexed, key=lambda pair: pair[0])), coefficient


def _check_terms(terms) -> list:
    if not isinstance(terms, (tuple, list)):
        raise ValueError("terms must be a list of (factors, coefficient)")
    return list(terms)


# ---------------------------------------------------------------------------------------------- engine terms
def _sparse_boson_factor(register, index, factor):
    site = register[index]
    if scipy.sparse.issparse(factor):
        return _checked_sparse(factor, site)
    if site.site_type == "boson" and _is_label_factor(factor):
        labels = (factor,) if isinstance(factor, str) else tuple(factor)
        if all(label in boson_operators.BOSON_LABELS for label in labels):
            return boson_operators._sparse_product(labels, site.n_max)
    return get_local_factor_matrix(register, index, factor)


def _get_reduced_term(term, register, factor_matrix):
    """(kept factors [(engine axis, user index, factor, matrix)], scalar from the n_max-0 factors, coefficient)."""
    factors, coefficient = _get_checked_term(term, register)
    kept, scalar = [], 1.0 + 0.0j
    for index, factor in factors:
        matrix = factor_matrix(register, index, factor)
        if register[index].local_dimension == 1:
            scalar = scalar * matrix[0, 0]               # a, adag, n, x, p give 0; identity and parity give 1
        else:
            kept.append((registers.get_engine_index_of_site(register, index), index, factor, matrix))
    return kept, scalar, coefficient


def get_engine_terms(terms, register) -> list:
    """The Hamiltonian as active-axis terms on the engine register.

    Parameters
    ----------
    terms : [(factors, coefficient), ...] (module docstring)
    register : a tuple from registers.make_register

    Returns
    -------
    [(engine sites ascending, operator (D_A, D_A) = Kronecker product of the factors in that order, coefficient), ...]
    on registers.get_engine_local_dimensions(register); terms that vanish on a n_max-0 boson are left out, and
    constants are put on the first engine site as constant * identity.
    """
    engine_terms = []
    for term in _check_terms(terms):
        kept, scalar, coefficient = _get_reduced_term(term, register, get_local_factor_matrix)
        try:
            if complex(scalar) == 0.0:
                continue                                     # a ladder or number operator on a frozen vacuum
        except (TypeError, jax.errors.ConcretizationTypeError):
            pass
        if not kept:
            dimension = registers.get_engine_local_dimensions(register)[0]
            engine_terms.append(((0,), scalar * jnp.eye(dimension, dtype=COMPLEX_DTYPE), coefficient))
            continue
        operator = kept[0][3]
        for _, _, _, matrix in kept[1:]:
            operator = jnp.kron(operator, matrix)
        engine_terms.append((tuple(axis for axis, _, _, _ in kept), (scalar * operator).astype(COMPLEX_DTYPE),
                             coefficient))
    return engine_terms


def get_full_matrix(terms, register) -> Array:
    """The dense matrix of H on the user register (dimension prod of get_local_dimensions), for checks on small
    registers. Built from the engine terms by quimerajax._tensor.get_full_matrix_of_terms; the axes of length 1
    of n_max-0 bosons do not change the flattened index, so the engine matrix is the user matrix."""
    engine_terms = get_engine_terms(terms, register)
    dimension = int(np.prod(registers.get_local_dimensions(register)))
    if not engine_terms:
        return jnp.zeros((dimension, dimension), dtype=COMPLEX_DTYPE)
    return multi_qudit.get_full_matrix_of_terms(engine_terms, registers.get_engine_local_dimensions(register))


def get_sparse_matrix(terms, register):
    """H on the user register as a scipy.sparse CSR matrix of the configured complex dtype.

    Parameters
    ----------
    terms : [(factors, coefficient), ...] (module docstring)
    register : a tuple from registers.make_register

    Construction (independent of the active register): for every engine term, the Kronecker product over all user sites of
    the local factor or the identity, times the coefficient, summed. Sites of dimension 1 contribute a factor 1 x 1,
    so the result has dimension prod(get_local_dimensions(register)) and the flattened index of a state tensor.

        term on (q0, c) of the register (q0, c, q1):   F-  (x)  a^dagger  (x)  1_q1        sparse kron, left to right
    """
    numpy_dtype = np.dtype(COMPLEX_DTYPE)
    dimensions = registers.get_local_dimensions(register)
    total = int(np.prod(dimensions))
    result = scipy.sparse.csr_matrix((total, total), dtype=numpy_dtype)
    for term in _check_terms(terms):
        kept, scalar, coefficient = _get_reduced_term(term, register, _sparse_boson_factor)
        factor_of_site = {index: matrix for _, index, _, matrix in kept}
        product = scipy.sparse.identity(1, dtype=numpy_dtype, format="csr")
        for index, dimension in enumerate(dimensions):
            local = factor_of_site.get(index)
            local = (scipy.sparse.identity(dimension, dtype=numpy_dtype, format="csr") if local is None
                     else scipy.sparse.csr_matrix(local))
            product = scipy.sparse.kron(product, local, format="csr")
        result = result + complex(scalar * coefficient) * product
    result.eliminate_zeros()
    return result.astype(numpy_dtype)


# ---------------------------------------------------------------------------------------------- banded action
def _shift_along_axis(tensor: Array, values: Array, offset: int, axis: int) -> Array:
    """(O psi)[.., i, ..] = v * psi[.., i + offset, ..] along `axis`, for one diagonal of O (boson_operators):
    rows i = max(0, -offset) .. D - 1 - max(0, offset), values of length D - |offset|; zeros elsewhere."""
    dimension = tensor.shape[axis]
    length = dimension - abs(offset)
    source = jax.lax.slice_in_dim(tensor, max(0, offset), max(0, offset) + length, axis=axis)
    shape = [1] * tensor.ndim
    shape[axis] = length
    product = source * values.reshape(shape)
    padding = [(0, 0)] * tensor.ndim
    padding[axis] = (max(0, -offset), max(0, offset))   # rows below the band (offset < 0) or above it (offset > 0)
    return jnp.pad(product, padding)


def _local_plan(matrix):
    """Prepare a dense block, a small set of diagonals, or irregular sparse coordinates."""
    if not scipy.sparse.issparse(matrix):
        return "dense", matrix
    coords = matrix.tocoo()
    offsets = tuple(int(k) for k in np.unique(coords.col - coords.row))
    if len(offsets) <= BANDED_MAXIMUM_DIAGONALS:
        return offsets, tuple(jnp.asarray(matrix.diagonal(k), dtype=COMPLEX_DTYPE) for k in offsets)
    return "coo", (jnp.asarray(coords.data, dtype=COMPLEX_DTYPE), jnp.asarray(coords.row), jnp.asarray(coords.col))


def _local_action(state, axis, form, values):
    if form == "dense":
        return multi_qudit._contract(state, values, (axis,))
    if form == "coo":
        data, rows, columns = values
        front = jnp.moveaxis(state, axis, 0)
        products = front[columns] * data.reshape((-1,) + (1,) * (front.ndim - 1))
        return jnp.moveaxis(jax.ops.segment_sum(products, rows, num_segments=front.shape[0]), 0, axis)
    if not form:
        return jnp.zeros_like(state)
    return sum(_shift_along_axis(state, v, k, axis) for k, v in zip(form, values))


def _get_banded_plan(terms, register):
    """(structure, values): a hashable structure of the Hamiltonian (static under jit) and the matching values.

    structure: tuple over terms of (banded factors ((axis, offsets), ...), dense axes (ascending)); values: tuple over
    terms of (tuple of tuples of diagonal values, dense operator or None, coefficient).
    """
    return _get_action_plan(terms, register, _sparse_boson_factor)


def _general_factor(register, index, factor):
    if scipy.sparse.issparse(factor):
        return _checked_sparse(factor, register[index])
    return get_local_factor_matrix(register, index, factor)


def _get_action_plan(terms, register, factor_matrix):
    structure, values = [], []
    for term in _check_terms(terms):
        kept, scalar, coefficient = _get_reduced_term(term, register, factor_matrix)
        banded_structure, banded_values, dense = [], [], []
        for axis, _, _, matrix in kept:
            form, data = _local_plan(matrix)
            if form == "dense":
                dense.append((axis, data))
            else:
                banded_structure.append((axis, form))
                banded_values.append(data)
        if len(dense) > 1 and math.prod(op.shape[0] for _, op in dense) > multi_qudit.ELEMENTWISE_MAXIMUM_DIMENSION:
            # A large product of local matrices acts successively, without materialising its Kronecker product.
            for axis, op in dense:
                banded_structure.append((axis, "dense"))
                banded_values.append(op)
            dense = []
        dense_axes = tuple(axis for axis, _ in dense)
        operator = None
        if dense:
            operator = dense[0][1]
            for _, matrix in dense[1:]:
                operator = jnp.kron(operator, matrix)
        structure.append((tuple(banded_structure), dense_axes))
        values.append((tuple(banded_values), operator, scalar * coefficient))
    return tuple(structure), tuple(values)


def _apply_banded(state: Array, values, structure) -> Array:
    """sum over terms of coefficient * (banded factors by shifts) (dense factors by the fast contraction) psi."""
    result = jnp.zeros_like(state)
    for (banded, dense_axes), (diagonal_values, operator, coefficient) in zip(structure, values):
        image = state
        for (axis, offsets), factor_values in zip(banded, diagonal_values):
            image = _local_action(image, axis, offsets, factor_values)
        if dense_axes:
            image = multi_qudit._contract(image, operator, dense_axes)
        result = result + coefficient * image
    return result


_apply_banded_compiled = jax.jit(_apply_banded, static_argnums=(2,))


def prepare_banded_action(factor_products, register, is_density_tensor: bool):
    """Prepare fixed local factors once and return apply(state, coefficients).

    factor_products lists the factors of each term in order. The returned function accepts one
    scalar per product, including terms on frozen modes. Coefficients and states can be traced.
    """
    if not isinstance(is_density_tensor, bool):
        raise TypeError("is_density_tensor must be a bool")
    terms = [(factors, 1.0) for factors in factor_products]
    structure, values = _get_banded_plan(terms, register)
    values = jax.tree.map(lambda value: jnp.array(value, copy=True), values)

    def apply(state, coefficients):
        if len(coefficients) != len(values):
            raise ValueError(f"expected {len(values)} coefficients")
        engine_state = states.to_engine_tensor(state, register, is_density_tensor)
        operands = tuple((bands, matrix, scale * type_checks.get_complex_scalar(c, "coefficient"))
                         for (bands, matrix, scale), c in zip(values, coefficients))
        result = _apply_banded_compiled(engine_state, operands, structure)
        return states.from_engine_tensor(result, register, is_density_tensor)
    return apply


def apply_hamiltonian(state, terms, register, is_density_tensor: bool, method: str) -> Array:
    """H psi for a state tensor of the register, or H rho (ket axes) for a density tensor.

    Parameters
    ----------
    state : complex tensor of shape get_local_dimensions(register), or that shape twice for a density tensor
    terms : [(factors, coefficient), ...] (module docstring)
    register : a tuple from registers.make_register
    is_density_tensor : bool
    method : "general" (matrix-free action of the engine terms) or "banded" (shifts for bosonic label
             factors, the fast contraction for the rest), see the module docstring

    Returns
    -------
    tensor of the same shape as `state`
    """
    if method not in ACTION_METHODS:
        raise ValueError(f"method must be one of {ACTION_METHODS}, got {method!r}")
    engine_state = states.to_engine_tensor(state, register, is_density_tensor)
    factors = _sparse_boson_factor if method == "banded" else _general_factor
    structure, values = _get_action_plan(terms, register, factors)
    result = _apply_banded_compiled(engine_state, values, structure)
    return states.from_engine_tensor(result, register, is_density_tensor)
