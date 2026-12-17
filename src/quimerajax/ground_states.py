"""
quimerajax.ground_states
========================

Ground states and the lowest few eigenstates of a register Hamiltonian, matrix-free.

Method
------
Restarted Lanczos on the banded action of hybrid_register. One cycle builds a Krylov space of krylov_dimension
vectors from the current vector v (the twice-reorthogonalised Lanczos of the Krylov propagator), diagonalises the
tridiagonal matrix, and replaces v by the Ritz vector of the lowest Ritz value. After every cycle the energy
E = <v|H|v> and the residual norm ||H v - E v|| are measured with one more action of H, and the iteration stops when

    ||H v - E v|| <= tolerance * max(1, |E|)

or after maximum_restarts cycles. The residual is measured, never estimated, and `converged` reports whether the
criterion was met. The residual bounds the energy error: an eigenvalue lies within ||H v - E v|| of E.

The cost of one cycle is krylov_dimension + 1 actions of H and krylov_dimension stored vectors. The number of cycles
grows as the gap above the ground level closes, relative to the width of the spectrum.

Lowest k states (locking)
-------------------------
The states are found one after another. For the state number j the action is P H P with P the projector orthogonal to
the j states already found, and the start vector is projected in the same way, so the Krylov space stays orthogonal
to them. A degenerate level therefore comes out as an orthonormal basis of the level. The states are sorted by energy
at the end. The error of a state found later contains the errors of the states locked before it.

Start vectors
-------------
Lanczos finds the lowest eigenstate that has a non-zero overlap with the start vector. A start vector inside one
symmetry sector stays in that sector. get_random_state gives a vector with weight on every basis state.

Phase
-----
Returned states are normalised and their global phase is fixed: the amplitude of largest modulus is real and
positive.

Full diagonalisation
--------------------
The functions ending in _with_full_matrix diagonalise the dense matrix of H (hybrid_register.get_full_matrix) with
jnp.linalg.eigh: exact to rounding, memory D^2 and time D^3 for D amplitudes, so for registers up to a few thousand
amplitudes. They return the same keys as the Lanczos functions, with number_of_restarts and converged set to None,
and they are differentiable in the coefficients in both modes where the levels involved are not degenerate. Inside
a degenerate level the basis returned is the one eigh chooses. The energy of find_ground_state_with_full_matrix carries
the Hellmann-Feynman rule dE = <v| dH |v>, so its gradient costs one diagonalisation and no eigenvector derivative.

Compilation and batches
-----------------------
The solver is compiled once per structure of the Hamiltonian (sites, labels, matrix shapes), Krylov dimension and
maximum number of restarts; coefficients, start vectors and the tolerance are arguments of the compiled program.
jax.vmap over coefficients solves many Hamiltonians of one structure at once, each to its own convergence.

Derivatives of the Lanczos ground state
---------------------------------------
"state" and "energy" of find_ground_state_with_lanczos are differentiable in the coefficients, in forward and
reverse mode, by a derivative rule at the converged solution; the Lanczos iterations are never differentiated. For a
change dH of the Hamiltonian,

    dE   = <v| dH |v>                                     (Hellmann-Feynman)
    (H - E) x = -(1 - |v><v|) dH v ,   <v|x> = 0          (response of the state)
    dv   = x + i c v ,   c = -Im(x_p) / v_p               (p the amplitude of largest modulus, kept real positive)

The linear system is solved matrix-free by conjugate gradients on the complement of v, where H - E is positive, to
the relative tolerance of the eigensolver and with at most krylov_dimension * maximum_restarts iterations. The rule
assumes a converged state and a non-degenerate ground level: at a degenerate level the response is not defined, and
find_low_lying_states_with_lanczos reports that case. "residual_norm", "number_of_restarts" and "converged" are
diagnostics and carry no derivative, and the result does not depend on the start vector. The states of
find_low_lying_states_with_lanczos carry no derivative.

get_two_shift_derivative gives the derivative of any function of the coefficients along one direction from two
evaluations at shifted coefficients, (f(c + delta g) - f(c - delta g)) / (2 delta), the form that needs only ground
states at two shifted Hamiltonians.

Contents
--------
get_random_state(register, key)                  normalised complex Gaussian state tensor of the register
find_ground_state_with_lanczos(terms, register, initial_state, krylov_dimension, tolerance, maximum_restarts)
find_low_lying_states_with_lanczos(terms, register, initial_states, number_of_states, krylov_dimension, tolerance,
                                   maximum_restarts, degeneracy_tolerance)
find_ground_state_with_full_matrix(terms, register)
find_low_lying_states_with_full_matrix(terms, register, number_of_states, degeneracy_tolerance)
get_eigensystem_with_full_matrix(terms, register)   all energies and eigenstates of the dense H
get_local_expectation_values(state, register, site_operators, is_density_tensor)   one-site expectation values
get_stacked_local_expectation_values(state, register, site, operators, is_density_tensor)   the same for one
                                                 stacked array of operators on one site
get_two_shift_derivative(function, coefficients, direction, shift)   central difference along one direction
"""
from __future__ import annotations

from functools import lru_cache, partial
import math

import jax
import jax.numpy as jnp

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import _unitary as _engine   # noqa: E402
from . import _tensor as multi_qudit   # noqa: E402
from . import closed_system_dynamics, hybrid_register, registers, states, type_checks   # noqa: E402
from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # noqa: E402

Array = jax.Array


def _fix_phase(vector: Array) -> Array:
    """The vector times the phase that makes its amplitude of largest modulus real and positive."""
    pivot = vector[jnp.argmax(jnp.abs(vector))]
    modulus = jnp.abs(pivot)
    phase = jnp.where(modulus > 0, pivot / jnp.where(modulus > 0, modulus, 1.0), 1.0)
    return vector * jnp.conj(phase)


def _project_out(vector: Array, locked: Array) -> Array:
    """vector - sum_j |l_j><l_j|vector> for the rows l_j of locked (orthonormal or zero)."""
    return vector - (jnp.conj(locked) @ vector) @ locked


def _normalise(vector: Array) -> Array:
    norm = multi_qudit._get_safe_norm(vector)
    return vector / jnp.where(norm > 0, norm, 1.0)


@partial(jax.jit, static_argnames=("structure", "krylov_dimension", "maximum_restarts"))
def _solve(start, locked, values, structure, krylov_dimension, tolerance, maximum_restarts):
    """Lowest eigenpair of P H P, P the projector orthogonal to the rows of locked. start: engine tensor."""
    shape = start.shape

    def action(tensor):
        vector = _project_out(tensor.reshape(-1), locked)
        image = hybrid_register._apply_banded(vector.reshape(shape), values, structure).reshape(-1)
        return _project_out(image, locked).reshape(shape)

    def measure(vector):
        image = action(vector.reshape(shape)).reshape(-1)
        energy = jnp.real(jnp.vdot(vector, image))
        return energy, multi_qudit._get_safe_norm(image - energy * vector)

    def is_converged(energy, residual):
        return residual <= tolerance * jnp.maximum(1.0, jnp.abs(energy))

    def one_cycle(carry):
        vector, _, _, count = carry
        basis, alphas, betas, _, _, genuine = _engine._run_lanczos(action, vector.reshape(shape), krylov_dimension)
        # rows beyond a Lanczos breakdown are padding: move them above every Ritz value of the active block
        ceiling = alphas[0] + 2.0 * (1.0 + jnp.sum(jnp.abs(alphas - alphas[0])) + 2.0 * jnp.sum(jnp.abs(betas)))
        diagonal = jnp.where(jnp.arange(krylov_dimension) < genuine, alphas, ceiling)
        _, ritz_vectors = jnp.linalg.eigh(_engine._get_tridiagonal_matrix(diagonal, betas))
        vector = _normalise(_project_out(ritz_vectors[:, 0].astype(basis.dtype) @ basis, locked))
        energy, residual = measure(vector)
        return vector, energy, residual, count + 1

    def goes_on(carry):
        _, energy, residual, count = carry
        return jnp.logical_and(jnp.logical_not(is_converged(energy, residual)), count < maximum_restarts)

    first = _normalise(_project_out(start.reshape(-1), locked))
    energy, residual = measure(first)
    vector, energy, residual, count = jax.lax.while_loop(goes_on, one_cycle, (first, energy, residual, jnp.array(0)))
    return _fix_phase(vector).reshape(shape), energy, residual, count, is_converged(energy, residual)


@lru_cache(maxsize=64)
def _get_derivative_rule(structure, maximum_iterations):
    """attach(values, vector, energy, tolerance) -> (vector, energy): the identity on a converged ground state,
    with the derivative rule of the module docstring with respect to values."""

    def solve(residuals, right_hand_side):
        """x = (1 - P) (H - E)^+ (1 - P) b by conjugate gradients on the complement of the ground state."""
        operands, vector, energy, tolerance = residuals
        shape = vector.shape
        flat = vector.reshape(-1)

        def project(other):
            return other - jnp.vdot(flat, other) * flat

        def shifted(other):                                           # (1 - P)(H - E)(1 - P), positive on the complement
            inside = project(other)
            image = hybrid_register._apply_banded(inside.reshape(shape), operands, structure).reshape(-1)
            return project(image - energy * inside)

        def conjugate_gradients(matvec, vector_b):
            return jax.scipy.sparse.linalg.cg(matvec, vector_b, x0=jnp.zeros_like(flat), tol=tolerance, atol=0.0,
                                              maxiter=maximum_iterations)[0]

        # custom_linear_solve carries the forward, reverse and batching rules of the solve
        response = jax.lax.custom_linear_solve(shifted, project(right_hand_side), conjugate_gradients,
                                               symmetric=True)
        return project(response)

    @jax.custom_jvp
    def attach(values, vector, energy, tolerance):
        return vector, energy

    @jax.jit   # compiled once per structure, so a gradient taken outside jit does not trace the solve at every call
    def get_changes(values, vector, energy, tolerance, values_change):
        shape = vector.shape
        flat = vector.reshape(-1)
        change = jax.jvp(partial(_apply_plan_to, vector, structure), (values,), (values_change,))[1].reshape(-1)   # dH v
        energy_change = jnp.real(jnp.vdot(flat, change))
        residuals = jax.lax.stop_gradient((values, vector, energy, tolerance))
        response = solve(residuals, -change)
        pivot = jnp.argmax(jnp.abs(flat))
        rotation = -jnp.imag(response[pivot]) / jnp.real(flat[pivot])
        return (response + 1j * rotation * flat).reshape(shape), energy_change

    @attach.defjvp
    def rule(primals, tangents):
        values, vector, energy, tolerance = primals
        return (vector, energy), get_changes(values, vector, energy, tolerance, tangents[0])

    return attach


def _apply_plan_to(tensor, structure, values):
    return hybrid_register._apply_banded(tensor, values, structure)


def _check_solver_arguments(krylov_dimension, tolerance, maximum_restarts, size: int) -> tuple[int, int]:
    dimension = type_checks.get_integer_label(krylov_dimension, "krylov_dimension")
    restarts = type_checks.get_integer_label(maximum_restarts, "maximum_restarts")
    if dimension < 2:
        raise ValueError(f"krylov_dimension must be at least 2, got {dimension}")
    if restarts < 1:
        raise ValueError(f"maximum_restarts must be at least 1, got {restarts}")
    type_checks.check_real_scalar(tolerance, "tolerance")
    if not isinstance(tolerance, jax.core.Tracer) and not float(tolerance) > 0:
        raise ValueError(f"tolerance must be positive, got {tolerance!r}")
    return min(dimension, size), restarts


def get_random_state(register, key) -> Array:
    """A normalised state tensor with independent complex Gaussian amplitudes (a start vector for the eigensolvers).

    Parameters
    ----------
    register : a tuple from registers.make_register
    key : a JAX random key (jax.random.key(seed))

    Returns
    -------
    complex tensor of shape get_local_dimensions(register), norm 1
    """
    shape = registers.get_local_dimensions(register)
    parts = jax.random.normal(key, (2,) + shape, dtype=REAL_DTYPE)
    amplitudes = (parts[0] + 1j * parts[1]).astype(COMPLEX_DTYPE)
    return amplitudes / jnp.linalg.norm(amplitudes.reshape(-1))


def find_ground_state_with_lanczos(terms, register, initial_state, krylov_dimension, tolerance,
                                   maximum_restarts) -> dict:
    """The ground state of H by restarted Lanczos on the matrix-free action (module docstring).

    Parameters
    ----------
    terms : [(factors, coefficient), ...] (hybrid_register); H must be Hermitian. Coefficients may be traced.
    register : a tuple from registers.make_register
    initial_state : complex tensor of shape get_local_dimensions(register), the start vector (any norm, not zero);
                    it must overlap with the ground state (get_random_state)
    krylov_dimension : int >= 2, Lanczos vectors per cycle (20 to 60 typical); capped at the Hilbert-space dimension
    tolerance : positive real, the relative residual at which the iteration stops
    maximum_restarts : int >= 1, the largest number of Lanczos cycles

    Returns
    -------
    dict with
        "state"              complex tensor of the register, normalised, largest amplitude real positive
        "energy"             real scalar <state|H|state>, in the units of the coefficients
        "residual_norm"      real scalar ||H state - energy state||
        "number_of_restarts" integer scalar, Lanczos cycles performed
        "converged"          boolean scalar, residual_norm <= tolerance * max(1, |energy|)

    "state" and "energy" are differentiable in the coefficients in both modes (module docstring, Derivatives).
    """
    start = states.to_engine_tensor(initial_state, register, False)
    dimension, restarts = _check_solver_arguments(krylov_dimension, tolerance, maximum_restarts, start.size)
    structure, values = closed_system_dynamics._prepare_action(terms, register)
    locked = jnp.zeros((0, start.size), dtype=COMPLEX_DTYPE)
    tolerance = jnp.asarray(tolerance, dtype=REAL_DTYPE)
    vector, energy, residual, count, converged = jax.lax.stop_gradient(_solve(
        jax.lax.stop_gradient(start), locked, jax.lax.stop_gradient(values), structure, dimension, tolerance,
        restarts))
    vector, energy = _get_derivative_rule(structure, dimension * restarts)(values, vector, energy, tolerance)
    return {"state": states.from_engine_tensor(vector, register, False), "energy": energy,
            "residual_norm": residual, "number_of_restarts": count, "converged": converged}


def find_low_lying_states_with_lanczos(terms, register, initial_states, number_of_states, krylov_dimension,
                                       tolerance, maximum_restarts, degeneracy_tolerance) -> dict:
    """The lowest number_of_states eigenstates of H, one after another by locking (module docstring).

    Parameters
    ----------
    terms, register, krylov_dimension, tolerance, maximum_restarts : as in find_ground_state_with_lanczos; the
        tolerance and the
        restart limit apply to every state separately
    initial_states : complex array (number_of_states,) + get_local_dimensions(register), one start vector per state
    number_of_states : int k, 1 <= k <= dimension of the Hilbert space (2 to 6 typical)
    degeneracy_tolerance : non-negative real, in the units of the energy: the ground level is reported as degenerate
        when energies[1] - energies[0] <= degeneracy_tolerance

    Returns
    -------
    dict with (states sorted by energy, ascending)
        "states"             complex array (k,) + register shape, orthonormal, phases fixed (module docstring)
        "energies"           real array (k,)
        "residual_norms"     real array (k,), ||H state - energy state|| with the full H
        "numbers_of_restarts" integer array (k,)
        "converged"          boolean array (k,)
        "spectral_gap"       real scalar energies[1] - energies[0] (NaN for k = 1)
        "ground_level_is_degenerate"   boolean scalar, spectral_gap <= degeneracy_tolerance (False for k = 1)
    """
    count = type_checks.get_integer_label(number_of_states, "number_of_states")
    user_shape = registers.get_local_dimensions(register)
    initial_states = type_checks.check_complex_array(initial_states, "initial_states")
    if count < 1 or initial_states.shape != (count,) + user_shape:
        raise ValueError(f"initial_states must have shape (number_of_states,) + {user_shape} with number_of_states "
                         f">= 1, got {initial_states.shape} for number_of_states = {count}")
    starts = jnp.stack([states.to_engine_tensor(initial_states[index], register, False) for index in range(count)])
    size = starts[0].size
    if count > size:
        raise ValueError(f"number_of_states = {count} exceeds the dimension {size} of the Hilbert space")
    dimension, restarts = _check_solver_arguments(krylov_dimension, tolerance, maximum_restarts, size)
    type_checks.check_real_scalar(degeneracy_tolerance, "degeneracy_tolerance")
    structure, values = closed_system_dynamics._prepare_action(terms, register)
    tolerance = jnp.asarray(tolerance, dtype=REAL_DTYPE)
    locked = jnp.zeros((count, size), dtype=COMPLEX_DTYPE)           # zero rows project nothing: one compilation
    found = []
    for index in range(count):
        vector, energy, _, cycles, _ = _solve(starts[index], locked, values, structure, dimension, tolerance, restarts)
        locked = locked.at[index].set(vector.reshape(-1))
        found.append((vector, energy, cycles))
    order = jnp.argsort(jnp.stack([energy for _, energy, _ in found]))
    vectors = jnp.stack([vector for vector, _, _ in found])[order]
    images = jax.vmap(_apply_plan, in_axes=(0, None, None))(vectors, values, structure)
    energies = jnp.real(jnp.sum(jnp.conj(vectors) * images, axis=tuple(range(1, vectors.ndim))))
    residuals = jax.vmap(multi_qudit._get_safe_norm)(
        (images - energies.reshape((count,) + (1,) * (vectors.ndim - 1)) * vectors).reshape(count, -1))
    gap, degenerate = _get_gap_report(energies, degeneracy_tolerance)
    return {"states": jnp.stack([states.from_engine_tensor(vectors[index], register, False)
                                 for index in range(count)]),
            "energies": energies, "residual_norms": residuals,
            "numbers_of_restarts": jnp.stack([cycles for _, _, cycles in found])[order],
            "converged": residuals <= tolerance * jnp.maximum(1.0, jnp.abs(energies)),
            "spectral_gap": gap,
            "ground_level_is_degenerate": degenerate}


def _get_gap_report(energies, degeneracy_tolerance) -> tuple:
    if energies.shape[0] < 2:
        return jnp.asarray(jnp.nan, dtype=REAL_DTYPE), jnp.array(False)
    gap = energies[1] - energies[0]
    return gap, gap <= degeneracy_tolerance


def _get_dense_eigensystem(terms, register) -> tuple:
    """(matrix, energies, vectors): the dense H, its eigenvalues ascending and its eigenvectors as rows, with the
    phases jnp.linalg.eigh gives them."""
    matrix = hybrid_register.get_full_matrix(terms, register)
    closed_system_dynamics._engine._check_hermitian_if_concrete(matrix, "the Hamiltonian")
    energies, vectors = jnp.linalg.eigh(matrix)
    return matrix, energies, vectors.T


def get_eigensystem_with_full_matrix(terms, register) -> dict:
    """All eigenvalues and eigenstates of the dense H (module docstring, Full diagonalisation).

    Parameters
    ----------
    terms : [(factors, coefficient), ...] (hybrid_register); H must be Hermitian
    register : a tuple from registers.make_register

    Returns
    -------
    dict with
        "energies"   real array (D,), ascending, D the product of get_local_dimensions(register)
        "states"     complex array (D,) + register shape, states[k] the eigenstate of energies[k], orthonormal,
                     the amplitude of largest modulus of each state real positive
    """
    _, energies, vectors = _get_dense_eigensystem(terms, register)
    vectors = jax.vmap(_fix_phase)(vectors)
    shape = registers.get_local_dimensions(register)
    return {"energies": energies, "states": vectors.reshape((vectors.shape[0],) + shape)}


def find_low_lying_states_with_full_matrix(terms, register, number_of_states, degeneracy_tolerance) -> dict:
    """The lowest number_of_states eigenstates of H by full diagonalisation; parameters and result as in
    find_low_lying_states_with_lanczos, without start vectors and solver settings. "numbers_of_restarts" and
    "converged" are None; "residual_norms" are measured with the dense H. The matrix is built once, and the phase
    is fixed for the states returned only."""
    count = type_checks.get_integer_label(number_of_states, "number_of_states")
    type_checks.check_real_scalar(degeneracy_tolerance, "degeneracy_tolerance")
    matrix, energies, vectors = _get_dense_eigensystem(terms, register)
    size = energies.shape[0]
    if not 1 <= count <= size:
        raise ValueError(f"number_of_states must be between 1 and the dimension {size}, got {count}")
    energies, flat = energies[:count], jax.vmap(_fix_phase)(vectors[:count])
    residuals = jax.vmap(multi_qudit._get_safe_norm)(flat @ matrix.T - energies[:, None] * flat)
    gap, degenerate = _get_gap_report(energies, degeneracy_tolerance)
    shape = registers.get_local_dimensions(register)
    return {"states": flat.reshape((count,) + shape), "energies": energies, "residual_norms": residuals,
            "numbers_of_restarts": None, "converged": None, "spectral_gap": gap,
            "ground_level_is_degenerate": degenerate}


@jax.custom_jvp
def _attach_hellmann_feynman(matrix, energy, vector):
    """The energy of the eigenvector of the Hermitian matrix, with the derivative dE = <vector| dH |vector>."""
    return energy


@_attach_hellmann_feynman.defjvp
def _hellmann_feynman_rule(primals, tangents):
    _, energy, vector = primals
    return energy, jnp.real(jnp.vdot(vector, tangents[0] @ vector))


def find_ground_state_with_full_matrix(terms, register) -> dict:
    """The ground state of H by full diagonalisation; result as in find_ground_state_with_lanczos, with
    "number_of_restarts" and "converged" None. For a degenerate ground level this is one state of the level.

    The derivative of "energy" is the Hellmann-Feynman rule dE = <state| dH |state>, in forward and reverse mode and
    in batches, so a gradient of the energy alone forms no derivative of an eigenvector; the derivative of "state"
    is the one of jnp.linalg.eigh with the phase convention."""
    matrix, energies, vectors = _get_dense_eigensystem(terms, register)
    vector = _fix_phase(vectors[0])
    energy = _attach_hellmann_feynman(matrix, jax.lax.stop_gradient(energies[0]), vector)
    residual = multi_qudit._get_safe_norm(matrix @ vector - energies[0] * vector)
    return {"state": vector.reshape(registers.get_local_dimensions(register)), "energy": energy,
            "residual_norm": residual, "number_of_restarts": None, "converged": None}


def _apply_plan(tensor, values, structure):
    return hybrid_register._apply_banded(tensor, values, structure)


def get_local_expectation_values(state, register, site_operators, is_density_tensor: bool) -> Array:
    """<state| O_a |state>, or tr(rho O_a), for one-site operators O_a, from the one-site reduced matrices.

    Parameters
    ----------
    state : complex tensor of shape get_local_dimensions(register), or that shape twice for a density tensor in the
            basis of the register (ket axes first); the values are not divided by the norm or the trace
    register : a tuple from registers.make_register
    site_operators : sequence of (site, factor); site an index or a name, factor a label, a tuple of labels or a
                     complex matrix of the site's dimension (hybrid_register.get_local_factor_matrix)
    is_density_tensor : bool

    Returns
    -------
    complex array (len(site_operators),), in the order given; real up to rounding for Hermitian operators

    The reduced matrix of a site is computed once, and all operators on that site are stacked and contracted with
    it at once, so the cost is one pass over the state and one contraction per distinct site. For many matrix
    operators on one site, get_stacked_local_expectation_values takes them as one array.
    """
    tensor, shape = _get_checked_state_tensor(state, register, is_density_tensor)
    site_operators = list(site_operators)
    if not site_operators:
        raise ValueError("site_operators must list at least one (site, factor)")
    positions, matrices = {}, {}
    for position, (site, factor) in enumerate(site_operators):
        index = registers._get_index(register, site)
        positions.setdefault(index, []).append(position)
        matrices.setdefault(index, []).append(hybrid_register.get_local_factor_matrix(register, index, factor))
    values = jnp.zeros(len(site_operators), dtype=COMPLEX_DTYPE)
    for index in positions:
        reduced = _get_reduced_matrix(tensor, shape, index, is_density_tensor)
        on_site = jnp.einsum("aij,ji->a", jnp.stack(matrices[index]), reduced)          # tr(O_a rho)
        values = on_site if len(positions) == 1 else values.at[jnp.asarray(positions[index])].set(on_site)
    return values


def _get_checked_state_tensor(state, register, is_density_tensor):
    if not isinstance(is_density_tensor, bool):
        raise TypeError(f"is_density_tensor must be a bool, got {is_density_tensor!r}")
    tensor = type_checks.check_complex_array(state, "state")
    shape = registers.get_local_dimensions(register)
    expected = shape * 2 if is_density_tensor else shape
    if tensor.shape != expected:
        raise ValueError(f"state must have shape {expected} for this register, got {tensor.shape}")
    return tensor, shape


def _get_reduced_matrix(tensor, shape, index: int, is_density_tensor: bool) -> Array:
    """The reduced matrix of one site, rho_ij = sum_rest psi_i conj(psi_j) or the partial trace of the density tensor."""
    if is_density_tensor:
        moved = jnp.moveaxis(tensor, (index, len(shape) + index), (0, len(shape)))
        rest = math.prod(shape) // shape[index]
        return jnp.einsum("iaja->ij", moved.reshape(shape[index], rest, shape[index], rest))
    rows = jnp.moveaxis(tensor, index, 0).reshape(shape[index], -1)
    return rows @ rows.conj().T


def get_stacked_local_expectation_values(state, register, site, operators, is_density_tensor: bool) -> Array:
    """<state| O_a |state>, or tr(rho O_a), for many operators O_a on one site, given as one stacked array.

    Parameters
    ----------
    state : as in get_local_expectation_values
    register : a tuple from registers.make_register
    site : index or name of the site of every O_a
    operators : complex array (A, d, d), d the local dimension of the site; operators[a] = O_a; may be traced
    is_density_tensor : bool

    Returns
    -------
    complex array (A,), the values of get_local_expectation_values for [(site, operators[a]) for a], from one
    contraction of the stacked operators with the reduced matrix of the site
    """
    tensor, shape = _get_checked_state_tensor(state, register, is_density_tensor)
    index = registers._get_index(register, site)
    stack = type_checks.check_complex_array(operators, "operators")
    if stack.ndim != 3 or stack.shape[0] < 1 or stack.shape[1:] != (shape[index], shape[index]):
        raise ValueError(f"operators must have shape (A, {shape[index]}, {shape[index]}) with A >= 1, "
                         f"got {stack.shape}")
    return jnp.einsum("aij,ji->a", stack, _get_reduced_matrix(tensor, shape, index, is_density_tensor))


def get_two_shift_derivative(function, coefficients, direction, shift):
    """(f(c + shift g) - f(c - shift g)) / (2 shift): the derivative of f along the direction g, from two evaluations.

    Parameters
    ----------
    function : callable, coefficients -> array or pytree of arrays (for example expectation values in the ground
               state of the Hamiltonian with these coefficients)
    coefficients : real array c of any shape
    direction : real array g of the same shape
    shift : positive real delta, in the units of the coefficients; the error is of order shift^2 times the third
            derivative, plus the solver error of the two evaluations divided by shift

    Returns
    -------
    the same structure as function(coefficients)
    """
    type_checks.check_real_scalar(shift, "shift")
    if not isinstance(shift, jax.core.Tracer) and not float(shift) > 0:
        raise ValueError(f"shift must be positive, got {shift!r}")
    if jnp.shape(coefficients) != jnp.shape(direction):
        raise ValueError(f"direction must have the shape {jnp.shape(coefficients)} of the coefficients, got "
                         f"{jnp.shape(direction)}")
    upper = function(coefficients + shift * direction)
    lower = function(coefficients - shift * direction)
    return jax.tree.map(partial(_get_central_difference, shift), upper, lower)


def _get_central_difference(shift, upper, lower):
    return (upper - lower) / (2 * shift)
