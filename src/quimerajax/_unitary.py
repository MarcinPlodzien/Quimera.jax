"""Hermitian propagation kernels for the hybrid-register solvers."""
from __future__ import annotations

from typing import Callable
import jax
import jax.numpy as jnp
import numpy as np
from . import configuration
from . import _tensor as multi_qudit
from .configuration import COMPLEX_DTYPE, REAL_DTYPE

configuration.check_explicit_configuration(__name__)


Array = jax.Array


def get_number_of_steps(time_interval: float, time_step: float) -> int:
    """Number of steps time_interval / time_step as a Python int.

    Parameters
    ----------
    time_interval, time_step : positive finite Python numbers (static)

    Raises ValueError unless time_step > 0 and the ratio is a positive integer to relative tolerance 1e-12.
    """
    if not (float(time_step) > 0.0 and np.isfinite(float(time_step))):
        raise ValueError(f"time_step = {time_step} must be positive and finite")
    ratio = float(time_interval) / float(time_step)
    if not np.isfinite(ratio):
        raise ValueError("time_interval / time_step must be finite")
    number_of_steps = int(round(ratio))
    if number_of_steps < 1 or abs(ratio - number_of_steps) > 1e-12 * max(1.0, abs(ratio)):
        raise ValueError(f"time_interval = {time_interval} is not a positive integer multiple of time_step = "
                         f"{time_step} (ratio {ratio!r})")
    return number_of_steps


def _check_hermitian_if_concrete(matrix: Array, description: str) -> None:
    """ValueError if a concrete matrix is not Hermitian, to 1e3 machine epsilon relative to its largest entry (no
    floor, so that a small anti-Hermitian part such as 1e-12 is detected at any energy scale); skipped silently when
    the matrix is traced (inside jit or grad), where the caller is responsible."""
    try:
        values = np.asarray(matrix)
    except (jax.errors.TracerArrayConversionError, jax.errors.ConcretizationTypeError):
        return
    scale = float(np.max(np.abs(values)))                     # relative to the matrix itself, no floor at one
    tolerance = 1e3 * float(np.finfo(np.dtype(REAL_DTYPE)).eps) * scale
    if scale > 0.0 and np.max(np.abs(values - values.conj().T)) > tolerance:
        raise ValueError(f"{description} must be Hermitian (real coefficients times Hermitian operators)")


_HERMITICITY_TEST_VECTORS: dict = {}       # (local dimensions, dtype) -> two fixed random vectors, at most 8 kept


def _get_hermiticity_test_vectors(local_dimensions: tuple[int, ...]) -> Array:
    """Two fixed random complex vectors of the register (seed 20261205), shape (2,) + local_dimensions, cached per
    register and precision as host constants so a traced value cannot escape into the cache."""
    key = (local_dimensions, str(np.dtype(COMPLEX_DTYPE)))
    if key not in _HERMITICITY_TEST_VECTORS:
        if len(_HERMITICITY_TEST_VECTORS) >= 8:
            _HERMITICITY_TEST_VECTORS.pop(next(iter(_HERMITICITY_TEST_VECTORS)))
        generator = np.random.default_rng(20261205)
        values = [generator.normal(size=local_dimensions) + 1j * generator.normal(size=local_dimensions)
                  for _ in range(2)]
        _HERMITICITY_TEST_VECTORS[key] = np.stack(values).astype(COMPLEX_DTYPE)
    return _HERMITICITY_TEST_VECTORS[key]


def _phase_kernel(left, right):
    """Divided difference of exp(-i*x), with the factor -i removed; finite at equal eigenvalues."""
    half_difference = 0.5 * (left[:, None] - right[None, :])
    return jnp.exp(-1j * (0.5 * left[:, None] + 0.5 * right[None, :])) * jnp.sinc(half_difference / jnp.pi)


def _phase_eigensystem(matrix):
    # Removing a common energy before diagonalisation keeps a small splitting resolvable.
    offset = jnp.real(matrix[0, 0])
    energies, vectors = jnp.linalg.eigh(matrix - offset * jnp.eye(matrix.shape[0], dtype=matrix.dtype))
    return offset, energies, vectors


@jax.custom_jvp
def _unitary_from_phase(matrix):
    """exp(-i matrix) for Hermitian matrix, including large phases and degenerate spectra."""
    offset, energies, vectors = _phase_eigensystem(matrix)
    return ((jnp.exp(-1j * offset) * jnp.exp(-1j * energies)) * vectors) @ vectors.conj().T


@_unitary_from_phase.defjvp
def _unitary_from_phase_jvp(primals, tangents):
    matrix, = primals
    tangent, = tangents
    offset, energies, vectors = _phase_eigensystem(matrix)
    phase = jnp.exp(-1j * offset)
    unitary = ((phase * jnp.exp(-1j * energies)) * vectors) @ vectors.conj().T
    local = vectors.conj().T @ tangent @ vectors
    derivative = (-1j * phase) * vectors @ (_phase_kernel(energies, energies) * local) @ vectors.conj().T
    return unitary, derivative


def _run_lanczos(action: Callable, start: Array, krylov_dimension: int):
    """Twice-reorthogonalized Lanczos with an energy-origin invariant breakdown threshold.

    Return the basis, tridiagonal coefficients, terminal residual, initial norm, and active size.
    Inactive rows are decoupled and padded at the starting Rayleigh quotient.
    """
    shape = start.shape
    flat_start = start.reshape(-1)
    start_norm = multi_qudit._get_safe_norm(flat_start)
    first = jnp.where(start_norm > 0, flat_start / jnp.where(start_norm > 0, start_norm, 1.0),
                      jnp.zeros_like(flat_start).at[0].set(1))
    basis = jnp.zeros((krylov_dimension, first.shape[0]), dtype=first.dtype).at[0].set(first)
    real_dtype = REAL_DTYPE
    relative_tolerance = 1e3 * jnp.finfo(real_dtype).eps

    def one_iteration(carry, index):
        basis, current, active, scale, origin = carry
        image = action(current.reshape(shape)).reshape(-1)
        alpha = jnp.real(jnp.vdot(current, image))
        residual = image - alpha * current
        for _ in range(2):                                                # full reorthogonalisation, twice
            overlaps = jnp.conj(basis @ jnp.conj(residual))            # <v_m|r>, no conjugated copy of V
            residual = residual - jnp.einsum("md,m->d", basis, overlaps)
        beta = multi_qudit._get_safe_norm(residual)                         # finite derivative at beta = 0
        origin = jnp.where(index == 0, alpha, origin)
        scale = jnp.maximum(scale, jnp.abs(alpha - origin) + beta)
        continuing = jnp.logical_and(active, beta > relative_tolerance * scale)
        following = jnp.where(continuing, residual / jnp.where(continuing, beta, 1.0), 0.0)
        next_index = jnp.minimum(index + 1, krylov_dimension - 1)
        basis = basis.at[next_index].set(jnp.where(index + 1 < krylov_dimension, following, basis[next_index]))
        return (basis, following, continuing, scale, origin), (jnp.where(active, alpha, jnp.inf),
                                                               jnp.where(active, beta, 0.0))

    zero = jnp.array(0.0, dtype=real_dtype)
    initial = (basis, first, jnp.array(True), zero, zero)
    (basis, _, _, scale, origin), (alphas, measured_betas) = jax.lax.scan(
        one_iteration, initial, jnp.arange(krylov_dimension))
    genuine = jnp.sum(jnp.isfinite(alphas))
    alphas = jnp.where(jnp.isinf(alphas), origin, alphas)
    betas = jnp.where(jnp.arange(krylov_dimension - 1) < genuine - 1, measured_betas[:-1], 0.0)
    return basis, alphas, betas, measured_betas[genuine - 1], start_norm, genuine


def _get_tridiagonal_matrix(alphas: Array, betas: Array) -> Array:
    """Symmetric tridiagonal matrix with diagonal alphas and off-diagonal betas."""
    return jnp.diag(alphas) + jnp.diag(betas, 1) + jnp.diag(betas, -1)


def _get_krylov_step_with_adjoint(make_action: Callable, dimension: int, time_step: float) -> Callable:
    """Differentiate the computed Lanczos map. At an early invariant-subspace breakdown, use
    the adjoint continuation for the state sensitivity (the normalized next basis vector is undefined).
    The scalar error bound is differentiated through the forward calculation.
    """
    def forward_values(current, operators):
        action = make_action(operators)
        basis, alphas, betas, last_beta, norm, genuine = _run_lanczos(action, current, dimension)
        tridiagonal = _get_tridiagonal_matrix(alphas, betas).astype(COMPLEX_DTYPE)
        coefficients = _unitary_from_phase(time_step * tridiagonal)[:, 0]
        following = (norm * (coefficients @ basis)).reshape(current.shape)
        # Repeatedly integrating the flux into the tail of a tridiagonal unitary gives
        # integral |y_k(s)| ds <= min(dt, dt^k prod(beta_1 ... beta_{k-1})/k!).
        active = jnp.arange(1, dimension) < genuine
        dt = jnp.abs(time_step)
        log_factors = jnp.log(dt) + jnp.log(jnp.where(active, betas, 1.0)) - jnp.log(jnp.arange(2, dimension + 1))
        integral_bound = dt * jnp.exp(jnp.minimum(0.0, jnp.sum(jnp.where(active, log_factors, 0.0))))
        estimate = norm * last_beta * integral_bound
        return following, estimate, (basis, tridiagonal, norm, genuine)

    @jax.custom_vjp
    def krylov_step(current, operators):
        following, estimate, _ = forward_values(current, operators)
        return following, estimate

    def forward(current, operators):
        following, estimate, (basis, tridiagonal, norm, genuine) = forward_values(current, operators)
        return (following, estimate), (current, operators, basis, tridiagonal, norm, genuine)

    def invariant_state_pullback(current, operators, basis, tridiagonal, norm, cotangent):
        cotangent = cotangent.reshape(-1)
        action = make_action(operators)
        cotangent_norm = multi_qudit._get_safe_norm(cotangent)
        nonzero = cotangent_norm > 0.0
        adjoint_start = jnp.where(nonzero, jnp.conj(cotangent), current.reshape(-1))   # any direction if g = 0
        adjoint_basis, adjoint_alphas, adjoint_betas, _, adjoint_norm, _ = _run_lanczos(
            action, adjoint_start.reshape(current.shape), dimension)
        adjoint_scale = jnp.where(nonzero, adjoint_norm, 0.0)
        adjoint_tridiagonal = _get_tridiagonal_matrix(adjoint_alphas, adjoint_betas).astype(COMPLEX_DTYPE)
        # Spectral evaluation of the adjoint integral in the two projected bases.
        # Both spectra share the same origin so the energy difference retains its precision.
        origin = tridiagonal[0, 0].real
        identity = jnp.eye(dimension, dtype=COMPLEX_DTYPE)
        left, w = jnp.linalg.eigh(time_step * (adjoint_tridiagonal - origin * identity))
        right, v = jnp.linalg.eigh(time_step * (tridiagonal - origin * identity))
        phase = jnp.exp(-1j * time_step * origin)
        phi = w @ (jnp.conj(phase) * jnp.exp(1j * left) * w[0].conj())
        state_cotangent = jnp.conj(adjoint_scale * (phi @ adjoint_basis)).reshape(current.shape)
        kernel = time_step * phase * _phase_kernel(left, right)
        integral = w @ (kernel * w[0].conj()[:, None] * v[0][None, :]) @ v.conj().T
        weighted = integral.T @ jnp.conj(adjoint_basis)            # row j: sum_i Y_ij conj(w_i)
        scale = -1j * adjoint_scale * norm

        def functional(operator_values):
            operator_action = make_action(operator_values)
            images = jax.lax.map(lambda vector: operator_action(vector.reshape(current.shape)).reshape(-1), basis)
            return scale * jnp.sum(weighted * images)

        _, functional_vjp = jax.vjp(functional, operators)
        operator_cotangent = functional_vjp(jnp.ones((), dtype=COMPLEX_DTYPE))[0]
        return state_cotangent, operator_cotangent

    def backward(residuals, cotangents):
        current, operators, basis, tridiagonal, norm, genuine = residuals

        def numerical_pullback(seeds):
            def outputs(state, values):
                following, estimate, _ = forward_values(state, values)
                return following, estimate
            _, pullback = jax.vjp(outputs, current, operators)
            return pullback(seeds)

        def invariant_pullback(seeds):
            state_part = invariant_state_pullback(current, operators, basis, tridiagonal, norm, seeds[0])
            def add_bound(_):
                bound_part = numerical_pullback((jnp.zeros_like(seeds[0]), seeds[1]))
                return jax.tree.map(lambda a, b: a if a.dtype == jax.dtypes.float0 else a + b, state_part, bound_part)
            return jax.lax.cond(seeds[1] != 0, add_bound, lambda _: state_part, operand=None)

        return jax.lax.cond((genuine < dimension) | (norm == 0), invariant_pullback, numerical_pullback, cotangents)

    krylov_step.defvjp(forward, backward)
    return krylov_step


def get_evolution_operator(hamiltonian_terms, local_dimensions, time_interval: Array) -> Array:
    """Dense Hermitian exponential with a divided-difference derivative at repeated energies."""
    local_dimensions = multi_qudit.check_local_dimensions(local_dimensions)
    hamiltonian = multi_qudit.get_full_matrix_of_terms(hamiltonian_terms, local_dimensions)
    _check_hermitian_if_concrete(hamiltonian, "the Hamiltonian")
    return _unitary_from_phase(time_interval * hamiltonian)
