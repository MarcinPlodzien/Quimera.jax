"""Closed-system propagation for mixed qudit-boson registers.

The returned state has the original site axes. top_level_populations reports the final population
of each highest Fock level. Use boson_observables.compare_cutoffs to assess observable convergence.
Krylov sums integrated residual bounds over steps. RK4 and dense evolution return error_estimate=None.
A ket's fastest angular frequency is max(abs(E)); a density's is max(E)-min(E).
"""
from __future__ import annotations

from functools import partial
import math

import numpy as np
import jax
import jax.numpy as jnp

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import _unitary as _engine   # noqa: E402

from . import boson_observables, hybrid_register, registers, states, type_checks   # noqa: E402
from .configuration import COMPLEX_DTYPE   # noqa: E402

Array = jax.Array


def _engine_hamiltonian(terms, register):
    engine_terms = hybrid_register.get_engine_terms(terms, register)
    dimensions = registers.get_engine_local_dimensions(register)
    if not engine_terms:                                  # only terms that vanish on n_max = 0 bosons: H = 0
        engine_terms = [((0,), jnp.zeros((dimensions[0], dimensions[0]), dtype=COMPLEX_DTYPE), 0.0)]
    return engine_terms, dimensions


def _check_time_grid(time_interval, time_step) -> None:
    type_checks.check_real_scalar(time_interval, "time_interval")
    type_checks.check_real_scalar(time_step, "time_step")


def _result(engine_state, error_estimate, register, is_density_tensor: bool) -> dict:
    state = states.from_engine_tensor(engine_state, register, is_density_tensor)
    return {"state": state, "error_estimate": error_estimate,
            "top_level_populations": boson_observables.get_top_level_populations(state, register, 1,
                                                                                 is_density_tensor)}


def _dagger(tensor):
    half = tensor.ndim // 2
    return tensor.conj().transpose(tuple(range(half, 2 * half)) + tuple(range(half)))


def _generator(state, values, structure, density):
    left = hybrid_register._apply_banded(state, values, structure)
    if density:
        return left - _dagger(hybrid_register._apply_banded(_dagger(state), values, structure))
    return left


@partial(jax.jit, static_argnames=("structure",))
def _hermiticity_residual(vectors, values, structure):
    hv = jax.vmap(lambda v: hybrid_register._apply_banded(v, values, structure))(vectors)
    residual = jnp.abs(jnp.vdot(vectors[0], hv[1]) - jnp.vdot(hv[0], vectors[1]))
    scale = jnp.linalg.norm(vectors[0]) * jnp.linalg.norm(hv[1]) + jnp.linalg.norm(hv[0]) * jnp.linalg.norm(vectors[1])
    return residual, scale


def _prepare_action(terms, register):
    structure, values = hybrid_register._get_banded_plan(terms, register)
    if structure and not any(isinstance(v, jax.core.Tracer) for v in jax.tree.leaves(values)):
        dims = registers.get_engine_local_dimensions(register)
        residual, scale = _hermiticity_residual(_engine._get_hermiticity_test_vectors(dims), values, structure)
        if not isinstance(residual, jax.core.Tracer) and float(residual) > configuration.get_numerical_tolerance() * float(scale):
            raise ValueError("the Hamiltonian must be Hermitian")
    return structure, values


def _rk4_step(action, state, dt):
    first = action(state)
    second = action(state + (dt / 2) * first)
    third = action(state + (dt / 2) * second)
    fourth = action(state + dt * third)
    return state + (dt / 6) * (first + 2 * second + 2 * third + fourth)


@partial(jax.jit, static_argnames=("structure", "steps", "dimension", "density", "dt"))
def _krylov(state, values, structure, steps, dt, dimension, density):
    def make_action(operands):
        return lambda tensor: _generator(tensor, operands, structure, density)
    step = _engine._get_krylov_step_with_adjoint(make_action, dimension, dt)
    final, bounds = jax.lax.scan(lambda tensor, _: step(tensor, values), state, None, length=steps)
    return final, jnp.sum(bounds)


@partial(jax.jit, static_argnames=("structure", "steps", "density"))
def _runge_kutta(state, values, structure, steps, dt, density):
    def rhs(tensor):
        return -1j * _generator(tensor, values, structure, density)
    def advance(tensor, _):
        return _rk4_step(rhs, tensor, dt), None
    return jax.lax.scan(advance, state, None, length=steps)[0]


def evolve_with_krylov(state, terms, register, time_interval: float, time_step: float, krylov_dimension: int,
                       is_density_tensor: bool) -> dict:
    """The state after time_interval, by Krylov (Lanczos) steps of length time_step (matrix-free).

    Parameters
    ----------
    state : state tensor of the register, or density tensor (shape twice)
    terms : [(factors, coefficient), ...] (hybrid_register); H must be Hermitian
    register : a tuple from registers.make_register
    time_interval, time_step : floats, time_interval an integer multiple of time_step
    krylov_dimension : m, the size of the Krylov space per step (10-30 typical)
    is_density_tensor : bool

    Returns
    -------
    {"state", "error_estimate", "top_level_populations"} (module docstring)
    """
    _check_time_grid(time_interval, time_step)
    engine_state = states.to_engine_tensor(state, register, is_density_tensor)
    dimension = min(type_checks.get_integer_label(krylov_dimension, "krylov_dimension"), engine_state.size)
    if dimension < 1:
        raise ValueError("krylov_dimension must be positive")
    steps = _engine.get_number_of_steps(time_interval, time_step)
    structure, values = _prepare_action(terms, register)
    evolved, error = _krylov(engine_state, values, structure, steps, float(time_step), dimension, is_density_tensor)
    return _result(evolved, error, register, is_density_tensor)


def _maximum_frequency(energies, is_density_tensor):
    return energies[-1] - energies[0] if is_density_tensor else jnp.max(jnp.abs(energies))


def get_runge_kutta_stability_limit(terms, register, is_density_tensor: bool):
    """Largest stable RK4 step for this closed-system generator. Dense diagnostic for small registers.

    Returns infinity for a zero generator. A stable step still needs a time-step convergence check.
    """
    energies = jnp.linalg.eigvalsh(hybrid_register.get_full_matrix(terms, register))
    frequency = _maximum_frequency(energies, is_density_tensor)
    return jnp.where(frequency > 0, math.sqrt(8) / frequency, jnp.inf)


def _check_runge_kutta_step(terms, register, time_step, is_density_tensor, values, structure):
    # For modest concrete registers an inexpensive term-norm bound often suffices.
    if math.prod(registers.get_local_dimensions(register)) > 64 or any(
            isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(values)):
        return
    row_bound = 0.
    for ((factors, _), (arrays, block, coefficient)) in zip(structure, values):
        norm = abs(complex(coefficient))
        if block is not None:
            norm *= np.linalg.norm(np.asarray(block), ord=np.inf)
        for (_, form), data in zip(factors, arrays):
            if form == "dense":
                norm *= np.linalg.norm(np.asarray(data), ord=np.inf)
            elif form == "coo":
                norm *= np.sum(np.abs(np.asarray(data[0])))
            else:
                norm *= sum(np.max(np.abs(np.asarray(diagonal))) for diagonal in data)
        row_bound += norm
    if float(time_step) * row_bound * (2 if is_density_tensor else 1) <= math.sqrt(8):
        return
    limit = get_runge_kutta_stability_limit(terms, register, is_density_tensor)
    if not isinstance(limit, jax.core.Tracer) and float(time_step) > float(limit) * (1 + 8 * np.finfo(limit.dtype).eps):
        raise ValueError(f"RK4 time_step exceeds the stability limit {float(limit):g}")


def evolve_with_runge_kutta(state, terms, register, time_interval: float, time_step: float,
                            is_density_tensor: bool) -> dict:
    """The state after time_interval, by fourth-order Runge-Kutta steps of length time_step (matrix-free). Same parameters and result as evolve_with_krylov, without krylov_dimension; error_estimate None."""
    _check_time_grid(time_interval, time_step)
    engine_state = states.to_engine_tensor(state, register, is_density_tensor)
    steps = _engine.get_number_of_steps(time_interval, time_step)
    structure, values = _prepare_action(terms, register)
    _check_runge_kutta_step(terms, register, time_step, is_density_tensor, values, structure)
    evolved = _runge_kutta(engine_state, values, structure, steps, time_step, is_density_tensor)
    return _result(evolved, None, register, is_density_tensor)


def evolve_with_full_matrix(state, terms, register, time_interval: float, time_step: float,
                            is_density_tensor: bool) -> dict:
    """The state after time_interval with the exact propagator exp(-i t H) of the dense H. Exact to
    rounding, D^2 memory; time_step is only checked for consistency (time_interval must be a multiple of it)."""
    _check_time_grid(time_interval, time_step)
    _engine.get_number_of_steps(time_interval, time_step)
    tensor = states.to_engine_tensor(state, register, is_density_tensor)
    unitary = get_evolution_operator(terms, register, time_interval)
    size = unitary.shape[0]
    vector = unitary @ tensor.reshape(size, size if is_density_tensor else 1)
    evolved = (vector @ unitary.conj().T if is_density_tensor else vector).reshape(tensor.shape)
    return _result(evolved, None, register, is_density_tensor)


def get_evolution_operator(terms, register, time_interval) -> Array:
    """The dense unitary U = exp(-i time_interval H) on the user register, shape (D, D), D the product of
    get_local_dimensions(register) (n_max = 0 bosons do not change D).

    Parameters
    ----------
    terms : [(factors, coefficient), ...]; H Hermitian
    register : a tuple from registers.make_register
    time_interval : real scalar (may be traced: U is differentiable in it and in the coefficients)

    Built once for loops that apply the same step many times. Memory D^2 complex numbers (8000^2 is 1 GB).
    """
    type_checks.check_real_scalar(time_interval, "time_interval")
    engine_terms, dimensions = _engine_hamiltonian(terms, register)
    return _engine.get_evolution_operator(engine_terms, dimensions, time_interval)
