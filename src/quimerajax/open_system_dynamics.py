"""Lindblad evolution on a hybrid register. Each jump is (site, local factor, nonnegative rate).

The rate multiplies D[L]rho = L rho L^dagger - {L^dagger L,rho}/2. Sites may be names or indices.
Use a, adag and n for loss, pumping and number dephasing. Qudit labels and complex local matrices
can occur alongside boson jumps. Pass an empty Hamiltonian for purely dissipative dynamics.
"""
import jax
import scipy.sparse as sparse
import jax.numpy as jnp

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import _lindblad as _engine, _unitary

from . import closed_system_dynamics as closed, hybrid_register, registers, states, type_checks
from .configuration import COMPLEX_DTYPE, REAL_DTYPE


def _rate(value, name):
    type_checks.check_real_scalar(value, name)
    type_checks.check_rate_if_concrete(value, name)
    return jnp.asarray(value, dtype=REAL_DTYPE)


def get_boson_bath_jumps(register, site, damping_rate, mean_occupation, dephasing_rate):
    """Loss, pump and number dephasing, with rates kappa*(nbar+1), kappa*nbar and gamma_phi.

    For pure number dephasing, coherence rho[m,n] decays at gamma_phi*(m-n)^2/2.
    Returned positions also specify the columns of the trajectory count array.
    """
    mode = registers.get_site(register, site)
    if mode.site_type != "boson":
        raise TypeError(f"bath site {mode.name!r} must be a boson")
    kappa = _rate(damping_rate, "damping_rate")
    nbar = _rate(mean_occupation, "mean_occupation")
    dephasing = _rate(dephasing_rate, "dephasing_rate")
    return [(mode.name, "a", kappa * (nbar + 1)), (mode.name, "adag", kappa * nbar), (mode.name, "n", dephasing)]


def get_engine_jump_terms(jumps, register):
    """Translate each jump separately, preserving channel order and the hybrid site's type checks."""
    dimensions = registers.get_engine_local_dimensions(register)
    translated = []
    for site, factor, rate in jumps:
        local = hybrid_register.get_local_factor_matrix(register, site, factor)
        if registers.get_site(register, site).local_dimension == 1:
            axis = 0
            local = local[0, 0] * jnp.eye(dimensions[0], dtype=COMPLEX_DTYPE)
        else:
            axis = registers.get_engine_index_of_site(register, site)
        translated.append(((axis,), local, _rate(rate, "jump rate")))
    return translated


def _jump_plan(jumps, register):
    channels, values = [], []
    for site, factor, raw_rate in jumps:
        index = registers._get_index(register, site)
        item = register[index]
        rate = _rate(raw_rate, "jump rate")
        op = hybrid_register._sparse_boson_factor(register, index, factor)
        if item.local_dimension == 1:
            # Scalar times identity. Retain the channel for trajectory counting.
            dim = registers.get_engine_local_dimensions(register)[0]
            scalar = op[0, 0]
            diagonal = jnp.broadcast_to(jnp.asarray(scalar, dtype=COMPLEX_DTYPE), (dim,))
            channels.append((0, (0,), (0,)))
            values.append(((diagonal,), (abs(diagonal)**2,), rate))
            continue
        axis = registers.get_engine_index_of_site(register, site)
        if isinstance(factor, str) and factor == "n" and item.site_type == "boson":
            levels = jnp.arange(item.local_dimension, dtype=REAL_DTYPE)
            channels.append((axis, "number", (0,)))
            values.append(((levels,), (levels**2,), rate))
            continue
        metric = op.conj().T @ op
        if sparse.issparse(metric):
            metric = metric.tocsr()
        form, data = hybrid_register._local_plan(op)
        metric_form, metric_data = hybrid_register._local_plan(metric)
        channels.append((axis, form, metric_form))
        values.append((data, metric_data, rate))
    return tuple(channels), tuple(values)


def get_lindblad_time_derivative(density_tensor, terms, jumps, register):
    """Matrix-free right-hand side on the user's ket and bra axes."""
    density = states.to_engine_tensor(density_tensor, register, True)
    structure, values = closed._prepare_action(terms, register)
    channels, jumps = _jump_plan(jumps, register)
    derivative = _engine.rhs(density, values, jumps, structure, channels)
    return states.from_engine_tensor(derivative, register, True)


def evolve_density_tensor(density_tensor, terms, jumps, register, time_interval, time_step, method):
    """Evolve with full_matrix (small systems) or runge_kutta (matrix-free). Return final state and cutoff readouts."""
    closed._check_time_grid(time_interval, time_step)
    steps = _unitary.get_number_of_steps(time_interval, time_step)
    density = states.to_engine_tensor(density_tensor, register, True)
    if method == "full_matrix":
        hamiltonian, dimensions = closed._engine_hamiltonian(terms, register)
        closed._prepare_action(terms, register)
        operators = get_engine_jump_terms(jumps, register)
        final = _engine.dense_evolution(density, tuple((op, c) for _, op, c in hamiltonian),
                                        tuple((op, r) for _, op, r in operators), dimensions,
                                        tuple(sites for sites, _, _ in hamiltonian),
                                        tuple(sites for sites, _, _ in operators), steps, time_step)
    elif method == "runge_kutta":
        structure, values = closed._prepare_action(terms, register)
        channels, jumps = _jump_plan(jumps, register)
        final = _engine.rk4(density, values, jumps, structure, channels, steps, time_step)
    else:
        raise ValueError("method must be 'full_matrix' or 'runge_kutta'")
    return closed._result(final, None, register, True)


def evolve_trajectories(state_tensors, terms, jumps, register, time_interval, time_step, key):
    """First-order jump sampling. Return final kets and counts indexed by trajectory and input jump.

    Use a step small compared with the inverse total jump rate and verify convergence by halving it.
    """
    closed._check_time_grid(time_interval, time_step)
    batch = type_checks.check_complex_array(state_tensors, "state_tensors")
    shape = registers.get_local_dimensions(register)
    if batch.ndim != len(shape) + 1 or batch.shape[1:] != shape or batch.shape[0] == 0:
        raise ValueError(f"state_tensors must be a non-empty batch of kets with shape {shape}")
    steps = _unitary.get_number_of_steps(time_interval, time_step)
    dimensions = registers.get_engine_local_dimensions(register)
    structure, values = closed._prepare_action(terms, register)
    channels, jumps = _jump_plan(jumps, register)
    flat = batch.reshape(batch.shape[0], -1)
    zero_ket = jnp.any(jnp.all(flat == 0, axis=1))
    if not isinstance(zero_ket, jax.core.Tracer) and bool(zero_ket):
        raise ValueError("each trajectory needs a nonzero initial ket")
    final, counts = _engine.trajectories(batch.reshape((batch.shape[0],) + dimensions), values, jumps,
                                         structure, channels, steps, time_step, key)
    return {"states": final.reshape(batch.shape), "jump_counts": counts}
