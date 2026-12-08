"""Dense reference, matrix-free Lindblad and batched quantum-jump kernels."""
from functools import partial

import jax
import jax.numpy as jnp

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import _tensor, closed_system_dynamics as closed, hybrid_register as hybrid, matrix_exponential
from .configuration import COMPLEX_DTYPE, REAL_DTYPE


@partial(jax.jit, static_argnames=("dims", "sites", "jump_sites", "steps"))
def dense_evolution(rho, terms, jumps, dims, sites, jump_sites, steps, dt):
    """Row-major vectorization: vec(A rho B) = (A kron B.T) vec(rho)."""
    h = _tensor.get_full_matrix_of_terms([(s, op, c) for s, (op, c) in zip(sites, terms)], dims)
    identity = jnp.eye(h.shape[0], dtype=COMPLEX_DTYPE)
    generator = -1j * (jnp.kron(h, identity) - jnp.kron(identity, h.T))
    for support, (op, rate) in zip(jump_sites, jumps):
        local = _tensor.get_full_matrix_of_operator_on_sites(op, support, dims)
        metric = local.conj().T @ local
        generator += rate * (jnp.kron(local, local.conj()) -
                             (jnp.kron(metric, identity) + jnp.kron(identity, metric.T)) / 2)
    propagator = matrix_exponential.expm(dt * generator, 64)
    final, _ = jax.lax.scan(lambda x, _: (propagator @ x, None), rho.reshape(-1), None, length=steps)
    return final.reshape(rho.shape)


def _conjugate(values):
    return jax.tree.map(jnp.conj, values)


def _rhs(rho, h_values, jump_values, structure, channels):
    result = -1j * closed._generator(rho, h_values, structure, True) if structure else jnp.zeros_like(rho)
    for (axis, form, metric_form), (op, metric, rate) in zip(channels, jump_values):
        bra = axis + rho.ndim // 2
        if form == "number":
            levels = op[0]
            ket_shape = [1] * rho.ndim
            bra_shape = [1] * rho.ndim
            ket_shape[axis] = bra_shape[bra] = levels.size
            difference = levels.reshape(ket_shape) - levels.reshape(bra_shape)
            result -= (rate / 2) * difference**2 * rho
            continue
        ket_jump = hybrid._local_action(rho, axis, form, op)
        gain = hybrid._local_action(ket_jump, bra, form, _conjugate(op))
        left = hybrid._local_action(rho, axis, metric_form, metric)
        right = hybrid._local_action(rho, bra, metric_form, _conjugate(metric))
        result += rate * (gain - (left + right) / 2)
    return result


rhs = jax.jit(_rhs, static_argnames=("structure", "channels"))


@partial(jax.jit, static_argnames=("structure", "channels", "steps"))
def rk4(rho, h_values, jump_values, structure, channels, steps, dt):
    def action(x):
        return _rhs(x, h_values, jump_values, structure, channels)
    def advance(x, _):
        return closed._rk4_step(action, x, dt), None
    return jax.lax.scan(advance, rho, None, length=steps)[0]


@partial(jax.jit, static_argnames=("structure", "channels", "steps"))
def trajectories(batch, h_values, jump_values, structure, channels, steps, dt, key):
    def effective(x):
        out = -1j * hybrid._apply_banded(x, h_values, structure) if structure else jnp.zeros_like(x)
        for (axis, _, metric_form), (_, metric, rate) in zip(channels, jump_values):
            out -= (rate / 2) * hybrid._local_action(x, axis, metric_form, metric)
        return out

    def advance(carry, _):
        state, counts, key = carry
        key, decision_key, channel_key = jax.random.split(key, 3)
        following = closed._rk4_step(effective, state, dt)
        no_jump = following / jnp.linalg.norm(following)
        if channels:
            images = jnp.stack([hybrid._local_action(state, axis, (0,) if form == "number" else form, op)
                                for (axis, form, _), (op, _, _) in zip(channels, jump_values)])
            norms = jnp.sum(abs(images.reshape(len(channels), -1))**2, axis=1)
            weights = norms * jnp.stack([rate for _, _, rate in jump_values])
            selected = jax.random.categorical(channel_key, jnp.log(weights))
            jump = jax.random.uniform(decision_key, dtype=REAL_DTYPE) < dt * weights.sum()
            after = images[selected] / jnp.sqrt(jnp.where(norms[selected] > 0, norms[selected], 1))
            no_jump = jnp.where(jump, after, no_jump)
            counts = counts.at[selected].add(jump.astype(counts.dtype))
        return (no_jump, counts, key), None

    def evolve(state, key):
        initial = (state / jnp.linalg.norm(state), jnp.zeros(len(channels), dtype=jnp.int32), key)
        (state, counts, _), _ = jax.lax.scan(advance, initial, None, length=steps)
        return state, counts
    return jax.vmap(evolve)(batch, jax.random.split(key, batch.shape[0]))
