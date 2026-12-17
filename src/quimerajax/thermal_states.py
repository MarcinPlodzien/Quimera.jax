"""
quimerajax.thermal_states
=========================

Thermal (Gibbs) states rho = exp(-beta H) / Z of a register Hamiltonian, with k_B = 1 and beta the inverse
temperature in units of 1 / energy.

Two bases
---------
The Gibbs state is diagonal in the eigenbasis of H, with the Boltzmann weights

    w_k = exp(-beta E_k) / Z,        Z = sum_k exp(-beta E_k),

on the diagonal. Operators of the register (local factors, Hamiltonian terms) are written in the computational basis
of the register, the product basis of qudit levels and Fock states. An expectation value tr(rho O) needs both in one
basis, so the diagonal matrix of weights is rotated back with the matrix V of eigenvectors (columns, in the
computational basis),

    rho = V diag(w) V^dagger,        rho_{ij} = sum_k w_k V_{ik} conj(V_{jk}).

Every density tensor returned by this module is this rotated matrix, in the computational basis of the register, with
the ket axes first, as all density tensors of the library. diag(w) alone is the state in the eigenbasis and gives
wrong expectation values for every operator that does not commute with H.

For registers too large for a density tensor the same expectation value is the weighted sum over eigenstates,
tr(rho O) = sum_k w_k <k|O|k>, with the eigenstates |k> as state tensors in the computational basis
(get_thermal_local_expectation_values). With the lowest states only (ground_states.find_low_lying_states_with_lanczos)
this is the low-temperature approximation, and the weight of the highest kept level measures what was left out.

Numerics
--------
Weights are computed from E_k - E_0, so that large |beta E| neither overflows nor underflows. beta = 0 gives the
maximally mixed state; a large beta gives the equal mixture of the ground level.

Contents
--------
get_gibbs_weights(energies, inverse_temperature)             normalised Boltzmann weights of the given levels
prepare_thermal_state_with_full_matrix(terms, register, inverse_temperature)     exact, dense
prepare_thermal_state_from_eigenstates(states, energies, register, inverse_temperature)   from given eigenpairs
get_thermal_local_expectation_values(states, energies, register, site_operators, inverse_temperature)
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import ground_states, registers, type_checks   # noqa: E402
from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # noqa: E402

Array = jax.Array


def _get_inverse_temperature(inverse_temperature) -> Array:
    type_checks.check_real_scalar(inverse_temperature, "inverse_temperature")
    if not isinstance(inverse_temperature, jax.core.Tracer) and float(inverse_temperature) < 0:
        raise ValueError(f"inverse_temperature must not be negative, got {inverse_temperature!r}")
    return jnp.asarray(inverse_temperature, dtype=REAL_DTYPE)


def _check_energies(energies) -> Array:
    dtype = getattr(energies, "dtype", None)
    if dtype is None or jnp.dtype(dtype) != jnp.dtype(REAL_DTYPE) or jnp.ndim(energies) != 1 or energies.shape[0] < 1:
        raise TypeError(f"energies must be a 1-d array of dtype {jnp.dtype(REAL_DTYPE)} with at least one entry")
    return jnp.asarray(energies)


def get_gibbs_weights(energies, inverse_temperature) -> Array:
    """w_k = exp(-beta E_k) / sum_j exp(-beta E_j) for the given levels (normalised over these levels only).

    Parameters
    ----------
    energies : real array (K,), in any order
    inverse_temperature : real beta >= 0, in units of 1 / energy

    Returns
    -------
    real array (K,), non-negative, sum 1
    """
    energies = _check_energies(energies)
    beta = _get_inverse_temperature(inverse_temperature)
    return jax.nn.softmax(-beta * (energies - jnp.min(energies)))


def _get_thermodynamics(energies, weights, beta) -> dict:
    lowest = jnp.min(energies)
    logarithm = -beta * lowest + jax.nn.logsumexp(-beta * (energies - lowest))
    positive = weights > 0
    entropy = -jnp.sum(jnp.where(positive, weights * jnp.log(jnp.where(positive, weights, 1.0)), 0.0))
    return {"energy": jnp.sum(weights * energies), "entropy": entropy,
            "logarithm_of_partition_function": logarithm}


def _get_density_tensor(states, weights, register) -> Array:
    shape = registers.get_local_dimensions(register)
    vectors = states.reshape(states.shape[0], -1)                     # rows: eigenstates in the computational basis
    matrix = (vectors.T * weights.astype(COMPLEX_DTYPE)) @ jnp.conj(vectors)      # V diag(w) V^dagger
    return matrix.reshape(shape * 2)


def _check_eigenstates(states, energies, register) -> tuple:
    energies = _check_energies(energies)
    states = type_checks.check_complex_array(states, "states")
    expected = (energies.shape[0],) + registers.get_local_dimensions(register)
    if states.shape != expected:
        raise ValueError(f"states must have shape {expected} (one state tensor per energy), got {states.shape}")
    return states, energies


def prepare_thermal_state_from_eigenstates(states, energies, register, inverse_temperature) -> dict:
    """The Gibbs state built from given eigenpairs, rotated to the computational basis (module docstring).

    Parameters
    ----------
    states : complex array (K,) + get_local_dimensions(register), orthonormal eigenstates of H as state tensors
             (ground_states.get_eigensystem_with_full_matrix for all of them, find_low_lying_states_* for the lowest)
    energies : real array (K,), their energies
    register : a tuple from registers.make_register
    inverse_temperature : real beta >= 0, in units of 1 / energy

    Returns
    -------
    dict with
        "state"      density tensor sum_k w_k |k><k| in the computational basis, shape of the register twice, trace 1
        "weights"    real array (K,), the Boltzmann weights, normalised over the K given levels
        "energy"     real scalar tr(rho H) = sum_k w_k E_k
        "entropy"    real scalar -sum_k w_k ln w_k
        "logarithm_of_partition_function"   real scalar ln sum_k exp(-beta E_k)
        "weight_of_highest_level"   real scalar, the weight of the level of largest energy given: with all D
                     eigenstates the state is exact; with the lowest K < D it is a low-temperature approximation,
                     and the levels left out each carry less than this weight

    Memory D^2 complex numbers for D amplitudes.
    """
    states, energies = _check_eigenstates(states, energies, register)
    beta = _get_inverse_temperature(inverse_temperature)
    weights = get_gibbs_weights(energies, beta)
    result = {"state": _get_density_tensor(states, weights, register), "weights": weights,
              "weight_of_highest_level": weights[jnp.argmax(energies)]}
    result.update(_get_thermodynamics(energies, weights, beta))
    return result


def prepare_thermal_state_with_full_matrix(terms, register, inverse_temperature) -> dict:
    """The exact Gibbs state exp(-beta H) / Z by full diagonalisation, in the computational basis.

    Parameters
    ----------
    terms : [(factors, coefficient), ...] (hybrid_register); H must be Hermitian
    register : a tuple from registers.make_register
    inverse_temperature : real beta >= 0, in units of 1 / energy

    Returns
    -------
    the dict of prepare_thermal_state_from_eigenstates with all D levels, and in addition
        "energies"   real array (D,), the spectrum, ascending

    Memory D^2 and time D^3 for D amplitudes (registers up to a few thousand amplitudes).
    """
    system = ground_states.get_eigensystem_with_full_matrix(terms, register)
    result = prepare_thermal_state_from_eigenstates(system["states"], system["energies"], register,
                                                    inverse_temperature)
    result["energies"] = system["energies"]
    return result


def get_thermal_local_expectation_values(states, energies, register, site_operators, inverse_temperature) -> Array:
    """tr(rho O_a) = sum_k w_k <k| O_a |k> for one-site operators, without forming the density tensor.

    Parameters
    ----------
    states, energies, register, inverse_temperature : as in prepare_thermal_state_from_eigenstates
    site_operators : sequence of (site, factor) (ground_states.get_local_expectation_values)

    Returns
    -------
    complex array (len(site_operators),); the weights are normalised over the given levels

    Memory of the K state tensors only, so it applies to registers too large for a density tensor.
    """
    states, energies = _check_eigenstates(states, energies, register)
    weights = get_gibbs_weights(energies, inverse_temperature)
    values = jnp.stack([ground_states.get_local_expectation_values(states[index], register, site_operators, False)
                        for index in range(states.shape[0])])
    return weights.astype(COMPLEX_DTYPE) @ values
