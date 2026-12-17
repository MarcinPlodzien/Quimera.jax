"""
quimerajax.boson_observables
============================

Observables of the boson sites of a hybrid register, and the truncation diagnostics built from them.

Occupation distribution of a boson site
---------------------------------------
For a boson site b, the probability of occupation n is the diagonal of its reduced density matrix,

    P_b(n) = <n| rho_b |n>,        rho_b = Tr_{all other sites} |psi><psi|      (or Tr of a density tensor)

and every other number below follows from it:

    mean occupation     <n_b> = sum_n n P_b(n)
    top-level population   P_b(n_max)                    the weight on the highest kept level
    weight near the top    sum_{n > n_max - k} P_b(n)    the weight on the k highest levels

Why the top levels are the truncation diagnostic
------------------------------------------------
The endpoint population measures occupancy at the instant of readout. A mode can reach the cutoff
and return between samples. Parity can keep the highest level empty even when lower levels are
strongly distorted. Monitor several levels over time and compare the target observable at larger cutoffs.

Contents
--------
get_occupation_distribution(state, register, site, is_density_tensor)   P_b(n), n = 0 .. n_max, real
get_mean_occupation(state, register, site, is_density_tensor)            <n_b>
get_top_level_populations(state, register, number_of_top_levels, is_density_tensor)
                                         {boson name: weight on its highest number_of_top_levels levels}
"""
from __future__ import annotations

import math

import jax
import jax.numpy as jnp

from . import configuration

configuration.check_explicit_configuration(__name__)

from . import registers, states, type_checks   # noqa: E402
from .configuration import REAL_DTYPE   # noqa: E402

Array = jax.Array


def _get_boson(register, site):
    site_object = registers.get_site(register, site)
    if site_object.site_type != "boson":
        raise TypeError(f"site {site_object.name!r} is a qudit; occupations belong to boson sites")
    return site_object


def get_occupation_distribution(state, register, site, is_density_tensor: bool) -> Array:
    """P_b(n) = <n| rho_b |n> for n = 0 .. n_max of the boson `site` (index or name), a real array of length n_max + 1.

    Parameters
    ----------
    state : state tensor or density tensor of the register (normalised; not divided by the norm)
    register : a tuple from registers.make_register
    site : index or name of a boson site
    is_density_tensor : bool

    For a boson with n_max = 0 the distribution is [norm^2] (the vacuum). The other site indices are summed out of the joint probabilities.
    """
    _get_boson(register, site)
    axis = registers._get_index(register, site)
    probabilities = _joint_probabilities(state, register, is_density_tensor)
    return _marginal(probabilities, axis)


def _joint_probabilities(state, register, is_density_tensor: bool):
    dimensions = registers.get_local_dimensions(register)
    tensor = states.to_engine_tensor(state, register, is_density_tensor)
    if is_density_tensor:
        size = math.prod(dimensions)
        return tensor.reshape(size, size).diagonal().real.reshape(dimensions)
    tensor = tensor.reshape(dimensions)
    return tensor.real**2 + tensor.imag**2


def _marginal(probabilities, axis):
    return jnp.sum(probabilities, axis=tuple(i for i in range(probabilities.ndim) if i != axis))


def get_mean_occupation(state, register, site, is_density_tensor: bool) -> Array:
    """<n_b> = sum_n n P_b(n) of the boson `site`, a real scalar."""
    distribution = get_occupation_distribution(state, register, site, is_density_tensor)
    return jnp.sum(jnp.arange(distribution.shape[0], dtype=REAL_DTYPE) * distribution)


def get_top_level_populations(state, register, number_of_top_levels, is_density_tensor: bool) -> dict:
    """{name of every boson site: the population of its highest `number_of_top_levels` Fock levels}.

    Parameters
    ----------
    state : state tensor or density tensor of the register
    register : a tuple from registers.make_register
    number_of_top_levels : integer >= 1 (1: the population of |n_max> only); capped at n_max + 1 per site
    is_density_tensor : bool

    The truncation diagnostic of the module docstring. An empty dict for a register without bosons.
    """
    number_of_top_levels = type_checks.get_integer_label(number_of_top_levels, "number_of_top_levels")
    if number_of_top_levels < 1:
        raise ValueError(f"number_of_top_levels must be at least 1, got {number_of_top_levels}")
    probabilities = _joint_probabilities(state, register, is_density_tensor)
    result = {}
    for index in registers.get_boson_site_indices(register):
        distribution = _marginal(probabilities, index)
        result[register[index].name] = jnp.sum(distribution[-number_of_top_levels:])
    return result


def sample_cutoff_populations(step, state, register, number_of_steps, number_of_top_levels, is_density_tensor):
    """Sample initial and subsequent top-band populations and their maximum.

    step(state) advances a fixed sampling interval and returns the next state. Each history has
    number_of_steps + 1 entries including time zero. Excursions between samples may be missed.
    """
    steps = type_checks.get_integer_label(number_of_steps, "number_of_steps")
    if steps < 0:
        raise ValueError("number_of_steps must be nonnegative")
    def populations(value):
        return get_top_level_populations(value, register, number_of_top_levels, is_density_tensor)
    initial = populations(state)
    def advance(value, _):
        following = step(value)
        return following, populations(following)
    final, sampled = jax.lax.scan(advance, state, None, length=steps)
    history = {name: jnp.concatenate((first[None], sampled[name])) for name, first in initial.items()}
    return {"state": final, "history": history, "max_populations": {key: series.max() for key, series in history.items()}}


def compare_cutoffs(observable_run, register, site, larger_n_max):
    """Run observable_run(register) at two cutoffs. The callback rebuilds its initial state and Hamiltonian.

    Compare the same physical observable, with the same shape, at both cutoffs.
    """
    mode = _get_boson(register, site)
    larger = registers.boson(larger_n_max, mode.name)
    if larger.n_max <= mode.n_max:
        raise ValueError("larger_n_max must exceed the original cutoff")
    enlarged = tuple(larger if item.name == mode.name else item for item in register)
    original = jnp.asarray(observable_run(register))
    refined = jnp.asarray(observable_run(enlarged))
    if original.shape != refined.shape:
        raise ValueError("observable_run must return the same observable shape at both cutoffs")
    return {"original": original, "refined": refined, "absolute_difference": jnp.abs(refined - original)}
