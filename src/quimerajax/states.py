r"""
quimerajax.states
=================

States of one mode, of one qudit, and product states of a hybrid register, as complex arrays of the configured dtype.

Truncation of states, made visible
----------------------------------
Most bosonic states have weight on every Fock level: a coherent state |alpha> has the amplitudes

    <n|alpha> = exp(-|alpha|^2 / 2) alpha^n / sqrt(n!)          n = 0, 1, 2, ...  (Poisson weights, mean |alpha|^2)

so any cutoff drops some weight. There are two honest ways to put such a state into the truncated space, and the
caller chooses one explicitly (method, no default):

    "truncated_series"   the exact amplitudes for n = 0 .. n_max, not renormalised. The norm is below 1, and
                         1 - norm^2 is exactly the weight beyond the cutoff: the truncation error is part of the state.
    "displacement"       D(alpha) |0> with the displacement of the truncated generator (boson_operators), as
                         qutip.coherent does by default. Unit norm, but the amplitudes near the top level differ from
                         the exact ones.

           |amplitude|                       cutoff
              |    ___                          |
              |  _/   \__                       |
              | /        \___                   | exact series continues; "truncated_series" stops here,
              |/              \______           | "displacement" redistributes the missing weight
              +-------------------------------- n

Both agree to rounding when the cutoff is far above |alpha|^2 (tests check the convergence). The same choice exists
for cat states. Thermal states are density matrices; with a cutoff the Bose-Einstein weights are renormalised over the
kept levels (as qutip.thermal_dm), and get_weight_beyond_cutoff_of_thermal_state reports the dropped weight.

Fock basis order: index n is the occupation n (CONVENTIONS.md). Qudit basis states use the qudit language of
index k = 0 .. d - 1 (k = 0 is m = +S in the spin language).

Contents
--------
COHERENT_METHODS                           ("truncated_series", "displacement")
prepare_fock_state(occupation, n_max)  |n>
prepare_coherent_state(alpha, cutoff, method)
prepare_squeezed_vacuum(z, n_max)         S(z)|0> with the truncated squeezing operator
prepare_cat_state(alpha, sign, cutoff, method)   (|alpha> + sign |-alpha>) / norm, sign = +1 or -1
prepare_thermal_state(mean_occupation, n_max)   density matrix, Boltzmann weights renormalised on the kept levels
get_weight_beyond_cutoff_of_thermal_state(mean_occupation, n_max)   the weight the renormalisation removed
prepare_qudit_basis_state(level, dimension)       |k> of a qudit
prepare_product_state(register, local_states)     tensor of shape get_local_dimensions(register)
to_engine_tensor(tensor, register, is_density_tensor)    drop the axes of n_max-0 bosons (free reshape)
from_engine_tensor(tensor, register, is_density_tensor)  insert them again
"""
from __future__ import annotations


import jax
import jax.numpy as jnp
import numpy as np

from . import configuration

configuration.check_explicit_configuration(__name__)
from . import boson_operators, registers, type_checks   # noqa: E402
from .configuration import COMPLEX_DTYPE, REAL_DTYPE   # noqa: E402

Array = jax.Array

COHERENT_METHODS: tuple[str, ...] = ("truncated_series", "displacement")
"""How a coherent or cat state is put into the truncated space (module docstring)."""


def _check_method(method) -> str:
    if method not in COHERENT_METHODS:
        raise ValueError(f"method must be one of {COHERENT_METHODS}, got {method!r}")
    return method


def prepare_fock_state(occupation, n_max) -> Array:
    """|n> of a mode with this cutoff, shape (n_max + 1,).

    Parameters
    ----------
    occupation : integer 0 <= n <= cutoff
    n_max : integer >= 0
    """
    n_max = type_checks.get_n_max(n_max, "n_max")
    occupation = type_checks.get_integer_label(occupation, "occupation")
    if not 0 <= occupation <= n_max:
        raise ValueError(f"occupation must be between 0 and the cutoff {n_max}, got {occupation}")
    return jnp.zeros(n_max + 1, dtype=COMPLEX_DTYPE).at[occupation].set(1.0)


def _get_coherent_series(alpha, n_max: int) -> Array:
    """exp(-|alpha|^2 / 2) alpha^n / sqrt(n!) for n = 0 .. n_max (exact amplitudes, not renormalised)."""
    levels = jnp.arange(n_max + 1, dtype=REAL_DTYPE)
    log_factorials = jax.scipy.special.gammaln(levels + 1)

    def near_vacuum(z):
        vacuum = jnp.exp(-0.5 * (z.real**2 + z.imag**2)).astype(COMPLEX_DTYPE)
        def advance(previous, level):
            amplitude = previous * z / jnp.sqrt(level)
            return amplitude, amplitude
        _, tail = jax.lax.scan(advance, vacuum, levels[1:])
        return jnp.concatenate((vacuum[None], tail))

    def away_from_vacuum(z):
        radius = jnp.maximum(jnp.abs(z), 1.0)
        log_magnitude = -0.5 * radius**2 + levels * jnp.log(radius) - 0.5 * log_factorials
        return jnp.exp(log_magnitude + 1j * levels * jnp.angle(z))

    return jax.lax.cond(jnp.abs(alpha) <= 1, near_vacuum, away_from_vacuum, alpha)


def prepare_coherent_state(alpha, n_max, method) -> Array:
    """The coherent state |alpha> of a mode with this cutoff, shape (n_max + 1,).

    Parameters
    ----------
    alpha : complex scalar (may be traced for "truncated_series" and "displacement")
    n_max : integer >= 0
    method : "truncated_series" (exact amplitudes up to the cutoff, norm < 1) or "displacement" (D(alpha)|0> of the
             truncated generator, unit norm), see the module docstring
    """
    n_max = type_checks.get_n_max(n_max, "n_max")
    alpha = type_checks.get_complex_scalar(alpha, "alpha")
    if _check_method(method) == "truncated_series":
        return _get_coherent_series(alpha, n_max)
    return boson_operators.get_displacement_operator(alpha, n_max)[:, 0]


def prepare_squeezed_vacuum(z, n_max) -> Array:
    """S(z)|0> with the truncated squeezing operator (as qutip.squeeze(N, z) * basis(N, 0)), shape (n_max + 1,)."""
    return boson_operators.get_squeezing_operator(z, n_max)[:, 0]


def prepare_cat_state(alpha, sign, n_max, method) -> Array:
    """(|alpha> + sign |-alpha>) / norm, normalised in the truncated space, shape (n_max + 1,).

    Parameters
    ----------
    alpha : complex scalar, alpha != 0
    sign : +1 (even cat, even occupations only) or -1 (odd cat)
    n_max : integer >= 1 (the odd cat needs the level 1)
    method : how |alpha> and |-alpha> are built, as in prepare_coherent_state

    The normalisation is done in the truncated space, so the result has unit norm with either method.
    """
    if isinstance(sign, bool) or sign not in (1, -1):
        raise ValueError(f"sign must be +1 or -1, got {sign!r}")
    plus = prepare_coherent_state(alpha, n_max, method)
    minus = prepare_coherent_state(-type_checks.get_complex_scalar(alpha, "alpha"), n_max, method)
    state = plus + sign * minus
    norm = jnp.linalg.norm(state)
    try:
        if float(norm) == 0.0:
            raise ValueError("the cat state vanishes in this truncated space (alpha = 0 or an odd cat with cutoff 0)")
    except jax.errors.ConcretizationTypeError:
        pass
    return state / norm


def _get_thermal_weights(mean_occupation, n_max: int) -> np.ndarray:
    """Bose-Einstein weights p_n = nbar^n / (nbar + 1)^(n + 1) for n = 0 .. n_max (not renormalised)."""
    levels = np.arange(n_max + 1)
    nbar = float(mean_occupation)
    if nbar == 0.0:                                     # zero temperature: the vacuum (0^0 = 1 written out)
        return np.where(levels == 0, 1.0, 0.0)
    return (nbar / (nbar + 1.0)) ** levels / (nbar + 1.0)


def _check_mean_occupation(value) -> float:
    if isinstance(value, (bool, np.bool_)) or (not hasattr(value, "dtype") and not isinstance(value, (int, float, complex))):
        raise ValueError(f"mean_occupation must be a real number >= 0, got {value!r}")
    type_checks.check_real_scalar(value, "mean_occupation")
    number = float(value)
    if number < 0.0:
        raise ValueError(f"mean_occupation must be a real number >= 0, got {value!r}")
    return number


def prepare_thermal_state(mean_occupation, n_max) -> Array:
    """Thermal density matrix of mean occupation nbar (in the infinite mode), shape (n_max + 1, n_max + 1).

    Parameters
    ----------
    mean_occupation : real nbar >= 0 (concrete)
    n_max : integer >= 0

    The Bose-Einstein weights nbar^n / (nbar + 1)^(n + 1) are renormalised over n = 0 .. n_max (as
    qutip.thermal_dm), so the trace is 1 and the mean occupation of the result is below nbar by an amount that
    vanishes as the cutoff grows. get_weight_beyond_cutoff_of_thermal_state gives the weight removed.
    """
    n_max = type_checks.get_n_max(n_max, "n_max")
    weights = _get_thermal_weights(_check_mean_occupation(mean_occupation), n_max)
    return jnp.diag(jnp.asarray(weights / weights.sum(), dtype=COMPLEX_DTYPE))


def get_weight_beyond_cutoff_of_thermal_state(mean_occupation, n_max) -> float:
    """1 - sum_{n <= cutoff} p_n = (nbar / (nbar + 1))^(n_max + 1), the thermal weight above the cutoff."""
    n_max = type_checks.get_n_max(n_max, "n_max")
    nbar = _check_mean_occupation(mean_occupation)
    return float((nbar / (nbar + 1.0)) ** (n_max + 1))


def prepare_qudit_basis_state(level, dimension) -> Array:
    """|k> of a qudit of dimension d (qudit language: k = 0 .. d - 1), shape (d,)."""
    dimension = type_checks.get_qudit_dimension(dimension, "dimension")
    level = type_checks.get_integer_label(level, "level")
    if not 0 <= level < dimension:
        raise ValueError(f"level must be between 0 and {dimension - 1}, got {level}")
    return jnp.zeros(dimension, dtype=COMPLEX_DTYPE).at[level].set(1.0)


def prepare_product_state(register, local_states) -> Array:
    """The product state psi_0 x psi_1 x ... of a register, as a tensor of shape get_local_dimensions(register).

    Parameters
    ----------
    register : a tuple from registers.make_register
    local_states : one complex vector per site, of length local_dimension of that site (for a n_max-0 boson the
                   vector of length 1, normally [1], the vacuum)

    The local states are not renormalised: a "truncated_series" coherent state carries its truncation error into the
    product state, whose norm is then the product of the local norms.
    """
    dimensions = registers.get_local_dimensions(register)
    local_states = list(local_states)
    if len(local_states) != len(dimensions):
        raise ValueError(f"local_states needs one vector per site ({len(dimensions)}), got {len(local_states)}")
    tensor = None
    for index, (state, dimension) in enumerate(zip(local_states, dimensions)):
        state = type_checks.check_complex_array(state, f"local_states[{index}]")
        if state.shape != (dimension,):
            raise ValueError(f"local_states[{index}] must have shape ({dimension},) for site {register[index].name!r}, "
                             f"got {state.shape}")
        tensor = state if tensor is None else jnp.tensordot(tensor, state, axes=0)
    return tensor


def _get_axes_shapes(register, is_density_tensor: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """(user shape, engine shape) of a state tensor (or density tensor, both halves) of the register."""
    if not isinstance(is_density_tensor, bool):
        raise TypeError(f"is_density_tensor must be a bool, got {is_density_tensor!r}")
    user = registers.get_local_dimensions(register)
    engine = registers.get_engine_local_dimensions(register)
    return (user * 2, engine * 2) if is_density_tensor else (user, engine)


def to_engine_tensor(tensor, register, is_density_tensor: bool) -> Array:
    """A state tensor (or density tensor) of the user register reshaped to the engine register: the axes of length 1
    of n_max-0 bosons are dropped. A reshape, so no amplitude is copied or changed."""
    user, engine = _get_axes_shapes(register, is_density_tensor)
    tensor = type_checks.check_complex_array(tensor, "tensor")
    if tensor.shape != user:
        raise ValueError(f"tensor must have shape {user} for this register, got {tensor.shape}")
    return tensor.reshape(engine)


def from_engine_tensor(tensor, register, is_density_tensor: bool) -> Array:
    """The inverse of to_engine_tensor: axes of length 1 inserted for the n_max-0 bosons."""
    user, engine = _get_axes_shapes(register, is_density_tensor)
    tensor = type_checks.check_complex_array(tensor, "tensor")
    if tensor.shape != engine:
        raise ValueError(f"tensor must have the engine shape {engine} for this register, got {tensor.shape}")
    return tensor.reshape(user)
