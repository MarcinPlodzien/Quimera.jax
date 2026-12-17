"""Tests of quimerajax.thermal_states: the Gibbs state in the computational basis against scipy.linalg.expm and
QuTiP, the rotation from the eigenbasis, thermodynamic quantities, the limits beta = 0 and beta large, and the
low-temperature approximation from the lowest states."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip
import scipy.linalg

from quimerajax import ground_states, hybrid_register, model_builders, registers, thermal_states
from quimerajax.configuration import COMPLEX_DTYPE, REAL_DTYPE

EPSILON = float(np.finfo(np.dtype(REAL_DTYPE)).eps)
TOLERANCE = 1e4 * EPSILON


def rabi_register():
    register = registers.make_register([registers.qudit(2, "q0"), registers.boson(8, "c"), registers.qudit(3, "s")])
    terms = model_builders.get_rabi_terms(register, ["q0"], "c", 1.0, 0.8, 0.4)
    return register, terms + [((("s", "Fz"),), 0.6), ((("s", "Fx"), ("c", "x")), 0.2), ((("s", ("Fz", "Fz")),), 0.3)]


def reference_gibbs(terms, register, beta):
    matrix = np.asarray(hybrid_register.get_full_matrix(terms, register))
    lowest = np.linalg.eigvalsh(matrix)[0]
    unnormalised = scipy.linalg.expm(-beta * (matrix - lowest * np.eye(matrix.shape[0])))
    return matrix, unnormalised / np.trace(unnormalised)


@pytest.mark.parametrize("beta", [0.0, 0.3, 2.0, 15.0])
def test_gibbs_state_agrees_with_the_matrix_exponential_in_the_computational_basis(beta):
    register, terms = rabi_register()
    matrix, reference = reference_gibbs(terms, register, beta)
    result = thermal_states.prepare_thermal_state_with_full_matrix(terms, register, beta)
    shape = registers.get_local_dimensions(register)
    assert result["state"].shape == shape * 2 and result["state"].dtype == COMPLEX_DTYPE
    density = np.asarray(result["state"]).reshape(matrix.shape)
    assert np.max(np.abs(density - reference)) < TOLERANCE
    assert abs(np.trace(density) - 1) < TOLERANCE
    assert abs(float(result["energy"]) - np.real(np.trace(reference @ matrix))) < TOLERANCE * np.linalg.norm(matrix, 2)
    energies = np.linalg.eigvalsh(matrix)
    weights = np.exp(-beta * (energies - energies[0]))
    weights /= weights.sum()
    entropy = -np.sum(weights[weights > 0] * np.log(weights[weights > 0]))
    assert abs(float(result["entropy"]) - entropy) < 1e2 * TOLERANCE
    logarithm = -beta * energies[0] + np.log(np.sum(np.exp(-beta * (energies - energies[0]))))
    assert abs(float(result["logarithm_of_partition_function"]) - logarithm) < 1e2 * TOLERANCE * max(1, abs(logarithm))
    assert np.max(np.abs(np.asarray(result["weights"]) - weights)) < TOLERANCE


def test_expectation_values_need_the_rotation_to_the_computational_basis():
    """tr(rho O) with rho = V diag(w) V^dagger agrees with QuTiP; diag(w) used as if it were rho does not."""
    register, terms = rabi_register()
    beta = 1.3
    result = thermal_states.prepare_thermal_state_with_full_matrix(terms, register, beta)
    operators = [("q0", "Fz"), ("q0", "Fx"), ("c", "n"), ("c", "x"), ("s", "Fz"), ("s", ("Fx", "Fx"))]
    values = np.asarray(ground_states.get_local_expectation_values(result["state"], register, operators, True))
    matrix, reference = reference_gibbs(terms, register, beta)
    dimensions = list(registers.get_local_dimensions(register))
    hamiltonian = qutip.Qobj(matrix, dims=[dimensions, dimensions])
    thermal = (-beta * (hamiltonian - np.linalg.eigvalsh(matrix)[0])).expm()
    thermal = thermal / thermal.tr()
    unrotated = np.diag(np.asarray(result["weights"]))
    differs = False
    for (site, factor), value in zip(operators, values):
        operator = np.asarray(hybrid_register.get_full_matrix([(((site, factor),), 1.0)], register))
        expected = qutip.expect(qutip.Qobj(operator, dims=[dimensions, dimensions]), thermal)
        assert abs(value - expected) < TOLERANCE * max(1.0, abs(expected))
        differs = differs or abs(np.trace(unrotated @ operator) - expected) > 1e-3
    assert differs


def test_weighted_sum_over_eigenstates_equals_the_density_tensor_route():
    register, terms = rabi_register()
    beta = 0.7
    system = ground_states.get_eigensystem_with_full_matrix(terms, register)
    operators = [("q0", "Fz"), ("c", "n"), ("s", "Fx"), ("c", "x")]
    result = thermal_states.prepare_thermal_state_from_eigenstates(system["states"], system["energies"], register,
                                                                   beta)
    from_density = np.asarray(ground_states.get_local_expectation_values(result["state"], register, operators, True))
    from_states = np.asarray(thermal_states.get_thermal_local_expectation_values(
        system["states"], system["energies"], register, operators, beta))
    assert np.max(np.abs(from_density - from_states)) < TOLERANCE


def test_limits_of_infinite_and_zero_temperature():
    register = registers.make_register([registers.qudit(2, f"q{k}") for k in range(5)])
    names = [f"q{k}" for k in range(5)]
    terms = model_builders.get_mixed_field_ising_terms(register, names, 1.0, 0.9, 0.3, "open")
    size = 2 ** 5
    hot = np.asarray(thermal_states.prepare_thermal_state_with_full_matrix(terms, register, 0.0)["state"])
    assert np.max(np.abs(hot.reshape(size, size) - np.eye(size) / size)) < TOLERANCE
    cold = thermal_states.prepare_thermal_state_with_full_matrix(terms, register, 5e3)
    ground = np.asarray(ground_states.find_ground_state_with_full_matrix(terms, register)["state"]).reshape(-1)
    assert np.max(np.abs(np.asarray(cold["state"]).reshape(size, size) - np.outer(ground, ground.conj()))) < TOLERANCE
    assert np.all(np.isfinite(np.asarray(cold["weights"]))) and abs(float(cold["entropy"])) < TOLERANCE
    # a twofold ground level gives the equal mixture of the level
    ferromagnet = model_builders.get_mixed_field_ising_terms(register, names, -1.0, 0.0, 0.0, "open")
    weights = np.asarray(thermal_states.prepare_thermal_state_with_full_matrix(ferromagnet, register, 5e3)["weights"])
    assert np.max(np.abs(weights[:2] - 0.5)) < TOLERANCE and abs(np.sum(weights[2:])) < TOLERANCE


def test_low_temperature_state_from_the_lowest_lanczos_states():
    register = registers.make_register([registers.qudit(2, f"q{k}") for k in range(8)])
    names = [f"q{k}" for k in range(8)]
    terms = model_builders.get_mixed_field_ising_terms(register, names, 1.0, 0.9, 0.3, "open")
    beta, count = 12.0, 5
    initial = jnp.stack([ground_states.get_random_state(register, jax.random.key(k)) for k in range(count)])
    lowest = ground_states.find_low_lying_states_with_lanczos(terms, register, initial, count, 40, 2e3 * EPSILON, 600,
                                                              1e-6)
    approximate = thermal_states.prepare_thermal_state_from_eigenstates(lowest["states"], lowest["energies"],
                                                                        register, beta)
    exact = thermal_states.prepare_thermal_state_with_full_matrix(terms, register, beta)
    left_out = float(np.sum(np.asarray(exact["weights"])[count:]))
    assert float(approximate["weight_of_highest_level"]) < 0.02
    difference = np.max(np.abs(np.asarray(approximate["state"]) - np.asarray(exact["state"])))
    assert difference < 4 * left_out + 1e6 * EPSILON
    assert left_out < 256 * float(approximate["weight_of_highest_level"])


def test_gibbs_weights_and_invalid_arguments():
    energies = jnp.asarray([3.0, -1.0, 0.5], dtype=REAL_DTYPE)
    weights = np.asarray(thermal_states.get_gibbs_weights(energies, 0.4))
    expected = np.exp(-0.4 * np.asarray(energies))
    assert np.max(np.abs(weights - expected / expected.sum())) < 10 * EPSILON
    assert weights.dtype == REAL_DTYPE
    huge = np.asarray(thermal_states.get_gibbs_weights(jnp.asarray([-1e6, 1e6], dtype=REAL_DTYPE), 1e3))
    assert np.all(np.isfinite(huge)) and abs(huge[0] - 1) < EPSILON
    with pytest.raises(ValueError):
        thermal_states.get_gibbs_weights(energies, -0.1)
    with pytest.raises(TypeError):
        thermal_states.get_gibbs_weights([0.0, 1.0], 0.1)
    register, terms = rabi_register()
    system = ground_states.get_eigensystem_with_full_matrix(terms, register)
    with pytest.raises(ValueError):
        thermal_states.prepare_thermal_state_from_eigenstates(system["states"][:3], system["energies"][:4], register,
                                                              1.0)
