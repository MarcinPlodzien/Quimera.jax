"""Tests of quimerajax.ground_states: restarted Lanczos and full diagonalisation against dense references
(jnp.linalg.eigh of hybrid_register.get_full_matrix) and against scipy.sparse.linalg.eigsh on a register too large for
the dense path; locking and degenerate levels; honest residual and convergence flags; batches without
recompilation; local expectation values."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse.linalg

from quimerajax import ground_states, hybrid_register, model_builders, registers
from quimerajax.configuration import COMPLEX_DTYPE, REAL_DTYPE

EPSILON = float(np.finfo(np.dtype(REAL_DTYPE)).eps)
SOLVER_TOLERANCE = 2e3 * EPSILON
ENERGY_TOLERANCE = 1e3 * EPSILON


def random_hermitian(generator, dimension):
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    return jnp.asarray((matrix + matrix.conj().T) / 2, dtype=COMPLEX_DTYPE)


def random_chain(dimension, number_of_sites, seed):
    """Qudit chain with random Hermitian one-site terms and random Hermitian two-site products on the bonds."""
    generator = np.random.default_rng(seed)
    register = registers.make_register([registers.qudit(dimension, f"q{k}") for k in range(number_of_sites)])
    terms = [(((f"q{k}", random_hermitian(generator, dimension)),), 1.0) for k in range(number_of_sites)]
    for k in range(number_of_sites - 1):
        for _ in range(2):
            terms.append((((f"q{k}", random_hermitian(generator, dimension)),
                           (f"q{k + 1}", random_hermitian(generator, dimension))), float(generator.normal())))
    return register, terms


def ising(number_of_qubits, transverse_field):
    register = registers.make_register([registers.qudit(2, f"q{k}") for k in range(number_of_qubits)])
    names = [f"q{k}" for k in range(number_of_qubits)]
    return register, model_builders.get_mixed_field_ising_terms(register, names, 1.0, transverse_field, 0.3, "open")


def bose_hubbard():
    register = registers.make_register([registers.boson(3, f"b{k}") for k in range(4)])
    return register, model_builders.get_bose_hubbard_terms(register, [f"b{k}" for k in range(4)], 1.0, 2.5, 1.2,
                                                           "open")


def qudit_boson():
    register = registers.make_register([registers.qudit(2, "q0"), registers.boson(12, "c"), registers.qudit(2, "q1")])
    terms = model_builders.get_rabi_terms(register, ["q0", "q1"], "c", 1.0, 0.8, 0.4)
    return register, terms + [((("q0", "Fx"),), 0.15), ((("q1", "Fz"),), 0.05)]


MODELS = {"qutrits": lambda: random_chain(3, 4, 1), "ququarts": lambda: random_chain(4, 3, 2),
          "d5": lambda: random_chain(5, 3, 3), "ising": lambda: ising(8, 0.9), "bose_hubbard": bose_hubbard,
          "qudit_boson": qudit_boson}


def dense_spectrum(terms, register):
    energies, vectors = np.linalg.eigh(np.asarray(hybrid_register.get_full_matrix(terms, register)))
    return energies, vectors


def start(register, seed):
    return ground_states.get_random_state(register, jax.random.key(seed))


def starts(register, count, seed):
    return jnp.stack([start(register, seed + k) for k in range(count)])


@pytest.mark.parametrize("name", sorted(MODELS))
def test_lanczos_ground_state_agrees_with_dense_diagonalisation(name):
    register, terms = MODELS[name]()
    energies, vectors = dense_spectrum(terms, register)
    result = ground_states.find_ground_state_with_lanczos(terms, register, start(register, 0), 40, SOLVER_TOLERANCE,
                                                          400)
    scale = max(1.0, np.max(np.abs(energies)))
    assert bool(result["converged"])
    assert result["state"].dtype == COMPLEX_DTYPE and result["energy"].dtype == REAL_DTYPE
    assert abs(float(result["energy"]) - energies[0]) < ENERGY_TOLERANCE * scale
    overlap = abs(np.vdot(vectors[:, 0], np.asarray(result["state"]).reshape(-1)))
    assert 1 - overlap < 1e4 * EPSILON
    assert abs(np.linalg.norm(np.asarray(result["state"])) - 1) < 10 * EPSILON


@pytest.mark.parametrize("name", sorted(MODELS))
def test_full_matrix_ground_state_agrees_with_lanczos(name):
    register, terms = MODELS[name]()
    dense = ground_states.find_ground_state_with_full_matrix(terms, register)
    lanczos = ground_states.find_ground_state_with_lanczos(terms, register, start(register, 0), 40, SOLVER_TOLERANCE,
                                                           400)
    scale = max(1.0, abs(float(dense["energy"])))
    assert abs(float(dense["energy"] - lanczos["energy"])) < ENERGY_TOLERANCE * scale
    assert float(dense["residual_norm"]) < 1e3 * EPSILON * scale
    assert dense["converged"] is None and dense["number_of_restarts"] is None
    # both states carry the same phase convention, so they agree as vectors
    assert np.max(np.abs(np.asarray(dense["state"]) - np.asarray(lanczos["state"]))) < 1e5 * EPSILON


def test_phase_convention_largest_amplitude_is_real_positive():
    register, terms = random_chain(3, 3, 4)
    for state in (ground_states.find_ground_state_with_lanczos(terms, register, start(register, 1), 27,
                                                               SOLVER_TOLERANCE, 50)["state"],
                  ground_states.find_ground_state_with_full_matrix(terms, register)["state"]):
        flat = np.asarray(state).reshape(-1)
        pivot = flat[np.argmax(np.abs(flat))]
        assert pivot.real > 0 and abs(pivot.imag) < 10 * EPSILON


def test_agrees_with_scipy_eigsh_beyond_the_dense_path():
    register, terms = ising(16, 1.1)                                              # 65536 amplitudes
    sparse = hybrid_register.get_sparse_matrix(terms, register)
    reference = scipy.sparse.linalg.eigsh(sparse, k=2, which="SA", tol=0)[0]
    result = ground_states.find_ground_state_with_lanczos(terms, register, start(register, 0), 40, SOLVER_TOLERANCE,
                                                          200)
    assert bool(result["converged"])
    assert abs(float(result["energy"]) - np.min(reference)) < 1e4 * EPSILON * abs(np.min(reference))


def test_low_lying_states_agree_with_dense_energies_and_level_projectors():
    register, terms = ising(8, 0.9)
    energies, vectors = dense_spectrum(terms, register)
    count = 5
    result = ground_states.find_low_lying_states_with_lanczos(terms, register, starts(register, count, 10), count, 40,
                                                              SOLVER_TOLERANCE, 600, 1e-6)
    assert np.all(np.asarray(result["converged"]))
    assert np.max(np.abs(np.asarray(result["energies"]) - energies[:count])) < 1e2 * ENERGY_TOLERANCE
    found = np.asarray(result["states"]).reshape(count, -1)
    assert np.max(np.abs(found.conj() @ found.T - np.eye(count))) < 1e4 * EPSILON
    for level in range(count):                                                    # the levels are not degenerate
        assert 1 - abs(np.vdot(vectors[:, level], found[level])) < 1e6 * EPSILON
    assert abs(float(result["spectral_gap"]) - (energies[1] - energies[0])) < 1e2 * ENERGY_TOLERANCE
    assert not bool(result["ground_level_is_degenerate"])
    dense = ground_states.find_low_lying_states_with_full_matrix(terms, register, count, 1e-6)
    assert np.max(np.abs(np.asarray(dense["energies"]) - energies[:count])) < 1e2 * ENERGY_TOLERANCE
    assert np.max(np.asarray(dense["residual_norms"])) < 1e4 * EPSILON


@pytest.mark.parametrize("solver", ["lanczos", "full_matrix"])
def test_degenerate_level_comes_out_as_an_orthonormal_basis_of_the_level(solver):
    """Two decoupled identical qudits: the level e_0 + e_1 is twofold. The Ising chain without fields has a twofold
    ground level, which must be reported."""
    generator = np.random.default_rng(7)
    local = random_hermitian(generator, 4)
    register = registers.make_register([registers.qudit(4, "a"), registers.qudit(4, "b")])
    terms = [((("a", local),), 1.0), ((("b", local),), 1.0)]
    energies, vectors = dense_spectrum(terms, register)
    assert abs(energies[1] - energies[2]) < 1e3 * EPSILON
    if solver == "lanczos":
        result = ground_states.find_low_lying_states_with_lanczos(terms, register, starts(register, 3, 20), 3, 16,
                                                                  SOLVER_TOLERANCE, 400, 1e-6)
        assert np.all(np.asarray(result["converged"]))
    else:
        result = ground_states.find_low_lying_states_with_full_matrix(terms, register, 3, 1e-6)
    assert np.max(np.abs(np.asarray(result["energies"]) - energies[:3])) < 1e2 * ENERGY_TOLERANCE
    found = np.asarray(result["states"]).reshape(3, -1)
    assert np.max(np.abs(found.conj() @ found.T - np.eye(3))) < 1e4 * EPSILON
    projector = found[1:].T @ found[1:].conj()
    reference = vectors[:, 1:3] @ vectors[:, 1:3].conj().T
    assert np.max(np.abs(projector - reference)) < 1e6 * EPSILON
    assert not bool(result["ground_level_is_degenerate"])

    chain = registers.make_register([registers.qudit(2, f"q{k}") for k in range(6)])
    ferromagnet = model_builders.get_mixed_field_ising_terms(chain, [f"q{k}" for k in range(6)], -1.0, 0.0, 0.0,
                                                             "open")
    if solver == "lanczos":
        result = ground_states.find_low_lying_states_with_lanczos(ferromagnet, chain, starts(chain, 2, 30), 2, 20,
                                                                  SOLVER_TOLERANCE, 200, 1e-6)
    else:
        result = ground_states.find_low_lying_states_with_full_matrix(ferromagnet, chain, 2, 1e-6)
    assert bool(result["ground_level_is_degenerate"]) and abs(float(result["spectral_gap"])) < 1e-6


def test_residual_and_convergence_flag_are_honest():
    register, terms = ising(8, 0.9)
    matrix = np.asarray(hybrid_register.get_full_matrix(terms, register))
    result = ground_states.find_ground_state_with_lanczos(terms, register, start(register, 0), 3, SOLVER_TOLERANCE, 1)
    assert not bool(result["converged"]) and int(result["number_of_restarts"]) == 1
    vector = np.asarray(result["state"]).reshape(-1)
    residual = np.linalg.norm(matrix @ vector - float(result["energy"]) * vector)
    assert abs(float(result["residual_norm"]) - residual) < 1e3 * EPSILON * np.linalg.norm(matrix, 2)
    assert residual > 1e-3
    assert abs(float(result["energy"]) - np.real(np.vdot(vector, matrix @ vector))) < 1e3 * EPSILON * 10


def test_an_eigenstate_as_start_vector_is_returned_without_a_cycle():
    register, terms = ising(6, 0.9)
    _, vectors = dense_spectrum(terms, register)
    exact = jnp.asarray(vectors[:, 0].reshape(registers.get_local_dimensions(register)), dtype=COMPLEX_DTYPE)
    result = ground_states.find_ground_state_with_lanczos(terms, register, exact, 20, 1e4 * EPSILON, 5)
    assert bool(result["converged"]) and int(result["number_of_restarts"]) == 0


def test_batch_over_coefficients_equals_single_solves_and_compiles_once():
    register = registers.make_register([registers.qudit(2, f"q{k}") for k in range(6)])
    names = [f"q{k}" for k in range(6)]
    initial = start(register, 0)

    def energy(field):
        terms = model_builders.get_mixed_field_ising_terms(register, names, 1.0, field, 0.3, "open")
        return ground_states.find_ground_state_with_lanczos(terms, register, initial, 24, SOLVER_TOLERANCE,
                                                            200)["energy"]
    fields = jnp.linspace(0.4, 1.6, 64, dtype=REAL_DTYPE)
    before = ground_states._solve._cache_size()
    batched = np.asarray(jax.vmap(energy)(fields))
    singles = np.array([float(energy(field)) for field in fields])
    assert np.max(np.abs(batched - singles)) < 1e2 * ENERGY_TOLERANCE * np.max(np.abs(singles))
    # one program for the batch and one for the single solves, whatever the 64 field values
    assert ground_states._solve._cache_size() - before <= 2
    for field in (0.5, 1.5):
        terms = model_builders.get_mixed_field_ising_terms(register, names, 1.0, field, 0.3, "open")
        reference = np.linalg.eigvalsh(np.asarray(hybrid_register.get_full_matrix(terms, register)))[0]
        assert abs(float(energy(jnp.asarray(field, dtype=REAL_DTYPE))) - reference) < 1e2 * ENERGY_TOLERANCE * 10


def test_full_matrix_energy_derivative_is_hellmann_feynman():
    register = registers.make_register([registers.qudit(2, f"q{k}") for k in range(5)])
    names = [f"q{k}" for k in range(5)]

    def energy(field):
        terms = model_builders.get_mixed_field_ising_terms(register, names, 1.0, field, 0.3, "open")
        return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]
    field = jnp.asarray(0.8, dtype=REAL_DTYPE)
    terms = model_builders.get_mixed_field_ising_terms(register, names, 1.0, field, 0.3, "open")
    state = ground_states.find_ground_state_with_full_matrix(terms, register)["state"]
    # dH / dh_x = sum_i sigma^x_i = 2 sum_i F^x_i
    expected = 2 * float(np.sum(np.real(np.asarray(ground_states.get_local_expectation_values(
        state, register, [(name, "Fx") for name in names], False)))))
    tolerance = 1e5 * EPSILON
    assert abs(float(jax.grad(energy)(field)) - expected) < tolerance
    assert abs(float(jax.jvp(energy, (field,), (jnp.ones_like(field),))[1]) - expected) < tolerance


def test_local_expectation_values_agree_with_the_dense_matrices():
    register, terms = qudit_boson()
    state = start(register, 5)
    flat = np.asarray(state).reshape(-1)
    generator = np.random.default_rng(3)
    operators = [("q0", "Fz"), ("c", "n"), ("q1", "Fx"), ("c", ("adag", "a", "a")), (0, random_hermitian(generator, 2))]
    values = np.asarray(ground_states.get_local_expectation_values(state, register, operators, False))
    density = jnp.asarray(np.outer(flat, flat.conj()).reshape(state.shape * 2), dtype=COMPLEX_DTYPE)
    from_density = np.asarray(ground_states.get_local_expectation_values(density, register, operators, True))
    for (site, factor), value, other in zip(operators, values, from_density):
        matrix = np.asarray(hybrid_register.get_full_matrix([(((site, factor),), 1.0)], register))
        reference = np.vdot(flat, matrix @ flat)
        assert abs(value - reference) < 1e3 * EPSILON * max(1.0, abs(reference))
        assert abs(other - reference) < 1e3 * EPSILON * max(1.0, abs(reference))


def test_invalid_arguments_are_refused():
    register, terms = ising(4, 0.9)
    initial = start(register, 0)
    with pytest.raises(ValueError):
        ground_states.find_ground_state_with_lanczos(terms, register, initial, 1, 1e-6, 10)
    with pytest.raises(ValueError):
        ground_states.find_ground_state_with_lanczos(terms, register, initial, 8, 0.0, 10)
    with pytest.raises(ValueError):
        ground_states.find_ground_state_with_lanczos(terms, register, initial, 8, 1e-6, 0)
    with pytest.raises(ValueError):
        ground_states.find_ground_state_with_lanczos(terms, register, initial, 8.0, 1e-6, 10)
    with pytest.raises(TypeError):
        ground_states.find_ground_state_with_lanczos(terms, register, jnp.real(initial), 8, 1e-6, 10)
    with pytest.raises(ValueError):
        ground_states.find_low_lying_states_with_lanczos(terms, register, starts(register, 2, 0), 3, 8, 1e-6, 10, 1e-6)
    with pytest.raises(ValueError):
        ground_states.find_low_lying_states_with_full_matrix(terms, register, 17, 1e-6)
    with pytest.raises(ValueError):
        ground_states.find_ground_state_with_full_matrix([((("q0", "F+"),), 1.0)], register)
    with pytest.raises(ValueError):
        ground_states.get_local_expectation_values(initial, register, [], False)


def ising_solution(coefficients, register, names, initial):
    terms = model_builders.get_mixed_field_ising_terms(register, names, coefficients[0], coefficients[1],
                                                       coefficients[2], "open")
    return ground_states.find_ground_state_with_lanczos(terms, register, initial, 30, 2e2 * EPSILON, 400)


def test_lanczos_derivatives_agree_in_both_modes_with_the_dense_solver_and_finite_differences():
    names = [f"q{k}" for k in range(6)]
    register = registers.make_register([registers.qudit(2, name) for name in names])
    initial = start(register, 0)
    operators = [(name, "Fz") for name in names] + [(name, "Fx") for name in names]

    def lanczos(coefficients):
        result = ising_solution(coefficients, register, names, initial)
        return result["energy"], jnp.real(ground_states.get_local_expectation_values(result["state"], register,
                                                                                     operators, False))

    def dense(coefficients):
        terms = model_builders.get_mixed_field_ising_terms(register, names, coefficients[0], coefficients[1],
                                                           coefficients[2], "open")
        result = ground_states.find_ground_state_with_full_matrix(terms, register)
        return result["energy"], jnp.real(ground_states.get_local_expectation_values(result["state"], register,
                                                                                     operators, False))
    point = jnp.asarray([1.0, 0.9, 0.3], dtype=REAL_DTYPE)
    reverse, forward, reference = jax.jacrev(lanczos)(point), jax.jacfwd(lanczos)(point), jax.jacrev(dense)(point)
    tolerance = 1e5 * EPSILON
    for position in range(2):
        assert np.max(np.abs(np.asarray(reverse[position] - forward[position]))) < tolerance
        assert np.max(np.abs(np.asarray(reverse[position] - reference[position]))) < tolerance
    # Hellmann-Feynman: dE / dh_x = sum_i <sigma^x_i> = 2 sum_i <F^x_i>
    values = lanczos(point)[1]
    assert abs(float(reverse[0][1]) - 2 * float(jnp.sum(values[6:]))) < tolerance
    # the state itself, with its phase convention, has the derivative of the dense solver
    jacobian = jax.jacfwd(lambda c: ising_solution(c, register, names, initial)["state"])(point)
    dense_jacobian = jax.jacfwd(lambda c: ground_states.find_ground_state_with_full_matrix(
        model_builders.get_mixed_field_ising_terms(register, names, c[0], c[1], c[2], "open"), register)["state"])(
            point)
    assert np.max(np.abs(np.asarray(jacobian - dense_jacobian))) < tolerance
    # two shifted ground states along one direction (central difference: error of order shift^2)
    direction = jnp.asarray([0.0, 1.0, 0.0], dtype=REAL_DTYPE)
    shift = float(EPSILON ** (1 / 3))
    shifted = ground_states.get_two_shift_derivative(lanczos, point, direction, shift)
    assert abs(float(shifted[0] - reverse[0][1])) < 50 * shift ** 2
    assert np.max(np.abs(np.asarray(shifted[1] - reverse[1][:, 1]))) < 50 * shift ** 2


def test_batched_gradient_of_the_lanczos_energy_equals_single_gradients():
    names = [f"q{k}" for k in range(5)]
    register = registers.make_register([registers.qudit(2, name) for name in names])
    initial = start(register, 3)

    def loss(coefficients):
        result = ising_solution(coefficients, register, names, initial)
        return result["energy"] + jnp.real(ground_states.get_local_expectation_values(
            result["state"], register, [("q2", "Fx")], False))[0]
    points = jnp.asarray([[1.0, 0.9, 0.3], [0.7, 1.2, -0.2], [1.3, 0.5, 0.1]], dtype=REAL_DTYPE)
    batched = np.asarray(jax.vmap(jax.grad(loss))(points))
    for index in range(3):
        assert np.max(np.abs(batched[index] - np.asarray(jax.grad(loss)(points[index])))) < 1e5 * EPSILON


def test_diagnostics_carry_no_derivative():
    names = [f"q{k}" for k in range(4)]
    register = registers.make_register([registers.qudit(2, name) for name in names])
    initial = start(register, 1)
    point = jnp.asarray([1.0, 0.9, 0.3], dtype=REAL_DTYPE)
    gradient = jax.grad(lambda c: ising_solution(c, register, names, initial)["residual_norm"])(point)
    assert np.max(np.abs(np.asarray(gradient))) == 0.0


def test_stacked_local_expectation_values_equal_the_listed_ones():
    register, _ = qudit_boson()
    state = start(register, 7)
    flat = np.asarray(state).reshape(-1)
    density = jnp.asarray(np.outer(flat, flat.conj()).reshape(state.shape * 2), dtype=COMPLEX_DTYPE)
    generator = np.random.default_rng(5)
    for site, dimension in (("q1", 2), ("c", 13)):
        stack = jnp.stack([random_hermitian(generator, dimension) for _ in range(6)])
        listed = [(site, matrix) for matrix in stack]
        for tensor, is_density in ((state, False), (density, True)):
            stacked = np.asarray(ground_states.get_stacked_local_expectation_values(tensor, register, site, stack,
                                                                                    is_density))
            reference = np.asarray(ground_states.get_local_expectation_values(tensor, register, listed, is_density))
            assert stacked.shape == (6,)
            assert np.max(np.abs(stacked - reference)) < 1e3 * EPSILON * max(1.0, np.max(np.abs(reference)))
        for matrix, value in zip(stack, stacked):
            dense = np.asarray(hybrid_register.get_full_matrix([(((site, matrix),), 1.0)], register))
            assert abs(value - np.vdot(flat, dense @ flat)) < 1e3 * EPSILON * max(1.0, abs(value))
    with pytest.raises(ValueError):
        ground_states.get_stacked_local_expectation_values(state, register, "q1", stack, False)
    with pytest.raises(ValueError):
        ground_states.get_stacked_local_expectation_values(state, register, "c", stack[0], False)
    with pytest.raises(TypeError):
        ground_states.get_stacked_local_expectation_values(state, register, "c", jnp.real(stack), False)


def test_stacked_expectation_gradients_equal_the_plain_contraction():
    register = registers.make_register([registers.qudit(5, "a")])
    generator = np.random.default_rng(8)
    stack = jnp.stack([random_hermitian(generator, 5) for _ in range(7)])
    states = starts(register, 3, 2)

    def plain(stack, states):
        return jnp.sum(jnp.einsum("bi,aij,bj->ba", states.conj(), stack, states).real ** 2)

    def stacked(stack, states):
        return jnp.sum(jax.vmap(lambda state: ground_states.get_stacked_local_expectation_values(
            state, register, "a", stack, False).real)(states) ** 2)

    def listed(stack, states):
        return jnp.sum(jax.vmap(lambda state: ground_states.get_local_expectation_values(
            state, register, [("a", matrix) for matrix in stack], False).real)(states) ** 2)
    reference = jax.value_and_grad(plain, argnums=(0, 1))(stack, states)
    scale = max(1.0, float(reference[0]))
    for function in (stacked, listed):
        value, gradient = jax.value_and_grad(function, argnums=(0, 1))(stack, states)
        assert abs(float(value - reference[0])) < 1e3 * EPSILON * scale
        for ours, theirs in zip(gradient, reference[1]):
            assert np.max(np.abs(np.asarray(ours - theirs))) < 1e3 * EPSILON * scale


def test_full_matrix_energy_rule_agrees_in_both_modes_in_batches_and_with_finite_differences():
    register, _ = random_chain(3, 3, 4)
    generator = np.random.default_rng(9)
    factors = [random_hermitian(generator, 3) for _ in range(4)]

    def get_terms(coefficients):
        return [((("q0", factors[0]),), coefficients[0]), ((("q1", factors[1]), ("q2", factors[2])), coefficients[1]),
                ((("q2", factors[3]),), coefficients[2]), ((("q0", "Fz"), ("q1", "Fz")), 1.0)]

    def energy(coefficients):
        return ground_states.find_ground_state_with_full_matrix(get_terms(coefficients), register)["energy"]

    def eigh_energy(coefficients):
        return jnp.linalg.eigvalsh(hybrid_register.get_full_matrix(get_terms(coefficients), register))[0]
    point = jnp.asarray([0.7, -0.4, 1.1], dtype=REAL_DTYPE)
    tolerance = 1e4 * EPSILON
    reverse, forward = jax.grad(energy)(point), jax.jacfwd(energy)(point)
    assert np.max(np.abs(np.asarray(reverse - forward))) < tolerance
    assert np.max(np.abs(np.asarray(reverse - jax.grad(eigh_energy)(point)))) < tolerance
    # Hellmann-Feynman written out: dE / dc_0 = <psi| T_0 |psi>
    state = ground_states.find_ground_state_with_full_matrix(get_terms(point), register)["state"]
    expected = ground_states.get_local_expectation_values(state, register, [("q0", factors[0])], False)[0].real
    assert abs(float(reverse[0] - expected)) < tolerance
    shift = float(EPSILON ** (1 / 3))
    for position in range(3):
        direction = jnp.zeros(3, dtype=REAL_DTYPE).at[position].set(1.0)
        difference = ground_states.get_two_shift_derivative(energy, point, direction, shift)
        assert abs(float(difference - reverse[position])) < 50 * shift ** 2
    points = jnp.asarray(generator.uniform(0.3, 1.2, size=(5, 3)), dtype=REAL_DTYPE)
    batched = np.asarray(jax.vmap(jax.grad(energy))(points))
    compiled = np.asarray(jax.jit(jax.vmap(jax.grad(energy)))(points))
    for index in range(5):
        single = np.asarray(jax.grad(energy)(points[index]))
        assert np.max(np.abs(batched[index] - single)) < tolerance
        assert np.max(np.abs(compiled[index] - single)) < tolerance
    # second derivatives: the rule is itself differentiable, through the response of the state
    hessian, reference = np.asarray(jax.hessian(energy)(point)), np.asarray(jax.hessian(eigh_energy)(point))
    assert np.max(np.abs(hessian - reference)) < 1e2 * tolerance * max(1.0, np.max(np.abs(reference)))
