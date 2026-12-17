"""Tests of quimerajax.model_builders against the models written out with QuTiP operators (Pauli matrices for
qubits, destroy for bosons), and the type checks of the builders."""
import numpy as np
import pytest
import qutip

from quimerajax import hybrid_register, model_builders as mb
from quimerajax.configuration import REAL_DTYPE as TOLERANCE_DTYPE, get_numerical_tolerance
from quimerajax.registers import boson, make_register, qudit

TOLERANCE = get_numerical_tolerance()


def embed(operator, position, dimensions):
    return qutip.tensor([operator if k == position else qutip.qeye(d) for k, d in enumerate(dimensions)])


def assert_equal_to_qutip(terms, register, hamiltonian):
    matrix = np.asarray(hybrid_register.get_full_matrix(terms, register))
    assert np.max(np.abs(matrix - hamiltonian.full())) < TOLERANCE * max(1.0, np.max(np.abs(matrix)))


@pytest.mark.parametrize("boundary", ["open", "periodic"])
def test_mixed_field_ising_chain(boundary):
    register = make_register([qudit(2, f"q{j}") for j in range(3)] + [boson(1, "b")])
    dims = [2, 2, 2, 2]
    J, hx, hz = 1.0, 0.9045, 0.809
    terms = mb.get_mixed_field_ising_terms(register, ["q0", "q1", "q2"], J, hx, hz, boundary)
    bonds = [(0, 1), (1, 2)] + ([(2, 0)] if boundary == "periodic" else [])
    hamiltonian = sum(J * embed(qutip.sigmaz(), i, dims) * embed(qutip.sigmaz(), j, dims) for i, j in bonds)
    hamiltonian += sum(hx * embed(qutip.sigmax(), i, dims) + hz * embed(qutip.sigmaz(), i, dims) for i in range(3))
    assert_equal_to_qutip(terms, register, hamiltonian)


def test_bose_hubbard_chain():
    register = make_register([boson(2, "b0"), qudit(2, "q"), boson(3, "b1"), boson(2, "b2")])
    dims = [3, 2, 4, 3]
    t, U, mu = 0.7, 2.3, 0.4
    terms = mb.get_bose_hubbard_terms(register, ["b0", "b1", "b2"], t, U, mu, "periodic")
    a = {k: embed(qutip.destroy(dims[k]), k, dims) for k in (0, 2, 3)}
    hamiltonian = sum(-t * (a[i].dag() * a[j] + a[j].dag() * a[i]) for i, j in ((0, 2), (2, 3), (3, 0)))
    hamiltonian += sum(0.5 * U * a[k].dag() * a[k].dag() * a[k] * a[k] - mu * a[k].dag() * a[k] for k in a)
    assert_equal_to_qutip(terms, register, hamiltonian)


def test_tavis_cummings_and_dicke():
    register = make_register([qudit(2, "q0"), boson(4, "c"), qudit(2, "q1")])
    dims = [2, 5, 2]
    omega, omega_q, g = 1.0, 0.9, 0.2
    a = embed(qutip.destroy(5), 1, dims)
    qubits = [0, 2]
    base = omega * a.dag() * a + sum(0.5 * omega_q * embed(qutip.sigmaz(), k, dims) for k in qubits)
    tavis = base + sum(g * (a.dag() * embed(qutip.sigmam(), k, dims) + a * embed(qutip.sigmap(), k, dims))
                       for k in qubits)
    dicke = base + sum(g * embed(qutip.sigmax(), k, dims) * (a + a.dag()) for k in qubits)
    assert_equal_to_qutip(mb.get_jaynes_cummings_terms(register, ["q0", "q1"], "c", omega, omega_q, g), register,
                          tavis)
    assert_equal_to_qutip(mb.get_rabi_terms(register, ["q0", "q1"], "c", omega, omega_q, g), register, dicke)


@pytest.mark.parametrize("rung_type, make", [
    ("XX", lambda q, o, d: embed(qutip.sigmax(), q, d) * embed(qutip.sigmax(), o, d)),
    ("YY", lambda q, o, d: embed(qutip.sigmay(), q, d) * embed(qutip.sigmay(), o, d)),
    ("ZZ", lambda q, o, d: embed(qutip.sigmaz(), q, d) * embed(qutip.sigmaz(), o, d)),
    ("XY", lambda q, o, d: embed(qutip.sigmax(), q, d) * embed(qutip.sigmax(), o, d)
     + embed(qutip.sigmay(), q, d) * embed(qutip.sigmay(), o, d)),
])
def test_qubit_qubit_rungs(rung_type, make):
    register = make_register([qudit(2, "i"), qudit(2, "m"), boson(1, "b")])
    dims = [2, 2, 2]
    assert_equal_to_qutip(mb.get_rung_terms(register, [("i", "m")], rung_type, 0.35), register,
                          0.35 * make(0, 1, dims))


@pytest.mark.parametrize("rung_type, make", [
    ("X_quadrature", lambda s, a: s["x"] * (a + a.dag())), ("Z_quadrature", lambda s, a: s["z"] * (a + a.dag())),
    ("Z_number", lambda s, a: s["z"] * a.dag() * a), ("jaynes_cummings", lambda s, a: s["+"] * a + s["-"] * a.dag()),
    ("rabi", lambda s, a: s["x"] * (a + a.dag())), ("dispersive", lambda s, a: s["z"] * a.dag() * a),
    ("holstein", lambda s, a: 0.5 * (s["1"] + s["z"]) * (a + a.dag())),
])
def test_qubit_boson_rungs(rung_type, make):
    register = make_register([qudit(2, "m"), boson(3, "b")])
    dims = [2, 4]
    sigma = {"x": embed(qutip.sigmax(), 0, dims), "z": embed(qutip.sigmaz(), 0, dims),
             "+": embed(qutip.sigmap(), 0, dims), "-": embed(qutip.sigmam(), 0, dims),
             "1": qutip.tensor(qutip.qeye(2), qutip.qeye(4))}
    a = embed(qutip.destroy(4), 1, dims)
    assert_equal_to_qutip(mb.get_rung_terms(register, [("m", "b")], rung_type, -0.6), register,
                          -0.6 * make(sigma, a))


def test_builders_refuse_wrong_sites_and_options():
    register = make_register([qudit(2, "q"), qudit(3, "t"), boson(2, "b"), boson(2, "c")])
    with pytest.raises(TypeError, match="needs a qudit"):
        mb.get_mixed_field_ising_terms(register, ["q", "b"], 1.0, 1.0, 1.0, "open")
    with pytest.raises(ValueError, match="written for qubits"):
        mb.get_mixed_field_ising_terms(register, ["q", "t"], 1.0, 1.0, 1.0, "open")
    with pytest.raises(TypeError, match="needs a boson"):
        mb.get_bose_hubbard_terms(register, ["b", "q"], 1.0, 1.0, 0.0, "open")
    with pytest.raises(ValueError, match="boundary"):
        mb.get_bose_hubbard_terms(register, ["b", "c"], 1.0, 1.0, 0.0, "closed")
    with pytest.raises(ValueError, match="at least 3 sites"):
        mb.get_bose_hubbard_terms(register, ["b", "c"], 1.0, 1.0, 0.0, "periodic")
    with pytest.raises(ValueError, match="rung_type"):
        mb.get_rung_terms(register, [("q", "b")], "XZ", 1.0)
    with pytest.raises(TypeError, match="needs a boson"):
        mb.get_rung_terms(register, [("q", "q")], "X_quadrature", 1.0)
    with pytest.raises(ValueError, match="must be real"):
        mb.get_rabi_terms(register, ["q"], "b", 1.0, 1.0, 0.5j)
    with pytest.raises(ValueError, match="repeated"):
        mb.get_bose_hubbard_terms(register, ["b", "b"], 1.0, 1.0, 0.0, "open")


def displacement_model():
    """Two ququarts and a mode; four pixel operators: one-site matrices, a label, a two-site sum with a boson label."""
    import jax.numpy as jnp
    from quimerajax.configuration import COMPLEX_DTYPE
    generator = np.random.default_rng(11)

    def hermitian(dimension):
        matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
        return jnp.asarray((matrix + matrix.conj().T) / 2, dtype=COMPLEX_DTYPE)
    register = make_register([qudit(4, "a"), boson(3, "c"), qudit(4, "b")])
    operators = [[((("a", hermitian(4)),), 1.0)],
                 [((("b", "Fz"),), 0.7), ((("b", hermitian(4)),), 0.3)],
                 [((("a", hermitian(4)), ("b", hermitian(4))), 0.5), ((("c", "x"),), 0.4)],
                 [((("c", "n"),), 1.0), ((("a", "Fx"), ("c", "x")), 0.2)]]
    return register, operators


def test_displacement_terms_equal_the_square_written_with_dense_matrices():
    import jax.numpy as jnp
    from quimerajax.configuration import REAL_DTYPE
    register, operators = displacement_model()
    image = jnp.asarray([0.3, -1.1, 0.8, 1.7], dtype=REAL_DTYPE)
    matrix = np.asarray(hybrid_register.get_full_matrix(mb.get_displacement_terms(register, operators, image),
                                                        register))
    size = matrix.shape[0]
    reference = np.zeros((size, size), dtype=matrix.dtype)
    for value, operator_terms in zip(np.asarray(image), operators):
        shifted = np.asarray(hybrid_register.get_full_matrix(operator_terms, register)) - value * np.eye(size)
        reference += shifted @ shifted / 2
    assert np.max(np.abs(matrix - reference)) < TOLERANCE * max(1.0, np.max(np.abs(reference)))
    assert np.max(np.abs(matrix - matrix.conj().T)) < TOLERANCE * np.max(np.abs(matrix))
    # (1/2)(X - x)^2 is positive, and vanishes for one operator at an eigenvalue x of X
    assert np.linalg.eigvalsh(matrix)[0] > -TOLERANCE
    single = operators[:1]
    eigenvalue = np.linalg.eigvalsh(np.asarray(hybrid_register.get_full_matrix(single[0], register)))[2]
    terms = mb.get_displacement_terms(register, single, jnp.asarray([eigenvalue], dtype=REAL_DTYPE))
    lowest = np.linalg.eigvalsh(np.asarray(hybrid_register.get_full_matrix(terms, register)))[0]
    assert abs(lowest) < TOLERANCE * 10


def test_displacement_ground_states_of_many_images_compile_once():
    import jax
    import jax.numpy as jnp
    from quimerajax import ground_states
    from quimerajax.configuration import REAL_DTYPE
    register, operators = displacement_model()
    initial = ground_states.get_random_state(register, jax.random.key(0))
    epsilon = float(np.finfo(np.dtype(REAL_DTYPE)).eps)

    def energy(image):
        terms = mb.get_displacement_terms(register, operators, image)
        return ground_states.find_ground_state_with_lanczos(terms, register, initial, 48, 2e3 * epsilon,
                                                            400)["energy"]
    images = jnp.asarray(np.random.default_rng(2).uniform(-1, 1, size=(6, 4)), dtype=REAL_DTYPE)
    before = ground_states._solve._cache_size()
    singles = np.array([float(energy(image)) for image in images])
    assert ground_states._solve._cache_size() - before == 1
    batched = np.asarray(jax.vmap(energy)(images))
    for image, single, value in zip(images, singles, batched):
        matrix = np.asarray(hybrid_register.get_full_matrix(mb.get_displacement_terms(register, operators, image),
                                                            register))
        reference = np.linalg.eigvalsh(matrix)[0]
        scale = max(1.0, np.max(np.abs(np.linalg.eigvalsh(matrix))))
        assert abs(single - reference) < 1e4 * epsilon * scale and abs(value - reference) < 1e4 * epsilon * scale


def test_displacement_terms_refuse_invalid_images():
    import jax.numpy as jnp
    from quimerajax.configuration import REAL_DTYPE
    register, operators = displacement_model()
    with pytest.raises(TypeError):
        mb.get_displacement_terms(register, operators, [0.1, 0.2, 0.3, 0.4])
    with pytest.raises(TypeError):
        mb.get_displacement_terms(register, operators, jnp.zeros(3, dtype=REAL_DTYPE))


def trained_operators(dimension, count, seed):
    import jax.numpy as jnp
    from quimerajax.configuration import COMPLEX_DTYPE, REAL_DTYPE
    generator = np.random.default_rng(seed)
    parts = generator.normal(size=(2, count, dimension, dimension))
    matrices = parts[0] + 1j * parts[1]
    stack = jnp.asarray((matrices + matrices.conj().swapaxes(1, 2)) / 2, dtype=COMPLEX_DTYPE)
    return stack, jnp.asarray(generator.uniform(-1, 1, size=count), dtype=REAL_DTYPE)


def plain_displacement_matrix(stack, image):
    import jax.numpy as jnp
    identity = jnp.eye(stack.shape[-1], dtype=stack.dtype)
    return (0.5 * jnp.einsum("aij,ajk->ik", stack, stack) - jnp.einsum("a,aij->ij", image.astype(stack.dtype), stack)
            + 0.5 * jnp.sum(image * image) * identity)


def test_one_qudit_displacement_terms_are_summed_into_one_matrix():
    register = make_register([qudit(5, "a"), boson(2, "c")])
    stack, image = trained_operators(5, 7, 4)
    listed = mb.get_displacement_terms(register, [[((("a", matrix),), 1.0)] for matrix in stack], image)
    stacked = mb.get_stacked_displacement_terms(register, "a", stack, image)
    assert len(listed) == 2 and len(stacked) == 2
    reference = np.kron(np.asarray(plain_displacement_matrix(stack, image)), np.eye(3))
    scale = np.max(np.abs(reference))
    for terms in (listed, stacked):
        matrix = np.asarray(hybrid_register.get_full_matrix(terms, register))
        assert np.max(np.abs(matrix - reference)) < TOLERANCE * scale


def test_displacement_energy_gradients_in_the_operators_equal_the_plain_contraction():
    import jax
    import jax.numpy as jnp
    from quimerajax import ground_states
    register = make_register([qudit(6, "a")])
    stack, image = trained_operators(6, 9, 5)

    def plain(stack, image):
        return jnp.linalg.eigvalsh(plain_displacement_matrix(stack, image))[0]

    def stacked(stack, image):
        terms = mb.get_stacked_displacement_terms(register, "a", stack, image)
        return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]

    def listed(stack, image):
        terms = mb.get_displacement_terms(register, [[((("a", matrix),), 1.0)] for matrix in stack], image)
        return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]
    reference = jax.value_and_grad(plain, argnums=(0, 1))(stack, image)
    scale = max(1.0, abs(float(reference[0])))
    direction = trained_operators(6, 9, 6)
    for energy in (stacked, listed):
        value, gradient = jax.value_and_grad(energy, argnums=(0, 1))(stack, image)
        assert abs(float(value - reference[0])) < TOLERANCE * scale
        for ours, theirs in zip(gradient, reference[1]):
            assert np.max(np.abs(np.asarray(ours - theirs))) < TOLERANCE * scale
        forward = jax.jvp(energy, (stack, image), direction)[1]
        reverse = jnp.real(jnp.vdot(jnp.conj(gradient[0]), direction[0])) + jnp.vdot(gradient[1], direction[1])
        assert abs(float(forward - reverse)) < TOLERANCE * scale * 10


def test_changing_the_image_or_the_operators_does_not_recompile():
    import jax
    from quimerajax import ground_states
    register = make_register([qudit(4, "a")])
    initial = ground_states.get_random_state(register, jax.random.key(0))
    epsilon = float(np.finfo(np.dtype(TOLERANCE_DTYPE)).eps)
    traces = []

    @jax.jit
    def dense_energy(stack, image):
        traces.append(1)
        terms = mb.get_stacked_displacement_terms(register, "a", stack, image)
        return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]
    before = ground_states._solve._cache_size()
    for seed in range(4):
        stack, image = trained_operators(4, 5, seed)
        for terms in (mb.get_stacked_displacement_terms(register, "a", stack, image),
                      mb.get_displacement_terms(register, [[((("a", matrix),), 1.0)] for matrix in stack], image)):
            energy = ground_states.find_ground_state_with_lanczos(terms, register, initial, 4, 2e3 * epsilon,
                                                                  400)["energy"]
            reference = np.linalg.eigvalsh(np.asarray(plain_displacement_matrix(stack, image)))[0]
            assert abs(float(energy) - reference) < 1e4 * epsilon * max(1.0, abs(reference))
            assert abs(float(dense_energy(stack, image)) - reference) < 1e4 * epsilon * max(1.0, abs(reference))
    assert ground_states._solve._cache_size() - before == 1
    assert len(traces) == 1


def test_stacked_displacement_terms_refuse_invalid_arguments():
    import jax.numpy as jnp
    from quimerajax.configuration import REAL_DTYPE
    register = make_register([qudit(4, "a"), boson(3, "c")])
    stack, image = trained_operators(4, 3, 0)
    with pytest.raises(TypeError):
        mb.get_stacked_displacement_terms(register, "c", stack, image)
    with pytest.raises(ValueError):
        mb.get_stacked_displacement_terms(register, "a", stack[0], image)
    with pytest.raises(ValueError):
        mb.get_stacked_displacement_terms(register, "a", stack[:, :3, :3], image)
    with pytest.raises(TypeError):
        mb.get_stacked_displacement_terms(register, "a", jnp.real(stack), image)
    with pytest.raises(TypeError):
        mb.get_stacked_displacement_terms(register, "a", stack, jnp.zeros(2, dtype=REAL_DTYPE))
    with pytest.raises(TypeError):
        mb.get_stacked_displacement_terms(register, "a", stack, [0.1, 0.2, 0.3])
