"""Tests of quimerajax.hybrid_register. The Hamiltonian of random hybrid registers, written with labels, label
products and matrix factors on random sites, is computed four ways and compared with an independent reference:

    reference   numpy Kronecker products of operators built here from their definitions (a from sqrt(n), spin
                operators from qutip.jmat)
    general     apply_hamiltonian(..., "general"), the general matrix-free action on the mixed register
    banded      apply_hamiltonian(..., "banded"), shifts for bosonic label factors
    sparse      get_sparse_matrix, and dense get_full_matrix

QuTiP checks a Jaynes-Cummings register written with its own operators. Also: density tensors, registers with
n_max-0 bosons against explicit spin matrices on the qudits alone, constants, type errors for factors on the wrong site type,
dtypes, gradients through the action, and one compilation per Hamiltonian structure."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip
from quimerajax.configuration import DTYPES_OF_PRECISION

from quimerajax import boson_operators, hybrid_register, registers
from quimerajax.configuration import COMPLEX_DTYPE, get_numerical_tolerance, get_precision
from quimerajax.registers import boson, make_register, qudit

BOSON_LABEL_FACTORS = ["a", "adag", "n", "x", "p", "parity", ("adag", "a"), ("a", "a"), ("adag", "adag", "a", "a"),
                       ("x", "x", "x")]
QUDIT_LABEL_FACTORS = ["Fx", "Fy", "Fz", "F+", "F-", ("F+", "F-"), "identity"]
REFERENCE_DTYPE = DTYPES_OF_PRECISION["double"][0]   # references are built in double precision in every run
REGISTERS = [
    [qudit(2, "q0"), boson(5, "c"), qudit(3, "q1")],
    [boson(3, "b0"), qudit(2, "q"), boson(4, "b1")],
    [qudit(2, "q0"), boson(0, "frozen"), qudit(3, "q1"), boson(6, "c")],
    [boson(2, "only"), boson(7, "two")],
]


# ------------------------------------------------------------------------------- independent reference operators
def reference_boson(label, n_max):
    annihilation = np.diag(np.sqrt(np.arange(1, n_max + 1)), 1).astype(REFERENCE_DTYPE)
    return {"a": annihilation, "adag": annihilation.conj().T,
            "n": np.diag(np.arange(n_max + 1)).astype(REFERENCE_DTYPE),
            "x": (annihilation + annihilation.conj().T) / np.sqrt(2),
            "p": -1j * (annihilation - annihilation.conj().T) / np.sqrt(2),
            "parity": np.diag((-1.0) ** np.arange(n_max + 1)).astype(REFERENCE_DTYPE),
            "identity": np.eye(n_max + 1, dtype=REFERENCE_DTYPE)}[label]


def reference_qudit(label, dimension):
    if label == "identity":
        return np.eye(dimension, dtype=REFERENCE_DTYPE)
    spin = (dimension - 1) / 2
    return qutip.jmat(spin, {"Fx": "x", "Fy": "y", "Fz": "z", "F+": "+", "F-": "-"}[label]).full()


def reference_factor(site, factor):
    if not isinstance(factor, (str, tuple)):
        return np.asarray(factor)
    labels = (factor,) if isinstance(factor, str) else factor
    product = np.eye(site.local_dimension, dtype=REFERENCE_DTYPE)
    for label in labels:
        product = product @ (reference_boson(label, site.n_max) if site.site_type == "boson"
                             else reference_qudit(label, site.local_dimension))
    return product


def reference_matrix(terms, register):
    total = int(np.prod([site.local_dimension for site in register]))
    result = np.zeros((total, total), dtype=REFERENCE_DTYPE)
    for factors, coefficient in terms:
        by_index = {}
        for site, factor in factors:
            index = registers.get_site_index(register, site) if isinstance(site, str) else site
            by_index[index] = reference_factor(register[index], factor)
        product = np.ones((1, 1), dtype=REFERENCE_DTYPE)
        for index, site in enumerate(register):
            product = np.kron(product, by_index.get(index, np.eye(site.local_dimension)))
        result += complex(coefficient) * product
    return result


def random_terms(register, seed):
    """Fields, two-site and three-site products with labels and matrices, on sites given by index or by name."""
    generator = np.random.default_rng(seed)

    def random_factor(site):
        choice = generator.integers(0, 4)
        if choice == 0:                                     # a dense complex matrix
            matrix = generator.normal(size=(site.local_dimension,) * 2) + 1j * generator.normal(
                size=(site.local_dimension,) * 2)
            return jnp.asarray(matrix, dtype=COMPLEX_DTYPE)
        labels = BOSON_LABEL_FACTORS if site.site_type == "boson" else QUDIT_LABEL_FACTORS
        return labels[generator.integers(0, len(labels))]

    terms = []
    for _ in range(12):
        size = int(generator.integers(1, min(3, len(register)) + 1))
        chosen = sorted(generator.choice(len(register), size=size, replace=False))
        factors = tuple((register[i].name if generator.integers(0, 2) else int(i), random_factor(register[i]))
                        for i in generator.permutation(chosen))
        coefficient = complex(generator.normal(), generator.normal()) if generator.integers(0, 2) else \
            float(generator.normal())
        terms.append((factors, coefficient))
    return terms


def random_tensor(shape, seed):
    generator = np.random.default_rng(seed)
    return jnp.asarray(generator.normal(size=shape) + 1j * generator.normal(size=shape), dtype=COMPLEX_DTYPE)


def assert_close(result, expected):
    assert result.dtype == COMPLEX_DTYPE
    scale = max(1.0, float(np.max(np.abs(expected))))
    difference = np.max(np.abs(np.asarray(result).reshape(np.shape(expected)) - expected))
    assert difference <= scale * get_numerical_tolerance()


# ------------------------------------------------------------------------------- the four computations agree
@pytest.mark.parametrize("sites", REGISTERS, ids=lambda sites: "-".join(site.name for site in sites))
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_representation_equals_the_independent_reference(sites, seed):
    register = make_register(sites)
    terms = random_terms(register, seed)
    expected_matrix = reference_matrix(terms, register)
    assert_close(hybrid_register.get_full_matrix(terms, register), expected_matrix)
    sparse = hybrid_register.get_sparse_matrix(terms, register)
    assert sparse.dtype == np.dtype(COMPLEX_DTYPE)
    assert np.max(np.abs(sparse.toarray() - expected_matrix)) <= max(1.0, np.max(np.abs(expected_matrix))) * \
        get_numerical_tolerance()
    psi = random_tensor(registers.get_local_dimensions(register), seed + 10)
    expected = expected_matrix @ np.asarray(psi).reshape(-1)
    for method in hybrid_register.ACTION_METHODS:
        result = hybrid_register.apply_hamiltonian(psi, terms, register, False, method)
        assert result.shape == psi.shape
        assert_close(result, expected)


@pytest.mark.parametrize("method", ["general", "banded"])
def test_action_on_the_ket_axes_of_a_density_tensor(method):
    register = make_register(REGISTERS[0])
    terms = random_terms(register, 7)
    dimensions = registers.get_local_dimensions(register)
    total = int(np.prod(dimensions))
    rho = random_tensor(dimensions * 2, 8)
    expected = reference_matrix(terms, register) @ np.asarray(rho).reshape(total, total)
    result = hybrid_register.apply_hamiltonian(rho, terms, register, True, method)
    assert result.shape == rho.shape
    assert_close(result.reshape(total, total), expected)


def test_jaynes_cummings_register_equals_qutip():
    """Two qubits on a cavity: omega a^dag a + sum_j (omega_q/2) sigma_z^j + g (a^dag sigma_-^j + a sigma_+^j),
    written once with quimerajax labels and once with QuTiP operators (sigma_z = 2 F_z, sigma_+- = F_+-)."""
    n_max, omega, omega_q, g = 8, 1.0, 0.9, 0.15
    register = make_register([qudit(2, "q0"), boson(n_max, "cavity"), qudit(2, "q1")])
    terms = [((("cavity", "n"),), omega)]
    for qubit in ("q0", "q1"):
        terms += [(((qubit, "Fz"),), omega_q),
                  ((("cavity", "adag"), (qubit, "F-")), g), ((("cavity", "a"), (qubit, "F+")), g)]
    a = qutip.tensor(qutip.qeye(2), qutip.destroy(n_max + 1), qutip.qeye(2))
    sigma = {name: [qutip.tensor(op, qutip.qeye(n_max + 1), qutip.qeye(2)),
                    qutip.tensor(qutip.qeye(2), qutip.qeye(n_max + 1), op)]
             for name, op in (("z", qutip.sigmaz()), ("+", qutip.sigmap()), ("-", qutip.sigmam()))}
    hamiltonian = omega * a.dag() * a + sum(0.5 * omega_q * sigma["z"][j] + g * (a.dag() * sigma["-"][j]
                                            + a * sigma["+"][j]) for j in range(2))
    assert_close(hybrid_register.get_full_matrix(terms, register), hamiltonian.full())
    psi = random_tensor((2, n_max + 1, 2), 4)
    for method in hybrid_register.ACTION_METHODS:
        assert_close(hybrid_register.apply_hamiltonian(psi, terms, register, False, method),
                     hamiltonian.full() @ np.asarray(psi).reshape(-1))


# ------------------------------------------------------------------------------- cutoff 0: the qudits alone
def test_n_max_zero_bosons_give_the_qudit_only_hamiltonian():
    """With every boson at cutoff 0, terms containing a, adag, n, x, p vanish and identity / parity factors are 1:
    the result must equal the explicit qudit-only Hamiltonian applied to the ket."""
    register = make_register([qudit(2, "q0"), boson(0, "bus"), qudit(3, "q1"), boson(0, "other")])
    generator = np.random.default_rng(5)
    exchange = generator.normal(size=(6, 6)) + 1j * generator.normal(size=(6, 6))
    exchange = jnp.asarray(exchange + exchange.conj().T, dtype=COMPLEX_DTYPE)
    terms = [((("q0", "Fz"),), 0.7), ((("q1", "Fx"),), -0.4), ((("q0", exchange[:2, :2]), ("q1", "Fz")), 0.3),
             ((("bus", "n"),), 5.0), ((("bus", "adag"), ("q0", "F-")), 1.0), ((("bus", "a"), ("q1", "F+")), 1.0),
             ((("bus", "x"), ("other", "p")), 2.0), ((("bus", "parity"), ("q1", "Fz")), 0.25),
             ((("other", "identity"), ("q0", "Fx")), 0.5)]
    qudit_terms = [((0,), reference_qudit("Fz", 2), 0.7), ((1,), reference_qudit("Fx", 3), -0.4),
                   ((0, 1), np.kron(np.asarray(exchange[:2, :2]), reference_qudit("Fz", 3)), 0.3),
                   ((1,), reference_qudit("Fz", 3), 0.25), ((0,), reference_qudit("Fx", 2), 0.5)]
    qudit_terms = [(sites, jnp.asarray(op, dtype=COMPLEX_DTYPE), c) for sites, op, c in qudit_terms]
    psi = random_tensor((2, 1, 3, 1), 6)
    matrix = sum(c * (np.kron(op, np.eye(3)) if sites == (0,) else
                      np.kron(np.eye(2), op) if sites == (1,) else op) for sites, op, c in qudit_terms)
    expected = (matrix @ np.asarray(psi).reshape(-1)).reshape(2, 3)
    for method in hybrid_register.ACTION_METHODS:
        result = hybrid_register.apply_hamiltonian(psi, terms, register, False, method)
        assert result.shape == (2, 1, 3, 1)
        assert_close(result.reshape(2, 3), np.asarray(expected))
    assert len(hybrid_register.get_engine_terms(terms, register)) == 5      # four boson terms dropped


def test_constant_terms_are_kept_as_identities():
    register = make_register([boson(0, "b"), qudit(2, "q")])
    terms = [((("b", "identity"),), 2.5), ((("b", "parity"),), 0.5), ((("b", "n"),), 9.0)]
    psi = random_tensor((1, 2), 9)
    for method in hybrid_register.ACTION_METHODS:
        assert_close(hybrid_register.apply_hamiltonian(psi, terms, register, False, method), 3.0 * np.asarray(psi))
    assert np.allclose(hybrid_register.get_sparse_matrix(terms, register).toarray(), 3.0 * np.eye(2))


def test_only_vanishing_terms_give_zero():
    register = make_register([boson(0, "b"), qudit(2, "q")])
    terms = [((("b", "a"), ("q", "Fx")), 1.0)]
    psi = random_tensor((1, 2), 10)
    for method in hybrid_register.ACTION_METHODS:
        result = hybrid_register.apply_hamiltonian(psi, terms, register, False, method)
        assert result.dtype == COMPLEX_DTYPE and np.array_equal(np.asarray(result), np.zeros((1, 2)))
    assert np.array_equal(np.asarray(hybrid_register.get_full_matrix(terms, register)), np.zeros((2, 2)))


# ------------------------------------------------------------------------------- types and refusals
REGISTER = make_register([qudit(2, "q"), boson(3, "c")])


@pytest.mark.parametrize("terms, error, message", [
    ([((("q", "a"),), 1.0)], TypeError, "boson operator .* on the qudit site"),
    ([((("q", ("Fx", "n")),), 1.0)], TypeError, "boson operator"),
    ([((("c", "Fz"),), 1.0)], TypeError, "qudit operator .* on the boson site"),
    ([((("c", "b"),), 1.0)], ValueError, "boson label"),
    ([((("q", "Sz"),), 1.0)], ValueError, "qudit label"),
    ([((("c", np.eye(4)),), 1.0)], TypeError, "complex array"),
    ([((("c", jnp.eye(3, dtype=COMPLEX_DTYPE)),), 1.0)], ValueError, "shape \\(4, 4\\)"),
    ([((("c", "n"), ("c", "a")), 1.0)], ValueError, "at most one factor per site"),
    ([((("x", "n"),), 1.0)], ValueError, "no site called"),
    ([(((5, "n"),), 1.0)], ValueError, "outside the register"),
    ([((("c", "n"),), True)], TypeError, "boolean"),
    ([((("c", "n"),), "1")], TypeError, "number or a 0-d array"),
    ([((), 1.0)], ValueError, "non-empty"),
    (None, ValueError, "must be a list"),
    ([("c", "n", 1.0)], ValueError, "\\(factors, coefficient\\)"),
])
def test_invalid_terms_are_refused(terms, error, message):
    psi = random_tensor((2, 4), 11)
    for method in hybrid_register.ACTION_METHODS:
        with pytest.raises(error, match=message):
            hybrid_register.apply_hamiltonian(psi, terms, REGISTER, False, method)


def test_coefficient_of_the_other_precision_is_refused():
    other = DTYPES_OF_PRECISION["single" if get_precision() == "double" else "double"][0]
    with pytest.raises(TypeError, match="no silent change of precision"):
        hybrid_register.get_engine_terms([((("c", "n"),), np.asarray(1.0, dtype=other))], REGISTER)


def test_invalid_states_and_methods_are_refused():
    terms = [((("c", "n"),), 1.0)]
    with pytest.raises(ValueError, match="method"):
        hybrid_register.apply_hamiltonian(random_tensor((2, 4), 1), terms, REGISTER, False, "dense")
    with pytest.raises(TypeError, match="complex"):
        hybrid_register.apply_hamiltonian(jnp.ones((2, 4)), terms, REGISTER, False, "banded")
    with pytest.raises(ValueError, match="shape"):
        hybrid_register.apply_hamiltonian(random_tensor((4, 2), 2), terms, REGISTER, False, "general")


# ------------------------------------------------------------------------------- jit, gradients, compilation
def test_gradient_with_respect_to_a_coupling_through_the_banded_action():
    """d/dg <psi| H(g) |psi> = <psi| V |psi> for H = omega n + g V."""
    register = make_register([qudit(2, "q"), boson(6, "c")])
    psi = random_tensor((2, 7), 12)
    psi = psi / jnp.linalg.norm(psi)
    coupling = [(("c", "adag"), ("q", "F-")), (("c", "a"), ("q", "F+"))]

    def energy(g):
        terms = [((("c", "n"),), 1.0)] + [(factors, g) for factors in coupling]
        return jnp.real(jnp.vdot(psi, hybrid_register.apply_hamiltonian(psi, terms, register, False, "banded")))
    expected = sum(jnp.real(jnp.vdot(psi, hybrid_register.apply_hamiltonian(psi, [(factors, 1.0)], register, False,
                                                                            "general"))) for factors in coupling)
    assert abs(float(jax.grad(energy)(0.3)) - float(expected)) < get_numerical_tolerance()


def test_banded_action_compiles_once_per_structure():
    register = make_register([qudit(2, "q"), boson(9, "c")])
    psi = random_tensor((2, 10), 13)
    compiled = hybrid_register._apply_banded_compiled

    def run(g, kerr):
        terms = [((("c", "n"),), 1.0), ((("c", "adag"), ("q", "F-")), g), ((("c", "a"), ("q", "F+")), g),
                 ((("c", ("adag", "adag", "a", "a")),), kerr)]
        return hybrid_register.apply_hamiltonian(psi, terms, register, False, "banded")
    run(0.1, 0.01)
    before = compiled._cache_size()
    for g, kerr in ((0.2, 0.02), (0.5, -0.1), (1, 3)):
        run(g, kerr)
    assert compiled._cache_size() == before                      # new values, same structure: no recompilation
    hybrid_register.apply_hamiltonian(psi, [((("c", "x"),), 1.0)], register, False, "banded")
    assert compiled._cache_size() == before + 1                  # a new structure compiles once
