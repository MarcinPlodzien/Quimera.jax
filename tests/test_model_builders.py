"""Tests of quimerajax.model_builders against the models written out with QuTiP operators (Pauli matrices for
qubits, destroy for bosons), and the type checks of the builders."""
import numpy as np
import pytest
import qutip

from quimerajax import hybrid_register, model_builders as mb
from quimerajax.configuration import get_numerical_tolerance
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
