"""Tests of quimerajax.closed_system_dynamics against analytic results, QuTiP and an exact dense propagator:

    vacuum Rabi oscillation        H = g (a^dag s- + a s+), |e, n>:  P_e(t) = cos^2(g sqrt(n + 1) t)
    Kerr revival                   H = (K/2) a^dag a^dag a a, any state returns exactly at t = 2 pi / K
    driven oscillator              H = omega n + F (a + a^dag) from the vacuum: <a>(t) = (F/omega)(e^{-i omega t} - 1),
                                   converging with n_max
    quantum Rabi model             against qutip.sesolve
    density tensors                U rho U^dagger
    diagnostics                    top-level populations after every evolution; n_max = 0 bosons
Every method is run where it applies (Krylov, Runge-Kutta, full matrix)."""
import jax.numpy as jnp
import numpy as np
import pytest
import qutip
import scipy.linalg

from quimerajax import boson_observables, closed_system_dynamics as csd, hybrid_register, model_builders, states
from quimerajax.configuration import COMPLEX_DTYPE, get_numerical_tolerance, get_precision
from quimerajax.registers import boson, make_register, qudit

DOUBLE = get_precision() == "double"
TOLERANCE = 1e-9 if DOUBLE else 1e-4


def evolve(method, state, terms, register, time, step, is_density_tensor):
    if method == "krylov":
        return csd.evolve_with_krylov(state, terms, register, time, step, 20, is_density_tensor)
    if method == "runge_kutta":
        return csd.evolve_with_runge_kutta(state, terms, register, time, step / 20, is_density_tensor)
    return csd.evolve_with_full_matrix(state, terms, register, time, step, is_density_tensor)


METHODS = ["krylov", "runge_kutta", "full_matrix"]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("bosons", [0, 2])
def test_vacuum_rabi_oscillation(method, bosons):
    g, n_max, time = 0.4, 5, 1.3
    register = make_register([qudit(2, "q"), boson(n_max, "c")])
    terms = [((("c", "adag"), ("q", "F-")), g), ((("c", "a"), ("q", "F+")), g)]
    initial = states.prepare_product_state(register, [states.prepare_qudit_basis_state(0, 2),
                                                      states.prepare_fock_state(bosons, n_max)])
    result = evolve(method, initial, terms, register, time, 0.1, False)
    psi = np.asarray(result["state"])
    excited = float(np.sum(np.abs(psi[0]) ** 2))
    tolerance = TOLERANCE if method != "runge_kutta" else max(TOLERANCE, 1e-8)
    assert abs(excited - np.cos(g * np.sqrt(bosons + 1) * time) ** 2) < tolerance
    assert result["state"].dtype == COMPLEX_DTYPE and set(result["top_level_populations"]) == {"c"}
    assert float(result["top_level_populations"]["c"]) < tolerance          # weight never reaches n = 5
    if method == "krylov":
        assert float(result["error_estimate"]) < 1e-6


@pytest.mark.parametrize("method", ["krylov", "full_matrix"])
def test_kerr_revival_is_exact(method):
    kerr, n_max = 0.7, 14
    register = make_register([boson(n_max, "c")])
    terms = [((("c", ("adag", "adag", "a", "a")),), 0.5 * kerr)]
    initial = states.prepare_coherent_state(1.2, n_max, "displacement").reshape(n_max + 1)
    revival = 2 * np.pi / kerr
    half = evolve(method, initial, terms, register, revival / 2, revival / 40, False)["state"]
    full = evolve(method, initial, terms, register, revival, revival / 40, False)["state"]
    assert abs(abs(np.vdot(np.asarray(initial), np.asarray(full))) - 1.0) < TOLERANCE
    assert abs(np.vdot(np.asarray(initial), np.asarray(half))) < 0.9      # the state has moved in between


def driven_oscillator_error(n_max, omega, force, time):
    register = make_register([boson(n_max, "c")])
    terms = [((("c", "n"),), omega), ((("c", "x"),), force * 2**0.5)]      # F (a + a^dag) = sqrt(2) F x
    vacuum = states.prepare_fock_state(0, n_max)
    psi = csd.evolve_with_full_matrix(vacuum, terms, register, time, time, False)["state"]
    expected = force / omega * (np.exp(-1j * omega * time) - 1)
    measured = complex(jnp.vdot(psi, hybrid_register.apply_hamiltonian(psi, [((("c", "a"),), 1.0)], register,
                                                                       False, "banded")))
    return abs(measured - expected)


def test_driven_oscillator_converges_to_the_exact_amplitude_with_n_max():
    errors = [driven_oscillator_error(n_max, 1.0, 0.8, 2.0) for n_max in (3, 6, 12, 24)]
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]) if earlier > 10 * TOLERANCE)
    assert errors[-1] < TOLERANCE


def test_quantum_rabi_model_equals_qutip_sesolve():
    n_max, omega, omega_q, g, time = 12, 1.0, 0.8, 0.3, 3.0
    register = make_register([qudit(2, "q"), boson(n_max, "c")])
    terms = model_builders.get_rabi_terms(register, ["q"], "c", omega, omega_q, g)
    initial = states.prepare_product_state(register, [states.prepare_qudit_basis_state(0, 2),
                                                      states.prepare_coherent_state(0.5, n_max, "displacement")])
    a = qutip.tensor(qutip.qeye(2), qutip.destroy(n_max + 1))
    sz, sx = qutip.tensor(qutip.sigmaz(), qutip.qeye(n_max + 1)), qutip.tensor(qutip.sigmax(), qutip.qeye(n_max + 1))
    hamiltonian = omega * a.dag() * a + 0.5 * omega_q * sz + g * sx * (a + a.dag())
    psi0 = qutip.Qobj(np.asarray(initial).reshape(-1, 1), dims=[[2, n_max + 1], [1, 1]])
    reference = qutip.sesolve(hamiltonian, psi0, [0.0, time],
                              options={"atol": 1e-12, "rtol": 1e-10}).states[-1].full().ravel()
    for method in ("krylov", "full_matrix"):
        psi = np.asarray(evolve(method, initial, terms, register, time, 0.1, False)["state"]).reshape(-1)
        assert np.max(np.abs(psi - reference)) < (1e-8 if DOUBLE else 1e-4)


@pytest.mark.parametrize("method", METHODS)
def test_density_tensor_evolution_equals_u_rho_u_dagger(method):
    register = make_register([qudit(2, "q"), boson(3, "c"), boson(2, "d")])
    terms = (model_builders.get_bose_hubbard_terms(register, ["c", "d"], 0.6, 1.1, 0.2, "open")
             + model_builders.get_rung_terms(register, [("q", "c")], "X_quadrature", 0.3)
             + [((("q", "Fz"),), 0.5)])
    dimension = 2 * 4 * 3
    generator = np.random.default_rng(1)
    matrix = generator.normal(size=(dimension, dimension)) + 1j * generator.normal(size=(dimension, dimension))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    hamiltonian = np.asarray(hybrid_register.get_full_matrix(terms, register))
    unitary = scipy.linalg.expm(-1j * 0.8 * hamiltonian)
    expected = unitary @ rho @ unitary.conj().T
    tensor = jnp.asarray(rho.reshape((2, 4, 3) * 2), dtype=COMPLEX_DTYPE)
    result = evolve(method, tensor, terms, register, 0.8, 0.1, True)
    assert result["state"].shape == (2, 4, 3) * 2
    tolerance = TOLERANCE if method != "runge_kutta" else max(TOLERANCE, 1e-8)
    assert np.max(np.abs(np.asarray(result["state"]).reshape(dimension, dimension) - expected)) < tolerance
    assert set(result["top_level_populations"]) == {"c", "d"}


def test_evolution_operator_on_the_user_register_with_a_frozen_boson():
    register = make_register([qudit(2, "q"), boson(0, "frozen"), boson(3, "c")])
    terms = (model_builders.get_rabi_terms(register, ["q"], "c", 1.0, 0.7, 0.2)
             + model_builders.get_rung_terms(register, [("q", "frozen")], "X_quadrature", 5.0))   # vanishes
    unitary = np.asarray(csd.get_evolution_operator(terms, register, 0.9))
    assert unitary.shape == (8, 8)
    hamiltonian = np.asarray(hybrid_register.get_full_matrix(terms, register))
    assert np.max(np.abs(unitary - scipy.linalg.expm(-1j * 0.9 * hamiltonian))) < TOLERANCE
    initial = states.prepare_product_state(register, [states.prepare_qudit_basis_state(0, 2), jnp.ones(
        1, dtype=COMPLEX_DTYPE), states.prepare_fock_state(1, 3)])
    result = csd.evolve_with_krylov(initial, terms, register, 0.9, 0.3, 8, False)
    assert result["state"].shape == (2, 1, 4)
    assert np.max(np.abs(np.asarray(result["state"]).reshape(-1) - unitary @ np.asarray(initial).reshape(-1))) < \
        TOLERANCE
    assert set(result["top_level_populations"]) == {"frozen", "c"}
    assert abs(float(result["top_level_populations"]["frozen"]) - 1.0) < TOLERANCE    # the vacuum is the top level


def test_only_vanishing_terms_give_the_identity_evolution():
    register = make_register([qudit(2, "q"), boson(0, "b")])
    terms = [((("b", "n"),), 3.0)]
    initial = states.prepare_product_state(register, [states.prepare_qudit_basis_state(1, 2),
                                                      jnp.ones(1, dtype=COMPLEX_DTYPE)])
    result = csd.evolve_with_krylov(initial, terms, register, 1.0, 0.5, 4, False)
    assert np.max(np.abs(np.asarray(result["state"]) - np.asarray(initial))) < TOLERANCE


def test_truncation_diagnostic_sees_weight_pushed_against_the_wall():
    """A strong drive on a small n_max pushes weight to the top level, and the diagnostic reports it."""
    register = make_register([boson(3, "c")])
    terms = [((("c", "x"),), 2.0)]
    result = csd.evolve_with_full_matrix(states.prepare_fock_state(0, 3), terms, register, 1.5, 1.5, False)
    assert float(result["top_level_populations"]["c"]) > 0.05
    distribution = boson_observables.get_occupation_distribution(result["state"], register, "c", False)
    assert abs(float(distribution[-1]) - float(result["top_level_populations"]["c"])) < TOLERANCE
    assert abs(float(jnp.sum(distribution)) - 1.0) < TOLERANCE
