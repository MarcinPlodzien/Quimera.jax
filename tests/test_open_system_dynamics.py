"""Boson dissipators on the physical register, including the truncated top and frozen vacuum."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from quimerajax import boson_observables as obs, configuration, open_system_dynamics as dynamics, states
from quimerajax.configuration import COMPLEX_DTYPE
from quimerajax.registers import boson, make_register, qudit

TOL = 8 * configuration.get_numerical_tolerance()


@pytest.mark.parametrize("method", ["full_matrix", "runge_kutta"])
def test_mixed_register_loss_pump_and_dephasing(method):
    reg = make_register([qudit(2, "q"), boson(0, "frozen"), boson(3, "b")])
    ket = jnp.kron(jnp.array([0, 1], dtype=COMPLEX_DTYPE), states.prepare_fock_state(2, 3))
    rho = jnp.outer(ket, ket.conj()).reshape((2, 1, 4)*2)
    jumps = [("q", "F+", .6), ("b", "a", .4), ("frozen", "adag", 3.)]
    out = dynamics.evolve_density_tensor(rho, [], jumps, reg, 1., .01, method)["state"]
    assert out.dtype == COMPLEX_DTYPE
    np.testing.assert_allclose(obs.get_mean_occupation(out, reg, "b", True), 2*np.exp(-.4), atol=TOL)
    np.testing.assert_allclose(out.reshape(8, 8).diagonal()[4:].sum(), np.exp(-.6), atol=TOL)
    reg = make_register([boson(3, "b")])
    psi = (states.prepare_fock_state(0, 3) + states.prepare_fock_state(2, 3)) / np.sqrt(2)
    out = dynamics.evolve_density_tensor(jnp.outer(psi, psi.conj()), [], [("b", "n", .4)], reg, 1., .01, method)
    np.testing.assert_allclose(out["state"][0, 2], .5*np.exp(-.8), atol=TOL)
    thermal = states.prepare_thermal_state(.5, 3)
    bath = dynamics.get_boson_bath_jumps(reg, "b", .4, .5, 0.)
    np.testing.assert_allclose([r for _, _, r in bath], [.6,.2,0.], atol=TOL)
    np.testing.assert_allclose(dynamics.evolve_density_tensor(thermal, [], bath, reg, 1., .01, method)["state"],
                               thermal, atol=TOL)


def test_pump_and_rate_checks():
    reg = make_register([boson(1, "b")])
    rho = jnp.diag(jnp.array([1., 0.], dtype=COMPLEX_DTYPE))
    derivative = dynamics.get_lindblad_time_derivative(rho, [], [("b", "adag", .3)], reg)
    np.testing.assert_allclose(derivative, np.diag([-.3, .3]), atol=TOL)
    for value in [-1., np.inf, np.nan]:
        with pytest.raises(ValueError):
            dynamics.get_boson_bath_jumps(reg, "b", value, 0., 0.)
    with pytest.raises(ValueError, match="Hermitian"):
        dynamics.get_lindblad_time_derivative(rho, [((("b", "a"),), 1.)], [], reg)


def test_seeded_loss_counts_match_trajectories():
    reg = make_register([boson(1, "b"), boson(0, "f")])
    batch = jnp.tile(states.prepare_fock_state(1, 1)[None, :, None], (512, 1, 1))
    jumps = [("f", "adag", 2.), ("b", "a", .7), ("b", "n", 0.)]
    args = (batch, [], jumps, reg, 1., .01, jax.random.key(42))
    out = dynamics.evolve_trajectories(*args)
    counts = np.asarray(out["jump_counts"])
    assert counts.shape == (512, 3)
    np.testing.assert_array_equal(counts, dynamics.evolve_trajectories(*args)["jump_counts"])
    np.testing.assert_array_equal(counts[:, [0, 2]], np.zeros((512, 2)))
    np.testing.assert_allclose(counts[:, 1], np.abs(out["states"][:, 0, 0])**2, atol=TOL)
    assert abs(counts[:, 1].mean() - (1 - np.exp(-.7))) < .08


def test_sparse_complex_channel_and_hamiltonian_against_dense_reference(monkeypatch):
    import scipy.sparse as sparse
    from scipy.linalg import expm
    reg = make_register([boson(2, "b")])
    ket = jnp.array([1., 1j, .5], dtype=COMPLEX_DTYPE) / 1.5
    rho = jnp.outer(ket, ket.conj())
    h = np.asarray([[0, 1j, 0], [-1j, .3, 0], [0, 0, -.2]], dtype=COMPLEX_DTYPE)
    op = np.asarray([[.2, 1j, 0], [0, .1j, -.4], [0, 0, .3]], dtype=COMPLEX_DTYPE)
    metric = op.conj().T @ op
    identity = np.eye(3)
    generator = (-1j*(np.kron(h, identity) - np.kron(identity, h.T))
                 + .2*(np.kron(op, op.conj()) - (np.kron(metric, identity) + np.kron(identity, metric.T))/2))
    expected = (expm(.2*generator) @ np.asarray(rho).ravel()).reshape(3, 3)
    terms, jumps = [((("b", sparse.csr_matrix(h)),), 1.)], [("b", sparse.csr_matrix(op), .2)]
    def forbid(*args, **kwargs):
        raise AssertionError("sparse dissipation allocated a dense local operator")
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbid)
    out = dynamics.evolve_density_tensor(rho, terms, jumps, reg, .2, .01, "runge_kutta")
    np.testing.assert_allclose(out["state"], expected, atol=TOL)


def test_compiled_rate_sweep_reuses_time_loop_and_has_correct_gradient():
    reg = make_register([boson(2, "b")])
    psi = states.prepare_fock_state(1, 2)
    rho = jnp.outer(psi, psi.conj())
    def survival(initial, rate):
        result = dynamics.evolve_density_tensor(initial, [], [("b", "a", rate)], reg, 1., .01, "runge_kutta")
        return result["state"][1, 1].real
    compiled = jax.jit(survival)
    for rate in (.2, .4):
        np.testing.assert_allclose(compiled(rho, rate), np.exp(-rate), atol=TOL)
    assert compiled._cache_size() == 1
    np.testing.assert_allclose(jax.jit(jax.grad(survival, argnums=1))(rho, .4), -np.exp(-.4), atol=TOL)
