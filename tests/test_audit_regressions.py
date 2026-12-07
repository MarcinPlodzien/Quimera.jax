"""Public numerical and composition regressions from the double-precision implementation audit."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm
from scipy.special import gammaln

from quimerajax import boson_observables as obs, closed_system_dynamics as closed, configuration
from quimerajax import hybrid_register as h, model_builders as models, states
from quimerajax.configuration import COMPLEX_DTYPE, REAL_DTYPE
from quimerajax.registers import Site, boson, make_register, qudit

TOL = 8 * configuration.get_numerical_tolerance()


def test_krylov_return_path_bound_and_derivatives():
    reg = make_register([qudit(3, "q")])
    chain = jnp.asarray([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=COMPLEX_DTYPE)
    ket = states.prepare_qudit_basis_state(0, 3)

    def run(g, dt, dimension):
        return closed.evolve_with_krylov(ket, [((("q", chain),), g)], reg, dt, dt, dimension, False)

    out = run(1., np.pi, 2)
    error = np.linalg.norm(np.asarray(out["state"]) - expm(-1j * np.pi * np.asarray(chain))[:, 0])
    assert error > 1.6 and float(out["error_estimate"]) >= error
    for m in (2, 3):
        def loss(g):
            return run(g, 1., m)["state"][2].real
        derivative = jax.jit(jax.grad(loss))(0.3)
        expected = 0 if m == 2 else -np.sin(np.sqrt(2) * 0.3) / np.sqrt(2)
        np.testing.assert_allclose(derivative, expected, atol=TOL)
    np.testing.assert_allclose(jax.grad(lambda g: run(g, 1., 1)["error_estimate"])(0.3), 1., atol=TOL)


def test_coherent_peak_and_vacuum_tangent():
    for alpha, n in [(16., 256), (40., 1600)]:
        amplitudes = states.prepare_coherent_state(alpha, n + 64, "truncated_series")
        expected = np.exp(-alpha**2 / 2 + n*np.log(alpha) - gammaln(n + 1)/2)
        assert np.isfinite(amplitudes).all()
        np.testing.assert_allclose(amplitudes[n], expected, atol=TOL)
    jacobian = jax.jacrev(lambda x: states.prepare_coherent_state(x, 2, "truncated_series").real)(0.)
    np.testing.assert_allclose(jacobian, [0., 1., 0.], atol=TOL)


def test_large_phase_and_degenerate_derivative():
    reg = make_register([boson(1, "b")])
    terms = [((("b", "n"),), 1.e6)]
    target = np.diag([1., np.exp(-1j * 1.e6)])
    np.testing.assert_allclose(closed.get_evolution_operator(terms, reg, 1.), target, atol=TOL)
    initial = jnp.ones(2, dtype=COMPLEX_DTYPE) / np.sqrt(2)
    out = closed.evolve_with_krylov(initial, terms, reg, 1., 1., 2, False)
    np.testing.assert_allclose(out["state"], target @ initial, atol=TOL)
    def element(g):
        return closed.get_evolution_operator([((("b", "x"),), g)], reg, 1.)[0, 1].imag
    np.testing.assert_allclose(jax.grad(element)(0.), -1 / np.sqrt(2), atol=TOL)
    shifted = [((("b", "identity"),), 1.e4), ((("b", "x"),), np.sqrt(2))]
    vacuum = states.prepare_fock_state(0, 1)
    result = closed.evolve_with_krylov(vacuum, shifted, reg, 1., 1., 2, False)
    np.testing.assert_allclose(abs(result["state"][1])**2, np.sin(1.)**2, atol=TOL)


def test_public_actions_propagation_and_prepared_couplings_under_jit():
    reg = make_register([qudit(2, "q"), boson(2, "b")])
    terms = [((("q", "Fx"), ("b", "x")), 0.7)]
    ket = jnp.ones((2, 3), dtype=COMPLEX_DTYPE) / np.sqrt(6)
    matrix = np.asarray(h.get_full_matrix(terms, reg))
    for method in h.ACTION_METHODS:
        out = jax.jit(lambda v: h.apply_hamiltonian(v, terms, reg, False, method))(ket)
        np.testing.assert_allclose(out.ravel(), matrix @ ket.ravel(), atol=TOL)
    prepared = h.prepare_banded_action([terms[0][0]], reg, False)
    out = jax.jit(prepared)(ket, jnp.asarray([1.4], dtype=REAL_DTYPE))
    np.testing.assert_allclose(out.ravel(), 2 * matrix @ ket.ravel(), atol=TOL)
    exact = expm(-1j * matrix) @ ket.ravel()
    out = jax.jit(lambda v: closed.evolve_with_krylov(v, terms, reg, 1., 1., 6, False)["state"])(ket)
    np.testing.assert_allclose(out.ravel(), exact, atol=TOL)


def test_rk4_density_stability_and_empty_sums():
    reg = make_register([qudit(2, "q")])
    terms = [((("q", "Fz"),), 2.)]
    ket = jnp.ones(2, dtype=COMPLEX_DTYPE) / np.sqrt(2)
    rho = jnp.outer(ket, ket.conj())
    for density, expected in [(False, np.sqrt(8)), (True, np.sqrt(2))]:
        np.testing.assert_allclose(closed.get_runge_kutta_stability_limit(terms, reg, density), expected, atol=TOL)
    with pytest.raises(ValueError, match="stability"):
        closed.evolve_with_runge_kutta(rho, terms, reg, 2., 2., True)
    np.testing.assert_array_equal(h.get_sparse_matrix([], reg).toarray(), np.zeros((2, 2)))
    np.testing.assert_array_equal(h.get_full_matrix([], reg), np.zeros((2, 2)))
    for density, initial in [(False, ket), (True, rho)]:
        for method in h.ACTION_METHODS:
            np.testing.assert_array_equal(h.apply_hamiltonian(initial, [], reg, density, method), np.zeros_like(initial))
        for evolve in (closed.evolve_with_runge_kutta, closed.evolve_with_full_matrix, closed.evolve_with_krylov):
            arguments = (2, density) if evolve == closed.evolve_with_krylov else (density,)
            np.testing.assert_allclose(evolve(initial, [], reg, 1., 1., *arguments)["state"], initial, atol=TOL)


def test_cutoff_history_and_independent_reruns():
    reg = make_register([boson(1, "b")])
    terms = [((("b", "x"),), np.sqrt(2))]
    unitary = closed.get_evolution_operator(terms, reg, np.pi / 2)
    out = obs.sample_cutoff_populations(lambda v: unitary @ v, states.prepare_fock_state(0, 1), reg, 2, 1, False)
    np.testing.assert_allclose(out["history"]["b"], [0, 1, 0], atol=TOL)
    np.testing.assert_allclose(out["max_populations"]["b"], 1., atol=TOL)
    def vacuum_probability(r):
        return abs(closed.get_evolution_operator(terms, r, np.pi)[0, 0])**2
    delta = obs.compare_cutoffs(vacuum_probability, reg, "b", 48)
    np.testing.assert_allclose(delta["refined"], np.exp(-np.pi**2), atol=TOL)
    assert delta["absolute_difference"] > .99


def test_site_aliases_structural_validation():
    reg = make_register([qudit(np.array(2), "q"), boson(np.array(1), "b")])
    assert hash(reg) == hash((qudit(2, "q"), boson(1, "b")))
    with pytest.raises(ValueError):
        Site("junk", 2, 9, "bad")
    with pytest.raises(ValueError):
        models.get_rabi_terms(reg, [0, "q"], "b", 0., 1., 0.)
    with pytest.raises(ValueError):
        models.get_rung_terms(reg, [("q", 0)], "XX", 1.)
    with pytest.raises(ValueError):
        models.get_bose_hubbard_terms(reg, ["b"], 0., 0., 0., "closed")


def test_irregular_sparse_factor_and_krylov_gradient_without_densification(monkeypatch):
    import scipy.sparse as sparse
    rng = np.random.default_rng(413)
    size = 14
    rows = np.arange(size)
    cols = rng.permutation(size)
    matrix = sparse.csr_matrix((rng.normal(size=size) + 1j*rng.normal(size=size), (rows, cols)),
                               shape=(size, size), dtype=COMPLEX_DTYPE)
    matrix = (matrix + matrix.conj().T).tocsr()
    reg = make_register([qudit(size, "q")])
    ket = states.prepare_qudit_basis_state(0, size)
    terms = [((("q", matrix),), .4)]
    reference = matrix.toarray()
    np.testing.assert_allclose(h.get_full_matrix(terms, reg), .4 * reference, atol=TOL)
    assert h.get_sparse_matrix(terms, reg).nnz == matrix.nnz
    def forbid(*args, **kwargs):
        raise AssertionError("matrix-free sparse input requested a dense matrix")
    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbid)
    np.testing.assert_allclose(h.apply_hamiltonian(ket, terms, reg, False, "banded"), .4*reference[:, 0], atol=TOL)
    def loss(g):
        return closed.evolve_with_krylov(ket, [((("q", matrix),), g)], reg, .1, .1, size, False)["state"][0].real
    exact = (-.1j * reference @ expm(-.04j * reference))[0, 0].real
    np.testing.assert_allclose(jax.grad(loss)(.4), exact, atol=TOL)


def test_large_dense_product_contracts_one_site_at_a_time(monkeypatch):
    reg = make_register([qudit(6, "a"), qudit(7, "b")])
    rng = np.random.default_rng(59)
    a, b = [np.asarray(rng.normal(size=(d, d)) + 1j*rng.normal(size=(d, d)), dtype=COMPLEX_DTYPE) for d in (6, 7)]
    ket = jnp.asarray(rng.normal(size=(6, 7)), dtype=COMPLEX_DTYPE)
    reference = a @ np.asarray(ket) @ b.T
    def forbid(*args, **kwargs):
        raise AssertionError("matrix-free action allocated a large product operator")
    monkeypatch.setattr(jnp, "kron", forbid)
    terms = [((("a", a), ("b", b)), 1.)]
    for method in h.ACTION_METHODS:
        np.testing.assert_allclose(h.apply_hamiltonian(ket, terms, reg, False, method), reference, atol=TOL)
