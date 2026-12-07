"""Tests of quimerajax.boson_operators against QuTiP (same cutoff: QuTiP's N = n_max + 1) and against the defining
relations written out with numpy: the ladder, number, quadrature and parity operators, products of labels in the
written order, the Kerr operator, displacement and squeezing, two-mode generators, the truncated commutator, the
diagonal description used by the banded action, cutoff 0, and the dtype."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from quimerajax import boson_operators as bo
from quimerajax.configuration import DTYPES_OF_PRECISION
from quimerajax.configuration import COMPLEX_DTYPE, REAL_DTYPE, get_numerical_tolerance, get_precision

CUTOFFS = [0, 1, 4, 15]


def qutip_matrix(make, size):
    """The QuTiP matrix, or for a single level (cutoff 0, which QuTiP's constructors do not build) the 1 x 1 matrix
    of the infinite-mode operator restricted to the vacuum: 0 for a, a^dagger, n, x, p; 1 for the identity."""
    if size == 1:
        return None
    return make(size).full()


def close(result, expected):
    """Same dtype as the configuration, and equal to the tolerance of the configuration (1e-9 in double, 1e-4 in
    single precision) relative to the size of the entries."""
    assert result.dtype == COMPLEX_DTYPE
    scale = max(1.0, float(np.max(np.abs(np.asarray(expected)))))
    assert np.max(np.abs(np.asarray(result) - np.asarray(expected))) <= scale * get_numerical_tolerance()


@pytest.mark.parametrize("n_max", CUTOFFS)
def test_single_mode_operators_equal_qutip(n_max):
    size = n_max + 1
    pairs = [(bo.get_annihilation_operator(n_max), qutip.destroy, 0.0),
             (bo.get_creation_operator(n_max), qutip.create, 0.0),
             (bo.get_number_operator(n_max), qutip.num, 0.0),
             (bo.get_position_operator(n_max), qutip.position, 0.0),
             (bo.get_momentum_operator(n_max), qutip.momentum, 0.0),
             (bo.get_identity(n_max), qutip.qeye, 1.0),
             (bo.get_parity_operator(n_max), lambda n: qutip.Qobj(np.diag((-1.0) ** np.arange(n))), 1.0)]
    for ours, make, vacuum_value in pairs:
        expected = qutip_matrix(make, size)
        close(ours, [[vacuum_value]] if expected is None else expected)


@pytest.mark.parametrize("n_max", [1, 5, 12])
def test_defining_relations(n_max):
    a = np.asarray(bo.get_annihilation_operator(n_max))
    for n in range(1, n_max + 1):                                   # a |n> = sqrt(n) |n - 1>
        assert np.allclose(a[:, n], np.sqrt(n) * np.eye(n_max + 1)[:, n - 1])
    assert np.allclose(a[:, 0], 0.0)
    commutator = a @ a.conj().T - a.conj().T @ a                     # 1 - (n_max + 1) |n_max><n_max|
    expected = np.eye(n_max + 1)
    expected[n_max, n_max] -= n_max + 1
    assert np.allclose(commutator, expected)


def test_products_of_labels_are_multiplied_in_the_written_order():
    n_max = 6
    a, adag = (np.asarray(bo.get_operator_of_labels(label, n_max)) for label in ("a", "adag"))
    assert np.allclose(bo.get_operator_of_labels(("a", "adag"), n_max), a @ adag)
    assert np.allclose(bo.get_operator_of_labels(["adag", "a"], n_max), adag @ a)
    assert not np.allclose(a @ adag, adag @ a)                           # no implicit normal ordering
    assert np.allclose(bo.get_kerr_operator(n_max), np.diag([n * (n - 1) for n in range(n_max + 1)]))
    destroy = qutip.destroy(n_max + 1)
    close(bo.get_kerr_operator(n_max), (destroy.dag() * destroy.dag() * destroy * destroy).full())


@pytest.mark.parametrize("n_max", [0, 3, 20])
@pytest.mark.parametrize("alpha", [0.0, 0.7, -0.4 + 1.1j])
def test_displacement_and_squeezing_equal_qutip(n_max, alpha):
    """Both are exponentials of the same truncated generator; the two expm implementations differ by rounding, which
    grows with the norm of the generator (2e-10 at cutoff 20), hence the tolerance of the configuration."""
    if n_max == 0:                                   # the generator is 0 on the vacuum: D = S = 1
        close(bo.get_displacement_operator(alpha, n_max), [[1.0]])
        close(bo.get_squeezing_operator(alpha, n_max), [[1.0]])
        return
    close(bo.get_displacement_operator(alpha, n_max), qutip.displace(n_max + 1, alpha).full())
    close(bo.get_squeezing_operator(alpha, n_max), qutip.squeeze(n_max + 1, alpha).full())
    displacement = np.asarray(bo.get_displacement_operator(alpha, n_max))
    deviation = np.max(np.abs(displacement.conj().T @ displacement - np.eye(n_max + 1)))
    assert deviation < get_numerical_tolerance()                     # unitary in the truncated space


def test_displacement_is_differentiable_in_alpha():
    n_max = 8

    def mean_occupation(alpha):
        vacuum = jnp.zeros(n_max + 1, dtype=COMPLEX_DTYPE).at[0].set(1.0)
        state = bo.get_displacement_operator(alpha, n_max) @ vacuum
        return jnp.real(jnp.vdot(state, bo.get_number_operator(n_max) @ state))
    alpha = 0.5
    derivative = float(jax.grad(mean_occupation)(alpha))
    # <n> = |alpha|^2 up to the truncation (cutoff 8 is far above |alpha|^2 = 0.25), so the derivative is 2 alpha
    assert abs(derivative - 2 * alpha) < 10 * get_numerical_tolerance()
    if get_precision() == "double":                       # a central difference needs double precision
        step = 1e-5
        finite = (mean_occupation(alpha + step) - mean_occupation(alpha - step)) / (2 * step)
        assert abs(derivative - float(finite)) < 1e-6


@pytest.mark.parametrize("n_maxes", [(1, 2), (3, 1), (4, 4)])
def test_two_mode_generators_equal_qutip(n_maxes):
    first, second = qutip.destroy(n_maxes[0] + 1), qutip.destroy(n_maxes[1] + 1)
    a, b = qutip.tensor(first, qutip.qeye(n_maxes[1] + 1)), qutip.tensor(qutip.qeye(n_maxes[0] + 1), second)
    close(bo.get_beam_splitter_generator(*n_maxes), (a.dag() * b + a * b.dag()).full())
    close(bo.get_two_mode_squeezing_generator(*n_maxes), (a.dag() * b.dag() + a * b).full())
    close(bo.get_cross_kerr_operator(*n_maxes), (a.dag() * a * b.dag() * b).full())


@pytest.mark.parametrize("labels, offsets", [("a", [1]), ("adag", [-1]), ("n", [0]), ("x", [-1, 1]),
                                             ("p", [-1, 1]), (("a", "a"), [2]), (("adag", "a", "a"), [1]),
                                             ("parity", [0])])
def test_diagonals_of_labelled_operators(labels, offsets):
    n_max = 7
    matrix = np.asarray(bo.get_operator_of_labels(labels, n_max))
    diagonals = bo.get_diagonals(matrix)
    assert [offset for offset, _ in diagonals] == offsets
    rebuilt = sum(np.diag(values, offset) for offset, values in diagonals)
    assert np.array_equal(rebuilt, matrix)


def test_diagonals_of_a_dense_matrix_and_of_zero():
    displacement = np.asarray(bo.get_displacement_operator(0.5, 4))
    assert len(bo.get_diagonals(displacement)) == 9
    assert bo.get_diagonals(np.zeros((3, 3))) == []
    with pytest.raises(ValueError, match="square"):
        bo.get_diagonals(np.zeros((2, 3)))


def test_n_max_zero_is_the_vacuum_only():
    for label in ("a", "adag", "n", "x", "p"):
        assert np.array_equal(np.asarray(bo.get_operator_of_labels(label, 0)), np.zeros((1, 1)))
    for label in ("identity", "parity"):
        assert np.array_equal(np.asarray(bo.get_operator_of_labels(label, 0)), np.ones((1, 1)))


@pytest.mark.parametrize("labels", ["b", "Fx", (), ("a", 3), 5, None])
def test_invalid_labels_are_refused(labels):
    with pytest.raises(ValueError, match="label"):
        bo.get_operator_of_labels(labels, 3)


def test_invalid_scalars_are_refused():
    with pytest.raises(TypeError, match="boolean"):
        bo.get_displacement_operator(True, 3)
    with pytest.raises(ValueError, match="scalar"):
        bo.get_squeezing_operator(jnp.ones(2, dtype=COMPLEX_DTYPE), 3)
    other = DTYPES_OF_PRECISION["single" if get_precision() == "double" else "double"]
    for dtype in other:                                   # no silent change of precision
        with pytest.raises(TypeError, match="no silent change of precision"):
            bo.get_displacement_operator(np.asarray(0.5, dtype=dtype), 3)
    with pytest.raises(TypeError, match="number or a 0-d array"):
        bo.get_displacement_operator("0.5", 3)


@pytest.mark.parametrize("alpha", [0.5, 1, 0.5 + 0.2j, np.asarray(0.5, dtype=REAL_DTYPE),
                                   jnp.asarray(0.5 + 0.1j, dtype=COMPLEX_DTYPE), np.int64(1)])
def test_admissible_scalars_keep_the_configured_dtype(alpha):
    assert bo.get_displacement_operator(alpha, 3).dtype == COMPLEX_DTYPE
    assert bo.get_squeezing_operator(alpha, 3).dtype == COMPLEX_DTYPE


@pytest.mark.parametrize("make", [bo.get_annihilation_operator, bo.get_creation_operator, bo.get_number_operator,
                                  bo.get_position_operator, bo.get_momentum_operator, bo.get_parity_operator,
                                  bo.get_identity, bo.get_kerr_operator])
def test_every_operator_has_the_configured_dtype(make):
    assert make(4).dtype == COMPLEX_DTYPE
    assert bo.get_beam_splitter_generator(2, 3).dtype == COMPLEX_DTYPE
