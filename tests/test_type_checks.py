"""Tests of quimerajax.type_checks: the complex-array rule of the family (states and operators of the configured complex
dtype only, nothing converted), and the structural numbers of a hybrid register, qudit dimensions (d >= 2) and mode
cutoffs (n_max >= 0, 0 = vacuum only), which must be integers. Adversarial inputs first: real arrays, the other
precision, lists, floats that look like integers, booleans, zero and negative values."""
import jax.numpy as jnp
import numpy as np
import pytest
from quimerajax.configuration import DTYPES_OF_PRECISION

from quimerajax import configuration, type_checks
from quimerajax.configuration import COMPLEX_DTYPE, REAL_DTYPE

OTHER_PRECISION = "single" if configuration.get_precision() == "double" else "double"


def test_complex_arrays_of_the_configured_dtype_pass_unchanged():
    array = jnp.asarray([[1.0, 0.0], [0.0, -1.0]], dtype=COMPLEX_DTYPE)
    checked = type_checks.check_complex_array(array, "operator")
    assert checked.dtype == COMPLEX_DTYPE and np.array_equal(np.asarray(checked), np.asarray(array))


@pytest.mark.parametrize("make", [lambda: jnp.ones(2, dtype=REAL_DTYPE), lambda: np.ones(2), lambda: [1.0, 0.0],
                                  lambda: np.ones(2, dtype=np.int64), lambda: 1.0 + 0.0j])
def test_non_complex_inputs_are_refused(make):
    with pytest.raises(TypeError, match="must be a complex array"):
        type_checks.check_complex_array(make(), "state")


def test_complex_array_of_the_other_precision_is_refused():
    other_dtype = DTYPES_OF_PRECISION[OTHER_PRECISION][0]   # the engine's table, the only place dtypes are written
    other = np.ones(2, dtype=other_dtype)
    with pytest.raises(TypeError, match="must be a complex array"):
        type_checks.check_complex_array(other, "state")


def test_non_finite_values_are_refused():
    with pytest.raises(ValueError, match="NaN or infinity"):
        type_checks.check_complex_array(jnp.asarray([np.nan, 1.0], dtype=COMPLEX_DTYPE), "state")


@pytest.mark.parametrize("value, expected", [(2, 2), (3, 3), (np.int64(9), 9), (np.asarray(5), 5)])
def test_qudit_dimension_accepts_integers_from_two(value, expected):
    result = type_checks.get_qudit_dimension(value, "d")
    assert result == expected and type(result) is int


@pytest.mark.parametrize("value", [1, 0, -3])
def test_qudit_dimension_below_two_is_refused(value):
    with pytest.raises(ValueError, match="the dimension of a qudit and must be at least 2"):
        type_checks.get_qudit_dimension(value, "d")


@pytest.mark.parametrize("value, expected", [(0, 0), (1, 1), (20, 20), (np.int32(50), 50), (np.asarray(3), 3)])
def test_n_max_accepts_integers_from_zero(value, expected):
    result = type_checks.get_n_max(value, "n_max")
    assert result == expected and type(result) is int
    assert type_checks.get_number_of_fock_levels(value, "n_max") == expected + 1


@pytest.mark.parametrize("value", [-1, -5])
def test_negative_cutoff_is_refused(value):
    with pytest.raises(ValueError, match="the cutoff of a mode .* must be at least 0"):
        type_checks.get_n_max(value, "n_max")
    with pytest.raises(ValueError):
        type_checks.get_number_of_fock_levels(value, "n_max")


@pytest.mark.parametrize("value", [3.0, 2.7, True, False, "3", None, np.asarray(4.0), 3 + 0j])
@pytest.mark.parametrize("function", [type_checks.get_qudit_dimension, type_checks.get_n_max,
                                      type_checks.get_number_of_fock_levels])
def test_non_integers_are_refused_not_truncated(value, function):
    with pytest.raises(ValueError, match="argument_name must be an integer"):
        function(value, "argument_name")


def test_truncated_commutator_of_the_module_docstring():
    """The worked example of the module docstring: cutoff 3, [a, a^dagger] = diag(1, 1, 1, -3)."""
    n_max = 3
    annihilation = np.diag(np.sqrt(np.arange(1, n_max + 1)), 1)
    commutator = annihilation @ annihilation.T - annihilation.T @ annihilation
    top = np.zeros((n_max + 1, n_max + 1))
    top[n_max, n_max] = 1.0
    assert np.allclose(commutator, np.eye(n_max + 1) - (n_max + 1) * top)
    assert np.allclose(np.diag(commutator), [1.0, 1.0, 1.0, -3.0])


def test_typed_scalars_reject_foreign_precision_before_arithmetic():
    from quimerajax import boson_operators, closed_system_dynamics, model_builders, states
    from quimerajax.registers import boson, make_register
    mode = make_register([boson(1, "b")])
    terms = [((("b", "n"),), 1.)]
    for other in DTYPES_OF_PRECISION[OTHER_PRECISION]:
        for value in (np.dtype(other).type(1), np.array(1., dtype=other)):
            with pytest.raises(TypeError, match="precision"):
                boson_operators.get_displacement_operator(value, 2)
            with pytest.raises(TypeError, match="precision"):
                model_builders.get_bose_hubbard_terms(mode, ["b"], value, 0., 0., "open")
            with pytest.raises(TypeError, match="precision"):
                closed_system_dynamics.get_evolution_operator(terms, mode, value)
            with pytest.raises(TypeError, match="precision"):
                states.prepare_thermal_state(value, 2)


def test_unitary_duration_is_a_finite_real_scalar():
    from quimerajax import closed_system_dynamics
    from quimerajax.registers import boson, make_register
    reg = make_register([boson(1, "b")])
    for invalid in (1j, jnp.ones(2, dtype=REAL_DTYPE), np.nan):
        with pytest.raises(ValueError, match="time_interval"):
            closed_system_dynamics.get_evolution_operator([((("b", "n"),), 1.)], reg, invalid)


def test_integer_bose_hubbard_parameters_use_configured_real_arithmetic():
    from quimerajax import hybrid_register, model_builders
    from quimerajax.registers import boson, make_register
    reg = make_register([boson(1, "a"), boson(1, "b")])
    one = np.array(1, dtype=np.uint8)
    terms = model_builders.get_bose_hubbard_terms(reg, ["a", "b"], one, 0., one, "open")
    assert all(coefficient.dtype == REAL_DTYPE for _, coefficient in terms)
    matrix = hybrid_register.get_full_matrix(terms, reg)
    assert matrix.dtype == COMPLEX_DTYPE and matrix[1, 2] == matrix[1, 1] == -1


def test_observable_state_checks_apply_even_without_active_bosons():
    from quimerajax import boson_observables
    from quimerajax.registers import boson, make_register, qudit
    reg = make_register([qudit(2, "q")])
    with pytest.raises(TypeError, match="complex"):
        boson_observables.get_top_level_populations(jnp.ones(2, dtype=REAL_DTYPE), reg, 1, False)
    frozen = make_register([qudit(2, "q"), boson(0, "b")])
    with pytest.raises(ValueError, match="shape"):
        boson_observables.get_occupation_distribution(jnp.ones(3, dtype=COMPLEX_DTYPE), frozen, "b", False)
