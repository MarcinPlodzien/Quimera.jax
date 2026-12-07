"""Tests of quimerajax.states against QuTiP and the exact formulas: Fock, coherent (both methods), squeezed vacuum,
cat and thermal states, convergence of the two coherent methods with the cutoff, product states of a register, and the
reshape to the engine register without n_max-0 bosons."""
import math

import jax.numpy as jnp
import numpy as np
import pytest
import qutip

from quimerajax import boson_operators, states
from quimerajax.configuration import COMPLEX_DTYPE, get_numerical_tolerance
from quimerajax.registers import boson, make_register, qudit


TOLERANCE = get_numerical_tolerance()   # 1e-9 in double, 1e-4 in single precision


def close(result, expected):
    """Same dtype as the configuration, and equal to TOLERANCE relative to the size of the entries."""
    assert result.dtype == COMPLEX_DTYPE
    scale = max(1.0, float(np.max(np.abs(np.asarray(expected)))))
    assert np.max(np.abs(np.asarray(result) - np.asarray(expected))) <= scale * TOLERANCE


def exact_coherent(alpha, n_max):
    return np.array([np.exp(-abs(alpha) ** 2 / 2) * alpha ** n / math.sqrt(math.factorial(n))
                     for n in range(n_max + 1)])


def test_fock_states():
    close(states.prepare_fock_state(3, 5), qutip.basis(6, 3).full().ravel())
    close(states.prepare_fock_state(0, 0), [1.0])
    for occupation in (-1, 6):
        with pytest.raises(ValueError, match="between 0 and the cutoff"):
            states.prepare_fock_state(occupation, 5)


@pytest.mark.parametrize("alpha", [0.0, 0.8, 1.2 - 0.5j])
@pytest.mark.parametrize("n_max", [0, 3, 25])
def test_coherent_states_equal_the_exact_series_and_qutip(alpha, n_max):
    series = states.prepare_coherent_state(alpha, n_max, "truncated_series")
    close(series, exact_coherent(alpha, n_max))
    displaced = states.prepare_coherent_state(alpha, n_max, "displacement")
    if n_max == 0:                                   # QuTiP builds no single-level space; D(alpha)|0> = |0> there
        close(displaced, [1.0])
    else:
        close(series, qutip.coherent(n_max + 1, alpha, method="analytic").full().ravel())
        close(displaced, qutip.coherent(n_max + 1, alpha, method="operator").full().ravel())
    assert abs(float(jnp.linalg.norm(displaced)) - 1.0) < TOLERANCE


def test_truncated_series_norm_is_the_weight_below_the_cutoff():
    alpha, n_max = 1.5, 4
    norm_squared = float(jnp.linalg.norm(states.prepare_coherent_state(alpha, n_max, "truncated_series")) ** 2)
    poisson = sum(np.exp(-alpha ** 2) * alpha ** (2 * n) / math.factorial(n) for n in range(n_max + 1))
    assert abs(norm_squared - poisson) < TOLERANCE and norm_squared < 0.97


def test_both_coherent_methods_converge_to_each_other_with_the_cutoff():
    alpha = 1.3
    differences = []
    for n_max in (4, 8, 16, 32):
        series = np.asarray(states.prepare_coherent_state(alpha, n_max, "truncated_series"))
        displaced = np.asarray(states.prepare_coherent_state(alpha, n_max, "displacement"))
        differences.append(np.max(np.abs(series - displaced)))
    assert differences[1] < differences[0] / 10                  # the difference falls fast with the cutoff ...
    assert differences[-1] < TOLERANCE                         # ... to rounding (1e-15 in double, 1e-7 in single)


def test_squeezed_vacuum_and_cat_states_equal_qutip():
    n_max, z, alpha = 20, 0.4 + 0.2j, 1.1
    close(states.prepare_squeezed_vacuum(z, n_max),
          (qutip.squeeze(n_max + 1, z) * qutip.basis(n_max + 1, 0)).full().ravel())
    for sign in (1, -1):
        expected = (qutip.coherent(n_max + 1, alpha) + sign * qutip.coherent(n_max + 1, -alpha)).unit()
        cat = states.prepare_cat_state(alpha, sign, n_max, "displacement")
        close(cat, expected.full().ravel())
        parity = np.asarray(boson_operators.get_parity_operator(n_max))
        assert abs(np.vdot(np.asarray(cat), parity @ np.asarray(cat)) - sign) < TOLERANCE   # even or odd occupations
    with pytest.raises(ValueError, match="sign"):
        states.prepare_cat_state(alpha, True, n_max, "displacement")
    with pytest.raises(ValueError, match="vanishes"):
        states.prepare_cat_state(alpha, -1, 0, "displacement")


@pytest.mark.parametrize("nbar, n_max", [(0.0, 3), (0.5, 4), (2.0, 4), (2.0, 40)])
def test_thermal_states_equal_qutip_and_report_the_dropped_weight(nbar, n_max):
    rho = states.prepare_thermal_state(nbar, n_max)
    close(rho, qutip.thermal_dm(n_max + 1, nbar).full())
    dropped = states.get_weight_beyond_cutoff_of_thermal_state(nbar, n_max)
    weights_kept = sum(nbar ** n / (nbar + 1) ** (n + 1) for n in range(n_max + 1))
    assert abs(dropped - (1.0 - weights_kept)) < 1e-14   # computed in Python floats
    for bad in (-0.1, True, "x", 1j):
        with pytest.raises(ValueError, match="mean_occupation"):
            states.prepare_thermal_state(bad, n_max)


def test_product_state_equals_qutip_tensor():
    register = make_register([qudit(2, "q0"), boson(4, "c"), qudit(3, "q1")])
    local = [states.prepare_qudit_basis_state(1, 2), states.prepare_coherent_state(0.6, 4, "displacement"),
             states.prepare_qudit_basis_state(2, 3)]
    product = states.prepare_product_state(register, local)
    assert product.shape == (2, 5, 3)
    expected = qutip.tensor(qutip.basis(2, 1), qutip.coherent(5, 0.6), qutip.basis(3, 2)).full().ravel()
    close(product.reshape(-1), expected)
    with pytest.raises(ValueError, match="one vector per site"):
        states.prepare_product_state(register, local[:2])
    with pytest.raises(ValueError, match="shape"):
        states.prepare_product_state(register, [local[0], local[0], local[2]])
    with pytest.raises(TypeError, match="complex"):
        states.prepare_product_state(register, [np.array([1.0, 0.0]), local[1], local[2]])


def test_engine_tensor_round_trip_without_cutoff_zero_axes():
    register = make_register([boson(0, "b"), qudit(2, "q"), boson(3, "c"), boson(0, "d")])
    generator = np.random.default_rng(3)
    psi = jnp.asarray(generator.normal(size=(1, 2, 4, 1)) + 0j, dtype=COMPLEX_DTYPE)
    engine = states.to_engine_tensor(psi, register, False)
    assert engine.shape == (2, 4) and np.array_equal(np.asarray(engine).ravel(), np.asarray(psi).ravel())
    assert np.array_equal(np.asarray(states.from_engine_tensor(engine, register, False)), np.asarray(psi))
    rho = jnp.asarray(generator.normal(size=(1, 2, 4, 1) * 2) + 0j, dtype=COMPLEX_DTYPE)
    assert states.to_engine_tensor(rho, register, True).shape == (2, 4, 2, 4)
    with pytest.raises(ValueError, match="shape"):
        states.to_engine_tensor(engine, register, False)
    with pytest.raises(TypeError, match="bool"):
        states.to_engine_tensor(psi, register, 0)


def test_qudit_basis_states():
    close(states.prepare_qudit_basis_state(0, 3), [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="between 0 and 2"):
        states.prepare_qudit_basis_state(3, 3)
