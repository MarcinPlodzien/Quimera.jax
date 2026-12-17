"""Tests of quimerajax.matrix_exponential, used in place of jax.scipy.linalg.expm (TO_FIX.md, 2026-12-08).

jax.scipy.linalg.expm (jax 0.12.1) chooses floor instead of ceil for the number of squarings and loses up to 1e-9
for 1-norms just below 2^k * 2 * 5.37. The replacement must agree with scipy.linalg.expm to rounding there, keep
exact derivatives in both modes, compile once for every norm, accept batches, and be the only route to an
exponential in src/."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import qutip
import scipy.linalg

from quimerajax import boson_operators, matrix_exponential
from quimerajax.configuration import COMPLEX_DTYPE

ROOT = Path(__file__).resolve().parents[1]


def is_double():
    return np.finfo(COMPLEX_DTYPE).bits == 64


def tolerance():
    return 200 * np.finfo(COMPLEX_DTYPE).eps


def displacement_generator(size, one_norm):
    """alpha a^dagger - conj(alpha) a of a size-level mode, rescaled to the given 1-norm (banded, the hard case)."""
    annihilation = np.diag(np.sqrt(np.arange(1, size)), 1)
    generator = (1.5 - 0.7j) * annihilation.conj().T - (1.5 + 0.7j) * annihilation
    return generator * (one_norm / np.linalg.norm(generator, 1))


@pytest.mark.parametrize("one_norm", [0.5, 5.0, 8.0, 10.0, 10.7, 10.8, 21.4, 42.9, 100.0])
def test_agrees_with_scipy_below_and_above_every_scaling_threshold(one_norm):
    matrix = displacement_generator(12, one_norm)
    reference = scipy.linalg.expm(matrix)
    result = np.asarray(matrix_exponential.expm(jnp.asarray(matrix, dtype=COMPLEX_DTYPE), 20))
    assert result.dtype == COMPLEX_DTYPE
    assert np.max(np.abs(result - reference)) < tolerance() * max(1.0, np.max(np.abs(reference)))


def test_tridiagonal_matrices_agree_with_scipy():
    generator = np.random.default_rng(5)
    for _ in range(40):
        diagonal, off = generator.normal(size=20), np.abs(generator.normal(size=19))
        tridiagonal = np.diag(diagonal) + np.diag(off, 1) + np.diag(off, -1)
        matrix = -1j * 10 ** generator.uniform(-1, 2) * tridiagonal / np.linalg.norm(tridiagonal, 1)
        result = np.asarray(matrix_exponential.expm(jnp.asarray(matrix, dtype=COMPLEX_DTYPE), 20))
        assert np.max(np.abs(result - scipy.linalg.expm(matrix))) < tolerance()


def test_displacement_and_squeezing_agree_with_qutip_at_the_reported_point():
    """D(1.5 - 0.7i) at n_max = 11 differed from qutip.displace by 1.5e-10 with jax.scipy.linalg.expm."""
    displacement = np.asarray(boson_operators.get_displacement_operator(1.5 - 0.7j, 11))
    assert np.max(np.abs(displacement - qutip.displace(12, 1.5 - 0.7j).full())) < tolerance()
    for z in (0.4 + 0.3j, 1.2 - 0.9j, 2.5j):
        squeezing = np.asarray(boson_operators.get_squeezing_operator(z, 11))
        assert np.max(np.abs(squeezing - qutip.squeeze(12, z).full())) < tolerance()


def test_reverse_and_forward_derivatives_agree_and_compile_once():
    base = jnp.asarray(displacement_generator(10, 1.0), dtype=COMPLEX_DTYPE)
    weights = jnp.asarray(np.diag(np.arange(10)), dtype=COMPLEX_DTYPE)

    @jax.jit
    def observable(scale):
        unitary = matrix_exponential.expm(scale * base, 20)
        return jnp.real(jnp.trace(unitary.conj().T @ weights @ unitary))

    for scale in (1.0, 10.7, 30.0):
        reverse, forward = jax.grad(observable)(scale), jax.jacfwd(observable)(scale)
        step = 1e-4 if is_double() else 1e-2
        finite = (observable(scale + step) - observable(scale - step)) / (2 * step)
        assert abs(reverse - forward) < 1e3 * tolerance() * max(1.0, abs(forward))
        assert abs(reverse - finite) < (1e-6 if is_double() else 5e-2) * max(1.0, abs(finite))
    assert observable._cache_size() == 1


def test_batches_zero_matrix_and_norms_beyond_the_squaring_limit():
    batch = jnp.asarray(np.stack([displacement_generator(8, s) for s in (1.0, 10.7, 30.0)]), dtype=COMPLEX_DTYPE)
    result = np.asarray(matrix_exponential.expm(batch, 20))
    for matrix, value in zip(np.asarray(batch), result):
        assert np.max(np.abs(value - scipy.linalg.expm(matrix))) < tolerance()
    zero = jnp.zeros((4, 4), dtype=COMPLEX_DTYPE)
    assert np.array_equal(np.asarray(matrix_exponential.expm(zero, 20)), np.eye(4))
    too_large = jnp.asarray(displacement_generator(4, 100.0), dtype=COMPLEX_DTYPE)
    assert np.all(np.isnan(np.asarray(matrix_exponential.expm(too_large, 3))))


def test_no_module_of_src_calls_jax_expm_directly():
    hits = [f"{path.relative_to(ROOT)}:{number}" for path in sorted((ROOT / "src").rglob("*.py"))
            if path.name != "matrix_exponential.py"
            for number, line in enumerate(path.read_text().splitlines(), 1) if "linalg.expm(" in line]
    assert not hits, "direct calls of jax.scipy.linalg.expm (use matrix_exponential.expm):\n" + "\n".join(hits)
