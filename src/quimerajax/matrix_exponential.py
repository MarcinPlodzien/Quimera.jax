"""
quimerajax.matrix_exponential
=============================

Matrix exponential accurate to rounding, used in place of jax.scipy.linalg.expm everywhere in quimerajax.

Why this module exists
----------------------
jax.scipy.linalg.expm (checked with jax 0.12.1) uses scaling and squaring with a Pade approximant (Higham 2005,
https://doi.org/10.1137/04061101X): exp(A) = (r_13(A / 2^s))^(2^s), where r_13 is accurate to rounding only for
||A / 2^s||_1 <= theta_13 = 5.37. The number of squarings must therefore be

    s = max(0, ceil(log2(||A||_1 / theta_13))),

but jax computes it with floor instead of ceil. For 1-norms between 2^k theta_13 and 2^(k+1) theta_13 it scales one
step too little and evaluates r_13 at norms up to 2 theta_13, where its error is far above rounding:

    ||A||_1          5.0      8.0      10.0     10.7     10.8     21.4     42.9
    jax expm error   2e-15    8e-14    2e-11    1e-10    3e-15    2e-10    7e-10

(12 x 12 generator of the displacement operator, max abs error against scipy.linalg.expm). Banded and tridiagonal
matrices show it most (displacement and squeezing generators); D(1.5 - 0.7i) at n_max = 11 differed from
qutip.displace by 1.5e-10. The result stays unitary for an anti-Hermitian argument; it is the value that is off.

What expm does
--------------
1. s = max(0, ceil(log2(||A||_1 / theta))), with theta of the precision of A (theta_13 = 5.37 in double, theta_7 =
   3.93 in single precision, the values jax uses).
2. R = jax.scipy.linalg.expm(A / 2^s). Now ||A / 2^s||_1 <= theta, so jax applies its Pade approximant without
   scaling of its own, the regime where it is accurate to rounding.
3. R is squared s times in a lax.scan of fixed length maximum_squarings with lax.cond, so the function compiles once
   for every norm and differentiates in forward and reverse mode. s is piecewise constant in A; its derivative is
   zero almost everywhere and is stopped.

A 1-norm above theta * 2^maximum_squarings returns NaN, as jax does beyond its own limit. Cost: the same Pade
evaluation as jax and at most one more matrix product.
"""
import jax
import jax.numpy as jnp

from . import configuration

configuration.check_explicit_configuration(__name__)

# theta_m of Higham (2005): the largest 1-norm for which the Pade approximant jax applies at this precision is
# accurate to rounding (the constants of jax.scipy.linalg.expm).
THETA_DOUBLE_PRECISION = 5.371920351148152
THETA_SINGLE_PRECISION = 3.925724783138660


def get_theta_of(matrix) -> float:
    """theta of the Pade approximant jax applies at the precision of matrix (decided at trace time)."""
    return THETA_DOUBLE_PRECISION if jnp.finfo(matrix.dtype).bits == 64 else THETA_SINGLE_PRECISION


def expm(matrix, maximum_squarings):
    """exp(matrix) accurate to rounding, for a square matrix (n, n) or a batch (..., n, n).

    Parameters
    ----------
    matrix : array (..., n, n); the result has the same dtype and shape
    maximum_squarings : Python integer, the length of the squaring loop; 1-norms up to theta * 2^maximum_squarings
        are exponentiated, larger ones give NaN (20 reaches 5.6e6 in double precision)

    Same value as scipy.linalg.expm to rounding; jit-, vmap- and grad-safe.
    """
    if matrix.ndim > 2:
        flat = matrix.reshape((-1,) + matrix.shape[-2:])
        return jax.vmap(lambda single: expm(single, maximum_squarings))(flat).reshape(matrix.shape)
    # 1. number of squarings that brings the 1-norm (largest column sum) to theta or below
    norm = jnp.max(jnp.sum(jnp.abs(matrix), axis=0))
    squarings = jax.lax.stop_gradient(jnp.maximum(0, jnp.ceil(jnp.log2(norm / get_theta_of(matrix)))))
    # 2. Pade approximant of the scaled matrix (jax adds no scaling of its own here)
    result = jax.scipy.linalg.expm(matrix / (2 ** squarings).astype(matrix.dtype))

    # 3. undo the scaling: square exactly `squarings` times in a loop of fixed length
    def square_if_needed(current, step):
        squared = jax.lax.cond(step < squarings,
                               lambda x: jnp.matmul(x, x, precision=jax.lax.Precision.HIGHEST),
                               lambda x: x, current)
        return squared, None

    result, _ = jax.lax.scan(square_if_needed, result, jnp.arange(maximum_squarings))
    return jnp.where(squarings > maximum_squarings, jnp.nan, result)
