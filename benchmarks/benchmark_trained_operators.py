"""Timings of the three paths used by models with many trained matrix operators on one qudit: the displacement
Hamiltonian H(z) = 1/2 sum_n (Z_n - z_n)^2 built from N operators and solved for a batch of images, the gradient of
the dense ground energy, and one-site expectation values of many operators in many states.

Every route is compiled (jax.jit) and timed per call after the first call; the first call is reported as the compile
time. "plain" routes are direct JAX contractions without Quimera and are the reference.

Run:  QUIMERAJAX_PRECISION=single QUIMERAJAX_DEVICE=cpu JAX_PLATFORMS=cpu python benchmark_trained_operators.py 8 32
Results with machine, precision and date: benchmark_trained_operators_results.md
"""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from quimerajax import configuration, ground_states, model_builders, registers

C, R = configuration.get_complex_dtype(), configuration.get_real_dtype()
NUMBER_OF_OPERATORS, NUMBER_OF_IMAGES = 794, 2500
NUMBER_OF_MEASURED, NUMBER_OF_STATES = 804, 250
REPETITIONS = 3


def hermitian(p, q):
    return (0.5 * (p + p.swapaxes(-1, -2)) + 0.5j * (q - q.swapaxes(-1, -2))).astype(C)


def report(name, function, arguments):
    start = time.perf_counter()
    jax.block_until_ready(function(*arguments))
    first = time.perf_counter() - start
    start = time.perf_counter()
    for _ in range(REPETITIONS):
        jax.block_until_ready(function(*arguments))
    print(f"    {name:46s} first call {first:7.1f} s   per call {(time.perf_counter() - start) / REPETITIONS:8.4f} s",
          flush=True)


def run(d):
    register = registers.make_register([registers.qudit(d, "qudit")])
    generator = np.random.default_rng(0)
    N, B = NUMBER_OF_OPERATORS, NUMBER_OF_IMAGES
    p = jnp.asarray(0.1 * generator.normal(size=(N, d, d)), R)
    q = jnp.asarray(0.1 * generator.normal(size=(N, d, d)), R)
    z = jnp.asarray(0.3 * generator.normal(size=(B, N)), R)

    def energy_plain(p, q, z):
        Z = hermitian(p, q)
        H = (0.5 * jnp.einsum("aij,ajk->ik", Z, Z)[None] - jnp.einsum("ba,aij->bij", z.astype(C), Z)
             + 0.5 * (z ** 2).sum(1)[:, None, None] * jnp.eye(d, dtype=C))
        return jnp.linalg.eigvalsh(H)[..., 0].mean()

    def energy_three_terms(p, q, z):
        Z = hermitian(p, q)
        Q = 0.5 * jnp.einsum("aij,ajk->ik", Z, Z)
        F = jnp.einsum("bn,nij->bij", z.astype(C), Z)
        c = 0.5 * (z * z).sum(1)

        def one(Fb, cb):
            terms = [((("qudit", Q),), 1.0), ((("qudit", Fb),), -1.0), ((("qudit", "identity"),), cb)]
            return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]
        return jax.vmap(one)(F, c).mean()

    def energy_builder(p, q, z):
        Z = hermitian(p, q)

        def one(image):
            operators = [[((("qudit", Z[n]),), 1.0)] for n in range(N)]
            terms = model_builders.get_displacement_terms(register, operators, image)
            return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]
        return jax.vmap(one)(z).mean()

    def energy_stacked_builder(p, q, z):
        Z = hermitian(p, q)

        def one(image):
            terms = model_builders.get_stacked_displacement_terms(register, "qudit", Z, image)
            return ground_states.find_ground_state_with_full_matrix(terms, register)["energy"]
        return jax.vmap(one)(z).mean()

    print(f"d = {d}: ground energy of {B} displacement Hamiltonians of {N} operators, value and gradient", flush=True)
    routes = [("plain JAX", energy_plain), ("three hand-written terms, dense solver", energy_three_terms)]
    if hasattr(model_builders, "get_stacked_displacement_terms"):
        routes.append(("get_stacked_displacement_terms, dense solver", energy_stacked_builder))
    routes.append(("get_displacement_terms, dense solver", energy_builder))
    for name, energy in routes:
        report(name, jax.jit(jax.value_and_grad(energy, argnums=(0, 1))), (p, q, z))

    A, S = NUMBER_OF_MEASURED, NUMBER_OF_STATES
    O = hermitian(jnp.asarray(generator.normal(size=(A, d, d)), R), jnp.asarray(generator.normal(size=(A, d, d)), R))
    psi = jnp.asarray(generator.normal(size=(S, d)) + 1j * generator.normal(size=(S, d)), C)

    def plain(O, psi):
        return jnp.einsum("bi,aij,bj->ba", psi.conj(), O, psi).real

    def mapped(O, psi):
        return jax.vmap(lambda s: jax.vmap(lambda o: ground_states.get_local_expectation_values(
            s, register, [("qudit", o)], False)[0].real)(O))(psi)

    def listed(O, psi):
        return jax.vmap(lambda s: ground_states.get_local_expectation_values(
            s, register, [("qudit", O[a]) for a in range(A)], False).real)(psi)

    def stacked(O, psi):
        return jax.vmap(lambda s: ground_states.get_stacked_local_expectation_values(
            s, register, "qudit", O, False).real)(psi)

    print(f"d = {d}: expectation values of {A} operators in {S} states", flush=True)
    routes = [("plain JAX", plain), ("one-operator call mapped over operators", mapped)]
    if hasattr(ground_states, "get_stacked_local_expectation_values"):
        routes += [("get_stacked_local_expectation_values", stacked), ("804 operators listed in one call", listed)]
    for name, function in routes:
        report(name + ", value", jax.jit(function), (O, psi))
        report(name + ", gradient", jax.jit(jax.grad(lambda O, psi: (function(O, psi) ** 2).sum(), argnums=(0, 1))),
               (O, psi))


if __name__ == "__main__":
    print(f"precision {configuration.get_precision()}, device {configuration.get_device()}", flush=True)
    for dimension in sys.argv[1:]:
        run(int(dimension))
