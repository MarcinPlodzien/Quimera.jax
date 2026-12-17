"""Measure preparation, repeated public calls and compiled prepared calls at fixed structure on a CPU."""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np

from quimerajax import hybrid_register as h, registers as r
from quimerajax.configuration import COMPLEX_DTYPE, REAL_DTYPE


def bench(nq, n_max, repetitions):
    reg = r.make_register([r.qudit(2, f"q{j}") for j in range(nq)] + [r.boson(n_max, "c")])
    terms = [((("c", "n"),), 1.0), ((("c", ("adag", "adag", "a", "a")),), .05)]
    for j in range(nq):
        terms.extend([(((f"q{j}", "Fz"),), .9), ((("c", "adag"), (f"q{j}", "F-")), .1),
                      ((("c", "a"), (f"q{j}", "F+")), .1)])
        if j:
            terms.append((((f"q{j-1}", "Fx"), (f"q{j}", "Fx")), .3))
    shape = r.get_local_dimensions(reg)
    state = jnp.asarray(np.random.default_rng(0).normal(size=shape), dtype=COMPLEX_DTYPE)
    coefficients = jnp.asarray([c for _, c in terms], dtype=REAL_DTYPE)
    jax.block_until_ready((state, coefficients))
    start = time.perf_counter()
    prepared = h.prepare_banded_action([f for f, _ in terms], reg, False)
    jax.effects_barrier()
    setup = (time.perf_counter() - start) * 1000
    compiled = jax.jit(prepared)
    def measure(f):
        sample = f().block_until_ready()
        times = []
        for _ in range(repetitions):
            start = time.perf_counter()
            f().block_until_ready()
            times.append((time.perf_counter() - start) * 1000)
        return sample, np.median(times)
    reference, general = measure(lambda: h.apply_hamiltonian(state, terms, reg, False, "general"))
    ordinary, public = measure(lambda: h.apply_hamiltonian(state, terms, reg, False, "banded"))
    result, kernel = measure(lambda: compiled(state, coefficients))
    error = max(float(jnp.max(jnp.abs(x - reference))) for x in (ordinary, result))
    print(f"qubits={nq} cutoff={n_max} preparation_ms={setup:.3f} general_ms={general:.3f} "
          f"public_banded_ms={public:.3f} prepared_jit_ms={kernel:.3f} max_difference={error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qubits", type=int, default=1)
    parser.add_argument("--cutoff", type=int, default=127)
    parser.add_argument("--repetitions", type=int, default=12)
    args = parser.parse_args()
    bench(args.qubits, args.cutoff, args.repetitions)
