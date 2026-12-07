"""Steady-state CPU timings of public RK4 evolution for the same bath supplied as labels and dense matrices."""
import argparse
from statistics import median
import time

import jax
import jax.numpy as jnp
import numpy as np

from quimerajax import boson_operators, open_system_dynamics as dynamics, registers, states
from quimerajax.configuration import REAL_DTYPE


def bench(cutoff, repetitions):
    reg = registers.make_register([registers.boson(cutoff, "b")])
    ket = states.prepare_coherent_state(1., cutoff, "truncated_series")
    rho = jnp.outer(ket, ket.conj()) / jnp.vdot(ket, ket).real
    labels = ("a", "adag", "n")
    matrices = tuple(boson_operators.get_operator_of_labels(label, cutoff) for label in labels)
    rates = jnp.array([.6, .2, .125], dtype=REAL_DTYPE)
    def run(factors, method):
        def evolve(state, rates):
            jumps = [("b", op, rate) for op, rate in zip(factors, rates)]
            return dynamics.evolve_density_tensor(state, [], jumps, reg, .008, .001, method)["state"]
        return evolve
    def measure(f):
        result = f(rho, rates).block_until_ready()
        timings = []
        for _ in range(repetitions):
            start = time.perf_counter()
            f(rho, rates).block_until_ready()
            timings.append((time.perf_counter() - start) * 1000)
        return result, median(timings)
    structured = run(labels, "runge_kutta")
    _, public = measure(structured)
    results = {}
    for name, f in [("structured", structured), ("dense_local", run(matrices, "runge_kutta"))]:
        compiled = jax.jit(f).lower(rho, rates).compile()
        out, timing = measure(compiled)
        results[name] = out
        print(f"cutoff={cutoff} method={name} compiled_ms={timing:.4f} "
              f"compiler_temp_bytes={compiled.memory_analysis().temp_size_in_bytes}")
    difference = np.max(np.abs(np.asarray(results["structured"] - results["dense_local"])))
    print(f"cutoff={cutoff} public_structured_ms={public:.4f} local_matrix_difference={difference:.3g}")
    if cutoff <= 12:
        exact, timing = measure(jax.jit(run(labels, "full_matrix")))
        error = float(jnp.max(jnp.abs(exact - results["structured"])))
        print(f"cutoff={cutoff} method=dense_liouvillian compiled_ms={timing:.4f} reference_difference={error:.3g}")


def bench_trajectories(batch_size, repetitions):
    reg = registers.make_register([registers.boson(15, "b")])
    ket = states.prepare_fock_state(4, 15)
    batch = jnp.broadcast_to(ket, (batch_size, ket.size))
    jumps = dynamics.get_boson_bath_jumps(reg, "b", .4, .5, .125)
    def evolve(initial, key):
        return dynamics.evolve_trajectories(initial, [], jumps, reg, .1, .002, key)
    kernel = jax.jit(evolve).lower(batch, jax.random.key(1)).compile()
    jax.block_until_ready(kernel(batch, jax.random.key(1)))
    times = []
    for seed in range(repetitions):
        key = jax.random.key(seed)
        start = time.perf_counter()
        jax.block_until_ready(kernel(batch, key))
        times.append(time.perf_counter() - start)
    seconds = median(times)
    print(f"trajectory_batch={batch_size} steps=50 compiled_ms={seconds*1000:.3f} "
          f"trajectory_steps_per_second={50*batch_size/seconds:.0f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[7, 63])
    parser.add_argument("--repetitions", type=int, default=15)
    parser.add_argument("--trajectory-batches", type=int, nargs="*", default=[])
    args = parser.parse_args()
    for cutoff in args.cutoffs:
        bench(cutoff, args.repetitions)
    for batch in args.trajectory_batches:
        bench_trajectories(batch, args.repetitions)
