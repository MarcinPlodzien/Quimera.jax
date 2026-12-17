# Trained matrix operators on one qudit: timings

Script: `benchmark_trained_operators.py 8 32`. Date 2026-12-17. Machine: Intel Core i7-11800H (16 logical cores),
CPU only, JAX 0.11.0, single precision. Every route is compiled; "first" is the first call (compilation included),
"call" the mean of three later calls. "Before" is Quimera.jax 0.1.1, "after" is version
0.1.2. Each column is one run of the script on an otherwise idle
machine; the plain JAX rows of the two runs differ by up to a factor 1.6, so compare each Quimera row with the plain
row of its own column.

## Ground energy of 2500 displacement Hamiltonians of 794 operators, value and gradient in the operators

| route | d | before: first (s) | before: call (s) | after: first (s) | after: call (s) |
|---|---|---|---|---|---|
| plain JAX | 8 | 0.3 | 0.049 | 0.3 | 0.048 |
| three hand-written terms, dense solver | 8 | 0.4 | 0.047 | 0.4 | 0.050 |
| `get_stacked_displacement_terms`, dense solver | 8 | - | - | 0.2 | 0.044 |
| `get_displacement_terms` (794 listed operators), dense solver | 8 | 36.9 | 0.97 | 12.6 | 0.19 |
| plain JAX | 32 | 1.5 | 0.77 | 0.8 | 0.49 |
| three hand-written terms, dense solver | 32 | 1.5 | 0.83 | 0.7 | 0.43 |
| `get_stacked_displacement_terms`, dense solver | 32 | - | - | 0.7 | 0.46 |
| `get_displacement_terms` (794 listed operators), dense solver | 32 | 84.5 | 28.0 | 14.7 | 3.7 |

The three-term rows contain the gradient of the dense ground energy: relative to plain JAX in the same run it went
from 1.08 to 0.89 at d = 32 with the Hellmann-Feynman rule.

## Expectation values of 804 operators in 250 states

| route | d | before: call, value (s) | before: call, gradient (s) | after: call, value (s) | after: call, gradient (s) |
|---|---|---|---|---|---|
| plain JAX | 8 | 0.0006 | 0.0018 | 0.0008 | 0.0016 |
| one-operator call mapped over operators | 8 | 0.0026 | 0.059 | 0.0006 | 0.0018 |
| `get_stacked_local_expectation_values` | 8 | - | - | 0.0007 | 0.0015 |
| 804 operators listed in one call | 8 | not run | not run | 0.0008 | 0.0090 |
| plain JAX | 32 | 0.0075 | 0.029 | 0.0072 | 0.029 |
| one-operator call mapped over operators | 32 | 0.074 | 0.83 | 0.0057 | 0.029 |
| `get_stacked_local_expectation_values` | 32 | - | - | 0.0062 | 0.027 |
| 804 operators listed in one call | 32 | not run | not run | 0.0061 | 0.18 |

First calls of the stacked and mapped routes are 0.1 s; the gradient of the listed route compiles in 14 to 16 s.

## Reading

The routes that take the operators as one array are on par with the plain contractions and compile in about a
second. The routes that take a Python list of several hundred operators cut out of one traced array remain slower
in reverse mode and compile in 13 to 16 s: the derivative of each slice is written back into an array of the full
size, a cost quadratic in the number of operators that arises before the library sees the operators. For many
operators on one site use `get_stacked_displacement_terms` and `get_stacked_local_expectation_values`.
