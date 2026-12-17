# Quimera.jax implementation audit and repair verification

7 December 2026. The audit started on Quimera 0.1.0 with a sibling numerical engine. The revised 0.2.0 package ships its own contractions, propagators, configuration and Lindblad dynamics. All production and acceptance runs below used CPU double precision, with complex128 states and operators and float64 rates and populations.

## Installation and precision

I built the wheel from the Quimera project alone, installed it in an isolated Python 3.13 environment and ran it with the source checkout off `PYTHONPATH`. Python resolved Quimera to the wheel installation, and `importlib.util.find_spec` returned `None` for `smoqjax`, `cerberjax` and `qrakenjax`. The wheel's runtime requirements were JAX, jaxlib, NumPy and SciPy. QuTiP was installed for tests. This was a local CPU run with JAX/jaxlib 0.12.1, NumPy 2.5.5, SciPy 1.18.1 and QuTiP 5.3.1.

**The installed wheel passed all 236 tests** in 233.35 seconds. Its 15 Python source files matched the workspace byte for byte. Historical shared routines were adapted into the local implementation under the project's MIT license. Python imports and package installation are independent of any sibling checkout.

Use `QUIMERAJAX_PRECISION=double QUIMERAJAX_DEVICE=cpu` before importing physics modules, or call `configuration.set_precision("double")` and `set_device("cpu")`. The selection locks on physics import. Sibling environment settings do not configure Quimera. JAX x64 and backend placement are process-wide.

## Numerical bugs and verified repairs

| Finding on the original code | Repair and regression result |
|---|---|
| A three-level nearest-neighbour chain starting at level 0, with a single step of pi and Krylov dimension 2, returned zero estimated error despite a state-norm error of 1.653404 and a missed level-2 population of 0.400850648. | The integrated residual bound is 3.141593 for this step. Increasing the dimension to 3 recovers the dense solution. The bound can be conservative and is subject to roundoff. |
| For the same chain at duration 1 and coupling 0.3, reverse mode returned -0.295520207 for a dimension-2 objective that is identically zero. The gradient of the dimension-1 error estimate was also lost. | The dimension-2 gradient is 0. The dimension-3 gradient is -0.2910806537, matching the analytic derivative. The dimension-1 bound derivative is 1. At early invariant-subspace breakdown, the state derivative uses an adjoint continuation. |
| The truncated coherent series overflowed at the Poisson peak for alpha=16. Reverse-mode amplitudes at the vacuum had NaN derivatives. | A recurrence near the vacuum gives derivatives (0, 1, 0). Combined log amplitudes give 0.157878995907 at level 256 for alpha=16 and 0.099865096843 at level 1600 for alpha=40. |
| Closed-system exponentiation returned NaNs for H=1e6 n, t=1. A large scalar energy offset could also trigger premature Lanczos breakdown. | Hermitian phase evaluation preserves the complex phase, has a finite first derivative at a degenerate spectrum, and passes the shifted 10000 I + X occupation check. The breakdown scale uses energy differences. |
| The advertised RK4 ket criterion accepted a density step that returned eigenvalues -3.30 and 4.30 for H=Z and dt=2. | The density criterion uses the spectral width. The concrete two-level call rejects dt=2 and reports a maximum stable step of sqrt(2). The ket limit here is sqrt(8). Stability, positivity and convergence are distinct checks. |
| Qudit labels and banded boson labels failed under an outer JIT. | Public actions, dense unitary construction, Krylov propagation and rate/coupling gradients run under JIT. A rate sweep tests reuse of the compiled function. |
| A mode could reach the cutoff and return before the final readout. A parity restriction could keep the highest level empty even when the target observable was wrong. | The returned populations describe the endpoint. The sampled history of a driven cutoff-1 mode is (0, 1, 0). A larger-cutoff rerun reveals the vacuum probability near exp(-pi^2) at the final time. Sampling can miss an excursion between samples. |
| A site selected by both name and index could double a spin contribution. Self-rungs, invalid direct sites and a one-mode invalid boundary could pass validation. Empty model output failed downstream. | Physical names are canonicalized, invalid sites and bonds fail at construction, and an empty Hamiltonian is zero for dense, sparse and matrix-free actions and all three closed propagators. |
| Unsigned couplings could wrap to +255. Scalar dtype validation, shared dtype attributes and readout validation depended on the entry point. | Integer couplings enter arithmetic in the configured dtype, foreign floating dtypes fail checks and populations validate register shape even for frozen or qudit-only registers. Quimera owns its dtype attributes. |
| Boson loss, thermal pumping and number dephasing lacked a public mixed-register dynamics interface. | The Lindblad and trajectory APIs accept named jumps. Tests cover pure loss, pure pump, dephasing, a truncated thermal fixed point, simultaneous qudit and boson jumps, frozen channels and seeded per-channel counts. At rate 0.4 from Fock level 2, RK4 gives mean occupation 1.340640092072 at t=1, within 1.2e-12 of 2 exp(-0.4). |

The original suite had 223 passes and one failure caused by the engine-version fixture. The intermediate explicit-dtype version passed 229 tests. The standalone suite replaces the shared-configuration and version-pin tests with local configuration, isolation and numerical regressions. [Numerical regressions](tests/test_audit_regressions.py), [open systems](tests/test_open_system_dynamics.py), [package checks](tests/test_standalone.py).

## Dense, sparse and matrix-free implementations

| Operation | Representation and JAX execution |
|---|---|
| Hamiltonian assembly | Dense construction returns a configured JAX matrix for small registers. SciPy CSR assembly uses sparse Kronecker products. A supplied complex SciPy sparse local factor retains sparse storage on the sparse and structured paths. |
| Hamiltonian action | Narrow bands use Fock-axis shifts. Irregular sparse coordinates use gather and segment reduction. Small dense products use a blocked contraction. Large dense products act on one site at a time to avoid forming the product matrix. Prepared actions accept dynamic coefficients. |
| Closed propagation | Matrix-free RK4 and Lanczos call the structured action inside compiled scans. The full-matrix solver uses the dense Hermitian exponential. Lanczos uses two reorthogonalization passes and a projected dense exponential per step. |
| Lindblad evolution | Matrix-free RK4 uses a compiled time scan. Loss and pump use shifts on ket and bra and diagonal damping. Number dephasing uses level differences directly. Dense or sparse custom jumps retain local contractions. The dense reference explicitly allocates a D^2 by D^2 Liouvillian. |
| Trajectories | Independent trajectories are batched by `vmap`. A compiled `lax.scan` carries the state, random key and jump counts. The first-order stochastic method needs a time-step and ensemble-size convergence check. |
| Boson observables | Ket marginals sum squared amplitudes. Density marginals use the density diagonal. Each state's joint probabilities are shared across its modes. For 256, 512 and 1024 levels the pure-state readout JAX traces contained no square intermediate. |

At 1024 levels the CSR number operator used 24,560 bytes for data and indices. The equivalent complex128 dense matrix takes 16,777,216 bytes. CSR retained 6,128 bytes at 256 levels and 12,272 bytes at 512. These are storage sizes, excluding temporary allocations and object headers.

### Timings on two CPU cores

Times are synchronized medians after warm-up except for the one-time setup measurement. The Hamiltonian case uses one qubit, a cutoff-127 cavity, number and Kerr terms, a spin field and Jaynes-Cummings couplings. Preparing the action took 111.3 ms in a fresh process. The repeated ordinary general call took 4.68 ms, ordinary banded call 4.78 ms, and compiled prepared banded call 0.170 ms. Outputs agreed entry by entry in this run. Both ordinary calls include Python validation and plan construction. [Hamiltonian benchmark](benchmarks/benchmark_banded_action.py).

The bath benchmark advances the same one-mode density matrix through eight RK4 steps at rates (0.6, 0.2, 0.125). Both compiled variants use the same integrator and precision. One receives named jumps and one receives equivalent dense local matrices. Compiler temporary storage estimates exclude arguments, outputs and allocator overhead. [Lindblad benchmark](benchmarks/benchmark_lindblad.py).

| Cutoff | Compiled named jumps | Compiled dense local jumps | Named / dense temporary bytes | Maximum entry difference |
|---:|---:|---:|---:|---:|
| 7 | 0.545 ms | 4.749 ms | 8,008 / 14,664 | 0 |
| 63 | 17.31 ms | 109.97 ms | 491,848 / 2,621,960 | 5.42e-20 |

At cutoff 7 the full dense Liouvillian exponential took 1.76 ms and agreed with RK4 to 1.68e-15. These measurements cover the indicated cases on CPU. GPU throughput and gradients on large registers were outside this benchmark.

A counted-trajectory benchmark used a cutoff-15 mode starting at occupation 4, with loss, pump and number dephasing. The compiled function advances 50 steps and returns every final ket and count. The table gives synchronized medians over 15 keys. Throughput measures simulated trajectory steps, including sampling.

| Batch size | Time for 50 steps | Trajectory steps per second |
|---:|---:|---:|
| 1 | 0.367 ms | 136,224 |
| 32 | 1.636 ms | 978,233 |
| 128 | 3.126 ms | 2,047,180 |

## Independent accuracy control

The post-repair control used a 12-dimensional mixed register with dimensions (3,1,2,2), a frozen mode, reversed operator order, a three-site term, random complex ket and mixed-state inputs and couplings -0.71, 0 and 0.93. NumPy Kronecker products and SciPy exponentials supplied the reference. The duration was 0.2, with step 0.1 and dimension 10 for Krylov, and step 0.01 for RK4.

| Check | Largest absolute entry error |
|---|---:|
| Dense and sparse Hamiltonians | 0 |
| General and banded actions | 1.39e-17 |
| Full-matrix propagation | 2.78e-16 |
| Krylov propagation | 4.01e-16 |
| RK4 propagation | 6.87e-13 |
| Occupation distributions | 4.80e-13 |

## Reproduce from the Quimera directory

```bash
python -m pip install ".[test]"
export QUIMERAJAX_PRECISION=double QUIMERAJAX_DEVICE=cpu JAX_PLATFORMS=cpu
python -m pytest -q
python benchmarks/benchmark_banded_action.py
python benchmarks/benchmark_lindblad.py --trajectory-batches 1 32 128
```

For large or traced RK4 problems, check the spectral scale and halve the time step to verify the observable. For any truncated mode, rerun at a larger cutoff. For many-body density matrices the state itself occupies O(D^2) storage even with a matrix-free solver.
