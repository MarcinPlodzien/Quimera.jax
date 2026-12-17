# Changelog

Versions follow [semantic versioning](https://semver.org); before 1.0 a minor version may break the API. Details,
reproductions and tests of every fix are in [TO_FIX.md](TO_FIX.md).

## 0.1.2 (2026-12-17)

Models with many trained matrix operators on one qudit (timings in
[benchmarks/benchmark_trained_operators_results.md](benchmarks/benchmark_trained_operators_results.md)).

- `model_builders.get_displacement_terms` sums the terms of the expansion that act on one qudit alone into one
  matrix on that qudit, each sum one contraction; it returns the same operator in fewer terms (two for one qudit
  with any number of matrix operators).
- `model_builders.get_stacked_displacement_terms`: the displacement Hamiltonian for operators on one qudit given as
  one array (A, d, d).
- `ground_states.get_stacked_local_expectation_values`: expectation values of operators on one site given as one
  array; `get_local_expectation_values` contracts all operators of a site at once.
- `ground_states.find_ground_state_with_full_matrix`: the energy carries the Hellmann-Feynman rule (forward,
  reverse, batched, twice differentiable); the dense solver builds the matrix once and fixes the phase of the
  returned states only.
- The derivative rule of `find_ground_state_with_lanczos` is compiled once per structure, so a gradient taken
  outside `jax.jit` no longer traces the linear solve at every call.

## 0.1.1 (2026-12-17)

Ground states, thermal states and the displacement Hamiltonian.

- `ground_states`: ground state and lowest few eigenstates of a register Hamiltonian, by restarted Lanczos on the
  matrix-free action (`find_ground_state_with_lanczos`, `find_low_lying_states_with_lanczos`, locking for degenerate
  levels) and by full diagonalisation (`find_ground_state_with_full_matrix`,
  `find_low_lying_states_with_full_matrix`, `get_eigensystem_with_full_matrix`); measured residuals, convergence
  flags, the gap and a degeneracy flag; `get_local_expectation_values` for states and density tensors.
  The Lanczos ground state and energy are differentiable in the coefficients in both modes and in batches
  (Hellmann-Feynman and a matrix-free linear solve for the state response); `get_two_shift_derivative`.
- `model_builders.get_displacement_terms`: H(x) = (1/2) sum_a (X_a - x_a)^2 expanded into ordinary terms, with x in
  the coefficients only.
- `thermal_states`: Gibbs states of a register Hamiltonian as density tensors in the computational basis
  (`prepare_thermal_state_with_full_matrix`, `prepare_thermal_state_from_eigenstates`), Boltzmann weights, energy,
  entropy and ln Z, and `get_thermal_local_expectation_values` without a density tensor.

## 0.1.0 (2026-12-17)

First public release. Quimera ships its tensor, spin, unitary and Lindblad kernels and owns its precision configuration.
Boson baths support loss, thermal pumping and number dephasing, density evolution and per-channel trajectory
counts. See the implementation audit for the numerical, validation and cutoff-diagnostic repairs.
Six argument checks inherited from the former engine, which no module called and whose unitarity message pointed to a
function Quimera does not have, are removed from `type_checks`.
The displacement and squeezing operators and the dense Lindblad propagator use `matrix_exponential.expm` in place
of `jax.scipy.linalg.expm`, which loses up to 1e-9 for 1-norms just below its scaling thresholds (D(1.5 - 0.7i)
at n_max = 11 differed from `qutip.displace` by 1.5e-10; now 4e-16).

### Private development before the first release (2026-12-07)

Phases 0 to 2 of [PLAN.md](PLAN.md).

### Precision controls

- The configuration dtype attributes immediately reflect a precision selected through either Quimera or Qraken.
- Real couplings, times, and thermal occupations validate the dtype of NumPy and JAX scalar inputs before conversion.
  Model builders perform arithmetic on integer inputs in the configured real dtype.
- Occupation readouts validate state dtype and shape for frozen modes and qudit-only registers.

### Phase 2

Phase 2 of [PLAN.md](PLAN.md): time evolution, truncation diagnostics, model builders.

#### Added

- `closed_system_dynamics`: `evolve_with_krylov`, `evolve_with_runge_kutta`, `evolve_with_full_matrix` for state and
  density tensors (the propagators of Qraken.jax on the engine terms), each returning the state, the error estimate and
  the top-level population of every boson; `get_evolution_operator` on the user register.
- `boson_observables`: occupation distribution, mean occupation, top-level populations.
- `model_builders`: mixed-field Ising chain, Bose-Hubbard chain, Jaynes-Cummings / Tavis-Cummings, Rabi / Dicke, and
  rungs between listed pairs (qubit-qubit XX, YY, ZZ, XY; qubit-boson rabi, holstein, jaynes_cummings, dispersive,
  X and Z quadratures).
- Tests: vacuum Rabi oscillations with sqrt(n + 1), exact Kerr revival, driven oscillator converging with n_max, Rabi
  model against qutip.sesolve, density tensors against U rho U^dagger, n_max = 0 bosons, the truncation diagnostic;
  every builder against QuTiP; 224 tests in double and single precision.

#### Changed

- The cutoff is written n_max everywhere (author): `boson(n_max, name)`, `get_annihilation_operator(n_max)`, ...
- "Boson occupation" instead of "photon number" (author): `get_occupation_distribution`, `get_mean_occupation`,
  `prepare_fock_state(occupation, n_max)`, `prepare_thermal_state(mean_occupation, n_max)`.

### Phase 1

Phase 1 of [PLAN.md](PLAN.md): typed registers, boson operators and states, Hamiltonians with typed factors, and the
matrix-free action of H in two methods.

#### Added

- `registers`: the two site types `qudit(dimension, name)` and `boson(n_max, name)`; registers with unique names;
  the engine register given to Qraken.jax without the cutoff-0 bosons.
- `boson_operators`: a, a^dagger, n, x, p, parity, identity as labels; products of labels in the written order;
  Kerr; displacement and squeezing (exponentials of the truncated generators, as QuTiP; differentiable); beam splitter,
  two-mode squeezing and cross-Kerr; `get_diagonals`.
- `states`: Fock, coherent (`"truncated_series"` or `"displacement"`, explicit), squeezed vacuum, cat, thermal (with
  the weight beyond the cutoff), qudit basis states, product states, reshape to and from the engine register.
- `hybrid_register`: terms written as products of typed local factors (labels, label products, complex matrices), type
  errors for factors on the wrong site type, translation into Qraken.jax terms, `get_full_matrix`, `get_sparse_matrix`
  (SciPy, independent of Qraken.jax), `apply_hamiltonian` with `"general"` (Qraken.jax) or `"banded"` (shifts for
  bosonic label factors, about twice as fast, compiled once per structure).
- `type_checks.get_complex_scalar`: coefficients and amplitudes of a foreign precision are refused.
- Cutoff 0 admitted: the mode is frozen in its vacuum and the register is the qudit register alone (checked against
  Qraken.jax on the qudits).
- Tests: registers, boson operators and states against QuTiP and exact formulas, hybrid Hamiltonians against an
  independent numpy reference, QuTiP, both methods, sparse and dense; 191 tests, double and single precision.
- `benchmarks/benchmark_banded_action.py`.

### Phase 0

Phase 0 of [PLAN.md](PLAN.md): the repository skeleton. No physics yet.

#### Added

- `configuration`: precision and device chosen explicitly, shared with Qraken.jax (setters forward to
  `qrakenjax.configuration`; `QUIMERAJAX_PRECISION` / `QUIMERAJAX_DEVICE`, and conflicting `QRAKENJAX_` variables
  refused).
- `type_checks`: the complex-array rule of Qraken.jax (re-exported), qudit dimensions (d >= 2) and mode cutoffs
  (n_max >= 0; cutoff 0 keeps the vacuum only), integers only.
- Qraken.jax pinned to 0.1.0 (`pyproject.toml`, `quimerajax.REQUIRED_QRAKENJAX_VERSION`, CI tag), any other version
  refused on import.
- Tests: configuration (fresh processes), type checks, engine pin and versions, source rules, dtype literals. CI on
  the CPU in double precision.
- `CONVENTIONS.md`, `TO_FIX.md`, `CITATION.cff`, `docs/METHODS_DETAILS.md` (sections 1-2).
